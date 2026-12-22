"""Find the research abstracts that bear on a scientific claim: by words, by meaning, and by reading both.

SciFact (D. Wadden et al., 2020), as packaged in BEIR (N. Thakur et al., 2021),
https://github.com/allenai/scifact: claims under CC-BY-4.0, abstracts from S2ORC under ODC-By 1.0.
Encoders: all-MiniLM-L6-v2 (Apache-2.0) and bge-small-en-v1.5 (MIT). Reranker: ms-marco-MiniLM-L6-v2
(Apache-2.0, trained on MS MARCO, whose data is offered for non-commercial research).
BM25 (Robertson and Zaragoza, 2009) and reciprocal rank fusion (Cormack et al., 2009) are written out here.
"""

import csv
import json
import logging
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from torch.nn import functional as F

from pyds.core.data import fetch

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
MD5 = "5f7d1de60b170fc8027bb7898e2efca1"
RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
# name: (model, revision, how token vectors become one, words put before a query, longest input in tokens)
ENCODERS = {
    "MiniLM": ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", "mean", "", 256),
    "BGE": (
        "BAAI/bge-small-en-v1.5",
        "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        "first",
        "Represent this sentence for searching relevant passages: ",
        512,
    ),
}
LOG = logging.getLogger(__name__)


def load_scifact(folder):
    """Download once and check. Returns the abstracts, their ids, and for "train" and "test" the claims
    with the ids of the abstracts that bear on each."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(fetch(URL, folder / "scifact.zip", MD5)) as archive:

        def lines(name):
            return archive.read(f"scifact/{name}").decode().splitlines()

        corpus = [json.loads(line) for line in lines("corpus.jsonl")]
        claims = {q["_id"]: q["text"] for q in map(json.loads, lines("queries.jsonl"))}
        splits = {}
        for split in ("train", "test"):
            relevant = {}
            for row in csv.DictReader(lines(f"qrels/{split}.tsv"), delimiter="\t"):
                if int(row["score"]) > 0:
                    relevant.setdefault(row["query-id"], set()).add(row["corpus-id"])
            splits[split] = ([claims[q] for q in relevant], list(relevant.values()))
    documents = [f"{d['title']} {d['text']}" for d in corpus]
    return documents, [d["_id"] for d in corpus], splits


def best(scores, k):
    """The positions of the k highest scores, highest first; ties go to the earlier position."""
    return np.argsort(-scores, kind="stable")[:k]


class BM25:
    """Score documents by the query words they hold: rare words count for more, repeats for less and less,
    and long documents are marked down."""

    def __init__(self, documents, k1=1.2, b=0.75, stop_words=None):
        self.words = CountVectorizer(token_pattern=r"(?u)\b\w+\b", stop_words=stop_words)
        counts = self.words.fit_transform(documents).tocoo()
        length = np.asarray(counts.sum(axis=1)).ravel()
        holding = np.bincount(counts.col, minlength=counts.shape[1])
        idf = np.log1p((len(documents) - holding + 0.5) / (holding + 0.5))
        norm = k1 * (1 - b + b * length[counts.row] / length.mean())
        weights = idf[counts.col] * counts.data / (counts.data + norm)
        self.weights = sparse.csc_matrix((weights, (counts.row, counts.col)), shape=counts.shape)

    def scores(self, query):
        asked = self.words.transform([query])
        return np.asarray(self.weights[:, asked.indices] @ asked.data, float).ravel()

    def search(self, query, k=100):
        return best(self.scores(query), k)


class Encoder:
    """A pretrained model that turns a text into one vector of length 1."""

    def __init__(self, tokenizer, model, pooling, prefix, length):
        self.tokenizer, self.model = tokenizer, model.eval()
        self.pooling, self.prefix, self.length = pooling, prefix, length

    def __call__(self, texts):
        batch = self.tokenizer(texts, padding=True, truncation=True, max_length=self.length, return_tensors="pt")
        with torch.inference_mode():
            tokens = self.model(**batch).last_hidden_state
        if self.pooling == "first":
            vectors = tokens[:, 0]
        else:
            mask = batch["attention_mask"][:, :, None]
            vectors = (tokens * mask).sum(dim=1) / mask.sum(dim=1)
        return F.normalize(vectors, dim=1).numpy()

    def documents(self, documents, batch=32):
        # texts of like length go together, so little time goes on padding
        order = np.argsort([len(d) for d in documents], kind="stable")
        parts = [self([documents[i] for i in order[start : start + batch]]) for start in _progress(order, batch)]
        vectors = np.concatenate(parts)
        return vectors[np.argsort(order)]

    def queries(self, queries):
        return self([self.prefix + q for q in queries])


def _progress(items, batch, every=30):
    """The start of each batch, logging how far along and how long is left."""
    begun = last = time.time()
    for start in range(0, len(items), batch):
        yield start
        done, now = min(start + batch, len(items)), time.time()
        if now - last > every or done == len(items):
            left = (now - begun) / done * (len(items) - done)
            LOG.info("%d of %d, %.0f s gone, about %.0f s left", done, len(items), now - begun, left)
            last = now


def load_encoder(name):
    from transformers import AutoModel, AutoTokenizer

    repo, revision, pooling, prefix, length = ENCODERS[name]
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
    return Encoder(tokenizer, AutoModel.from_pretrained(repo, revision=revision), pooling, prefix, length)


class Reranker:
    """A model that reads a query and a document together and says how well the one answers the other."""

    def __init__(self, tokenizer, model, length=512):
        self.tokenizer, self.model, self.length = tokenizer, model.eval(), length

    def __call__(self, query, documents, batch=32):
        # documents of like length go together, so little time goes on padding
        order = np.argsort([len(d) for d in documents], kind="stable")
        scores = []
        for start in range(0, len(documents), batch):
            part = [documents[i] for i in order[start : start + batch]]
            pairs = self.tokenizer(
                [query] * len(part),
                part,
                padding=True,
                truncation="only_second",
                max_length=self.length,
                return_tensors="pt",
            )
            with torch.inference_mode():
                scores.append(self.model(**pairs).logits[:, 0])
        return torch.cat(scores).numpy()[np.argsort(order)]


def load_reranker():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(RERANKER, revision=RERANKER_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(RERANKER, revision=RERANKER_REVISION)
    return Reranker(tokenizer, model)


def fuse(rankings, k=100, damping=60):
    """Reciprocal rank fusion: each list gives a document 1 / (damping + its rank), and the sums are ranked."""
    total = {}
    for ranking in rankings:
        for rank, document in enumerate(ranking, 1):
            total[document] = total.get(document, 0) + 1 / (damping + rank)
    return np.array(sorted(total, key=lambda d: (-total[d], d))[:k])


def reorder(ranking, scores):
    """The first len(scores) of a ranking put in the order of their scores; the rest stay where they were."""
    head = ranking[: len(scores)]
    return np.concatenate([head[best(np.asarray(scores), len(head))], ranking[len(scores) :]])


def ndcg(found, relevant, k=10):
    """How near the top the relevant documents are: 1 if they fill the first places."""
    gained = sum(1 / np.log2(rank + 1) for rank, d in enumerate(found[:k], 1) if d in relevant)
    ideal = sum(1 / np.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return gained / ideal


def recall(found, relevant, k=100):
    return len(relevant & set(found[:k])) / len(relevant)


def reciprocal_rank(found, relevant, k=10):
    return next((1 / rank for rank, d in enumerate(found[:k], 1) if d in relevant), 0.0)


def evaluate(rankings, ids, relevant):
    """Per-query scores for rankings given as positions in the corpus: {measure: array (queries,)}."""
    found = [[ids[i] for i in ranking] for ranking in rankings]
    measures = {"nDCG@10": ndcg, "MRR@10": reciprocal_rank, "recall@100": recall}
    return {name: np.array([f(d, r) for d, r in zip(found, relevant, strict=True)]) for name, f in measures.items()}
