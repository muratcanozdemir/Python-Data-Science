"""From ranked abstracts to an answer: does the evidence support a claim, contradict it, or say nothing?

Chapter 27 finds the abstracts that bear on a scientific claim. Here a small reader looks at the best of them and gives
a verdict, which is the task SciFact (Wadden and others, 2020; claims CC-BY-4.0, abstracts ODC-By 1.0) was built for.
The labelled claims come from the authors' own release, as the BEIR copy of chapter 27 keeps only which abstracts bear
on a claim and not whether each supports it. The readers are natural-language-inference models, which are given a
premise and a claim and give the chances that the premise entails the claim, is neutral to it, or contradicts it:
cross-encoder/nli-deberta-v3-xsmall (Apache-2.0) and MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli (MIT; He
and others, 2021, trained on MultiNLI, FEVER, ANLI, LingNLI and WANLI).
"""

import json
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from pyds.core.data import fetch
from pyds.language.search import best

URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
MD5 = "cb7da4d8609e30f2c7483b61aa447f7e"
VERDICTS = ("SUPPORT", "CONTRADICT", "NOT ENOUGH INFO")
READERS = {
    "small reader": ("cross-encoder/nli-deberta-v3-xsmall", "a150876415327c80daeff35ca6f68f5ed8cf5c24"),
    "large reader": (
        "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
        "b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7",
    ),
}


def load_labelled(folder):
    """Download once and check. Returns the ids, titles and sentences of the 5,183 abstracts and, for "train" and "dev",
    a list of (claim, {abstract id: SUPPORT or CONTRADICT}) with an empty dictionary for a claim with no evidence."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fetch(URL, folder / "data.tar.gz", MD5)) as archive:

        def rows(name):
            return [json.loads(line) for line in archive.extractfile(f"data/{name}.jsonl").read().decode().splitlines()]

        corpus = rows("corpus")
        claims = {
            split: [
                (c["claim"], {int(doc): ev[0]["label"] for doc, ev in c["evidence"].items()})
                for c in rows(f"claims_{split}")
            ]
            for split in ("train", "dev")
        }
    ids = [d["doc_id"] for d in corpus]
    return ids, [d["title"] for d in corpus], [d["abstract"] for d in corpus], claims


def claim_verdict(evidence):
    """The claim's label: that of its evidence (SciFact's agrees, bar a few), else no evidence."""
    if not evidence:
        return VERDICTS[2]
    return Counter(evidence.values()).most_common(1)[0][0]


def best_sentences(scores, k=3):
    """Positions of the k best-scoring sentences, in the order they stand in the abstract."""
    return sorted(best(np.asarray(scores), k).tolist())


def premise(title, sentences, chosen):
    return title + ". " + " ".join(sentences[i] for i in chosen)


class Reader:
    """A natural-language-inference model: chances (entailed, neutral, contradicted) per premise."""

    def __init__(self, tokenizer, model, length=256):
        self.tokenizer, self.model, self.length = tokenizer, model.eval(), length
        names = {i: n.lower() for i, n in model.config.id2label.items()}
        self.columns = [
            next(i for i, n in names.items() if n == want) for want in ("entailment", "neutral", "contradiction")
        ]

    def __call__(self, premises, claim, batch=8):
        out = []
        for start in range(0, len(premises), batch):
            part = list(premises[start : start + batch])
            pairs = self.tokenizer(
                part,
                [claim] * len(part),
                padding=True,
                truncation="only_first",
                max_length=self.length,
                return_tensors="pt",
            )
            with torch.inference_mode():
                out.append(self.model(**pairs).logits.softmax(-1)[:, self.columns])
        return torch.cat(out).numpy() if out else np.zeros((0, 3))


def load_reader(name):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    repo, revision = READERS[name]
    return Reader(
        AutoTokenizer.from_pretrained(repo, revision=revision),
        AutoModelForSequenceClassification.from_pretrained(repo, revision=revision),
    )


def verdict_features(probabilities, retrieval_scores):
    """What the verdict is decided on, from the reader's chances for each abstract read (rows) and the abstracts'
    retrieval scores: the strongest entailment, the strongest contradiction, and the best retrieval score."""
    p = np.asarray(probabilities)
    if not len(p):
        return np.array([0.0, 0.0, float(np.min(retrieval_scores)) if len(retrieval_scores) else 0.0])
    return np.array([p[:, 0].max(), p[:, 2].max(), float(np.max(retrieval_scores))])


def fit_verdict(features, verdicts, seed=0):
    """A logistic regression from `verdict_features` to a verdict, fitted on claims the reader was not tested on."""
    return LogisticRegression(max_iter=1000, random_state=seed, class_weight="balanced").fit(
        features, [VERDICTS.index(v) for v in verdicts]
    )


def scores(truth, predicted):
    """Accuracy and macro F1 of verdicts (indices into VERDICTS)."""
    truth, predicted = np.asarray(truth), np.asarray(predicted)
    return {
        "accuracy": float((truth == predicted).mean()),
        "macro F1": float(f1_score(truth, predicted, labels=[0, 1, 2], average="macro", zero_division=0)),
    }
