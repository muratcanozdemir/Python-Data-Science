"""Choose chapter 15's settings on the training claims only; the test claims are never scored here.

uv run python -u tuning/search.py > tuning/search.txt 2>&1    (about half an hour on 12 threads)
"""

import logging
import os
import time

import numpy as np
import torch
from transformers.utils import logging as hf

from pyds import search as s

logging.basicConfig(format="%(asctime)s %(message)s", datefmt="%H:%M:%S", level=logging.INFO)
log = logging.getLogger("tune")
SAMPLE = 200
logging.getLogger("httpx").setLevel(logging.WARNING)
hf.set_verbosity_error()
hf.disable_progress_bar()
torch.set_num_threads(12)
documents, ids, splits = s.load_scifact("book/data/scifact")
queries, relevant = splits["train"]
log.info("%d documents, %d train claims, 12 threads of %d", len(documents), len(queries), os.cpu_count())


def score(rankings):
    return {k: round(float(v.mean()), 4) for k, v in s.evaluate(rankings, ids, relevant).items()}


tried = {}
for stop in (None, "english"):
    for k1 in (0.6, 0.9, 1.2, 1.6, 2.0):
        for b in (0.4, 0.6, 0.75, 0.9):
            m = s.BM25(documents, k1, b, stop)
            tried[(stop, k1, b)] = score([m.search(q) for q in queries])
top = max(tried, key=lambda k: tried[k]["nDCG@10"])
log.info("BM25 best %s %s; default %s", top, tried[top], tried[(None, 1.2, 0.75)])
index = s.BM25(documents, top[1], top[2], top[0])
bm25 = [index.search(q) for q in queries]

dense = {}
for name in s.ENCODERS:
    log.info("embedding the corpus with %s", name)
    enc = s.load_encoder(name)
    vectors = enc.documents(documents)
    asked = enc.queries(queries)
    dense[name] = [s.best(vectors @ q, 100) for q in asked]
    log.info("%s %s", name, score(dense[name]))
chosen = max(dense, key=lambda n: score(dense[n])["nDCG@10"])
hybrids = {}
for damping in (10, 60):
    for name in dense:
        hybrids[name, damping] = [s.fuse([a, c], damping=damping) for a, c in zip(bm25, dense[name], strict=True)]
        log.info("hybrid BM25+%s damping %d %s", name, damping, score(hybrids[name, damping]))
name, damping = max(hybrids, key=lambda h: score(hybrids[h])["nDCG@10"])

# reading 100 abstracts takes seconds a claim, so the depth is chosen on a random sample of the claims
sample = np.sort(np.random.default_rng(0).permutation(len(queries))[:SAMPLE])
queries, relevant = [queries[i] for i in sample], [relevant[i] for i in sample]
hybrid = [hybrids[name, damping][i] for i in sample]
log.info("reranking the top 100 of BM25+%s damping %d for %d claims", name, damping, len(queries))
log.info("those claims before reranking %s", score(hybrid))
rerank = s.load_reranker()
scores = []
start = last = time.time()
for i, (q, r) in enumerate(zip(queries, hybrid, strict=True)):
    scores.append(rerank(q, [documents[d] for d in r]))
    if time.time() - last > 60 or i + 1 == len(queries):
        last = time.time()
        left = (last - start) / (i + 1) * (len(queries) - i - 1)
        log.info("claim %d of %d, %.0f s gone, about %.0f s left", i + 1, len(queries), last - start, left)
for k in (10, 20, 50, 100):
    reordered = [s.reorder(r, x[:k]) for r, x in zip(hybrid, scores, strict=True)]
    log.info("rerank top %d %s", k, score(reordered))
log.info("done")
