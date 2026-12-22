"""Which subject is a paper? Its words, its citations, or both.

ogbn-arxiv from the Open Graph Benchmark (Hu and others, 2020), https://ogb.stanford.edu/docs/nodeprop/:
169,343 computer-science papers on arXiv, the citations among them, a 128-number summary of each title and
abstract, and 40 subject areas. Licence ODC-BY; built on the Microsoft Academic Graph. It is downloaded here
and not redistributed.
"""

import io
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch import nn

from pyds.core.data import fetch

URL = "https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip"
MD5 = "0ffca92e524249099541ba75cd9235ac"
PARTS = ("train", "valid", "test")  # published up to 2017, in 2018, and from 2019 on


def load_arxiv(folder):
    """Download once and check. (features, labels, citations (2, m), {part: paper numbers})"""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(fetch(URL, folder / "arxiv.zip", MD5)) as archive:

        def table(name, kind):
            data = io.BytesIO(archive.read(f"arxiv/{name}.csv.gz"))
            return pd.read_csv(data, header=None, compression="gzip", dtype=kind).to_numpy()

        features = table("raw/node-feat", np.float32)
        labels = table("raw/node-label", np.int64).ravel()
        citations = table("raw/edge", np.int64).T
        split = {part: table(f"split/time/{part}", np.int64).ravel() for part in PARTS}
    return features, labels, citations, split


def neighbours(citations, n, self_loops=False):
    """The citation graph, direction forgotten, as D^-1/2 A D^-1/2: one step of averaging over neighbours."""
    a = sp.coo_array((np.ones(citations.shape[1]), (citations[0], citations[1])), shape=(n, n)).tocsr()
    a = a + a.T
    if self_loops:
        a = a + sp.eye_array(n)
    a.data[:] = 1
    degree = a.sum(axis=1)
    scale = sp.diags_array(np.divide(1, np.sqrt(degree), out=np.zeros(n), where=degree > 0))
    return (scale @ a @ scale).tocsr().astype(np.float32)


def spread(a, start, alpha, rounds=50):
    """Repeatedly take `alpha` of the neighbours' average and the rest from where each paper started."""
    values = start
    for _ in range(rounds):
        values = alpha * (a @ values) + (1 - alpha) * start
    return values


def one_hot(labels, known, classes):
    """A row per paper: its subject if it is one of the `known`, else zeros."""
    table = np.zeros((len(labels), classes), np.float32)
    table[known, labels[known]] = 1
    return table


def propagate_labels(a, labels, train, classes, alpha):
    """No words at all: each paper gets the subject that spreads to it from the labelled ones."""
    return spread(a, one_hot(labels, train, classes), alpha).argmax(axis=1)


def correct_and_smooth(a, chances, labels, train, correct, smooth, scale):
    """Mend a classifier's chances using the graph (Huang and others, 2020).

    Its mistakes on the training papers spread to their neighbours and are added back, `scale` times over;
    then the training papers are set to their true subjects and the result is spread once more.
    """
    truth = one_hot(labels, train, chances.shape[1])
    mistakes = np.zeros_like(chances)
    mistakes[train] = truth[train] - chances[train]
    mended = chances + scale * spread(a, mistakes, correct)
    mended[train] = truth[train]
    return spread(a, mended, smooth).argmax(axis=1)


class Network(nn.Module):
    """Three layers. With a graph, each first averages every paper with those it cites and is cited by (a GCN)."""

    def __init__(self, inputs, classes, width, a=None):
        super().__init__()
        self.a = a
        self.layers = nn.ModuleList(nn.Linear(p, q) for p, q in [(inputs, width), (width, width), (width, classes)])
        self.norms = nn.ModuleList(nn.BatchNorm1d(width) for _ in range(2))

    def forward(self, h):
        for i, layer in enumerate(self.layers):
            h = layer(h if self.a is None else torch.sparse.mm(self.a, h))
            if i < 2:
                h = nn.functional.dropout(self.norms[i](h).relu(), 0.5, self.training)
        return h


def as_tensor(a):
    a = a.tocsr()
    parts = (torch.from_numpy(np.asarray(p)) for p in (a.indptr.astype(np.int64), a.indices.astype(np.int64), a.data))
    return torch.sparse_csr_tensor(*parts, a.shape, check_invariants=False)


def train_network(features, labels, split, classes, a=None, width=256, epochs=300, seed=0, log_every=25):
    """Learn from the training papers and keep the epoch that does best on the validation papers.

    Returns (chances for every paper, seconds taken, number of weights).
    """
    torch.manual_seed(seed)
    x, y = torch.from_numpy(features), torch.from_numpy(labels)
    train, valid = (torch.from_numpy(split[part]) for part in ("train", "valid"))
    model = Network(x.shape[1], classes, width, None if a is None else as_tensor(a))
    optimiser = torch.optim.Adam(model.parameters(), lr=0.01)
    best, chances, start = -1.0, None, time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        optimiser.zero_grad()
        nn.functional.cross_entropy(model(x)[train], y[train]).backward()
        optimiser.step()
        model.eval()
        with torch.no_grad():
            out = model(x)
        score = (out[valid].argmax(1) == y[valid]).float().mean().item()
        if score > best:
            best, chances = score, out.softmax(1).numpy()
        if log_every and epoch % log_every == 0:
            each = (time.time() - start) / epoch
            print(
                f"seed {seed}, epoch {epoch}/{epochs}: validation {score:.3f}, best {best:.3f}, "
                f"{each * (epochs - epoch) / 60:.0f} min left",
                flush=True,
            )
    return chances, time.time() - start, sum(p.numel() for p in model.parameters())


def accuracy(predicted, labels, papers):
    return float(np.mean(predicted[papers] == labels[papers]))
