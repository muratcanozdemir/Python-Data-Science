"""Which paper will cite which? Link prediction on the citation graph, from neighbour counts to graph networks.

The graph is ogbn-arxiv (see `pyds.tables.graph`), with the direction of each citation forgotten. A random share of its
edges is hidden. Every method sees only the graph that is left and ranks pairs of papers by how likely they are to be
joined. A method is scored on the hidden edges, each against 1,000 random papers that the first paper does not cite:
the rank of the true partner among them gives the mean reciprocal rank and the hit rate at 10 and at 50, as in the
Open Graph Benchmark's citation task.

The methods are the neighbour counts of Liben-Nowell and Kleinberg (2003), the similarity of two papers' own text
summaries, node2vec with p = q = 1 (Grover and Leskovec, 2016, which is DeepWalk), a graph autoencoder in the style of
Kipf and Welling (2016) whose graph layers are the averaging of GraphSAGE (Hamilton and others, 2017) done once, and a
gradient-boosted model that is given all of their scores.
"""

import math
import time

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from torch import nn


def unique_edges(citations):
    """Each pair of papers once, as (a, b) with a < b: direction forgotten, self-citations and repeats dropped."""
    a, b = np.minimum(citations[0], citations[1]), np.maximum(citations[0], citations[1])
    pairs = np.unique(np.stack([a[a != b], b[a != b]], axis=1), axis=0)
    return pairs


def hide_edges(edges, valid_share, test_share, seed):
    """Split the edges at random into (kept for the graph, validation edges, test edges)."""
    order = np.random.default_rng(seed).permutation(len(edges))
    n_valid, n_test = int(valid_share * len(edges)), int(test_share * len(edges))
    return edges[order[n_valid + n_test :]], edges[order[:n_valid]], edges[order[n_valid : n_valid + n_test]]


def adjacency(edges, n):
    """The graph as a symmetric 0/1 sparse matrix."""
    a = sp.coo_array((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()
    a = a + a.T
    a.data[:] = 1
    return a.tocsr()


class EdgeSet:
    """Fast membership test for pairs of papers, in either order."""

    def __init__(self, edges, n):
        self.n = n
        self.keys = np.unique(np.concatenate([edges[:, 0] * n + edges[:, 1], edges[:, 1] * n + edges[:, 0]]))

    def __contains__(self, pair):
        return bool(np.isin(pair[0] * self.n + pair[1], self.keys))

    def has(self, a, b):
        return np.isin(a * self.n + b, self.keys)


def random_partners(sources, known, n, count, seed):
    """`count` random papers for each source, none joined to it in the full graph: shape (len(sources), count)."""
    rng = np.random.default_rng(seed)
    out = rng.integers(n, size=(len(sources), count))
    for _ in range(10):
        bad = known.has(np.repeat(sources, count), out.ravel()).reshape(out.shape) | (out == sources[:, None])
        if not bad.any():
            break
        out[bad] = rng.integers(n, size=bad.sum())
    return out


# ----- scores for pairs of papers: every function takes arrays a, b and returns one score per pair -----


def common_neighbours(adj, a, b, chunk=200_000):
    out = np.empty(len(a))
    for i in range(0, len(a), chunk):
        out[i : i + chunk] = np.asarray(adj[a[i : i + chunk]].multiply(adj[b[i : i + chunk]]).sum(1)).ravel()
    return out


def weighted_common_neighbours(adj, weights, a, b, chunk=200_000):
    """The sum over shared neighbours of `weights[neighbour]`: Adamic-Adar and resource allocation are two choices."""
    weighted = adj @ sp.diags_array(weights)
    out = np.empty(len(a))
    for i in range(0, len(a), chunk):
        out[i : i + chunk] = np.asarray(weighted[a[i : i + chunk]].multiply(adj[b[i : i + chunk]]).sum(1)).ravel()
    return out


def degree_of(adj):
    return np.asarray(adj.sum(1)).ravel()


def adamic_adar(adj, a, b):
    d = degree_of(adj)
    return weighted_common_neighbours(
        adj, np.divide(1, np.log(np.maximum(d, 2)), where=d > 0, out=np.zeros(len(d))), a, b
    )


def resource_allocation(adj, a, b):
    d = degree_of(adj)
    return weighted_common_neighbours(adj, np.divide(1, d, where=d > 0, out=np.zeros(len(d))), a, b)


def jaccard(adj, a, b):
    d = degree_of(adj)
    shared = common_neighbours(adj, a, b)
    return shared / np.maximum(d[a] + d[b] - shared, 1)


def preferential_attachment(adj, a, b):
    d = degree_of(adj)
    return d[a] * d[b]


def cosine(vectors, a, b, chunk=500_000):
    """Cosine of the angle between two papers' own 128-number text summaries; nothing from the graph."""
    unit = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
    out = np.empty(len(a))
    for i in range(0, len(a), chunk):
        out[i : i + chunk] = (unit[a[i : i + chunk]] * unit[b[i : i + chunk]]).sum(1)
    return out


def dot(embedding, a, b, chunk=500_000):
    out = np.empty(len(a))
    for i in range(0, len(a), chunk):
        out[i : i + chunk] = (embedding[a[i : i + chunk]] * embedding[b[i : i + chunk]]).sum(1)
    return out


HEURISTICS = {
    "common neighbours": common_neighbours,
    "Jaccard": jaccard,
    "Adamic-Adar": adamic_adar,
    "resource allocation": resource_allocation,
    "preferential attachment": preferential_attachment,
}


# ----- node2vec with p = q = 1 -----


def random_walks(adj, walks_per_node, length, seed):
    """Uniform random walks over the graph, all nodes at once: shape (walks_per_node * n, length)."""
    rng = np.random.default_rng(seed)
    n = adj.shape[0]
    indptr, indices = adj.indptr, adj.indices
    degree = np.diff(indptr)
    start = np.tile(np.arange(n), walks_per_node)
    walk = np.empty((len(start), length), dtype=np.int32)
    walk[:, 0] = start
    here = start.copy()
    for t in range(1, length):
        stuck = degree[here] == 0
        step = (rng.random(len(here)) * np.maximum(degree[here], 1)).astype(np.int64)
        here = np.where(stuck, here, indices[np.minimum(indptr[here] + step, len(indices) - 1)])
        walk[:, t] = here
    return walk


def train_node2vec(
    adj, seed, dim=64, walks_per_node=4, length=20, window=4, epochs=1, batch=16384, negatives=5, lr=0.01, log=print
):
    """Skip-gram with negative sampling over random walks, the way word2vec learns from sentences."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = adj.shape[0]
    walks = random_walks(adj, walks_per_node, length, seed)
    inside, outside = nn.Embedding(n, dim, sparse=True), nn.Embedding(n, dim, sparse=True)
    nn.init.normal_(inside.weight, std=1 / math.sqrt(dim))
    nn.init.zeros_(outside.weight)
    optimiser = torch.optim.SparseAdam([*inside.parameters(), *outside.parameters()], lr=lr)
    counts = np.bincount(walks.ravel(), minlength=n).astype(float)
    noise = torch.as_tensor(counts**0.75 / (counts**0.75).sum(), dtype=torch.float)
    started = time.time()
    offsets = [o for o in range(-window, window + 1) if o]
    total_batches = epochs * len(offsets) * math.ceil(walks.size / batch)
    done = 0
    for _epoch in range(epochs):
        for offset in rng.permutation(offsets):
            left = walks[:, max(0, -offset) : length - max(0, offset)].ravel()
            right = walks[:, max(0, offset) : length - max(0, -offset)].ravel()
            order = rng.permutation(len(left))
            for start in range(0, len(order), batch):
                idx = order[start : start + batch]
                centre, context = (
                    torch.as_tensor(left[idx], dtype=torch.long),
                    torch.as_tensor(right[idx], dtype=torch.long),
                )
                drawn = torch.multinomial(noise, len(idx) * negatives, replacement=True).view(len(idx), negatives)
                c = inside(centre)
                loss = -(
                    nn.functional.logsigmoid((c * outside(context)).sum(-1))
                    + nn.functional.logsigmoid(-(c.unsqueeze(1) * outside(drawn)).sum(-1)).sum(-1)
                ).mean()
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
                done += 1
                if done % 500 == 0:
                    each = (time.time() - started) / done
                    log(
                        f"node2vec seed {seed}: batch {done}/{total_batches}, loss {loss.item():.3f}, "
                        f"{each * (total_batches - done) / 60:.0f} min left"
                    )
    return inside.weight.detach().numpy()


# ----- a graph autoencoder: each paper's own summary, and its neighbours' averaged, one and two steps out -----


def mean_neighbours(edges, n):
    """Each paper's average over its neighbours, as a row-normalised sparse matrix."""
    a = adjacency(edges, n).astype(np.float32)
    degree = np.asarray(a.sum(1)).ravel()
    return (sp.diags_array(np.divide(1, degree, where=degree > 0, out=np.zeros(n, dtype=np.float32))) @ a).tocsr()


def with_neighbours(features, edges):
    """[own summary, neighbours' average, neighbours' neighbours' average] for every paper, from the edges given.

    This is the first step of a graph network: the averaging is done once,
    and what is learned is a small network on top of it, which is why it can be trained a batch of edges at a time.
    """
    mean = mean_neighbours(edges, len(features))
    first = mean @ features
    return np.hstack([features, first, mean @ first]).astype(np.float32)


class Encoder(nn.Module):
    def __init__(self, inputs, width, out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(inputs, width),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, out),
        )

    def forward(self, x):
        return self.net(x)


def train_graph_autoencoder(
    features, edges, seed, width=256, out=128, epochs=30, steps=20, lr=0.002, hold=0.3, batch=20_000, log=print
):
    """Learn to tell the kept edges from random pairs by the dot product of two papers' codes.

    Each epoch hides a random `hold` of the kept edges from the averaging and uses those as the edges to predict,
    so that the network cannot read an answer off a graph that already contains it. Returns the code of every paper,
    computed from all the kept edges.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(features)
    features = ((features - features.mean(0)) / (features.std(0) + 1e-6)).astype(np.float32)
    model = Encoder(3 * features.shape[1], width, out)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    known = EdgeSet(edges, n)
    started = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(edges))
        cut = int(hold * len(edges))
        target, message = edges[order[:cut]], edges[order[cut:]]
        inputs = torch.from_numpy(with_neighbours(features, message))
        for _ in range(steps):
            take = min(batch, len(target))
            positive = target[rng.choice(len(target), take, replace=False)]
            wrong = rng.integers(n, size=(take, 2))
            wrong = wrong[~known.has(wrong[:, 0], wrong[:, 1]) & (wrong[:, 0] != wrong[:, 1])]
            pairs = torch.as_tensor(np.vstack([positive, wrong]), dtype=torch.long)
            labels = torch.cat([torch.ones(len(positive)), torch.zeros(len(wrong))])
            logits = (model(inputs[pairs[:, 0]]) * model(inputs[pairs[:, 1]])).sum(-1)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        if epoch % 5 == 0 or epoch == epochs:
            each = (time.time() - started) / epoch
            log(
                f"graph autoencoder seed {seed}: epoch {epoch}/{epochs}, loss {loss.item():.3f}, "
                f"{each * (epochs - epoch) / 60:.0f} min left"
            )
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(with_neighbours(features, edges))).numpy()


# ----- scoring -----


def rank_scores(positive, negatives):
    """Rank (1 is best) of each true partner among its random ones; ties count against it."""
    return 1 + (negatives >= positive[:, None]).sum(1)


def metrics(ranks):
    return {
        "mrr": float((1 / ranks).mean()),
        "hits@10": float((ranks <= 10).mean()),
        "hits@50": float((ranks <= 50).mean()),
    }


def evaluate(score_pairs, positives, partners):
    """Score every true pair and every pair with a random partner; return the ranks of the true ones.

    `score_pairs(a, b)` returns one number per pair; `partners` is (len(positives), count) random papers.
    """
    a, b = positives[:, 0], positives[:, 1]
    true = score_pairs(a, b)
    wrong = score_pairs(np.repeat(a, partners.shape[1]), partners.ravel()).reshape(partners.shape)
    return rank_scores(true, wrong)


def stack(features_for, valid_positive, valid_negative, seed):
    """A gradient-boosted classifier of 'is this a real link' on all the scores, fitted on the validation edges."""
    x = np.vstack(
        [
            features_for(valid_positive[:, 0], valid_positive[:, 1]),
            features_for(valid_negative[:, 0], valid_negative[:, 1]),
        ]
    )
    y = np.r_[np.ones(len(valid_positive)), np.zeros(len(valid_negative))]
    model = HistGradientBoostingClassifier(random_state=seed, max_iter=200).fit(x, y)
    return lambda a, b: model.predict_proba(features_for(a, b))[:, 1]
