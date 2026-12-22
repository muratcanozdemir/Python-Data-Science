import gzip
import hashlib
import zipfile

import numpy as np
import pytest

from pyds.tables import graph as g


@pytest.fixture(scope="module")
def clubs():
    """Three subjects whose papers mostly cite their own, with words that say little about which is which."""
    rng = np.random.default_rng(0)
    n, classes = 600, 3
    labels = rng.integers(0, classes, n)
    pairs = rng.integers(0, n, (2, 40_000))
    pairs = pairs[:, (labels[pairs[0]] == labels[pairs[1]]) & (pairs[0] != pairs[1])][:, :3000]
    features = (rng.standard_normal((n, 8)) + 0.3 * np.eye(8)[labels]).astype(np.float32)
    order = rng.permutation(n)
    split = dict(zip(g.PARTS, np.split(order, [200, 300]), strict=True))
    return features, labels, pairs, split


def test_neighbours_forgets_direction_and_counts_each_pair_once():
    a = g.neighbours(np.array([[0, 1, 0], [1, 0, 2]]), 4).toarray()
    np.testing.assert_allclose(a, a.T)
    np.testing.assert_allclose(a[0, 1:], [1 / np.sqrt(2), 1 / np.sqrt(2), 0])  # 0-1 cited both ways, counted once
    assert not a[3].any()  # a paper nothing cites and that cites nothing
    assert g.neighbours(np.array([[0], [1]]), 2, self_loops=True).toarray().tolist() == [[0.5, 0.5], [0.5, 0.5]]


def test_graph_methods_beat_words_alone(clubs):
    features, labels, pairs, split = clubs
    a, looped = (g.neighbours(pairs, len(labels), self_loops=s) for s in (False, True))
    test = split["test"]
    plain, seconds, weights = g.train_network(features, labels, split, 3, width=16, epochs=30, log_every=0)
    cited, _, _ = g.train_network(features, labels, split, 3, looped, width=16, epochs=30, log_every=10)
    words = g.accuracy(plain.argmax(1), labels, test)
    assert seconds > 0 and weights == 8 * 16 + 16 * 16 + 16 * 3 + 16 + 16 + 3 + 4 * 16
    assert words < 0.7
    assert g.accuracy(cited.argmax(1), labels, test) > words + 0.2
    assert g.accuracy(g.propagate_labels(a, labels, split["train"], 3, 0.9), labels, test) > 0.9
    mended = g.correct_and_smooth(a, plain, labels, split["train"], 0.9, 0.8, 1.0)
    assert g.accuracy(mended, labels, test) > words + 0.2


def test_correct_and_smooth_without_a_graph_keeps_the_classifier():
    a = g.neighbours(np.zeros((2, 0), int), 4)
    chances = np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4], [0.3, 0.7]], np.float32)
    found = g.correct_and_smooth(a, chances, np.array([1, 1, 0, 0]), np.array([0]), 0.5, 0.5, 1.0)
    assert found.tolist() == [1, 1, 0, 1]  # the training paper gets its true subject, the rest are untouched


def test_load(tmp_path, monkeypatch):
    path = tmp_path / "arxiv.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in [
            ("raw/node-feat", "0.5,1\n-1,2\n"),
            ("raw/node-label", "3\n4\n"),
            ("raw/edge", "0,1\n"),
            ("split/time/train", "0\n"),
            ("split/time/valid", "1\n"),
            ("split/time/test", "1\n"),
        ]:
            archive.writestr(f"arxiv/{name}.csv.gz", gzip.compress(text.encode()))
    monkeypatch.setattr(g, "MD5", hashlib.md5(path.read_bytes()).hexdigest())
    features, labels, citations, split = g.load_arxiv(tmp_path)
    assert features.shape == (2, 2) and labels.tolist() == [3, 4] and citations.tolist() == [[0], [1]]
    assert split["test"].tolist() == [1]
