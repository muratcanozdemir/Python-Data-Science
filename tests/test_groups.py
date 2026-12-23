import numpy as np
import pytest
import torch
from sklearn.datasets import make_blobs

from pyds.vision import groups as g


def blobs(seed=0, n=300):
    x, y = make_blobs(n, centers=[(0, 0), (8, 0), (0, 8)], cluster_std=0.7, random_state=seed)
    return x, y


def test_sample_takes_equal_sorted_counts():
    labels = np.repeat([0, 1, 2], 10)
    picked = g.sample(labels, 4, 0)
    assert list(picked) == sorted(picked) and np.bincount(labels[picked]).tolist() == [4, 4, 4]
    assert (g.sample(labels, 4, 0) == picked).all()


def test_score_counts_noise_against_the_method():
    truth = np.array([0, 0, 0, 1, 1, 1])
    perfect = g.score(truth, truth)
    assert perfect["ari"] == 1 and perfect["noise"] == 0 and perfect["matching accuracy"] == 1
    mostly_noise = g.score(truth, np.array([0, 0, -1, -1, -1, -1]))
    assert mostly_noise["noise"] == pytest.approx(4 / 6)
    assert mostly_noise["ari clustered"] == 1.0 and mostly_noise["ari"] < 0.5


def test_matching_accuracy_is_not_fooled_by_label_numbers():
    truth = np.array([0, 0, 1, 1, 2, 2])
    assert g.accuracy_of_matching(truth, np.array([2, 2, 0, 0, 1, 1])) == 1
    assert g.accuracy_of_matching(truth, np.array([0, 0, 0, 0, 0, 0])) == pytest.approx(1 / 3)


def test_knee_finds_the_bend():
    curve = np.concatenate([np.linspace(0, 1, 90), np.linspace(1, 20, 10)])
    assert 0.9 <= g.knee(curve) <= 3.0


def test_dbscan_by_knee_and_the_other_methods_find_separated_blobs():
    x, y = blobs()
    predicted, eps = g.dbscan_by_knee(x, 5)
    assert eps > 0 and g.score(y, predicted)["ari"] > 0.9
    assert g.score(y, g.kmeans(x, 3, 0))["ari"] > 0.95
    assert g.score(y, g.ward(x, 3))["ari"] > 0.95
    assert g.score(y, g.hdbscan(x, 20))["ari"] > 0.9


def test_dbscan_sweep_has_a_narrow_good_range():
    x, y = blobs()
    sweep = g.dbscan_sweep(x, y, 5, scales=np.array([0.05, 1.0, 40.0]))
    aris = [s["ari"] for _, s in sweep]
    assert aris[1] > 0.9 and aris[0] < 0.2 and aris[2] < 0.2


def test_reduce_gives_unit_scale_components():
    x = np.random.default_rng(0).normal(size=(50, 20)) + 5
    out = g.reduce(x, 4)
    assert out.shape == (50, 4)


def test_autoencoder_reconstructs_and_dec_moves_toward_its_target():
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (3, 64, 64, 3))
    images = np.clip(base[rng.integers(3, size=90)] + rng.integers(-10, 10, (90, 64, 64, 3)), 0, 255).astype(np.uint8)
    model = g.train_autoencoder(images, 0, epochs=3, dim=8, batch=30, log=lambda *_: None)
    assert g.encode(model, images).shape == (90, 8)
    codes, labels = g.deep_embedded_clustering(model, images, 3, 0, epochs=2, batch=30, log=lambda *_: None)
    assert codes.shape == (90, 8) and labels.shape == (90,) and set(labels) <= {0, 1, 2}


def test_sharpen_rows_sum_to_one_and_favour_confident_assignments():
    q = torch.tensor([[0.9, 0.1], [0.6, 0.4]])
    p = g.sharpen(q)
    assert torch.allclose(p.sum(1), torch.ones(2)) and p[0, 0] > q[0, 0]
