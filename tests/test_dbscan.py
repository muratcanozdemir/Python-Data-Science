"""Checked against scikit-learn. Border points may legitimately join either neighbouring cluster."""

from collections import Counter

import numpy as np
import pytest
from sklearn.cluster import DBSCAN
from sklearn.metrics import adjusted_rand_score

from pyds.tables.dbscan import DDBSCAN


def fit(points, eps, min_pts):
    model = DDBSCAN(eps, min_pts)
    for point, count in Counter(map(tuple, points.tolist())).items():
        model.add_point(list(point), count)
    model.compute()
    return model


def assert_matches_sklearn(model):
    xy = np.array(model.points)
    weights = [d.count for d in model.points_data]
    reference = DBSCAN(eps=model.eps, min_samples=model.min_pts).fit(xy, sample_weight=weights)
    labels = np.array([d.cluster for d in model.points_data])
    np.testing.assert_array_equal(labels == -1, reference.labels_ == -1)
    core = reference.core_sample_indices_
    assert adjusted_rand_score(reference.labels_[core], labels[core]) == 1.0


@pytest.mark.parametrize("seed", range(40))
def test_matches_sklearn_on_random_grids(seed):
    rng = np.random.default_rng(seed)
    points = rng.integers(0, 12, size=(int(rng.integers(20, 200)), 2))
    assert_matches_sklearn(fit(points, float(rng.choice([1.0, 1.5, 2.0])), int(rng.integers(3, 12))))


def test_border_point_seen_before_its_core_point():
    model = fit(np.array([[0, 0], [1, 0], [2, 0], [2, 0], [2, 0]]), eps=1.0, min_pts=5)
    assert [d.cluster for d in model.points_data] == [0, 0, 0]  # (0, 0) was first set aside as noise


def test_adding_in_pieces_equals_adding_at_once():
    pieces = DDBSCAN(1.0, 3)
    for _ in range(3):
        pieces.add_point([0, 0])
        pieces.add_point([0, 1])
    pieces.add_point([0, 0], 5, compute_increment=True)
    assert [d.count for d in pieces.points_data] == [5, 3]
    assert [d.size_neighbourhood for d in pieces.points_data] == [8, 8]


def test_count_cannot_shrink():
    model = DDBSCAN(1.0, 3)
    model.add_point([0, 0], 4)
    with pytest.raises(ValueError, match="negative"):
        model.add_point([0, 0], 3, compute_increment=True)


def test_set_params_and_recompute():
    rng = np.random.default_rng(1)
    model = fit(rng.integers(0, 15, size=(150, 2)), 1.0, 4)
    model.set_params(2.0, 9)
    model.compute()
    assert_matches_sklearn(model)
