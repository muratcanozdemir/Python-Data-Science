import numpy as np
import pytest
import torch

from pyds.tables import outliers as o


def planted(seed=0, n=600, d=5):
    rng = np.random.default_rng(seed)
    normal = rng.normal(size=(n, d))
    odd = rng.normal(
        0, 6, size=(12, d)
    )  # scattered far out, so that no few-neighbour method can mistake them for a group
    X = np.vstack([normal, odd])
    y = np.r_[np.zeros(n), np.ones(12)].astype(int)
    return X, y


def test_split_is_stratified_capped_and_scaled_by_the_fitted_rows():
    X, y = planted()
    fx, tx, fy, ty = o.split(X, y, 0)
    assert len(fx) <= o.MAX_TRAIN and len(tx) <= o.MAX_TEST
    assert fy.mean() == pytest.approx(ty.mean(), abs=0.02)
    assert np.allclose(fx.mean(0), 0, atol=1e-8) and np.allclose(fx.std(0), 1)
    again = o.split(X, y, 0)
    assert np.array_equal(fx, again[0]) and np.array_equal(ty, again[3])


def test_split_caps_large_tables():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5000, 3))
    y = (rng.random(5000) < 0.05).astype(int)
    fx, tx, _fy, ty = o.split(X, y, 1)
    assert len(fx) == o.MAX_TRAIN and len(tx) == o.MAX_TEST and ty.sum() > 0


@pytest.mark.parametrize("name", list(o.DETECTORS))
def test_every_old_detector_ranks_planted_outliers_first(name):
    X, y = planted()
    fx, tx, _fy, ty = o.split(X, y, 0)
    result = o.scores_of(ty, o.DETECTORS[name](fx, tx, 0))
    assert result["auroc"] > 0.97 and result["ap"] > 0.5


def test_constant_columns_do_not_break_the_detectors():
    X, y = planted()
    X[:, 0] = 3.0
    fx, tx, _fy, _ty = o.split(X, y, 0)
    for name in o.DETECTORS:
        assert np.isfinite(o.DETECTORS[name](fx, tx, 0)).all()


class FakeRegressor:
    """Predicts a column as the mean of the others, with a unit-width Gaussian, in TabPFN's output format."""

    def fit(self, x, y):
        self.offset = 0.0
        return self

    def predict(self, x, output_type="mean"):
        centre = torch.as_tensor(x.mean(1), dtype=torch.float32)
        return {"logits": centre, "criterion": lambda logits, target: 0.5 * (target - logits) ** 2 + 0.9189}


def test_tabpfn_density_adds_one_surprise_per_column_and_flags_planted_rows():
    X, y = planted(d=4)
    fx, tx, _fy, ty = o.split(X, y, 0)
    score = o.tabpfn_density(fx, tx, 0, make_regressor=FakeRegressor)
    assert score.shape == (len(tx),) and np.isfinite(score).all()
    assert o.scores_of(ty, score)["auroc"] > 0.9


def test_a_column_that_never_varies_costs_nothing_unless_the_value_changes():
    assert (o.first_column_surprise(np.ones(10), np.ones(4)) == 0).all()
    assert o.first_column_surprise(np.ones(10), np.array([1.0, 2.0])).tolist() == [0.0, pytest.approx(np.log(11))]

    X, y = planted(d=4)
    X[:, 2] = 3.0  # constant in the rows fitted, in the middle of the order or at its start
    fx, tx, _fy, _ty = o.split(X, y, 0)
    tx = tx.copy()
    tx[0, 2] = 9.0
    score = o.tabpfn_density(fx, tx, 0, make_regressor=FakeRegressor)
    assert np.isfinite(score).all() and score[0] > np.log(len(fx)) - 1e-9
    s = o.first_column_surprise(np.random.default_rng(0).normal(size=200), np.array([0.0, 8.0]))
    assert s[1] > s[0]


def test_load_dataset_refuses_a_file_that_is_not_the_published_one(tmp_path, monkeypatch):
    name = "4_breastw.npz"
    np.savez(tmp_path / name, X=np.zeros((3, 2)), y=np.zeros(3))
    with pytest.raises(ValueError, match="not the published file"):
        o.load_dataset(tmp_path, name)
