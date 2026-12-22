import zipfile

import numpy as np
import pytest

from pyds.tables import recommend as rec

TRAIN = np.array(
    [
        [5, 4, 0, 1],
        [4, 5, 1, 0],
        [1, 0, 5, 4],
        [0, 1, 4, 5],
        [0, 0, 0, 0],  # a user who has rated nothing
    ],
    dtype=float,
)


def test_user_means_ignore_unrated_cells():
    means = rec.user_means(TRAIN)
    assert means[0] == pytest.approx(10 / 3)
    assert means[4] == pytest.approx(TRAIN.sum() / (TRAIN > 0).sum())


def test_centre_leaves_unrated_cells_at_zero():
    assert (rec.centre(TRAIN)[TRAIN == 0] == 0).all()


@pytest.mark.parametrize(
    "predict",
    [
        rec.predict_user_based,
        rec.predict_item_based,
        lambda t: rec.predict_svd(t, factors=2),
    ],
)
def test_predictions_are_valid_ratings(predict):
    p = predict(TRAIN)
    assert p.shape == TRAIN.shape
    assert np.isfinite(p).all()
    assert ((p >= 1) & (p <= 5)).all()


def test_similar_users_drive_the_prediction():
    # user 0 has not rated item 2, which the like-minded user 1 disliked and the others loved
    assert rec.predict_user_based(TRAIN)[0, 2] < rec.user_means(TRAIN)[0]


def test_svd_is_repeatable():
    np.testing.assert_array_equal(rec.predict_svd(TRAIN, 2), rec.predict_svd(TRAIN, 2))


def test_rmse_only_counts_rated_cells():
    test = np.array([[3.0, 0.0], [0.0, 5.0]])
    assert rec.rmse(np.array([[4.0, 99.0], [99.0, 4.0]]), test) == 1.0


def test_ratings_matrix_reads_the_archive(tmp_path):
    archive = tmp_path / "ml.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("ml-100k/ua.base", "1\t2\t5\t0\n2\t1\t3\t0\n")
    np.testing.assert_array_equal(rec.ratings_matrix(archive, "ua.base", shape=(2, 2)), [[0, 5], [3, 0]])


def test_wrong_download_is_refused(tmp_path):
    bad = tmp_path / "ml-100k.zip"
    bad.write_bytes(b"<!DOCTYPE html>")  # the way the old anomaly "CSV" was broken
    with pytest.raises(ValueError, match="not the published"):
        rec.fetch_movielens(bad)


def test_holdout_moves_ratings_without_copying_or_losing_them():
    train = np.where(np.random.default_rng(0).random((20, 30)) < 0.6, 3.0, 0.0)
    fit, valid = rec.holdout(train, per_user=4)
    assert not ((fit > 0) & (valid > 0)).any()
    np.testing.assert_array_equal(fit + valid, train)
    assert ((valid > 0).sum(axis=1) == 4).all()


def test_biased_factorisation_recovers_hidden_structure():
    rng = np.random.default_rng(0)
    truth = np.clip(
        3
        + rng.normal(0, 0.5, (60, 1))
        + rng.normal(0, 0.5, (1, 40))
        + rng.normal(0, 0.7, (60, 2)) @ rng.normal(0, 0.7, (2, 40)),
        1,
        5,
    )
    seen = rng.random(truth.shape) < 0.6
    train, unseen = np.where(seen, truth, 0), np.where(seen, 0, truth)
    error = rec.rmse(rec.predict_biased_mf(train, factors=2, reg=0.5), unseen)
    assert error < 0.5 * rec.rmse(rec.predict_mean(train), unseen)


def test_biased_factorisation_handles_users_and_items_without_ratings():
    train = np.array([[5, 0, 1], [4, 0, 2], [0, 0, 0]], dtype=float)
    assert np.isfinite(rec.predict_biased_mf(train, factors=2, sweeps=3)).all()


def test_tune_returns_the_best_settings():
    train = np.where(np.random.default_rng(0).random((20, 30)) < 0.8, 4.0, 0.0)
    best = rec.tune(train, lambda t, value: np.full(t.shape, value), [{"value": 1}, {"value": 4}, {"value": 5}])
    assert best == {"value": 4}


def test_rmse_gap_sees_a_real_difference_only():
    rng = np.random.default_rng(0)
    test = rng.integers(0, 6, (200, 30)).astype(float)
    close, far = test + rng.normal(0, 0.5, test.shape), test + rng.normal(0, 1.0, test.shape)
    low, high = rec.rmse_gap(far, close, test)
    assert 0 < low < rec.rmse(far, test) - rec.rmse(close, test) < high
    assert not rec.rmse_gap(close, close, test).any()
