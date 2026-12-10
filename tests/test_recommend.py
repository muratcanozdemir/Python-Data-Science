import zipfile

import numpy as np
import pytest

from pyds import recommend as rec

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
