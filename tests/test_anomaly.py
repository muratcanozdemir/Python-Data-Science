import numpy as np
import pandas as pd

from pyds.anomaly import best_threshold, build_autoencoder, curve_shift, prepare, reconstruction_error


def test_curve_shift_marks_the_rows_before_and_drops_the_event():
    df = pd.DataFrame({"y": [0, 0, 0, 1, 0, 0], "row": range(6)})
    shifted = curve_shift(df, 2)
    assert shifted["row"].tolist() == [0, 1, 2, 4, 5]
    assert shifted["y"].tolist() == [0, 1, 1, 0, 0]


def test_curve_shift_leaves_the_input_alone():
    df = pd.DataFrame({"y": [0, 1]})
    curve_shift(df, 1)
    assert df["y"].tolist() == [0, 1]


def test_scaler_is_fitted_on_normal_training_rows():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(5, 3, (500, 4)), columns=list("abcd")).assign(y=(rng.random(500) < 0.1).astype(int))
    (x_train, y_train), (x_valid, _), (x_test, _) = prepare(df)
    np.testing.assert_allclose(x_train[y_train == 0].mean(axis=0), 0, atol=1e-9)
    assert len(x_train) + len(x_valid) + len(x_test) == len(df)


def test_threshold_separates_clear_outliers():
    error = np.array([0.1, 0.2, 0.3, 5.0, 6.0])
    y = np.array([0, 0, 0, 1, 1])
    np.testing.assert_array_equal(error >= best_threshold(y, error), y.astype(bool))


def test_autoencoder_shapes():
    x = np.random.default_rng(0).random((6, 9))
    assert reconstruction_error(build_autoencoder(9), x).shape == (6,)
