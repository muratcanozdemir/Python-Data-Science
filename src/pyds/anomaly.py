"""Anomaly detectors that learn what normal looks like from the start of a recording.

Each detector learns from the rows it is given and returns a score for every row of the whole recording:
the higher, the less normal. None of them sees a label.
"""

import keras
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

TRAIN = 400  # rows at the start of each recording that the benchmark gives for training
FIT = 300  # of those, rows to learn from; the rest set the alarm threshold
WINDOW = 60  # rows seen at once by the convolutional autoencoder


def t_squared(normal, rows):
    """Hotelling's T-squared: distance from the normal mean, allowing for how the sensors move together."""
    away = rows - normal.mean(axis=0)
    return np.einsum("ij,jk,ik->i", away, np.linalg.pinv(np.cov(normal, rowvar=False)), away)


def pca_error(normal, rows):
    """What is left of a row after rebuilding it from the components holding 90% of the normal variation."""
    pca = PCA(0.9).fit(normal)
    return ((rows - pca.inverse_transform(pca.transform(rows))) ** 2).mean(axis=1)


def build_autoencoder(width):
    model = keras.Sequential(
        [
            keras.Input((width,)),
            keras.layers.Dense(32, activation="tanh", activity_regularizer=keras.regularizers.l1(1e-3)),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(16, activation="tanh"),
            keras.layers.Dense(width),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    return model


def reconstruction_error(model, x):
    return ((x - model.predict(x, verbose=0)) ** 2).mean(axis=1)


def autoencoder(normal, rows, epochs, seed=0):
    """One row at a time."""
    keras.utils.set_random_seed(seed)
    model = build_autoencoder(normal.shape[1])
    model.fit(normal, normal, epochs=epochs, batch_size=32, verbose=0)
    return reconstruction_error(model, rows)


def build_conv_autoencoder(width):
    model = keras.Sequential(
        [
            keras.Input((WINDOW, width)),
            keras.layers.Conv1D(32, 7, strides=2, padding="same", activation="relu"),
            keras.layers.Conv1D(16, 7, strides=2, padding="same", activation="relu"),
            keras.layers.Conv1DTranspose(16, 7, strides=2, padding="same", activation="relu"),
            keras.layers.Conv1DTranspose(32, 7, strides=2, padding="same", activation="relu"),
            keras.layers.Conv1D(width, 7, padding="same"),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    return model


def conv_autoencoder(normal, rows, epochs, seed=0):
    """A stretch of rows at a time. A row's score comes from the stretch that ends with it, so nothing later."""
    keras.utils.set_random_seed(seed)

    def stretches(x):
        return np.lib.stride_tricks.sliding_window_view(x, WINDOW, axis=0).transpose(0, 2, 1)

    model = build_conv_autoencoder(normal.shape[1])
    model.fit(stretches(normal), stretches(normal), epochs=epochs, batch_size=32, verbose=0)
    everything = stretches(rows)
    error = ((everything - model.predict(everything, verbose=0)) ** 2).mean(axis=(1, 2))
    # the first rows have no full stretch behind them; they are never scored against labels
    return np.concatenate([np.full(WINDOW - 1, error[0]), error])


def score_run(sensors, detector):
    """Scale on the fitting rows, run the detector, and return (scores after TRAIN, alarm threshold)."""
    scaled = StandardScaler().fit(sensors[:FIT]).transform(sensors)
    scores = detector(scaled[:FIT], scaled)
    return scores[TRAIN:], float(np.quantile(scores[FIT:TRAIN], 0.99))


def evaluate(truth, flags, scores=None):
    """F1 and false- and missed-alarm rates over all recordings pooled; AUC averaged over recordings.

    `truth`, `flags` and `scores` hold one array per recording.
    """
    t, f = np.concatenate(truth).astype(bool), np.concatenate(flags).astype(bool)
    hits, false, missed = (t & f).sum(), (~t & f).sum(), (t & ~f).sum()
    result = {
        "F1": 2 * hits / (2 * hits + false + missed),
        "false alarms": false / (~t).sum(),
        "missed alarms": missed / t.sum(),
    }
    if scores is not None:
        both = [(a, s) for a, s in zip(truth, scores, strict=True) if 0 < a.sum() < len(a)]
        result["AUC"] = np.mean([roc_auc_score(a, s) for a, s in both])
    return result
