"""Next-day price forecasting from a window of daily returns."""

from dataclasses import dataclass

import keras
import numpy as np


@dataclass
class Windows:
    X: np.ndarray  # (days, window, 1): scaled returns before each target day
    y: np.ndarray  # scaled return on the target day
    cut: int  # the first `cut` rows are for training
    scale: float  # standard deviation of the training returns
    today: np.ndarray  # price before each target day
    actual: np.ndarray  # price on each target day

    def to_prices(self, scaled_returns):
        """Turn predicted scaled returns into predicted prices."""
        return self.today * np.exp(np.asarray(scaled_returns).ravel() * self.scale)


def make_windows(prices, window=10, train_fraction=0.8):
    """Split by time. The scale comes from the training period only."""
    prices = np.asarray(prices, dtype=float)
    returns = np.diff(np.log(prices))
    split = int(len(returns) * train_fraction)
    scale = float(returns[:split].std())
    X = np.lib.stride_tricks.sliding_window_view(returns[:-1], window)[..., None] / scale
    return Windows(X, returns[window:] / scale, split - window, scale, prices[window:-1], prices[window + 1 :])


def mean_absolute_error(forecast, actual):
    return float(np.abs(forecast - actual).mean())


def build_rnn(window=10, units=100):
    model = keras.Sequential(
        [
            keras.Input((window, 1)),
            keras.layers.SimpleRNN(units, activation="relu", kernel_initializer="glorot_uniform"),
            keras.layers.Dense(1),
        ]
    )
    model.compile(optimizer=keras.optimizers.Adam(1e-3, clipnorm=1.0), loss="mse")
    return model
