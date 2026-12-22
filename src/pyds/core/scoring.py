"""Scores for forecasts given as quantiles: an array whose last axis matches `levels`."""

import numpy as np

LEVELS = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)


def pinball(actual, forecast, levels=LEVELS):
    """Mean quantile (pinball) loss. Lower is better; it rewards ranges that are both honest and narrow."""
    return float(_losses(actual, forecast, levels).mean())


def _losses(actual, forecast, levels):
    error = np.asarray(actual, dtype=float)[..., None] - np.asarray(forecast, dtype=float)
    levels = np.asarray(levels)
    return np.maximum(levels * error, (levels - 1) * error)


def coverage(actual, forecast, low=0.05, high=0.95, levels=LEVELS):
    """Share of outcomes inside the range between two of the quantiles."""
    forecast = np.asarray(forecast)
    lower, upper = forecast[..., levels.index(low)], forecast[..., levels.index(high)]
    return float(np.mean((actual >= lower) & (actual <= upper)))


def pinball_gap(actual, first, second, levels=LEVELS, block=20, repeats=2000, seed=0):
    """95% interval for pinball(first) - pinball(second) on the same days.

    An interval that includes zero means the two cannot be told apart.
    """
    return block_interval(_losses(actual, first, levels) - _losses(actual, second, levels), block, repeats, seed)


def block_interval(gaps, block, repeats=2000, seed=0):
    """95% interval for the mean of `gaps`, whose first axis is time.

    Resamples runs of consecutive rows (a moving-block bootstrap), because neighbouring days are alike.
    """
    gaps = np.asarray(gaps, dtype=float)
    gaps = gaps.reshape(len(gaps), -1).mean(axis=1)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(gaps) - block + 1, size=(repeats, int(np.ceil(len(gaps) / block))))
    samples = (starts[..., None] + np.arange(block)).reshape(repeats, -1)[:, : len(gaps)]
    return np.quantile(gaps[samples].mean(axis=1), [0.025, 0.975])
