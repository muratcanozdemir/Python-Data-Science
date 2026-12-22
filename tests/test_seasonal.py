import numpy as np
import pytest

from pyds.core.scoring import LEVELS
from pyds.forecasting.seasonal import sarima, seasonal_naive

MONTHS = np.arange(120)
SERIES = 1000 * np.exp(0.2 * np.sin(2 * np.pi * MONTHS / 12) + np.random.default_rng(0).normal(0, 0.01, len(MONTHS)))


@pytest.mark.parametrize("method", [seasonal_naive, sarima])
def test_follows_the_season(method):
    forecast = method(SERIES[:96], 24)
    assert forecast.shape == (24, len(LEVELS))
    assert (np.diff(forecast, axis=1) >= 0).all()
    np.testing.assert_allclose(forecast[:, LEVELS.index(0.5)], SERIES[96:], rtol=0.05)


def test_seasonal_naive_repeats_the_last_year():
    history = np.tile(np.arange(1.0, 13), 3)  # identical years, so no past misses
    np.testing.assert_allclose(seasonal_naive(history, 24)[:, 0], np.resize(history[:12], 24))
