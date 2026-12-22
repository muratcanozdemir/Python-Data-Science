"""Classical forecasts of a monthly series, from its own past."""

import numpy as np
from scipy.stats import norm
from statsmodels.tsa.statespace.sarimax import SARIMAX

from pyds.core.scoring import LEVELS


def seasonal_naive(history, horizon, levels=LEVELS):
    """Same month as the last year seen. The range comes from how far such guesses missed in the past."""
    logs = np.log(np.asarray(history, dtype=float))
    rows = []
    for step in range(horizon):
        lag = 12 * (step // 12 + 1)  # months back to the latest observed value of the same month
        misses = logs[lag:] - logs[:-lag]
        rows.append(logs[len(logs) + step - lag] + np.quantile(misses, levels))
    return np.exp(rows)


def sarima(history, horizon, levels=LEVELS):
    """The "airline model" of Box and Jenkins, fitted to the logarithm of the series."""
    logs = np.log(np.asarray(history, dtype=float))
    fit = SARIMAX(logs, order=(0, 1, 1), seasonal_order=(0, 1, 1, 12)).fit(disp=False)
    forecast = fit.get_forecast(int(horizon))
    mean, error = np.asarray(forecast.predicted_mean), np.asarray(forecast.se_mean)
    return np.exp(mean[:, None] + error[:, None] * norm.ppf(levels))
