"""Widen or narrow forecast ranges according to how often they missed before (conformalized quantile regression).

Romano, Patterson and Candès, "Conformalized Quantile Regression", NeurIPS 2019, applied to a series in time order.
"""

import numpy as np

from pyds.core.scoring import LEVELS


def conformalize(forecasts, actual, origins, window=60, levels=LEVELS):
    """Adjust each range using only misses that were already known when the forecast was made.

    `forecasts` is (origins, horizon, levels) for a positive series, `actual` is (origins, horizon), and
    `origins` holds each forecast's last observed position, in increasing order. Outcomes of `actual` that
    had not happened by an origin are never read for it. Ranges are adjusted in logarithms, symmetrically
    about the median, which is left alone. Where there is no history yet, the result is NaN.
    """
    logs, truth = np.log(np.asarray(forecasts, dtype=float)), np.log(np.asarray(actual, dtype=float))
    origins = np.asarray(origins)
    pairs = [(i, len(levels) - 1 - i) for i in range(len(levels) // 2)]
    adjusted = np.full_like(logs, np.nan)
    middle = len(levels) // 2
    for step in range(logs.shape[1]):
        for row, now in enumerate(origins):
            # the outcome `step + 1` ahead of an earlier origin is known if it is no later than `now`
            known = np.flatnonzero(origins + step + 1 <= now)[-window:]
            if not len(known):
                continue
            adjusted[row, step, middle] = logs[row, step, middle]
            for low, high in pairs:
                misses = np.maximum(
                    logs[known, step, low] - truth[known, step], truth[known, step] - logs[known, step, high]
                )
                n = len(misses)
                share = min(1.0, np.ceil((n + 1) * (levels[high] - levels[low])) / n)
                shift = np.quantile(misses, share, method="higher")
                adjusted[row, step, low] = min(logs[row, step, low] - shift, logs[row, step, middle])
                adjusted[row, step, high] = max(logs[row, step, high] + shift, logs[row, step, middle])
    return np.exp(np.sort(adjusted, axis=-1))
