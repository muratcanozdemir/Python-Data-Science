"""How far might the price move tomorrow? Quantiles of the next day's log return."""

import numpy as np
from arch import arch_model
from scipy.stats import norm

from pyds.core.scoring import LEVELS


def constant(returns, split, levels=LEVELS):
    """The same range every day: the quantiles of the training returns."""
    return np.tile(np.quantile(returns[:split], levels), (len(returns) - split, 1))


def ewma(returns, split, levels=LEVELS, decay=0.94):
    """RiskMetrics (1996): variance is a fading average of past squared returns."""
    variance = np.empty(len(returns))
    variance[0] = np.var(returns[:split])
    for t in range(1, len(returns)):
        variance[t] = decay * variance[t - 1] + (1 - decay) * returns[t - 1] ** 2
    return np.sqrt(variance[split:])[:, None] * norm.ppf(levels)


def garch(returns, split, levels=LEVELS):
    """GARCH(1,1) with Student-t shocks, fitted on the training days only."""
    model = arch_model(100 * np.asarray(returns), mean="Constant", vol="GARCH", p=1, q=1, dist="t")
    fit = model.fit(last_obs=split, disp="off")
    # origin t forecasts day t + 1, so start one day before the first test day and drop the last
    ahead = fit.forecast(start=split - 1, horizon=1, reindex=False)
    mean, variance = ahead.mean.to_numpy()[:-1], ahead.variance.to_numpy()[:-1]
    shocks = model.distribution.ppf(np.asarray(levels), fit.params[["nu"]].to_numpy())
    return (mean + np.sqrt(variance) * shocks) / 100
