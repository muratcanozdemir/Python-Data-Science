import numpy as np

from pyds.core.conformal import conformalize
from pyds.core.scoring import LEVELS, coverage


def made_up(spread, n=400, horizon=3):
    """A positive series of noise, and forecasts whose ranges are `spread` times as wide as they should be."""
    rng = np.random.default_rng(0)
    series = np.exp(rng.standard_normal(n + horizon))
    origins = np.arange(n)
    actual = np.stack([series[o + 1 : o + 1 + horizon] for o in origins])
    z = np.array([-1.645, -1.282, -0.674, 0, 0.674, 1.282, 1.645])
    return np.tile(np.exp(spread * z), (n, horizon, 1)), actual, origins


def covered(forecasts, actual, rows):
    return coverage(actual[rows], forecasts[rows])


def test_widens_ranges_that_are_too_narrow_and_narrows_ones_that_are_too_wide():
    for spread in (0.5, 3.0):
        forecasts, actual, origins = made_up(spread)
        fixed = conformalize(forecasts, actual, origins, window=100)
        assert abs(covered(fixed, actual, slice(150, None)) - 0.9) < 0.04
        assert np.all(np.diff(fixed[150:], axis=-1) >= 0)


def test_median_is_unchanged():
    forecasts, actual, origins = made_up(0.5)
    fixed = conformalize(forecasts, actual, origins)
    middle = LEVELS.index(0.5)
    np.testing.assert_allclose(fixed[10:, :, middle], forecasts[10:, :, middle])


def test_never_reads_the_future():
    forecasts, actual, origins = made_up(0.5)
    row = 200
    # change every outcome later than this origin: its adjusted forecast must not move
    later = (origins[:, None] + 1 + np.arange(actual.shape[1])) > origins[row]
    changed = np.where(later, actual * 100, actual)
    np.testing.assert_allclose(
        conformalize(forecasts, changed, origins)[row], conformalize(forecasts, actual, origins)[row]
    )


def test_no_history_gives_no_range():
    forecasts, actual, origins = made_up(1.0, n=5)
    assert np.isnan(conformalize(forecasts, actual, origins)[0]).all()
