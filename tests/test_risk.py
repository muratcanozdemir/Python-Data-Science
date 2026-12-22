import numpy as np
import pytest

from pyds.core.scoring import LEVELS
from pyds.forecasting.risk import constant, ewma, garch

RETURNS = np.random.default_rng(0).standard_t(5, 600) * 0.02
SPLIT = 400


@pytest.mark.parametrize("method", [constant, ewma, garch])
def test_no_look_ahead(method):
    """Changing the future must not change today's forecast."""
    changed = RETURNS.copy()
    changed[500:] *= 10
    before, after = method(RETURNS, SPLIT), method(changed, SPLIT)
    assert before.shape == (len(RETURNS) - SPLIT, len(LEVELS))
    np.testing.assert_allclose(before[:101], after[:101])  # day 500 is forecast from days up to 499


@pytest.mark.parametrize("method", [ewma, garch])
def test_range_widens_after_a_big_move(method):
    changed = RETURNS.copy()
    changed[500] = 0.5
    width = np.diff(method(changed, SPLIT)[:, [0, -1]], axis=1).ravel()
    assert width[101] > 1.5 * width[100]
