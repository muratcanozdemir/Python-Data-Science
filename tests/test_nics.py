import numpy as np
import pytest

from pyds.tables.nics import load_checks, national_monthly, totals_by_state


@pytest.fixture(scope="module")
def checks(root):
    return load_checks(root / "book/data/nics_background_checks.csv")


def test_one_row_per_state_and_month(checks):
    assert not checks.duplicated(["month", "state"]).any()


def test_aggregations_agree(checks):
    monthly, by_state = national_monthly(checks), totals_by_state(checks)
    assert monthly.index.is_monotonic_increasing
    np.testing.assert_allclose(monthly["totals"], by_state.sum(axis=1))
