from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from pyds.core.scoring import LEVELS
from pyds.forecasting import ledger


@pytest.fixture(autouse=True)
def stand_in_model(monkeypatch):
    """No download: repeats the last value, with a fixed spread."""

    def fake(histories, horizon, levels=LEVELS):
        return np.stack([np.tile(h[-1] + 0.1 * (np.array(levels) - 0.5), (horizon, 1)) for h in histories])

    monkeypatch.setattr(ledger, "chronos_quantiles", fake)


@pytest.fixture
def prices():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2024-01-01", periods=800, freq="D")
    return pd.Series(100 * np.exp(np.cumsum(0.02 * rng.standard_normal(800))), index=dates)


def at(day):
    return datetime(day.year, day.month, day.day, 6, tzinfo=UTC)


def empty():
    return pd.DataFrame(columns=ledger.COLUMNS)


def test_forecast_is_about_a_day_that_has_not_happened(prices):
    now = at(prices.index[700])
    book = ledger.update(empty(), prices, now)
    assert len(book) == 4
    assert set(book["origin"]) == {prices.index[699].date().isoformat()}
    assert (pd.to_datetime(book["target"]) >= pd.Timestamp(now.date())).all()
    assert book["actual_price"].isna().all()


def test_later_prices_do_not_reach_the_forecast(prices):
    now = at(prices.index[700])
    changed = prices.copy()
    changed.iloc[700:] *= 10
    pd.testing.assert_frame_equal(ledger.update(empty(), changed, now), ledger.update(empty(), prices, now))


def test_one_a_week_and_old_rows_never_change(prices):
    first = ledger.update(empty(), prices, at(prices.index[700]))
    assert len(ledger.update(first, prices, at(prices.index[703]))) == 4
    second = ledger.update(first, prices, at(prices.index[709]))
    assert len(second) == 8
    assert (second["actual_price"].iloc[:4] == prices[pd.Timestamp(first["target"][0])]).all()
    third = ledger.update(second, prices * 2, at(prices.index[716]))
    pd.testing.assert_frame_equal(third.iloc[:4], second.iloc[:4])


def test_refuses_stale_prices(prices):
    with pytest.raises(ValueError, match="too old"):
        ledger.update(empty(), prices.iloc[:600], at(prices.index[700]))


def test_page_and_scores(prices, tmp_path):
    book = ledger.update(empty(), prices, at(prices.index[700]))
    assert "No outcome has arrived yet" in ledger.render(book)
    book = ledger.update(book, prices, at(prices.index[709]))
    board = ledger.scoreboard(book)
    assert list(board["forecasts"]) == [1, 1, 1, 1]
    assert "| Chronos-2 | 1 |" in ledger.render(book)
    # survives a round trip through the file it is kept in
    book.to_csv(tmp_path / "x.csv", index=False)
    pd.testing.assert_frame_equal(ledger.scoreboard(pd.read_csv(tmp_path / "x.csv")), board)
