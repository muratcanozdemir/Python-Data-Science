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


def test_backup_fills_the_days_after_a_stale_main_source(prices, tmp_path, monkeypatch):
    main = prices.iloc[:600]
    path = tmp_path / "main.csv"
    main.to_csv(path, header=False)
    first = main.index[-1] + pd.Timedelta(days=1)
    asked = []

    def fake(start):
        asked.append(start)
        return pd.Series([1.0, 2.0], index=pd.date_range(start, periods=2))

    monkeypatch.setattr(ledger, "_backup_prices", fake)
    out = ledger.load_prices(path, today=main.index[-1] + pd.Timedelta(days=10))
    assert asked == [first]
    assert list(out.iloc[-2:]) == [1.0, 2.0]
    assert out.index.is_monotonic_increasing


def test_no_backup_while_the_main_source_is_fresh(prices, tmp_path, monkeypatch):
    path = tmp_path / "main.csv"
    prices.iloc[:600].to_csv(path, header=False)
    monkeypatch.setattr(ledger, "_backup_prices", lambda start: pytest.fail("backup used"))
    ledger.load_prices(path, today=prices.index[601])


def test_backup_alone_when_the_main_source_is_down(monkeypatch, tmp_path):
    monkeypatch.setattr(ledger, "_backup_prices", lambda start: pd.Series([5.0], index=[start]))
    out = ledger.load_prices(tmp_path / "missing.csv", today=pd.Timestamp("2026-12-28"))
    assert list(out) == [5.0]
