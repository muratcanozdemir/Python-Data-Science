"""A ledger of Bitcoin forecasts, each written down before its outcome exists.

Run weekly by `.github/workflows/ledger.yml`:  python -m pyds.forecasting.ledger
It fills in the outcomes that have arrived, adds one forecast a week, and rewrites the page in the book.
"""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from arch import arch_model
from scipy.stats import norm

from pyds.core.scoring import LEVELS, coverage, pinball
from pyds.forecasting.foundation import chronos_quantiles

HISTORY = "https://github.com/muratcanozdemir/Python-Data-Science/commits/master/ledger/bitcoin.csv"
SOURCE = "https://api.blockchain.info/charts/market-price?timespan=all&sampled=false&format=csv"
HORIZON = 7  # days
QUANTILES = [f"q{round(100 * level):02d}" for level in LEVELS]
COLUMNS = ["made", "origin", "target", "method", "origin_price", *QUANTILES, "actual_price"]


BACKUP = "https://data-api.binance.vision/api/v3/klines"


def _backup_prices(start):
    """Daily closes of BTCUSDT (UTC) from `start` on: a stand-in while the main source is down."""
    pages, now = [], pd.Timestamp.now("UTC").tz_localize(None)
    while start < now:
        url = f"{BACKUP}?symbol=BTCUSDT&interval=1d&limit=1000&startTime={int(start.timestamp() * 1000)}"
        frame = pd.read_json(url)
        if frame.empty:
            break
        pages.append(frame)
        start = pd.to_datetime(frame[0].iloc[-1], unit="ms") + timedelta(days=1)
    frame = pd.concat(pages)
    return pd.Series(frame[4].to_numpy(float), index=pd.to_datetime(frame[0], unit="ms").rename("date"), name="usd")


def load_prices(source=SOURCE, today=None):
    """Daily prices from 2017. If the main source fails or stops more than 3 days ago, the days after
    its last one come from the backup (a close, not a daily average, so a little off)."""
    today = pd.Timestamp(today or datetime.now(UTC)).tz_localize(None).normalize()
    try:
        prices = pd.read_csv(source, names=["date", "usd"], parse_dates=["date"]).set_index("date")["usd"]
        prices = prices.loc["2017-01-01":]
    except Exception as error:  # outages happen; the ledger should not stop for one
        print(f"main price source failed ({error}); using the backup")
        prices = None
    if prices is not None and today - prices.index[-1] <= timedelta(days=3):
        return prices
    start = prices.index[-1] + timedelta(days=1) if prices is not None else pd.Timestamp("2017-08-17")
    backup = _backup_prices(start)
    print(f"backup source used from {start.date()}")
    return backup if prices is None else pd.concat([prices, backup])


def _garch_totals(daily, rng, paths=100_000):
    """Possible returns over HORIZON days, from a GARCH(1,1) with Student-t shocks stepped forward day by day."""
    x = 100 * daily
    fit = arch_model(x, mean="Constant", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
    mu, omega, alpha, beta, nu = (fit.params[k] for k in ["mu", "omega", "alpha[1]", "beta[1]", "nu"])
    variance = np.full(paths, omega + alpha * (x[-1] - mu) ** 2 + beta * fit.conditional_volatility[-1] ** 2)
    total = np.zeros(paths)
    for _ in range(HORIZON):
        shock = np.sqrt(variance) * rng.standard_t(nu, paths) * np.sqrt((nu - 2) / nu)
        total += mu + shock
        variance = omega + alpha * shock**2 + beta * variance
    return total / 100


def forecast_returns(prices, seed=0):
    """Quantiles of the log return over the next HORIZON days, for each method."""
    logs = np.log(prices.to_numpy(dtype=float))
    daily = np.diff(logs)

    variance = np.var(daily)
    for r in daily:
        variance = 0.94 * variance + 0.06 * r**2

    totals = _garch_totals(daily, np.random.default_rng(seed))

    chronos = chronos_quantiles([logs[-512:]], HORIZON)[0, -1] - logs[-1]
    return {
        "Constant": np.quantile(logs[HORIZON:] - logs[:-HORIZON], LEVELS),
        "EWMA": np.sqrt(HORIZON * variance) * norm.ppf(LEVELS),
        "GARCH": np.quantile(totals, LEVELS),
        "Chronos-2": chronos,
    }


def update(ledger, prices, now):
    """Return the ledger with new outcomes filled in and, once a week, a new forecast.

    Only whole days before `now` are used. A recorded forecast or outcome is never changed.
    """
    today = pd.Timestamp(now.date())
    prices = prices[prices.index < today]
    ledger = ledger.copy()

    for row in ledger.index[ledger["actual_price"].isna()]:
        target = pd.Timestamp(ledger.loc[row, "target"])
        if target in prices.index:
            ledger.loc[row, "actual_price"] = prices[target]

    origin = prices.index[-1]
    if today - origin > timedelta(days=3):
        raise ValueError(f"the price series stops at {origin.date()}: too old to forecast from")
    if len(ledger) and origin - pd.to_datetime(ledger["origin"]).max() < timedelta(days=HORIZON):
        return ledger  # one forecast a week, so that no two outcomes overlap

    target = origin + timedelta(days=HORIZON)
    assert target >= today, "the outcome must still be in the future"
    rows = [
        {
            "made": now.isoformat(timespec="seconds"),
            "origin": origin.date().isoformat(),
            "target": target.date().isoformat(),
            "method": method,
            "origin_price": prices.iloc[-1],
            **dict(zip(QUANTILES, np.round(quantiles, 6), strict=True)),
            "actual_price": np.nan,
        }
        for method, quantiles in forecast_returns(prices).items()
    ]
    new = pd.DataFrame(rows, columns=COLUMNS)
    return new if ledger.empty else pd.concat([ledger, new], ignore_index=True)


def scoreboard(ledger):
    """Scores of the forecasts whose outcome is known, per method."""
    done = ledger.dropna(subset=["actual_price"])
    rows = {}
    for method, group in done.groupby("method", sort=False):
        outcome = np.log(group["actual_price"].to_numpy(float) / group["origin_price"].to_numpy(float))
        quantiles = group[QUANTILES].to_numpy(float)
        rows[method] = {
            "forecasts": len(group),
            "pinball loss": pinball(outcome, quantiles),
            "inside 90% range": coverage(outcome, quantiles),
            "inside 50% range": coverage(outcome, quantiles, 0.25, 0.75),
        }
    return pd.DataFrame(rows).T


def _table(header, rows):
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


def _price(row, quantile):
    return f"{row['origin_price'] * np.exp(row[quantile]):,.0f}"


def render(ledger):
    """The ledger as a page of the book."""
    parts = [
        "# Forecast ledger",
        "Every other score in this book comes from data that already existed. These forecasts do not: each is "
        "committed to the repository before its outcome happens, then scored when it arrives. A scheduled "
        "GitHub Actions job adds one a week and never edits an old one, so the history of "
        f"[`ledger/bitcoin.csv`]({HISTORY}) "
        "shows when each was written.",
        f"The question is the Bitcoin price {HORIZON} days ahead, asked of the four methods in "
        "[Bitcoin forecasting](chapters/20-bitcoin.ipynb). Nothing here is investment advice.",
        "## Waiting for an outcome",
    ]
    waiting = ledger[ledger["actual_price"].isna()]
    if waiting.empty:
        parts.append("No forecast is open.")
    for (origin, target), group in waiting.groupby(["origin", "target"]):
        price = group["origin_price"].iloc[0]
        parts.append(f"Price in US dollars on **{target}**, forecast from {price:,.0f} on {origin}:")
        parts.append(
            _table(
                ["Method", "5%", "Median", "95%"],
                [[r["method"], _price(r, "q05"), _price(r, "q50"), _price(r, "q95")] for _, r in group.iterrows()],
            )
        )

    parts.append("## Score so far")
    board = scoreboard(ledger)
    if board.empty:
        parts.append(f"No outcome has arrived yet. The first score appears {HORIZON} days after the first forecast.")
    else:
        parts.append(
            _table(
                ["Method", *board.columns],
                [
                    [name, int(r.iloc[0]), f"{r.iloc[1]:.5f}", f"{r.iloc[2]:.0%}", f"{r.iloc[3]:.0%}"]
                    for name, r in board.iterrows()
                ],
            )
        )
        parts.append(
            "Lower pinball loss is better. A 90% range should hold the outcome nine times in ten. "
            "With one forecast a week, differences between methods will take a year or more to mean much."
        )
    return "\n\n".join(parts) + "\n"


def main(root=Path()):
    path, page = root / "ledger/bitcoin.csv", root / "book/ledger.md"
    path.parent.mkdir(exist_ok=True)
    ledger = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=COLUMNS)
    ledger = update(ledger, load_prices(), datetime.now(UTC))
    ledger.to_csv(path, index=False)
    page.write_text(render(ledger))


if __name__ == "__main__":
    main()
