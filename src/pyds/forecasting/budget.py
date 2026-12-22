"""A forecaster on a budget: copy a slow pretrained forecaster into a small network, and choose what to ask it.

The data are the M5 competition's daily unit sales of 30,490 Walmart items in stores in three US states
(Makridakis, Spiliotis and Assimakopoulos, "The M5 competition", International Journal of Forecasting, 2022), from the
Zenodo copy that Kaggle published under CC BY 4.0. Chronos-2 is pretrained on a long list of series (its paper's
Table 6) that does not include M5.
"""

import time
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from torch import nn

from pyds.core.data import fetch
from pyds.core.scoring import LEVELS

URL = "https://zenodo.org/api/records/12636070/files/m5-forecasting-accuracy.zip/content"
MD5 = "86f57416a314197f40a17cc6fc60cbb4"
HORIZON = 28  # days ahead, as in the competition
HISTORY = 56  # days of history the cheap models read: eight weeks, so every weekday appears eight times
CONTEXT = 365  # days of history the teacher reads
FLOOR = 0.01  # smallest average daily sales used to put a series on a common scale


def load_m5(folder):
    """Download once and check, then return the sales as an array (series, days) and a table naming each series."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = fetch(URL, folder / "m5-forecasting-accuracy.zip", MD5)
    with zipfile.ZipFile(path) as archive:
        table = pd.read_csv(archive.open("sales_train_evaluation.csv"))
    days = [c for c in table.columns if c.startswith("d_")]
    return table[days].to_numpy(np.float32), table[["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]]


def scale_of(history):
    """Each series' average daily sales over the last year, never below FLOOR: what puts series on one scale."""
    return np.maximum(history[:, -CONTEXT:].mean(axis=1), FLOOR)


def step_error_of(history):
    """Average size of the day-to-day change over the last year: the unit the M5 scores use."""
    return np.maximum(np.abs(np.diff(history[:, -CONTEXT:], axis=1)).mean(axis=1), FLOOR)


def features(history, step=None):
    """What the small models see: eight weeks of sales in units of the series' own scale, and two summaries.

    With `step`, one row per (series, day ahead) is returned, the day ahead being the last column.
    """
    scale = scale_of(history)
    recent = history[:, -HISTORY:]
    rows = np.hstack([recent / scale[:, None], np.log(scale)[:, None], (recent == 0).mean(axis=1, keepdims=True)])
    if step is None:
        return rows.astype(np.float32)
    return np.hstack([np.repeat(rows, len(step), axis=0), np.tile(step, len(rows))[:, None]]).astype(np.float32)


# ---------------------------------------------------------------- scores


def score_each(history, actual, forecast):
    """Scores for each series: scaled pinball loss, scaled error of the median, and whether the 90% range held.

    Both errors are in units of the series' day-to-day change, so a series that sells ten a day does not count more
    than one that sells one. `forecast` is (series, days, levels).
    """
    unit = step_error_of(history)
    error = actual[..., None] - forecast
    levels = np.asarray(LEVELS)
    loss = np.maximum(levels * error, (levels - 1) * error).mean(axis=(1, 2)) / unit
    rmsse = np.sqrt(np.mean((actual - forecast[..., LEVELS.index(0.5)]) ** 2, axis=1)) / unit
    inside = ((actual >= forecast[..., 0]) & (actual <= forecast[..., -1])).mean(axis=1)
    return {"pinball": loss, "rmsse": rmsse, "coverage": inside}


def score(history, actual, forecast):
    """The averages over series of `score_each`."""
    return {name: float(values.mean()) for name, values in score_each(history, actual, forecast).items()}


def gap_interval(first, second, repeats=2000, seed=0):
    """95% interval for the mean of first - second over series, resampling series. If it holds 0, they tie.

    Items sold in one store share their days, so series are not independent and the interval is a little too narrow.
    """
    gaps = np.asarray(first, dtype=float) - np.asarray(second, dtype=float)
    picks = np.random.default_rng(seed).integers(0, len(gaps), (repeats, len(gaps)))
    return np.quantile(gaps[picks].mean(axis=1), [0.025, 0.975])


def windows(sales, series, origins):
    """Every series at every origin, as (history, actual): the real outcomes a cheap model can always train on.

    History is the CONTEXT days before an origin, and actual the HORIZON days from it. Rows run series by series.
    """
    history = np.stack([sales[series, o - CONTEXT : o] for o in origins], axis=1).reshape(-1, CONTEXT)
    actual = np.stack([sales[series, o : o + HORIZON] for o in origins], axis=1).reshape(-1, HORIZON)
    return history, actual


# ---------------------------------------------------------------- cheap forecasters


def same_weekday(history):
    """For each day ahead, the quantiles of the last eight values on that weekday. Returns (series, days, levels)."""
    weeks = history[:, -HISTORY:].reshape(len(history), HISTORY // 7, 7)  # (series, week, weekday)
    quantiles = np.quantile(weeks, LEVELS, axis=1)  # (levels, series, weekday)
    return np.stack([quantiles[:, :, h % 7].T for h in range(HORIZON)], axis=1)


def last_month(history):
    """The quantiles of the last 28 days, the same for every day ahead."""
    quantiles = np.quantile(history[:, -HORIZON:], LEVELS, axis=1).T
    return np.repeat(quantiles[:, None, :], HORIZON, axis=1)


def fit_global_trees(history, actual, seed=0, max_iter=100):
    """One boosted-tree model per quantile, trained on many series at once: the strong cheap competitor.

    Rows are (series, day ahead); the target is the day's sales in units of the series' scale.
    """
    step = np.arange(HORIZON)
    x = features(history, step)
    scale = scale_of(history)
    y = (actual / scale[:, None]).reshape(-1)
    return [
        HistGradientBoostingRegressor(loss="quantile", quantile=level, max_iter=max_iter, random_state=seed).fit(x, y)
        for level in LEVELS
    ]


def predict_global_trees(models, history):
    x = features(history, np.arange(HORIZON))
    scale = scale_of(history)
    out = np.stack([m.predict(x) for m in models], axis=-1).reshape(len(history), HORIZON, len(LEVELS))
    return np.sort(np.maximum(out, 0) * scale[:, None, None], axis=-1)


# ---------------------------------------------------------------- the teacher, with its answers kept


def ask_teacher(history, cache, batch=500, log=print):
    """Chronos-2's quantile forecasts for each history, kept on disk so that a rerun does not ask again."""
    from pyds.forecasting.foundation import chronos_quantiles

    cache = Path(cache)
    if cache.exists():
        kept = np.load(cache)["forecast"]
        if len(kept) == len(history):
            return kept
    out, started = [], time.time()
    for start in range(0, len(history), batch):
        rows = [h[-CONTEXT:] for h in history[start : start + batch]]
        out.append(np.maximum(chronos_quantiles(rows, HORIZON), 0))
        done = start + len(rows)
        left = (time.time() - started) / done * (len(history) - done)
        log(f"teacher: {done:,} of {len(history):,} series, about {left / 60:.1f} minutes left")
    forecast = np.concatenate(out).astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, forecast=forecast)
    return forecast


# ---------------------------------------------------------------- the student


class Student(nn.Module):
    """A small network from a series' recent sales to all 28 days of all 7 quantiles, in units of its scale."""

    def __init__(self, width=256):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(HISTORY + 2, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, HORIZON * len(LEVELS)),
        )

    def forward(self, x):
        return self.layers(x).reshape(-1, HORIZON, len(LEVELS))


def train_student(history, target, loss, steps=2000, seed=0, width=256):
    """Fit a Student to `target` (series, days), which is either a teacher's quantiles or real sales.

    `loss` is "copy", the mean absolute gap to the teacher's quantiles, or "pinball", the quantile loss against
    real sales. Both are computed in units of each series' scale.
    """
    torch.manual_seed(seed)
    scale = scale_of(history)
    x = torch.tensor(features(history))
    y = torch.tensor((target / (scale[:, None, None] if target.ndim == 3 else scale[:, None])).astype(np.float32))
    levels = torch.tensor(LEVELS, dtype=torch.float32)
    model = Student(width)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    draw = np.random.default_rng(seed)
    for _ in range(steps):  # the same number of updates however many series there are, so budgets compare fairly
        pick = draw.integers(0, len(x), min(128, len(x)))
        out = model(x[pick])
        if loss == "copy":
            value = (out - y[pick]).abs().mean()
        else:
            gap = y[pick][..., None] - out
            value = torch.maximum(levels * gap, (levels - 1) * gap).mean()
        optimiser.zero_grad()
        value.backward()
        optimiser.step()
    return model.eval()


def predict_student(model, history):
    with torch.no_grad():
        out = model(torch.tensor(features(history))).numpy()
    return np.sort(np.maximum(out, 0) * scale_of(history)[:, None, None], axis=-1)


def int8(model):
    """The same network with its weights stored as 8-bit integers.

    PyTorch marks this function as deprecated, with a message that says it goes in 2.10; it still works in the pinned
    2.15, and its replacement lives in a separate package the book does not use.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)


def seconds_per_thousand(run, history, repeats=3, threads=1):
    """Time `run(history)`, scaled to 1,000 series: the best of a few runs, on `threads` threads."""
    best = np.inf
    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        for _ in range(repeats):
            start = time.perf_counter()
            run(history)
            best = min(best, time.perf_counter() - start)
    finally:
        torch.set_num_threads(previous)
    return best / len(history) * 1000


# ---------------------------------------------------------------- choosing whom to ask


def choose(history, how, count, seed=0):
    """Which `count` series to ask the teacher about, from cheap facts about the series only."""
    rng = np.random.default_rng(seed)
    if how == "random":
        return rng.permutation(len(history))[:count]
    if how == "disagreement":
        # where two cheap models disagree most about the middle of the range, in units of the series' scale
        middle = LEVELS.index(0.5)
        gap = np.abs(same_weekday(history)[..., middle] - last_month(history)[..., middle]).mean(axis=1)
        return np.argsort(-gap / scale_of(history), kind="stable")[:count]
    if how == "diverse":
        scale = scale_of(history)
        recent = history[:, -HISTORY:]
        weekly = recent.reshape(len(history), HISTORY // 7, 7).mean(axis=1)
        traits = np.column_stack(
            [np.log(scale), (recent == 0).mean(axis=1), weekly.std(axis=1) / scale, recent.std(axis=1) / scale]
        )
        traits = (traits - traits.mean(axis=0)) / (traits.std(axis=0) + 1e-9)
        groups = KMeans(count, n_init=1, random_state=seed).fit(traits)
        nearest = np.unique([np.argmin(((traits - c) ** 2).sum(axis=1)) for c in groups.cluster_centers_])
        spare = np.setdiff1d(np.arange(len(history)), nearest)  # two centres can share a nearest series
        return np.concatenate([nearest, rng.permutation(spare)[: count - len(nearest)]])
    raise ValueError(how)
