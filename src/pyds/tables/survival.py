"""How long has an engine left, when most of the engines to learn from have not failed yet?

NASA's C-MAPSS simulation of turbofan engines: A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage
Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM 2008. NASA states no licence; the copy
at https://zenodo.org/records/15346912 is marked CC BY 4.0. It is downloaded here and not redistributed.

The last `HORIZON` cycles are what matters, so every method estimates min(cycles left, HORIZON): regression
directly, survival analysis as the area under the predicted survival curve up to there.
"""

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pyds.core.data import fetch

URL = "https://zenodo.org/records/15346912/files/CMAPSSData.zip?download=1"
MD5 = "79a22f36e80606c69d0e9e4da5bb2b7a"
FLEETS = ("FD001", "FD002", "FD003", "FD004")
SENSORS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["engine", "cycle", "altitude", "mach", "throttle", *SENSORS]
HORIZON = 125  # cycles; the usual cap on this data
WIDTH = 5  # cycles in one step of the hazard model
STEPS = HORIZON // WIDTH
EVERY = 5  # learn from every fifth cycle: neighbouring ones say nearly the same


def load_cmapss(folder):
    """Download once and check. {fleet: (training cycles, test cycles, cycles left after each test engine's last)}"""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(fetch(URL, folder / "CMAPSSData.zip", MD5)) as archive:

        def table(name, names):
            return pd.read_csv(io.BytesIO(archive.read(name)), sep=r"\s+", header=None, names=names)

        return {
            fleet: (
                table(f"train_{fleet}.txt", COLUMNS),
                table(f"test_{fleet}.txt", COLUMNS),
                table(f"RUL_{fleet}.txt", ["left"])["left"].to_numpy(),
            )
            for fleet in FLEETS
        }


def snapshot(cycles, share, seed, dated=False):
    """The fleet as it might look today, with a `share` of its engines not yet failed.

    By default those are picked at random and each is cut off at a random point of its life, so the failed
    engines are a fair sample of all of them. With `dated`, each engine instead entered service on a random
    date in the last so-many flights and is seen as far as today: the ones that have failed by now are then
    mostly the short-lived ones, as in a real fleet.

    Returns the cycles seen so far and, for each engine, whether its failure is among them.
    """
    rng = np.random.default_rng(seed)
    lives = cycles.groupby("engine")["cycle"].max()
    seen, count = lives.copy(), round(share * len(lives))
    if not dated:
        running = rng.choice(lives.index, count, replace=False)
        seen[running] = rng.integers(1, lives[running].to_numpy())  # one draw each, short of its life
    else:
        start = 1 - rng.random(len(lives))  # how long ago it entered service, as a part of the period
        needed = lives / start  # an engine has failed once the period is at least this long
        order = needed.sort_values().index
        running = order[len(lives) - count :]
        if count:
            failed_by_now = needed[order[: len(lives) - count]].max() if count < len(lives) else 0.0
            period = (failed_by_now + needed[running].min()) / 2
            age = np.ceil(pd.Series(start, index=lives.index)[running] * period).astype(int)
            seen[running] = age.clip(1, lives[running] - 1)
    failed = pd.Series(~lives.index.isin(running), index=lives.index)
    return cycles[cycles["cycle"] <= cycles["engine"].map(seen)].reset_index(drop=True), failed


def condition_scales(cycles):
    """Mean and spread of each sensor in each flight condition (told apart by altitude)."""
    groups = cycles.groupby(cycles["altitude"].round())[SENSORS]
    return groups.mean(), groups.std()


def features(cycles, scales):
    """For each cycle: its number, and every sensor's recent level, over 5 cycles and over 30.

    Sensors are measured from what is usual in that flight condition. Only the past of the same engine is used.
    """
    mean, spread = (s.reindex(cycles["altitude"].round()).to_numpy() for s in scales)
    values = (cycles[SENSORS].to_numpy(float) - mean) / np.where(spread > 1e-8, spread, np.inf)
    by_engine = pd.DataFrame(values).groupby(cycles["engine"].to_numpy())
    levels = [by_engine.rolling(window, min_periods=1).mean().to_numpy() for window in (5, 30)]
    return np.column_stack([cycles["cycle"].to_numpy(float), *levels])


def person_steps(left, failed):
    """One example per row and step of `WIDTH` cycles that the row's engine is known to have entered.

    `left` counts the cycles seen after the row; `failed` says whether the last of them was the failure.
    Returns (row, step, whether it failed in that step). An engine still running tells us about the steps it
    lived through, and nothing about later ones.
    """
    left, failed = np.asarray(left), np.asarray(failed)
    steps = np.where(failed, left // WIDTH + 1, (left + 1) // WIDTH).clip(max=STEPS)
    row = np.repeat(np.arange(len(left)), steps)
    step = np.arange(steps.sum()) - np.repeat(np.cumsum(steps) - steps, steps)
    return row, step, failed[row] & (step == left[row] // WIDTH)


def expected_left(hazard):
    """E[min(cycles left, HORIZON)] from the chance of failing in each step, one row per engine."""
    survival = np.cumprod(1 - hazard, axis=1)
    start = np.column_stack([np.ones(len(hazard)), survival[:, :-1]])
    return WIDTH * (start + survival).sum(axis=1) / 2


def boosting(kind):
    """Small trees at fixed settings, the same for regression and for the hazard."""
    make = {"regression": HistGradientBoostingRegressor, "hazard": HistGradientBoostingClassifier}[kind]
    return make(learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=50, early_stopping=False)


def linear(kind):
    model = Ridge(alpha=1.0) if kind == "regression" else LogisticRegression(max_iter=1000)
    return make_pipeline(StandardScaler(), model)


def regression(make, x, left, new):
    return np.clip(make("regression").fit(x, np.minimum(left, HORIZON)).predict(new), 0, HORIZON)


def hazard(make, x, left, failed, new):
    """Learn the chance of failing in the next step, then chain the steps."""
    row, step, event = person_steps(left, failed)
    model = make("hazard").fit(np.column_stack([x[row], np.eye(STEPS)[step]]), event)
    chances = [
        model.predict_proba(np.column_stack([new, np.tile(np.eye(STEPS)[k], (len(new), 1))]))[:, 1]
        for k in range(STEPS)
    ]
    return expected_left(np.column_stack(chances))


def age_only(lives, failed, ages):
    """No sensors: the Kaplan-Meier survival curve of the fleet, read from each engine's age onwards."""
    lives, failed = np.asarray(lives), np.asarray(failed, bool)
    t = np.arange(1, max(lives.max(), max(ages)) + HORIZON + 1)
    at_risk = (lives[:, None] >= t).sum(axis=0)
    deaths = (lives[failed, None] == t).sum(axis=0)
    survival = np.concatenate([[1.0], np.cumprod(1 - deaths / np.maximum(at_risk, 1))])  # survival[t] = P(life > t)
    return np.array(
        [survival[a : a + HORIZON].sum() / survival[a] if survival[a] > 0 else 0.0 for a in np.asarray(ages)]
    )


LEARNERS = {"linear": linear, "trees": boosting}


def predictions(train, test, share, seed, dated=False):
    """Every method's estimate for each test engine, learned from one snapshot of the training fleet."""
    seen, failed = snapshot(train, share, seed, dated)
    lives = seen.groupby("engine")["cycle"].max()
    scales = condition_scales(seen)
    x = features(seen, scales)
    left = (seen["engine"].map(lives) - seen["cycle"]).to_numpy()
    dead = seen["engine"].map(failed).to_numpy(bool)
    keep = seen["cycle"].to_numpy() % EVERY == 0
    x, left, dead = x[keep], left[keep], dead[keep]
    last = test.groupby("engine")["cycle"].idxmax().to_numpy()
    new = features(test, scales)[last]

    found = {"age only": age_only(lives, failed, test["cycle"].to_numpy()[last])}
    for name, make in LEARNERS.items():
        found[f"regression, failed engines, {name}"] = regression(make, x[dead], left[dead], new)
        found[f"regression, running taken as failed, {name}"] = regression(make, x, left, new)
        found[f"survival, {name}"] = hazard(make, x, left, dead, new)
    return found


def rmse(error, axis=-1):
    return np.sqrt(np.mean(np.square(error), axis=axis))


def difference_interval(first, second, repeats=2000, seed=0):
    """95% interval of the gap in mean RMSE (first - second), resampling the test engines of each fleet.

    Each argument is {fleet: errors, one row per snapshot and one column per test engine}.
    """
    rng = np.random.default_rng(seed)
    gaps = np.zeros(repeats)
    for fleet in first:
        engines = rng.integers(0, first[fleet].shape[1], (repeats, first[fleet].shape[1]))
        for errors, sign in ((first[fleet], 1), (second[fleet], -1)):
            gaps += sign * rmse(errors[:, engines]).mean(axis=0) / len(first)
    return np.quantile(gaps, [0.025, 0.975])
