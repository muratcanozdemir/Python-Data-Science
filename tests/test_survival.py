import hashlib
import zipfile

import numpy as np
import pandas as pd
import pytest

from pyds.tables import survival as s


def fleet(engines=30, seed=0):
    """Engines whose first sensor climbs steadily to 1 at failure."""
    rng = np.random.default_rng(seed)
    rows = []
    for engine in range(1, engines + 1):
        life = int(rng.integers(60, 200))
        cycle = np.arange(1, life + 1)
        sensors = rng.normal(0, 0.01, (life, len(s.SENSORS)))
        sensors[:, 0] += np.clip(1 - (life - cycle) / 150, 0, 1)
        frame = pd.DataFrame(sensors, columns=s.SENSORS).assign(engine=engine, cycle=cycle, altitude=0.0)
        rows.append(frame.assign(mach=0.0, throttle=100.0)[s.COLUMNS])
    return pd.concat(rows, ignore_index=True)


def test_snapshot_cuts_only_the_running_engines():
    cycles = fleet()
    seen, failed = s.snapshot(cycles, 0.6, seed=1)
    lives, so_far = (c.groupby("engine")["cycle"].max() for c in (cycles, seen))
    assert (~failed).sum() == 18
    assert (so_far[failed] == lives[failed]).all() and (so_far[~failed] < lives[~failed]).all()
    assert len(s.snapshot(cycles, 0, seed=1)[0]) == len(cycles)


def test_dated_snapshot_has_the_short_lived_fail_first():
    cycles = fleet(200)
    seen, failed = s.snapshot(cycles, 0.8, seed=1, dated=True)
    lives, so_far = (c.groupby("engine")["cycle"].max() for c in (cycles, seen))
    assert (~failed).sum() == 160
    assert (so_far[failed] == lives[failed]).all() and (so_far[~failed] < lives[~failed]).all()
    assert lives[failed].mean() < lives[~failed].mean() - 10
    assert len(s.snapshot(cycles, 0, seed=1, dated=True)[0]) == len(cycles)


def test_person_steps():
    # failed after 7 more cycles: at risk in two steps, failing in the second
    # still running after 9 more: lived through two whole steps, and nothing is said of a third
    # failed long after the horizon: every step, no failure in any
    row, step, event = s.person_steps([7, 9, 1000, 3], [True, False, True, False])
    assert row.tolist() == [0, 0, 1, 1, *[2] * s.STEPS]
    assert step.tolist() == [0, 1, 0, 1, *range(s.STEPS)]
    assert event.tolist() == [False, True] + [False] * (2 + s.STEPS)


def test_expected_left():
    never, at_once = np.zeros(s.STEPS), np.ones(s.STEPS)
    third = never.copy()
    third[2] = 1
    np.testing.assert_allclose(s.expected_left(np.array([never, at_once, third])), [s.HORIZON, 2.5, 12.5])


def test_age_only():
    # all engines live 100 cycles
    np.testing.assert_allclose(s.age_only([100] * 4, [True] * 4, [1, 40, 99]), [99, 60, 1])
    # none has failed: nothing says they ever will
    np.testing.assert_allclose(s.age_only([100] * 4, [False] * 4, [40]), [s.HORIZON])


def test_features_use_only_the_past_of_the_same_engine():
    cycles = fleet(3)
    scales = s.condition_scales(cycles)
    whole = s.features(cycles, scales)
    np.testing.assert_allclose(
        s.features(cycles[cycles["cycle"] <= 20].reset_index(drop=True), scales)[:20], whole[:20]
    )
    assert whole.shape == (len(cycles), 1 + 2 * len(s.SENSORS))


def test_survival_learns_from_running_engines():
    train, new = fleet(), fleet(20, seed=1)
    rng = np.random.default_rng(2)
    test = new[new["cycle"] <= new["engine"].map({e: int(rng.integers(30, 55)) for e in range(1, 21)})]
    test = test.reset_index(drop=True)
    lives, ages = (c.groupby("engine")["cycle"].max() for c in (new, test))
    truth = np.minimum(lives - ages, s.HORIZON).to_numpy()
    found = s.predictions(train, test, 0.7, seed=0)
    assert all(((p >= 0) & (p <= s.HORIZON)).all() for p in found.values())
    for name in s.LEARNERS:
        survival = s.rmse(found[f"survival, {name}"] - truth)
        assert survival < s.rmse(found[f"regression, running taken as failed, {name}"] - truth)
        assert survival < s.rmse(found["age only"] - truth)


def test_load(tmp_path, monkeypatch):
    path = tmp_path / "CMAPSSData.zip"
    line = " ".join(["1", "1", *["0"] * (len(s.COLUMNS) - 2)]) + "  \n"
    with zipfile.ZipFile(path, "w") as archive:
        for name in s.FLEETS:
            archive.writestr(f"train_{name}.txt", line)
            archive.writestr(f"test_{name}.txt", line)
            archive.writestr(f"RUL_{name}.txt", "42 \n")
    monkeypatch.setattr(s, "MD5", hashlib.md5(path.read_bytes()).hexdigest())
    train, test, left = s.load_cmapss(tmp_path)["FD004"]
    assert list(train.columns) == s.COLUMNS and len(test) == 1 and left.tolist() == [42]


def test_difference_interval():
    good = {"a": np.ones((2, 50)), "b": np.ones((2, 50))}
    bad = {"a": 3 * np.ones((2, 50)), "b": 3 * np.ones((2, 50))}
    assert s.difference_interval(good, bad) == pytest.approx([-2, -2])
