import hashlib

import numpy as np
import pandas as pd
import pytest

from pyds.tables import uplift as u


@pytest.fixture
def shop():
    """The first column says who buys anyway, the second who buys only when e-mailed."""
    rng = np.random.default_rng(0)
    n = 8000
    x = rng.integers(0, 2, (n, 2)).astype(float)
    treated = rng.random(n) < 0.5
    bought = (rng.random(n) < 0.05 + 0.5 * x[:, 0] + 0.3 * x[:, 1] * treated).astype(int)
    return x, treated, {"visit": bought}


def test_uplift_finds_the_persuadable_and_response_the_sure_buyers(shop):
    x, treated, outcomes = shop
    rankers = {"buyers": u.response(u.logistic, "visit"), "uplift": u.uplift(u.logistic, "visit")}
    chosen = u.cross_select(rankers, x, treated, outcomes, [0.5], repeats=2)
    assert x[chosen["buyers"][0] == 1, 0].mean() > 0.95
    assert x[chosen["uplift"][0] == 1, 1].mean() > 0.95
    y = outcomes["visit"]
    assert u.gain(y, treated, chosen["uplift"][0], 0.5) > 120 > 100 > u.gain(y, treated, chosen["buyers"][0], 0.5)


def test_cross_select_takes_the_fraction_asked_for(shop):
    x, treated, outcomes = shop
    chosen = u.cross_select({"first column": u.column(0)}, x, treated, outcomes, [0.3, 1.0], repeats=3)
    some, everyone = chosen["first column"]
    assert some.sum() == pytest.approx(0.3 * len(x), abs=3)
    np.testing.assert_allclose(everyone, 1)


def test_gain():
    y = np.array([1, 1, 0, 0, 1, 0])
    treated = np.array([True, True, True, False, False, False])
    assert u.gain(y, treated, np.ones(6), 1) == pytest.approx(1000 / 3)
    assert u.gain(y, treated, np.array([1, 0, 0, 1, 0, 0]), 1 / 3) == pytest.approx(1000 / 3)


def test_resampled_gains_surround_the_gain(shop):
    x, treated, outcomes = shop
    y, everyone = outcomes["visit"], np.ones(len(x))
    gains = u.resampled_gains(y, treated, {"a": everyone, "b": everyone}, 1, repeats=200)
    np.testing.assert_array_equal(gains["a"], gains["b"])  # the same resamples for every ranker
    low, high = np.quantile(gains["a"], [0.025, 0.975])
    assert low < u.gain(y, treated, everyone, 1) < high


def test_load_features_and_campaign(tmp_path, monkeypatch):
    path = tmp_path / "hillstrom.csv"
    pd.DataFrame(
        {
            "recency": [1, 2, 3],
            "history": [10.0, 20.0, 30.0],
            "mens": [1, 0, 1],
            "womens": [0, 1, 1],
            "newbie": [0, 0, 1],
            "zip_code": ["Rural", "Urban", "Rural"],
            "channel": ["Web", "Phone", "Web"],
            "segment": ["Mens E-Mail", "Womens E-Mail", "No E-Mail"],
        }
    ).to_csv(path, index=False)
    monkeypatch.setattr(u, "MD5", hashlib.md5(path.read_bytes()).hexdigest())
    customers = u.load_hillstrom(tmp_path)
    x = u.features(customers)
    assert x.shape == (3, 7) and x[:, 1].tolist() == [10, 20, 30]  # history is the second column
    rows, sent = u.campaign(customers, "Mens E-Mail")
    assert len(rows) == 2 and sent.tolist() == [True, False]
