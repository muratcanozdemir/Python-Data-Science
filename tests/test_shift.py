import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from pyds.tables import shift as s


def people(n, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "AGEP": rng.integers(17, 80, n),
            "COW": rng.integers(1, 9, n),
            "SCHL": rng.integers(1, 25, n),
            "MAR": rng.integers(1, 6, n),
            "OCCP": rng.integers(0, 99, n),
            "POBP": rng.integers(1, 60, n),
            "WKHP": rng.integers(1, 80, n),
            "SEX": rng.integers(1, 3, n),
            "RAC1P": rng.integers(1, 10, n),
        }
    )


def test_unit_weights_give_the_usual_split_conformal_quantile():
    scores = np.random.default_rng(0).random(99)
    # ceil(100 * 0.9) = 90th smallest of 99
    assert s.weighted_threshold(scores, np.ones(99), 0.9)[0] == np.sort(scores)[89]
    assert s.weighted_threshold(scores, np.ones(99), 0.999)[0] == np.inf


def test_a_heavier_test_point_gets_a_wider_threshold():
    scores = np.random.default_rng(0).random(200)
    low, high = s.weighted_threshold(scores, np.ones(200), 0.9, np.array([0.1, 20.0]))
    assert low <= high


def test_conformal_sets_cover_about_as_often_as_asked():
    rng = np.random.default_rng(1)
    p = rng.random(40_000)
    y = (rng.random(40_000) < p).astype(int)  # calibrated by construction
    scores = np.where(y == 1, 1 - p, p)
    q = s.weighted_threshold(scores[:20_000], np.ones(20_000), 0.9)[0]
    sets = s.conformal_sets(p[20_000:], q)
    assert s.set_coverage(sets, y[20_000:]) == pytest.approx(0.9, abs=0.01)
    assert 1 < s.set_size(sets) < 2


def test_calibration_error_sees_overconfidence_and_platt_scaling_removes_it():
    rng = np.random.default_rng(2)
    p = rng.random(30_000)
    y = (rng.random(30_000) < p).astype(int)
    assert s.calibration_error(p, y) < 0.02
    boasting = expit(2.5 * logit(p))  # sure of itself, in a way that a slope can undo
    assert s.calibration_error(boasting, y) > 0.05
    assert s.calibration_error(s.platt(boasting, y)(boasting), y) < 0.02


def test_a_model_trained_on_one_place_is_miscalibrated_where_the_base_rate_differs():
    rng = np.random.default_rng(3)
    x = people(6000)
    y = (rng.random(6000) < 1 / (1 + np.exp(-(x["SCHL"] - 12) / 4))).astype(int)
    model = s.boosting(0, max_iter=30).fit(x[:3000], y[:3000])
    p = model.predict_proba(x[3000:])[:, 1]
    assert s.calibration_error(p, y[3000:]) < 0.05
    assert s.calibration_error(p, 1 - y[3000:]) > 0.3  # the same people, the opposite outcome


def test_domain_weights_tell_apart_different_populations_and_not_equal_ones():
    a, b, c = people(4000, 0), people(4000, 1), people(4000, 2)
    c["AGEP"] = c["AGEP"].clip(upper=40)
    _, _, same = s.domain_weights(a, b)
    weights, _, different = s.domain_weights(a, c)
    assert same == pytest.approx(0.5, abs=0.03)
    assert different > 0.65
    assert weights[a["AGEP"] < 40].mean() > weights[a["AGEP"] >= 40].mean()  # source rows that look like the target


def test_estimates_of_accuracy_on_the_target():
    rng = np.random.default_rng(4)
    p = rng.random(20_000)
    y = (rng.random(20_000) < p).astype(int)
    assert s.average_confidence_estimate(p, y, p) == pytest.approx(np.mean((p > 0.5) == y), abs=0.02)
    assert s.weighted_accuracy_estimate(p, y, np.ones(len(p))) == pytest.approx(np.mean((p > 0.5) == y))


def test_permutation_importance_finds_the_column_that_matters():
    x = people(5000)
    y = (x["SCHL"] > 12).astype(int).to_numpy()
    model = s.boosting(0, max_iter=30).fit(x, y)
    found = s.permutation_importance(model, x.iloc[:1000], y[:1000], repeats=2)
    assert found.idxmax() == "SCHL"
    assert found.drop("SCHL").max() < 0.1 * found["SCHL"]


def test_the_planted_effect_is_recovered_and_the_naive_difference_is_not():
    x = people(6000)
    treated, outcome, effect = s.plant(x, np.random.default_rng(0))
    average, errors, person, pseudo = s.estimate_effects(x, treated, outcome, folds=3)
    assert abs(average["naive difference"] - effect.mean()) > 0.3
    for method in ("double machine learning", "doubly robust"):
        assert abs(average[method] - effect.mean()) < 4 * errors[method] + 0.05
    assert np.corrcoef(person["pseudo-outcome, straight line"], effect)[0, 1] > 0.5
    assert abs(s.transport(x, pseudo, x) - pseudo.mean()) < 1e-6  # carrying it back to its own people changes nothing


def test_planting_measures_everyone_against_the_same_reference():
    x = people(3000)
    older = x.assign(AGEP=x["AGEP"] + 15)
    assert (
        s.plant(older, np.random.default_rng(0), reference=x)[2].mean() < s.plant(x, np.random.default_rng(0))[2].mean()
    )
