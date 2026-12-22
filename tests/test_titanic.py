import numpy as np
import pandas as pd
import pytest

from pyds.tables.titanic import (
    FEATURES,
    add_family_size,
    best_threshold,
    compare_models,
    decision_cost,
    make_models,
    make_preprocessor,
    probability_scores,
    survival_probabilities,
    tuned_flags,
)


@pytest.fixture(scope="module")
def passengers():
    rng = np.random.default_rng(0)
    n = 200
    sex = rng.choice(["male", "female"], n)
    df = pd.DataFrame(
        {
            "sex": sex,
            "pclass": rng.integers(1, 4, n),
            "age": rng.uniform(1, 70, n),
            "fare": rng.uniform(5, 200, n),
            "sibsp": rng.integers(0, 3, n),
            "parch": rng.integers(0, 3, n),
            "survived": np.where(rng.random(n) < 0.9, sex == "female", sex == "male").astype(int),
        }
    )
    df.loc[::7, "age"] = np.nan
    return add_family_size(df)


def test_family_size_includes_the_passenger():
    assert add_family_size(pd.DataFrame({"sibsp": [0, 2], "parch": [0, 1]}))["family_size"].tolist() == [1, 4]


def test_features_do_not_leak_the_outcome():
    assert not {"boat", "body", "survived"} & set(FEATURES)


def test_preprocessor_fills_missing_values(passengers):
    assert not np.isnan(make_preprocessor().fit_transform(passengers)).any()


def test_every_model_finds_a_strong_signal(passengers):
    table = compare_models(passengers, folds=3)
    assert set(table["model"]) == set(make_models())
    assert (table["cross-validated"] > 0.7).all()
    assert table["cross-validated"].is_monotonic_decreasing


def test_cost_counts_each_kind_of_mistake():
    died, flagged = [1, 1, 0, 0], [1, 0, 1, 0]
    assert decision_cost(died, flagged, miss=5, false_alarm=1) == (5 + 1) / 4


def test_threshold_formula():
    assert best_threshold(miss=1, false_alarm=1) == 0.5
    assert best_threshold(miss=4, false_alarm=1) == 0.2


def test_probabilities_are_scored_for_every_model_and_calibration(passengers):
    found = survival_probabilities(passengers, folds=3)
    assert ("SVM (RBF)", "as it comes") not in found  # it gives no probabilities of its own
    assert ("SVM (RBF)", "sigmoid") in found
    assert all(((p >= 0) & (p <= 1)).all() for p in found.values())
    assert (probability_scores(passengers["survived"], found)["Brier score"] < 0.25).all()


def test_tuned_threshold_flags_most_of_those_who_die(passengers):
    flags = tuned_flags(passengers, "Logistic regression", folds=3)
    assert flags[passengers["survived"] == 0].mean() > 0.8
