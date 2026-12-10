import numpy as np
import pandas as pd
import pytest

from pyds.titanic import FEATURES, add_family_size, compare_models, make_models, make_preprocessor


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
