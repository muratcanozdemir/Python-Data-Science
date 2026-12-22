import numpy as np
import pandas as pd
import pytest
from sklearn.naive_bayes import GaussianNB
from sklearn.utils import Bunch

from pyds.tables import tabular


def table(data_id=1, rows=90, classes=3):
    """Numbers, a column of words with gaps, and a class the first number mostly gives away."""
    rng = np.random.default_rng(data_id)
    y = np.arange(rows) % classes
    x = pd.DataFrame({"a": y + rng.normal(0, 0.5, rows), "b": rng.normal(0, 1, rows)})
    x.loc[::7, "b"] = np.nan
    x["c"] = pd.Series(rng.choice(["red", "blue"], rows), dtype="category")
    x.loc[::11, "c"] = np.nan
    return f"table {data_id}", x, y


def fetched(rows, features):
    target = pd.Series(np.where(np.arange(rows) % 2, "yes", "no"))
    return Bunch(data=pd.DataFrame(np.zeros((rows, features))), target=target, details={"name": "made up"})


def test_load_dataset_numbers_the_classes(monkeypatch):
    monkeypatch.setattr(tabular, "fetch_openml", lambda **_: fetched(10, 3))
    name, x, y = tabular.load_dataset(1, "nowhere")
    assert name == "made up" and x.shape == (10, 3)
    assert sorted(set(y)) == [0, 1]


def test_load_dataset_refuses_a_table_over_the_limits(monkeypatch):
    monkeypatch.setattr(tabular, "fetch_openml", lambda **_: fetched(tabular.MOST_ROWS + 1, 3))
    with pytest.raises(ValueError, match="outside the limits"):
        tabular.load_dataset(1, "nowhere")


@pytest.mark.parametrize("name", ["logistic regression", "boosting, tuned", "neural network, tuned"])
def test_models_cope_with_words_and_gaps(name):
    _, x, y = table()
    train, test = np.arange(60), np.arange(60, 90)
    scores = tabular.score(tabular.MODELS[name](2, 1), x, y, train, test)
    assert scores["auc"] > 0.8 and scores["accuracy"] > 0.6 and scores["seconds"] > 0


def test_pretrained_models_can_be_built_without_downloading_them(monkeypatch):
    asked = []
    monkeypatch.setattr(tabular, "fetch_weights", lambda *pinned: asked.append(pinned) or "weights.ckpt")
    assert tabular.tabpfn(0, 1).__class__.__name__ == "TabPFNClassifier"
    assert tabular.tabicl(0, 1).__class__.__name__ == "TabICLClassifier"
    assert asked == [tabular.TABPFN_WEIGHTS, tabular.TABICL_WEIGHTS]
    assert all(len(commit) == 40 for _, _, commit in asked)


def quick(trials, jobs):
    return tabular.make_pipeline(tabular.scaled(), GaussianNB())


def test_benchmark_resumes_from_its_cache(tmp_path):
    models = {"first": quick, "second": tabular.logistic}
    cache = tmp_path / "results.csv"
    results = tabular.benchmark((1, 2), table, models, cache, folds=3, trials=1, jobs=1)
    assert len(results) == 2 * 3 * 2

    def refuse(data_id):
        raise AssertionError("everything is cached")

    again = tabular.benchmark((1, 2), refuse, models, cache, folds=3, trials=1, jobs=1)
    pd.testing.assert_frame_equal(again, results, check_dtype=False)
    fewer = tabular.benchmark((2,), refuse, {"first": quick}, cache, folds=3, trials=1, jobs=1)
    assert len(fewer) == 3


def test_summary_and_comparison():
    rows = []
    for dataset, gap in [("x", 0.1), ("y", 0.2), ("z", 0.0)]:
        for model, auc in [("a", 0.7 + gap), ("b", 0.7)]:
            rows += [
                {"dataset": dataset, "model": model, "auc": auc, "accuracy": auc, "log loss": 1 - auc, "seconds": 2.0}
            ]
    results = pd.DataFrame(rows)
    board = tabular.summary(results, ["b", "a"])
    assert list(board.index) == ["b", "a"]
    assert board.loc["a", "mean AUC"] == pytest.approx(0.8)
    assert board.loc["a", "average rank"] == pytest.approx(7 / 6)  # first on two, level on one
    gap = tabular.compare(results, "a", "b")
    assert gap["mean gap"] == pytest.approx(0.1)
    assert (gap["better on"], gap["worse on"]) == (2, 0)
    assert 0 <= gap["low"] <= gap["mean gap"] <= gap["high"] <= 0.2 + 1e-9
