"""Gradient boosting, neural networks and pretrained tabular models on the same small tables.

The tables are from OpenML-CC18 (Bischl and others, 2021), https://www.openml.org/search?type=study&id=99:
those with at most 2,500 rows, 500 features and 10 classes, the last two being what TabPFN v2 accepts.
They are downloaded from OpenML, which marks them "Public", and not redistributed.

The pretrained models are TabPFN v2 (Hollmann and others, 2025; Prior Labs License, "Built with
PriorLabs-TabPFN") and TabICLv2 (Qu and others, 2026; BSD-3-Clause). Their weights are downloaded from
Hugging Face on first use, at the revisions pinned below, so a later upload cannot change a result.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import loguniform, rankdata
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

# OpenML data ids
DATASETS = (
    11, 12, 14, 15, 16, 18, 22, 23, 29, 31, 37, 50, 54, 188, 458, 469, 1049, 1050, 1063, 1067, 1068,
    1462, 1464, 1480, 1494, 1501, 1510, 6332, 23381, 40966, 40975, 40979, 40982, 40984, 40994,
)  # fmt: skip
MOST_ROWS, MOST_FEATURES, MOST_CLASSES = 2500, 500, 10

BOOSTING = {
    "histgradientboostingclassifier__learning_rate": loguniform(0.01, 0.3),
    "histgradientboostingclassifier__max_iter": [50, 100, 200, 400],
    "histgradientboostingclassifier__max_leaf_nodes": [7, 15, 31, 63],
    "histgradientboostingclassifier__min_samples_leaf": [1, 5, 10, 20, 50],
    "histgradientboostingclassifier__l2_regularization": [0.0, 0.1, 1.0, 10.0],
    "histgradientboostingclassifier__max_features": [0.5, 1.0],
}
NETWORK = {
    "mlpclassifier__hidden_layer_sizes": [(64,), (256,), (128, 128), (256, 256)],
    "mlpclassifier__alpha": loguniform(1e-6, 1e-1),
    "mlpclassifier__learning_rate_init": loguniform(1e-4, 1e-2),
    "mlpclassifier__batch_size": [32, 128],
}
LOGISTIC = {"logisticregression__alpha": [100.0, 10.0, 1.0, 0.1, 0.01]}


def load_dataset(data_id, folder):
    """Download once (scikit-learn checks OpenML's checksum). (name, features, classes as 0, 1, ...)"""
    data = fetch_openml(data_id=data_id, as_frame=True, data_home=folder)
    y = LabelEncoder().fit_transform(data.target)
    rows, features = data.data.shape
    if rows > MOST_ROWS or features > MOST_FEATURES or y.max() >= MOST_CLASSES:
        raise ValueError(f"OpenML {data_id} is outside the limits: {rows} rows, {features} features")
    return data.details["name"], data.data, y


def scaled():
    """One-hot categories, fill gaps and standardise: what a linear model or a neural network needs."""
    categories = make_column_selector(dtype_include=["category", object, "str"])
    words = make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore"))
    numbers = make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler())
    return make_column_transformer((words, categories), remainder=numbers, sparse_threshold=0)


def tuned(model, space, trials, jobs):
    """Random search, scored by log loss over three folds of the training rows only."""
    inner = StratifiedKFold(3, shuffle=True, random_state=1)
    return RandomizedSearchCV(
        model, space, n_iter=trials, scoring="neg_log_loss", cv=inner, n_jobs=jobs, random_state=0
    )


def logistic(trials, jobs):
    # five strengths of the penalty, however many trials the others get
    return tuned(make_pipeline(scaled(), LogisticRegression(max_iter=2000)), LOGISTIC, min(trials, 5), jobs)


def boosting_defaults(trials, jobs):
    return make_pipeline(HistGradientBoostingClassifier(random_state=0))


def boosting(trials, jobs):
    return tuned(boosting_defaults(trials, jobs), BOOSTING, trials, jobs)


def network(trials, jobs):
    model = MLPClassifier(early_stopping=True, max_iter=200, random_state=0)
    return tuned(make_pipeline(scaled(), model), NETWORK, trials, jobs)


# (repository, file, commit) of each set of weights; both libraries would otherwise fetch whatever is newest
TABPFN_WEIGHTS = (
    "Prior-Labs/TabPFN-v2-clf",
    "tabpfn-v2-classifier-finetuned-zk73skhh.ckpt",
    "275f19d2add9c2c0de38f9ebaded3856599fa2e7",
)
TABICL_WEIGHTS = (
    "jingang/TabICL",
    "tabicl-classifier-v2-20260212.ckpt",
    "4dcd344ece2c00be9e831fdd35bed57b5ad83e19",
)


def fetch_weights(repo, filename, revision):
    """The path of one weights file at one commit, downloaded if it is not already cached."""
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, filename, revision=revision)


def tabpfn(trials, jobs):
    """TabPFN v2 as published. Newer versions' weights are not licensed for commercial use."""
    import sklearn.utils._dataframe as frames

    if not hasattr(frames, "is_pandas_df"):  # removed in scikit-learn 1.10, still imported by tabpfn 10.3.0
        frames.is_pandas_df = lambda x: frames.is_pandas_df_or_series(x) and hasattr(x, "columns")
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    # without the flag, more than 1,000 rows are refused on a CPU, for speed
    return TabPFNClassifier.create_default_for_version(
        ModelVersion.V2,
        model_path=fetch_weights(*TABPFN_WEIGHTS),
        device="cpu",
        ignore_pretraining_limits=True,
        random_state=0,
    )


def tabicl(trials, jobs):
    from tabicl import TabICLClassifier

    return TabICLClassifier(
        model_path=fetch_weights(*TABICL_WEIGHTS),
        checkpoint_version=TABICL_WEIGHTS[1],
        device="cpu",
        random_state=0,
    )


MODELS = {
    "logistic regression": logistic,
    "boosting, defaults": boosting_defaults,
    "boosting, tuned": boosting,
    "neural network, tuned": network,
    "TabPFN v2": tabpfn,
    "TabICLv2": tabicl,
}


def score(model, x, y, train, test):
    """Fit on the training rows and score the test rows. Seconds cover fitting (with any search) and predicting."""
    start = time.time()
    chances = model.fit(x.iloc[train], y[train]).predict_proba(x.iloc[test])
    seconds = time.time() - start
    chances = np.asarray(chances, float)
    chances /= chances.sum(axis=1, keepdims=True)
    classes = np.arange(chances.shape[1])
    return {
        "auc": roc_auc_score(y[test], chances[:, 1] if len(classes) == 2 else chances, multi_class="ovr"),
        "accuracy": accuracy_score(y[test], chances.argmax(axis=1)),
        "log loss": log_loss(y[test], chances, labels=classes),
        "seconds": seconds,
    }


def benchmark(datasets, load, models, cache, folds=3, trials=30, jobs=-1):
    """Every model on every fold of every dataset, one row each.

    Rows are written to `cache` as they are made, and rows already there are not made again, so a run that
    stops can be resumed. Delete the file to run everything afresh, as after any change to the models.
    """
    cache = Path(cache)
    cache.parent.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(cache).to_dict("records") if cache.exists() else []
    done = {(r["id"], r["fold"], r["model"], r["folds"], r["trials"]) for r in rows}
    wanted = len(datasets) * folds * len(models)
    start, made = time.time(), 0
    for i, data_id in enumerate(datasets, 1):
        missing = [(f, m) for f in range(folds) for m in models if (data_id, f, m, folds, trials) not in done]
        if not missing:
            continue
        name, x, y = load(data_id)
        splits = list(StratifiedKFold(folds, shuffle=True, random_state=0).split(x, y))
        for fold, model in missing:
            row = {"id": data_id, "dataset": name, "rows": len(x), "features": x.shape[1], "classes": int(y.max()) + 1}
            row |= {"model": model, "fold": fold, "folds": folds, "trials": trials}
            row |= score(models[model](trials, jobs), x, y, *splits[fold])
            rows.append(row)
            made += 1
            pd.DataFrame(rows).to_csv(cache, index=False)
            print(
                f"dataset {i}/{len(datasets)} {name} ({len(x)} x {x.shape[1]}), fold {fold + 1}/{folds}, {model}: "
                f"AUC {row['auc']:.3f} in {row['seconds']:.0f} s; {len(rows)}/{wanted} rows, "
                f"{(time.time() - start) / 60:.0f} min so far",
                flush=True,
            )
    results = pd.DataFrame(rows)
    keep = results["id"].isin(datasets) & results["model"].isin(list(models))
    return results[keep & (results["folds"] == folds) & (results["trials"] == trials)].reset_index(drop=True)


def per_dataset(results, measure):
    """A row per dataset and a column per model: the mean over folds."""
    return results.pivot_table(index="dataset", columns="model", values=measure, aggfunc="mean", sort=False)


def summary(results, order):
    """Each model's mean over datasets, its average rank by AUC (1 is best) and its usual time."""
    auc = per_dataset(results, "auc")[list(order)]
    ranks = pd.DataFrame(rankdata(-auc.to_numpy().round(6), axis=1), columns=auc.columns)
    return pd.DataFrame(
        {
            "mean AUC": auc.mean(),
            "average rank": ranks.mean(),
            "mean accuracy": per_dataset(results, "accuracy")[list(order)].mean(),
            "mean log loss": per_dataset(results, "log loss")[list(order)].mean(),
            "median seconds": per_dataset(results, "seconds")[list(order)].median(),
        }
    ).loc[list(order)]


def compare(results, first, second, measure="auc", resamples=10_000):
    """`first` minus `second` per dataset: mean, a 95% interval from resampling datasets, and wins and losses."""
    table = per_dataset(results, measure)
    gap = (table[first] - table[second]).to_numpy()
    rng = np.random.default_rng(0)
    means = gap[rng.integers(0, len(gap), (resamples, len(gap)))].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "mean gap": gap.mean(),
        "low": low,
        "high": high,
        "better on": int((gap > 1e-6).sum()),
        "worse on": int((gap < -1e-6).sum()),
    }
