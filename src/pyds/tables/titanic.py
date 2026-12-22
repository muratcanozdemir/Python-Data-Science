"""Survival models for the Titanic passengers."""

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Perceptron, SGDClassifier
from sklearn.metrics import brier_score_loss, log_loss, make_scorer
from sklearn.model_selection import StratifiedKFold, TunedThresholdClassifierCV, cross_val_predict, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

# `boat` and `body` are deliberately absent: they reveal who survived.
NUMERIC = ["pclass", "age", "fare", "family_size"]
FEATURES = [*NUMERIC, "sex"]


def add_family_size(df):
    return df.assign(family_size=df["sibsp"] + df["parch"] + 1)


def make_models(seed=0):
    return {
        "Logistic regression": LogisticRegression(),
        "SVM (RBF)": SVC(),
        "Linear SVC": LinearSVC(),
        "k-nearest neighbours": KNeighborsClassifier(n_neighbors=3),
        "Gaussian naive Bayes": GaussianNB(),
        "Perceptron": Perceptron(random_state=seed),
        "SGD": SGDClassifier(random_state=seed),
        "Decision tree": DecisionTreeClassifier(random_state=seed),
        "Random forest": RandomForestClassifier(n_estimators=100, random_state=seed),
        "Gradient boosting": GradientBoostingClassifier(random_state=seed),
    }


def make_preprocessor():
    """Fill gaps and scale. Fitted inside each fold, so nothing leaks from held-out data."""
    return ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="mean"), StandardScaler()), NUMERIC),
            ("cat", OneHotEncoder(drop="if_binary"), ["sex"]),
        ]
    )


def compare_models(df, folds=5, seed=0):
    X, y = df[FEATURES], df["survived"]
    splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
    rows = []
    for name, model in make_models(seed).items():
        pipe = make_pipeline(make_preprocessor(), model)
        scores = cross_validate(pipe, X, y, cv=splitter)["test_score"]
        rows.append((name, pipe.fit(X, y).score(X, y), scores.mean(), scores.std()))
    table = pd.DataFrame(rows, columns=["model", "training accuracy", "cross-validated", "std"])
    return table.sort_values("cross-validated", ascending=False).reset_index(drop=True)


# --- Where it went next: probabilities that can be trusted, and a decision made from them ---

PROBABILITY_MODELS = [
    "Logistic regression",
    "SVM (RBF)",
    "Gaussian naive Bayes",
    "Random forest",
    "Gradient boosting",
]
CALIBRATIONS = {"as it comes": None, "sigmoid": "sigmoid", "isotonic": "isotonic"}


def make_probability_model(name, calibration=None, seed=0):
    pipe = make_pipeline(make_preprocessor(), make_models(seed)[name])
    return pipe if calibration is None else CalibratedClassifierCV(pipe, method=calibration, cv=5)


def survival_probabilities(df, folds=5, seed=0):
    """P(survived) for every passenger, each from a model that never saw them.

    Keys are (model, calibration). A model with no probabilities of its own has no "as it comes" entry.
    """
    X, y = df[FEATURES], df["survived"]
    splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
    found = {}
    for name in PROBABILITY_MODELS:
        for label, method in CALIBRATIONS.items():
            model = make_probability_model(name, method, seed)
            if hasattr(model, "predict_proba"):
                found[name, label] = cross_val_predict(model, X, y, cv=splitter, method="predict_proba")[:, 1]
    return found


def probability_scores(survived, probabilities):
    """Brier score and log loss: lower is better for both."""
    rows = [
        (name, label, brier_score_loss(survived, p), log_loss(survived, p))
        for (name, label), p in probabilities.items()
    ]
    return pd.DataFrame(rows, columns=["model", "calibration", "Brier score", "log loss"])


def decision_cost(died, flagged, miss=5.0, false_alarm=1.0):
    """Average cost per passenger of flagging some of them as needing help.

    Missing someone who goes on to die costs `miss`; flagging someone who would have survived costs `false_alarm`.
    """
    died, flagged = np.asarray(died, dtype=bool), np.asarray(flagged, dtype=bool)
    return float(np.mean(miss * (died & ~flagged) + false_alarm * (~died & flagged)))


def best_threshold(miss=5.0, false_alarm=1.0):
    """Flag when P(died) is at least this. Right only if the probabilities are calibrated."""
    return false_alarm / (false_alarm + miss)


def tuned_flags(df, name, miss=5.0, false_alarm=1.0, folds=5, seed=0):
    """Learn the threshold from each training fold instead of trusting the formula."""
    X, died = df[FEATURES], 1 - df["survived"]
    scorer = make_scorer(decision_cost, greater_is_better=False, miss=miss, false_alarm=false_alarm)
    model = TunedThresholdClassifierCV(
        make_probability_model(name, "isotonic", seed), scoring=scorer, response_method="predict_proba", cv=5
    )
    splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
    return cross_val_predict(model, X, died, cv=splitter).astype(bool)
