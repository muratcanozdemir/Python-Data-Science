"""Survival models for the Titanic passengers."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Perceptron, SGDClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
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
