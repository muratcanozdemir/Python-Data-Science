"""Trust a model after the world changes: calibration, conformal sets, shift detection and a causal estimate.

The data are the American Community Survey (US Census Bureau) public-use microdata, one row per person, in the
form of the "income" task of Ding, Hardt, Miller and Schmidt, "Retiring Adult: New Datasets for Fair Machine
Learning", NeurIPS 2021: does a working adult earn more than $50,000? The files are US government statistics and
are downloaded here, not redistributed.
"""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

from pyds.core.data import fetch

BASE = "https://www2.census.gov/programs-surveys/acs/data/pums"
# year, state file code, state number, md5 of the published zip file
PLACES = {
    "CA 2018": (2018, "ca", "06", "2d87384683b319f0b2f5901d1eda569c"),
    "TX 2018": (2018, "tx", "48", "9a67a3d0ff5a124e070c4b67878e05a9"),
    "NY 2018": (2018, "ny", "36", "522d64aed7d55b3581a13fd7d3df836f"),
    "FL 2018": (2018, "fl", "12", "5bcde7bfe704599960143edc389484a5"),
    "MI 2018": (2018, "mi", "26", "7a579f8f08948d9fd62ebabd4ce2e86c"),
    "MS 2018": (2018, "ms", "28", "afa86500204396d024d6b73b3d9d1b61"),
    "MA 2018": (2018, "ma", "25", "9ae00db4e38f83ab901895f0233da6cd"),
    "CA 2021": (2021, "ca", "06", "6b9ad95244d88ce1e281a7a725f2c5bc"),
    "CA 2023": (2023, "ca", "06", "d8a550e1eb4415964065c669196da701"),
}
THRESHOLD = 50_000  # dollars a year, the same figure in every year, as in the published task
# the published task also uses the relationship to the householder, but the Census renamed and recoded it after 2018
COLUMNS = ["AGEP", "COW", "SCHL", "MAR", "OCCP", "POBP", "WKHP", "SEX", "RAC1P"]
CATEGORICAL = ["COW", "MAR", "OCCP", "POBP", "SEX", "RAC1P"]
NAMES = {
    "AGEP": "age",
    "COW": "class of worker",
    "SCHL": "schooling",
    "MAR": "marital status",
    "OCCP": "occupation",
    "POBP": "place of birth",
    "WKHP": "hours a week",
    "SEX": "sex",
    "RAC1P": "race",
}


def load_acs(folder, place):
    """Download once and check, then return the working adults of one state and year: features, income over the line."""
    year, code, number, md5 = PLACES[place]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = fetch(f"{BASE}/{year}/1-Year/csv_p{code}.zip", folder / f"{year}_{code}.zip", md5)
    with ZipFile(path) as archive:
        table = pd.read_csv(archive.open(f"psam_p{number}.csv"), usecols=[*COLUMNS, "PINCP", "PWGTP"])
    table = table[(table.AGEP > 16) & (table.PINCP > 100) & (table.WKHP > 0) & (table.PWGTP >= 1)]
    x = table[COLUMNS].copy()
    x["OCCP"] = x["OCCP"] // 100  # the first two digits of the occupation code: about a hundred groups
    x["POBP"] = np.where(x["POBP"] < 100, x["POBP"], 100 + x["POBP"] // 100)  # a US state, or a world region
    return x.reset_index(drop=True), (table["PINCP"] > THRESHOLD).to_numpy().astype(int)


def boosting(seed=0, columns=COLUMNS, **settings):
    """Gradient-boosted trees that read the codes in CATEGORICAL as categories, for a table with these columns."""
    return HistGradientBoostingClassifier(
        categorical_features=[c in CATEGORICAL for c in columns], random_state=seed, **settings
    )


# ---------------------------------------------------------------- how good the stated probabilities are


def calibration_error(p, y, bins=15):
    """Expected calibration error: the typical gap between the stated chance and how often it happened."""
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    error = 0.0
    for b in range(bins):
        here = which == b
        if here.any():
            error += here.mean() * abs(p[here].mean() - y[here].mean())
    return error


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def platt(p, y):
    """Fit a slope and an intercept to the log-odds of a model's probabilities: returns the corrected function."""
    z = logit(np.clip(p, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    fit = LogisticRegression(alpha=1e-6).fit(z, y)
    return lambda q: fit.predict_proba(logit(np.clip(q, 1e-6, 1 - 1e-6)).reshape(-1, 1))[:, 1]


# ---------------------------------------------------------------- conformal sets


def weighted_threshold(scores, weights, level, test_weight=1.0):
    """The weighted quantile of the calibration scores for each test point (Tibshirani et al., 2019).

    With every weight 1 this is the usual split-conformal quantile: the ceil((n + 1) * level)-th smallest score.
    A test point of weight `test_weight` puts that weight on the score infinity, so a point that is rare in the
    calibration data gets a wider set.
    """
    order = np.argsort(scores)
    scores, cumulative = scores[order], np.cumsum(weights[order])
    need = level * (cumulative[-1] + np.atleast_1d(test_weight))
    where = np.searchsorted(cumulative, need - 1e-12 * cumulative[-1])
    return np.where(where < len(scores), scores[np.minimum(where, len(scores) - 1)], np.inf)


def conformal_sets(p, threshold):
    """For a yes/no question, which answers stay in: those whose score, one minus their probability, is small enough."""
    return np.stack([p <= threshold, 1 - p <= threshold], axis=1)


def set_coverage(sets, y):
    return float(sets[np.arange(len(y)), y].mean())


def set_size(sets):
    return float(sets.sum(axis=1).mean())


# ---------------------------------------------------------------- noticing a shift


def domain_weights(source, target, seed=0, folds=5, columns=COLUMNS):
    """How much likelier each row is in the target than in the source, from a classifier that tells them apart.

    Returns the weights for the source rows, the weights for the target rows, and the area under the curve of the
    classifier on rows it was not trained on: 0.5 means the two cannot be told apart, 1 that they never overlap.
    Weights are the odds of "target", scaled for the sizes, and are never above 20.
    """
    both = pd.concat([source[columns], target[columns]], ignore_index=True)
    label = np.r_[np.zeros(len(source)), np.ones(len(target))].astype(int)
    chance = np.zeros(len(both))
    for train, test in StratifiedKFold(folds, shuffle=True, random_state=seed).split(both, label):
        chance[test] = (
            boosting(seed, columns, max_iter=100)
            .fit(both.iloc[train], label[train])
            .predict_proba(both.iloc[test])[:, 1]
        )
    chance = np.clip(chance, 1e-3, 1 - 1e-3)
    weights = np.minimum(chance / (1 - chance) * len(source) / len(target), 20.0)
    return weights[: len(source)], weights[len(source) :], roc_auc_score(label, chance)


def confidence(p):
    return np.maximum(p, 1 - p)


def average_confidence_estimate(p_source, y_source, p_target):
    """Estimate accuracy on unlabelled target rows (Garg et al., 2022).

    Find the confidence below which as many source rows fall as the source model gets wrong, then count the
    target rows above it.
    """
    wrong = np.mean((p_source > 0.5) != y_source)
    cut = np.quantile(confidence(p_source), wrong)
    return float(np.mean(confidence(p_target) > cut))


def weighted_accuracy_estimate(p_source, y_source, weights):
    """Estimate accuracy on the target from source rows, counting those that look like the target more."""
    return float(np.average((p_source > 0.5) == y_source, weights=weights))


# ---------------------------------------------------------------- explanations


def permutation_importance(model, x, y, repeats=5, seed=0):
    """How much the log loss grows when one feature's values are shuffled, for each feature."""
    rng = np.random.default_rng(seed)

    def loss(table):
        p = np.clip(model.predict_proba(table)[:, 1], 1e-6, 1 - 1e-6)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    base = loss(x)
    rise = {}
    for column in x.columns:
        gaps = []
        for _ in range(repeats):
            shuffled = x.copy()
            shuffled[column] = rng.permutation(shuffled[column].to_numpy())
            gaps.append(loss(shuffled) - base)
        rise[column] = float(np.mean(gaps))
    return pd.Series(rise)


# ---------------------------------------------------------------- a causal effect with a known answer


def _traits(x, reference):
    """Age, schooling and hours in standard units of the reference population, and whether a woman."""
    z = lambda c: ((x[c] - reference[c].mean()) / reference[c].std()).to_numpy()  # noqa: E731
    return z("AGEP"), z("SCHL"), z("WKHP"), (x["SEX"] == 2).to_numpy()


def propensity(x, reference=None):
    """The planted chance of taking the course: likelier for the schooled and the hard working, less so for the old."""
    age, school, hours, _ = _traits(x, x if reference is None else reference)
    return expit(-0.3 + 0.6 * school + 0.4 * hours - 0.3 * age)


def plant(x, rng, reference=None):
    """Keep real people, invent what an extra course did for them.

    Returns the treatment (a course taken, likelier for the better educated, the older and the hard working: the
    same things that raise income anyway), the outcome, and the true effect for each person. The effect is larger
    for the young, for men and for the less schooled, so it differs from person to person, and the average differs
    between populations.
    Ages, schooling and hours are measured against `reference` (by default `x`), so that one rule applies to every
    population.
    """
    reference = x if reference is None else reference
    age, school, hours, woman = _traits(x, reference)
    treated = (rng.random(len(x)) < propensity(x, reference)).astype(int)
    base = 1.0 * school + 0.5 * hours + 0.8 * np.tanh(age) - 0.3 * woman + 0.4 * school * hours
    effect = 1.0 - 0.6 * np.tanh(age) - 0.3 * woman - 0.5 * school
    outcome = base + effect * treated + rng.normal(0, 1, len(x))
    return treated, outcome, effect


def numbers(x):
    """The same people as numbers for a linear model: age, schooling, hours, and the codes as 0/1 columns."""
    columns = [x[["AGEP", "SCHL", "WKHP"]].to_numpy(float)]
    for name, codes in (("SEX", range(1, 3)), ("COW", range(1, 10)), ("MAR", range(1, 6))):
        columns.append(np.stack([(x[name] == code).to_numpy(float) for code in codes], axis=1))
    return np.hstack(columns)


def _regressor(seed):
    return HistGradientBoostingRegressor(
        categorical_features=[c in CATEGORICAL for c in COLUMNS], max_iter=150, random_state=seed
    )


def _classifier(seed):
    return boosting(seed, max_iter=100)


def estimate_effects(x, treated, outcome, seed=0, folds=5):
    """Estimate the average effect, and each person's effect, fitting every model on rows it is not scored on.

    Returns the average effects by method, the standard errors of the two that have one, each person's effect by
    method, and the doubly robust pseudo-outcome, the one number per person whose average is the effect.
    """
    n = len(x)
    chance = np.zeros(n)
    mean = np.zeros(n)
    mu = np.zeros((n, 2))
    for train, test in KFold(folds, shuffle=True, random_state=seed).split(x):
        chance[test] = _classifier(seed).fit(x.iloc[train], treated[train]).predict_proba(x.iloc[test])[:, 1]
        mean[test] = _regressor(seed).fit(x.iloc[train], outcome[train]).predict(x.iloc[test])
        for arm in (0, 1):
            kept = train[treated[train] == arm]
            mu[test, arm] = _regressor(seed).fit(x.iloc[kept], outcome[kept]).predict(x.iloc[test])
    chance = np.clip(chance, 0.02, 0.98)
    # doubly robust (AIPW): the outcome models, corrected by the inverse-propensity-weighted residuals
    pseudo = (
        mu[:, 1]
        - mu[:, 0]
        + treated * (outcome - mu[:, 1]) / chance
        - (1 - treated) * (outcome - mu[:, 0]) / (1 - chance)
    )
    # double machine learning: regress the outcome's leftovers on the treatment's leftovers
    t_left, y_left = treated - chance, outcome - mean
    dml = float(np.sum(t_left * y_left) / np.sum(t_left**2))
    dml_se = float(np.sqrt(np.mean((t_left * (y_left - dml * t_left)) ** 2) / n) / np.mean(t_left**2))
    ols = LinearRegression().fit(np.c_[treated, numbers(x)], outcome).coef_[0]
    average = {
        "naive difference": float(outcome[treated == 1].mean() - outcome[treated == 0].mean()),
        "regression": float(ols),
        "inverse weighting": float(np.mean(treated * outcome / chance - (1 - treated) * outcome / (1 - chance))),
        "double machine learning": dml,
        "doubly robust": float(pseudo.mean()),
    }
    errors = {"double machine learning": dml_se, "doubly robust": float(pseudo.std() / np.sqrt(n))}
    # each person's effect: two outcome models subtracted, or the pseudo-outcome regressed on the features
    smooth = np.zeros(n)
    straight = np.zeros(n)
    for train, test in KFold(folds, shuffle=True, random_state=seed + 1).split(x):
        smooth[test] = _regressor(seed).fit(x.iloc[train], pseudo[train]).predict(x.iloc[test])
        straight[test] = LinearRegression().fit(numbers(x.iloc[train]), pseudo[train]).predict(numbers(x.iloc[test]))
    person = {
        "two models": mu[:, 1] - mu[:, 0],
        "pseudo-outcome, trees": smooth,
        "pseudo-outcome, straight line": straight,
    }
    return average, errors, person, pseudo


def transport(x_source, pseudo, x_target):
    """Carry what was learned about who benefits to another population: its average effect, from its mix of people."""
    fit = LinearRegression().fit(numbers(x_source), pseudo)
    return float(fit.predict(numbers(x_target)).mean())
