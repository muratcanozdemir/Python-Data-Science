"""Who should get the e-mail: the customers likeliest to buy, or those the e-mail changes?

The MineThatData e-mail test (K. Hillstrom, 2008): 64,000 customers, a third each sent an e-mail about
men's goods, one about women's, or nothing, chosen at random,
https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html. The post states no licence,
so the file is downloaded here and not redistributed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pyds.core.data import fetch

# the author's server has no valid certificate, hence plain http; the checksum guards the contents
URL = "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
MD5 = "0af45f3c7ee495ed5654b398b1aab809"
NOTHING = "No E-Mail"


def load_hillstrom(folder):
    """Download once and check, then return the table, one row per customer."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    return pd.read_csv(fetch(URL, folder / "hillstrom.csv", MD5))


def features(customers):
    """What was known about each customer before anything was sent, as numbers."""
    numbers = customers[["recency", "history", "mens", "womens", "newbie"]]
    words = pd.get_dummies(customers[["zip_code", "channel"]], drop_first=True)
    return pd.concat([numbers, words], axis=1).to_numpy(float)


def campaign(customers, email):
    """The customers sent `email` or nothing, and which of them were sent it."""
    rows = customers[customers["segment"].isin([email, NOTHING])].reset_index(drop=True)
    return rows, (rows["segment"] == email).to_numpy()


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def boosting():
    """Small trees, few of them, large leaves: the effects looked for are a few points at most."""
    return HistGradientBoostingClassifier(
        max_depth=2, learning_rate=0.05, max_iter=100, min_samples_leaf=200, early_stopping=False, random_state=0
    )


def response(make, outcome):
    """Rank by the chance of `outcome` among customers who were sent the e-mail."""

    def rank(x, treated, outcomes, new):
        return make().fit(x[treated], outcomes[outcome][treated]).predict_proba(new)[:, 1]

    return rank


def uplift(make, outcome):
    """Rank by how much the e-mail raises that chance: one model with it, one without, and the difference."""

    def rank(x, treated, outcomes, new):
        with_email, without = (
            make().fit(x[group], outcomes[outcome][group]).predict_proba(new)[:, 1] for group in (treated, ~treated)
        )
        return with_email - without

    return rank


def column(index):
    """Rank by one column of the features as it is, with nothing fitted."""

    def rank(x, treated, outcomes, new):
        return new[:, index]

    return rank


def cross_select(rankers, x, treated, outcomes, fractions, folds=5, repeats=20, seed=0):
    """How often each ranker puts each customer in the top fraction, when fitted on other customers.

    Returns {ranker: array (fractions, customers)} of the share of `repeats` that chose the customer.
    """
    chosen = {name: np.zeros((len(fractions), len(x))) for name in rankers}
    # each fold gets the same share of e-mailed customers, and of those who visited
    strata = 2 * treated + next(iter(outcomes.values()))
    rng = np.random.default_rng(seed)
    for repeat in range(repeats):
        splitter = StratifiedKFold(folds, shuffle=True, random_state=seed + repeat)
        for train, test in splitter.split(x, strata):
            fitted = {o: values[train] for o, values in outcomes.items()}
            for name, rank in rankers.items():
                scores = rank(x[train], treated[train], fitted, x[test])
                order = test[np.lexsort((rng.random(len(test)), -scores))]  # ties fall at random
                for i, fraction in enumerate(fractions):
                    chosen[name][i, order[: round(fraction * len(test))]] += 1 / repeats
    return chosen


def gain(y, treated, chosen, fraction):
    """Extra outcomes per 1,000 customers on the list, from e-mailing the chosen fraction of them.

    The e-mail was sent at random, so among the chosen the difference between those sent it and those not is
    its effect on them.
    """
    sent, held = chosen * treated, chosen * ~treated
    return 1000 * fraction * (sent @ y / sent.sum() - held @ y / held.sum())


def resampled_gains(y, treated, chosen, fraction, repeats=2000, seed=0):
    """`gain` of every ranker on the same resamples of the customers: {ranker: array (repeats,)}.

    The models are not refitted, so this is the uncertainty from who was in the test, not from training.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    gains = {name: np.empty(repeats) for name in chosen}
    for r in range(repeats):
        count = np.bincount(rng.integers(0, n, n), minlength=n)
        for name, weight in chosen.items():
            gains[name][r] = gain(y, treated, weight * count, fraction)
    return gains
