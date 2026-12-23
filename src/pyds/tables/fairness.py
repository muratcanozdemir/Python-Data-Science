"""Audit an income model for fairness between women and men: reweighing, thresholds, and a causal model of sex.

The data are chapter 21's: working adults in the American Community Survey, and the question "does this person earn
more than $50,000?". Three methods that treat the model as a black box, from 2012 to 2016, are set beside one that
takes a stand on how sex shapes the other columns:

* reweighing (Kamiran and Calders, 2012): weight the training rows so that sex and income look independent;
* group thresholds (Hardt, Price and Srebro, 2016): one cut-off per group on the model's score;
* counterfactual fairness (Kusner, Loftus, Russell and Silva, 2017): draw the causal graph, keep what sex did not
  cause (age) and where a person stands in schooling and hours among people of their sex and age, and predict from
  those only.

The graph is an assumption. The data cannot confirm it.
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from pyds.tables import shift

PARENT = "AGEP"  # age: nothing about sex causes it
MEDIATORS = ["SCHL", "WKHP"]  # schooling and hours a week: sex may shape them


def load(folder, place):
    """Age, schooling and hours a week as a matrix, a 1 for each woman, and the income label (over $50,000)."""
    x, y = shift.load_acs(folder, place)
    woman = (x["SEX"] == 2).to_numpy().astype(int)
    return x[[PARENT, *MEDIATORS]].to_numpy(float), woman, y


def booster(seed=0, **settings):
    """The same learner for every method, so that only the fairness idea differs."""
    return HistGradientBoostingClassifier(random_state=seed, **settings)


# ---------------------------------------------------------------- measuring unfairness


def audit(y, decided, woman):
    """What a yes/no decision does to the two groups.

    Gaps are women minus men, so a negative gap says women are treated worse:
    parity (how often each is told yes), opportunity (how often a real high earner is told yes) and false alarms.
    """
    y, decided, woman = np.asarray(y), np.asarray(decided), np.asarray(woman).astype(bool)

    def rate(mask):
        return decided[mask].mean() if mask.any() else np.nan

    return {
        "accuracy": float((decided == y).mean()),
        "parity gap": float(rate(woman) - rate(~woman)),
        "opportunity gap": float(rate(woman & (y == 1)) - rate(~woman & (y == 1))),
        "false alarm gap": float(rate(woman & (y == 0)) - rate(~woman & (y == 0))),
    }


# ---------------------------------------------------------------- the two black-box methods


def reweighing(y, woman):
    """Row weights that make sex and income independent: w = P(sex) P(income) / P(sex, income)."""
    y, woman = np.asarray(y), np.asarray(woman)
    weights = np.ones(len(y))
    for g in (0, 1):
        for label in (0, 1):
            cell = (woman == g) & (y == label)
            if cell.any():
                weights[cell] = (woman == g).mean() * (y == label).mean() / cell.mean()
    return weights


def fit_thresholds(score, y, woman, goal="opportunity", base=0.5):
    """One cut-off per group so that the groups are treated alike on `goal`, at the pooled rate of the cut-off `base`.

    "parity": each group has the same share of yes. "opportunity": each group's real high earners have the same
    share of yes. Returns {group: cut-off}.
    """
    score, y, woman = np.asarray(score), np.asarray(y), np.asarray(woman)
    target = (score >= base).mean() if goal == "parity" else (score[y == 1] >= base).mean()
    cuts = {}
    for g in (0, 1):
        pool = score[(woman == g) & ((y == 1) if goal == "opportunity" else True)]
        cuts[g] = float(np.quantile(pool, 1 - target))
    return cuts


def apply_thresholds(score, woman, cuts):
    """Yes where a person's score reaches their own group's cut-off."""
    return (np.asarray(score) >= np.where(np.asarray(woman) == 1, cuts[1], cuts[0])).astype(int)


# ---------------------------------------------------------------- the causal model


class Structure:
    """How schooling and hours depend on age and sex, as where a person stands among people of their age and sex.

    Assumed graph: sex -> schooling, sex -> hours, age -> schooling, age -> hours, and all four -> income. A person's
    standing (the share of same-sex people of about their age who have less schooling, or work fewer hours) is taken
    to be what sex did not touch: had they been the other sex, they would stand just as high among those people. So
    the counterfactual of a woman who works longer hours than 60% of women her age is the number of hours that 60%
    of men her age work fewer than. A tie (many work exactly 40 hours) is broken at random, once, by `jitter`.

    This is a rank-preserving assumption, and the weakest link: the graph and the claim that standing survives a
    change of sex are untestable. A fitted-function residual would not do here: hours are whole numbers, so a residual
    from a piecewise-constant fit gives the hours, and the sex, straight back.
    """

    BAND = 5  # years of age
    MINIMUM = 30  # people a group needs before it stands on its own

    def _band(self, age):
        return np.clip((np.asarray(age) - self.first) // self.BAND, 0, self.last).astype(int)

    def fit(self, age, woman, mediators):
        age, woman = np.asarray(age), np.asarray(woman)
        self.first = age.min()
        self.last = int((age.max() - self.first) // self.BAND)
        band = self._band(age)
        self.pool = {g: np.sort(mediators[woman == g], axis=0) for g in (0, 1)}
        self.groups = {}
        for g in (0, 1):
            for b in range(self.last + 1):
                rows = (woman == g) & (band == b)
                if rows.sum() >= self.MINIMUM:
                    self.groups[g, b] = np.sort(mediators[rows], axis=0)
        return self

    def _people(self, age, woman):
        """For each group present in the data: the rows, the sex, and the age band."""
        age, woman = np.asarray(age), np.asarray(woman)
        band = self._band(age)
        for g in (0, 1):
            for b in np.unique(band[woman == g]):
                yield np.flatnonzero((woman == g) & (band == b)), g, b

    def _sample(self, g, b):
        return self.groups.get((g, b), self.pool[g])

    def standing(self, age, woman, mediators, jitter):
        """Each mediator as a number in [0, 1): the share of same-sex, same-age people below this one."""
        out = np.zeros(mediators.shape)
        for rows, g, b in self._people(age, woman):
            ref = self._sample(g, b)
            for j in range(mediators.shape[1]):
                below = np.searchsorted(ref[:, j], mediators[rows, j], "left")
                equal = np.searchsorted(ref[:, j], mediators[rows, j], "right") - below
                out[rows, j] = (below + jitter[rows, j] * equal) / len(ref)
        return out

    def values(self, age, woman, standing):
        """The schooling and hours at these standings among people of this sex and age."""
        out = np.zeros(standing.shape)
        for rows, g, b in self._people(age, woman):
            ref = self._sample(g, b)
            for j in range(standing.shape[1]):
                out[rows, j] = ref[np.minimum((standing[rows, j] * len(ref)).astype(int), len(ref) - 1), j]
        return out

    def counterfactual(self, age, woman, mediators, jitter):
        """Schooling and hours had the sex been the other, and the tie-break that keeps the standing the same."""
        woman = np.asarray(woman)
        standing = self.standing(age, woman, mediators, jitter)
        moved = self.values(age, 1 - woman, standing)
        tie = np.zeros(moved.shape)
        for rows, g, b in self._people(age, 1 - woman):
            ref = self._sample(g, b)
            for j in range(moved.shape[1]):
                below = np.searchsorted(ref[:, j], moved[rows, j], "left")
                equal = np.maximum(np.searchsorted(ref[:, j], moved[rows, j], "right") - below, 1)
                tie[rows, j] = np.clip((standing[rows, j] * len(ref) - below) / equal, 0, 1)
        return moved, tie


def fair_inputs(structure, age, woman, mediators, jitter):
    """The inputs a counterfactually fair predictor may use: age and standing, never sex or the mediators themselves."""
    return np.column_stack([age, structure.standing(age, woman, mediators, jitter)])


def flip_rate(predict, age, woman, mediators, jitter, structure, through_mediators=True):
    """Share of people whose yes/no changes if their sex had been the other.

    `predict(woman, age, mediators, jitter)` returns decisions. With `through_mediators` the schooling and hours change
    too (the counterfactual of the causal model); without, only the sex input changes.
    """
    woman = np.asarray(woman)
    kept = predict(woman, age, mediators, jitter)
    if through_mediators:
        moved, tie = structure.counterfactual(age, woman, mediators, jitter)
    else:
        moved, tie = mediators, jitter
    return float((predict(1 - woman, age, moved, tie) != kept).mean())


def sex_effects(probability, age, woman, mediators, jitter, structure):
    """How much a woman's chance of earning over the line moves if her sex were a man's, split by route.

    `probability(woman, age, mediators, jitter)` is a model that is allowed to read sex. Returns, for the women,
    direct (only the sex input changes), total (schooling and hours change too) and indirect (the difference),
    each in percentage points of the predicted chance. A positive number means being a man raises the chance.
    """
    mask = np.asarray(woman) == 1
    a, m, t = age[mask], mediators[mask], jitter[mask]
    ones, zeros = np.ones(mask.sum(), dtype=int), np.zeros(mask.sum(), dtype=int)
    here = probability(ones, a, m, t)
    direct = probability(zeros, a, m, t)
    moved, tie = structure.counterfactual(a, ones, m, t)
    total = probability(zeros, a, moved, tie)
    return {
        "direct": 100 * float((direct - here).mean()),
        "indirect": 100 * float((total - direct).mean()),
        "total": 100 * float((total - here).mean()),
    }


def auroc(score, y):
    return float(roc_auc_score(y, score))
