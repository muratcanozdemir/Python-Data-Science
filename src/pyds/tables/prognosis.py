"""How long will a seriously ill patient live? Cox models, a neural Cox model and boosted trees, scored for care.

The data are SUPPORT2 (the Study to Understand Prognoses and Preferences for Outcomes and Risks of Treatments, in the
copy of F. Harrell on the UCI repository, which states no licence and points to hbiostat.org/data): 9,105 critically ill
adults in five US hospitals, with what was known about each on the third day in hospital and the days until death or
until the end of follow-up. 68% died; the rest were still alive 344 days or more after entering the study.

Nothing in this module comes from a survival-analysis package: the Cox models, the boosted trees and the scores
(Harrell's and Uno's concordance, the time-dependent AUC, the Brier score, calibration) are written out, and the tests
check them against definitions worked out by hand. They were also compared once with scikit-survival (GPL-3.0), which
this repository cannot install because of its scikit-learn pin.
"""

import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import QuantileTransformer
from sklearn.tree import DecisionTreeRegressor
from torch import nn

from pyds.core.data import fetch

URL = "https://archive.ics.uci.edu/static/public/880/data.csv"
MD5 = "6233de9505bb46b0d69047fe52713979"
# What was known on day 3 in hospital. Left out: the outcome (death, d.time), everything measured after day 3
# (hospital stay and death in hospital, costs, the disability score at two months, the average intensity of care over
# days 3 to 25, the date and kind of do-not-resuscitate order), and the survival estimates other people made
# (surv2m, surv6m, prg2m, prg6m), which are used as rivals instead.
NUMERIC = [
    "age", "num_co", "edu", "scoma", "sps", "aps", "meanbp", "wblc", "hrt", "resp", "temp", "pafi", "alb", "bili",
    "crea", "sod", "ph", "glucose", "bun", "urine", "adlp", "adls", "adlsc", "hday", "diabetes", "dementia",
]  # fmt: skip
CATEGORICAL = ["sex", "dzgroup", "dzclass", "income", "race", "ca"]
HORIZONS = (60, 180, 365)  # days: two months, six months, a year
TAU = 730  # the concordance of Uno is judged on deaths within two years


def load_support2(folder):
    path = fetch(URL, f"{folder}/support2.csv", MD5)
    data = pd.read_csv(path, na_values=["NaN"])
    return data.rename(columns={"d.time": "time", "num.co": "num_co"})


def split(n, seed, shares=(0.6, 0.2)):
    """Random train, validation and test rows."""
    order = np.random.default_rng(seed).permutation(n)
    a, b = int(shares[0] * n), int((shares[0] + shares[1]) * n)
    return order[:a], order[a:b], order[b:]


class Prepare:
    """Numbers for a model: each measurement made Gaussian by its rank, gaps filled by the median and flagged, and
    each category one-hot (a missing category is a category). Everything is learned from the rows given to ``fit``."""

    def fit(self, frame):
        self.numeric = NUMERIC
        self.flagged = [c for c in NUMERIC if frame[c].isna().mean() > 0.05]
        self.median = frame[NUMERIC].median()
        self.rank = QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=0).fit(
            frame[NUMERIC].fillna(self.median)
        )
        self.levels = {c: sorted(frame[c].fillna("unknown").astype(str).unique()) for c in CATEGORICAL}
        return self

    def __call__(self, frame):
        parts = [
            self.rank.transform(frame[self.numeric].fillna(self.median)),
            frame[self.flagged].isna().to_numpy(float),
        ]
        for column, levels in self.levels.items():
            values = frame[column].fillna("unknown").astype(str)
            parts.append(np.stack([(values == level).to_numpy(float) for level in levels], axis=1))
        return np.hstack(parts)


# --- Kaplan-Meier and the scores -------------------------------------------------------------


def kaplan_meier(time_, event):
    """Times where the curve drops, and the share still alive after each."""
    times = np.unique(time_[event == 1])
    at_risk = np.array([(time_ >= t).sum() for t in times])
    deaths = np.array([((time_ == t) & (event == 1)).sum() for t in times])
    return times, np.cumprod(1 - deaths / at_risk)


def step(times, values, at, before=1.0):
    """A step function (right-continuous) given by `times` and `values`, read at the points `at`."""
    at = np.asarray(at, dtype=float)
    if len(times) == 0:
        return np.full(at.shape, before)
    index = np.searchsorted(times, at, side="right") - 1
    return np.where(index >= 0, np.asarray(values)[np.maximum(index, 0)], before)


class Censoring:
    """The chance of not yet having been censored at a time, learned from the training patients (Kaplan-Meier with the
    roles swapped). Patients who died are counted as if they could not have been censored."""

    def __init__(self, time_, event):
        self.times, self.survival = kaplan_meier(time_, 1 - event)

    def __call__(self, at):
        return np.maximum(step(self.times, self.survival, at), 1e-6)


def harrell_c(time_, event, risk):
    """Of all pairs where the patient with the shorter time died, the share where that patient had the higher risk
    (ties in risk count half)."""
    total = agree = 0.0
    for i in np.flatnonzero(event == 1):
        later = time_ > time_[i]
        total += later.sum()
        agree += (risk[i] > risk[later]).sum() + 0.5 * (risk[i] == risk[later]).sum()
    return agree / total


def uno_c(censor, time_, event, risk, tau=TAU):
    """Concordance as Uno and others defined it: pairs are weighted by the inverse of the chance of the earlier patient
    still being uncensored, and only deaths before `tau` start a pair, so the score does not depend on who was lost."""
    keep = (event == 1) & (time_ < tau)
    weight = 1 / censor(time_) ** 2
    total = agree = 0.0
    for i in np.flatnonzero(keep):
        later = time_ > time_[i]
        total += weight[i] * later.sum()
        agree += weight[i] * ((risk[i] > risk[later]).sum() + 0.5 * (risk[i] == risk[later]).sum())
    return agree / total


def brier(censor, time_, event, survival_at, horizon):
    """Mean squared error of the predicted chance of being alive at `horizon`, with each patient weighted by the inverse
    chance of still being followed (patients lost before the horizon do not count)."""
    dead = (time_ <= horizon) & (event == 1)
    alive = time_ > horizon
    weights = np.where(dead, 1 / censor(time_), 0.0) + np.where(alive, 1 / censor(np.array([horizon])), 0.0)
    errors = np.where(dead, survival_at**2, 0.0) + np.where(alive, (1 - survival_at) ** 2, 0.0)
    return float((weights * errors).sum() / len(time_))


def dynamic_auc(censor, time_, event, risk, horizon):
    """The chance that a patient who died by `horizon` was given a higher risk than one who lived past it."""
    cases = (time_ <= horizon) & (event == 1)
    controls = time_ > horizon
    weight = 1 / censor(time_[cases])
    higher = (risk[cases][:, None] > risk[controls][None, :]).astype(float) + 0.5 * (
        risk[cases][:, None] == risk[controls][None, :]
    )
    return float((weight[:, None] * higher).sum() / (weight.sum() * controls.sum()))


def calibration_curve(time_, event, survival_at, horizon, groups=10):
    """Patients ranked by predicted chance of being alive at `horizon` and cut into equal groups: for each group the
    mean prediction and the Kaplan-Meier share actually alive then, and the size of the group."""
    predicted, observed, sizes = [], [], []
    for part in np.array_split(np.argsort(survival_at), groups):
        times, curve = kaplan_meier(time_[part], event[part])
        predicted.append(float(survival_at[part].mean()))
        observed.append(float(step(times, curve, np.array([horizon]))[0]))
        sizes.append(len(part))
    return np.array(predicted), np.array(observed), np.array(sizes)


def calibration_gap(time_, event, survival_at, horizon, groups=10):
    """How far the predictions are from what happened: the average over groups of the gap in `calibration_curve`."""
    predicted, observed, sizes = calibration_curve(time_, event, survival_at, horizon, groups)
    return float(np.average(np.abs(predicted - observed), weights=sizes))


# --- Cox models ----------------------------------------------------------------------------------


class Ordered:
    """One set of patients, sorted so that each one's risk set (everyone who lived at least as long) is a prefix."""

    def __init__(self, time_, event):
        self.order = np.argsort(-time_, kind="stable")
        t = time_[self.order]
        self.event = torch.tensor(event[self.order], dtype=torch.float64)
        # ties: every patient with the same time shares the risk set that ends at the last of them
        last = np.searchsorted(-t, -t, side="right") - 1
        self.last = torch.tensor(last)


def negative_log_likelihood(eta, data):
    """Cox's partial likelihood (Breslow's treatment of ties), averaged over deaths. `eta` is in the original order."""
    eta = eta[data.order]
    log_risk = torch.logcumsumexp(eta, 0)[data.last]
    return -((eta - log_risk) * data.event).sum() / data.event.sum()


class Cox:
    """What the three Cox models share: a score `eta(x)` per patient (the log of their hazard compared with the
    baseline), and the baseline's cumulative hazard learned from the training patients by Breslow's estimator."""

    def survival(self, x, times):
        """Chance of being alive at each of `times` (one row per patient)."""
        baseline = step(self.times, self.cumulative, np.asarray(times, dtype=float), before=0.0)
        return np.exp(-np.exp(self.eta(x))[:, None] * baseline[None, :])

    def baseline(self, x, time_, event):
        score = np.exp(self.eta(x))
        self.times = np.unique(time_[event == 1])
        at_risk = np.array([score[time_ >= t].sum() for t in self.times])
        deaths = np.array([((time_ == t) & (event == 1)).sum() for t in self.times])
        self.cumulative = np.cumsum(deaths / at_risk)
        return self


def as_tensor(x):
    return torch.tensor(np.asarray(x), dtype=torch.float64)


def ridge_cox(x, data, penalty):
    """The coefficients of a Cox model with a ridge penalty, by L-BFGS."""
    beta = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    optimiser = torch.optim.LBFGS([beta], lr=1, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        optimiser.zero_grad()
        loss = negative_log_likelihood(x @ beta, data) + penalty * (beta**2).sum()
        loss.backward()
        return loss

    optimiser.step(closure)
    return beta.detach()


def fit_cox(x, time_, event, xv, tv, ev, penalties=(0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)):
    """A Cox model, one coefficient per column, with a ridge penalty chosen on the validation patients."""
    train, valid = Ordered(time_, event), Ordered(tv, ev)
    x, xv_ = as_tensor(x), as_tensor(xv)
    fits = {penalty: ridge_cox(x, train, penalty) for penalty in penalties}
    penalty = min(fits, key=lambda p: negative_log_likelihood(xv_ @ fits[p], valid).item())
    model = Cox()
    model.penalty, coefficients = penalty, fits[penalty].numpy()
    model.eta = lambda z: np.asarray(z) @ coefficients
    return model.baseline(x.numpy(), time_, event)


class Network(nn.Module):
    def __init__(self, inputs, width, layers, dropout):
        super().__init__()
        blocks, size = [], inputs
        for _ in range(layers):
            blocks += [nn.Linear(size, width), nn.SiLU(), nn.Dropout(dropout)]
            size = width
        self.body = nn.Sequential(*blocks, nn.Linear(size, 1))

    def forward(self, x):
        return self.body(x).squeeze(-1)


def train_network(
    x, time_, event, xv, tv, ev, *, width=64, layers=2, dropout=0.2, rate=1e-3, decay=1e-2, steps=600, seed=0
):
    """A neural Cox model in the style of DeepSurv: a small network gives each patient's score, trained on the whole
    training set at once, keeping the step with the lowest validation loss."""
    torch.manual_seed(seed)
    train, valid = Ordered(time_, event), Ordered(tv, ev)
    x, xv_ = as_tensor(x), as_tensor(xv)
    net = Network(x.shape[1], width, layers, dropout).double()
    optimiser = torch.optim.AdamW(net.parameters(), rate, weight_decay=decay)
    best, kept, history = np.inf, None, []
    for step_number in range(1, steps + 1):
        net.train()
        loss = negative_log_likelihood(net(x), train)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        if step_number % 10 == 0:
            net.eval()
            with torch.no_grad():
                score = negative_log_likelihood(net(xv_), valid).item()
            history.append((step_number, loss.item(), score))
            if score < best:
                best, kept = score, copy.deepcopy(net.state_dict())
    net.load_state_dict(kept)
    net.eval()
    model = Cox()
    model.history = history

    def eta(z):
        with torch.no_grad():
            return net(as_tensor(z)).numpy()

    model.eta = eta
    return model.baseline(x.numpy(), time_, event)


def cox_gradient(eta, time_, event):
    """How the partial likelihood would change if each patient's score rose: the death indicator minus the deaths
    expected by then (the 'martingale residual')."""
    order = np.argsort(time_, kind="stable")
    t, d, score = time_[order], event[order], np.exp(eta[order])
    first = np.searchsorted(t, t, side="left")
    last = np.searchsorted(t, t, side="right") - 1
    at_risk = np.cumsum(score[::-1])[::-1][first]
    expected = np.cumsum(d / at_risk)[last]
    gradient = np.empty_like(eta)
    gradient[order] = d - score * expected
    return gradient


def train_boosted(x, time_, event, xv, tv, ev, *, rounds=600, rate=0.05, depth=3, leaf=20, share=0.7, seed=0):
    """Boosted trees for the Cox score: each tree is fitted to the gradient of the partial likelihood, with a small
    step. The number of trees is the one with the lowest validation loss."""
    rng = np.random.default_rng(seed)
    valid = Ordered(tv, ev)
    eta, eta_v, trees, losses = np.zeros(len(x)), np.zeros(len(xv)), [], []
    for _ in range(rounds):
        rows = rng.random(len(x)) < share
        tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf, random_state=int(rng.integers(1 << 30)))
        tree.fit(x[rows], cox_gradient(eta, time_, event)[rows])
        eta += rate * tree.predict(x)
        eta_v += rate * tree.predict(xv)
        trees.append(tree)
        losses.append(negative_log_likelihood(as_tensor(eta_v), valid).item())
    kept = int(np.argmin(losses)) + 1
    model = Cox()
    model.rounds, model.losses = kept, losses
    model.eta = lambda z: rate * sum(tree.predict(z) for tree in trees[:kept])
    return model.baseline(x, time_, event)


NETWORKS = (  # what the search tries: width, hidden layers, dropout, learning rate
    (64, 2, 0.2, 1e-3), (32, 2, 0.2, 1e-3), (128, 2, 0.2, 1e-3), (64, 2, 0.5, 1e-3),
    (128, 2, 0.5, 1e-3), (64, 1, 0.2, 1e-3), (64, 2, 0.2, 3e-3), (64, 2, 0.2, 3e-4),
)  # fmt: skip
DEPTHS = (1, 2, 3, 4)


def validation_loss(model, xv, tv, ev):
    return negative_log_likelihood(as_tensor(model.eta(xv)), Ordered(tv, ev)).item()


def fit_network(x, time_, event, xv, tv, ev, seed=0, grid=NETWORKS):
    """The neural Cox model whose settings (of those in `grid`) give the lowest loss on the validation patients."""
    best = None
    for width, layers, dropout, rate in grid:
        model = train_network(
            x, time_, event, xv, tv, ev, width=width, layers=layers, dropout=dropout, rate=rate, seed=seed
        )
        score = validation_loss(model, xv, tv, ev)
        if best is None or score < best[0]:
            best = (score, model, (width, layers, dropout, rate))
    best[1].chosen = best[2]
    return best[1]


def fit_boosted(x, time_, event, xv, tv, ev, seed=0, depths=DEPTHS):
    """The boosted trees whose depth (of those in `depths`) and number give the lowest validation loss."""
    best = None
    for depth in depths:
        model = train_boosted(x, time_, event, xv, tv, ev, depth=depth, seed=seed)
        score = min(model.losses)
        if best is None or score < best[0]:
            best = (score, model, depth)
    best[1].chosen = best[2]
    return best[1]


FITTERS = {"cox": fit_cox, "network": fit_network, "boosted": fit_boosted}


def scores(model, x, time_, event, censor):
    """Every score of one model on one set of patients."""
    eta = model.eta(x)
    curves = model.survival(x, HORIZONS)
    result = {"harrell": harrell_c(time_, event, eta), "uno": uno_c(censor, time_, event, eta)}
    for k, horizon in enumerate(HORIZONS):
        result[f"auc{horizon}"] = dynamic_auc(censor, time_, event, eta, horizon)
        result[f"brier{horizon}"] = brier(censor, time_, event, curves[:, k], horizon)
        result[f"gap{horizon}"] = calibration_gap(time_, event, curves[:, k], horizon)
    predicted, observed, _ = calibration_curve(time_, event, curves[:, 1], HORIZONS[1])
    result["calibration180"] = {"predicted": predicted.round(4).tolist(), "observed": observed.round(4).tolist()}
    return result


def rival_scores(risk, time_, event, censor):
    """The scores that need only a ranking, for a prognosis somebody else made (a higher number means a higher risk)."""
    result = {"harrell": harrell_c(time_, event, risk), "uno": uno_c(censor, time_, event, risk)}
    for horizon in HORIZONS:
        result[f"auc{horizon}"] = dynamic_auc(censor, time_, event, risk, horizon)
    return result


def one_run(spec, frame, folder=None, report=print):
    """Fit one method on one split of the patients and score it on the held-out ones."""
    path = Path(folder) / f"{spec['method']}-n{spec['n']}-seed{spec['seed']}.json" if folder else None
    if path and path.exists():
        return json.loads(path.read_text())
    train, valid, test = split(len(frame), spec["seed"])
    train = train[: spec["n"]]
    prepare = Prepare().fit(frame.iloc[train])
    time_, event = frame.time.to_numpy(float), frame.death.to_numpy(int)
    x, xv, xt = (prepare(frame.iloc[rows]) for rows in (train, valid, test))
    started = time.time()
    extra = {} if spec["method"] == "cox" else {"seed": spec["seed"]}
    model = FITTERS[spec["method"]](x, time_[train], event[train], xv, time_[valid], event[valid], **extra)
    seconds = time.time() - started
    censor = Censoring(time_[train], event[train])
    result = {**spec, "seconds": seconds, **scores(model, xt, time_[test], event[test], censor)}
    if spec["method"] == "boosted":
        result["trees"], result["depth"] = model.rounds, model.chosen
    if spec["method"] == "network":
        result["width"], result["layers"], result["dropout"], result["rate"] = model.chosen
    if spec["method"] == "cox":
        result["penalty"] = model.penalty
    both = frame.prg6m.iloc[test].notna().to_numpy()  # the patients whose physician also gave an estimate
    result["harrell_physician_subset"] = harrell_c(time_[test][both], event[test][both], model.eta(xt)[both])
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result))
    report(f"DONE {spec['method']} n{spec['n']} seed{spec['seed']} harrell {result['harrell']:.3f} in {seconds:.0f}s")
    return result
