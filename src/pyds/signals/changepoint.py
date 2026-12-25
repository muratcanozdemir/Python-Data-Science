"""Where did it change? Change-point detectors against people's annotations on the Turing Change Point Dataset.

The data are the TCPD (van den Burg and Williams, 2020; MIT licence on the repository): real series from economics,
health, industry, sport and the natural sciences, each marked by five people who were asked where the series changes.
Ten of its 42 series cannot be redistributed and are not in the repository, and one more has two dimensions, so 31
single-valued series are used. Everything is read at one commit of the repository.

The scores follow the benchmark of that paper: the F1 score with a margin of five steps, where a detection is right if
it is within the margin of any annotator's point and recall is the average over annotators, and the segmentation
covering metric. Both count the first step as a change point (a series starts a new segment there).

The detectors are written out here with no package behind them: CUSUM, PELT (Killick and others, 2012), Bayesian
online change-point detection (Adams and MacKay, 2007) and a small network trained on made-up series.
"""

import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import gammaln
from torch import nn

from pyds.core.data import fetch

COMMIT = "86aa8ebb8bd459f16a86205cdd6ea49d3c24c7ab"
BASE = f"https://raw.githubusercontent.com/alan-turing-institute/TCPD/{COMMIT}/"
ANNOTATIONS_MD5 = "d6f4693acaf73ece23e5268fddd79f5e"
MD5 = {
    "bank": "5207135ea53fc6fa2a8119908da73abf",
    "brent_spot": "79892116ef8a0aa16e2450123655b31d",
    "businv": "d2ab178da17b2e659a10a102a4b9f332",
    "centralia": "addb9b70ac1294eba6da958f3ab26595",
    "children_per_woman": "826e0a2328b8a8a085050115768eef98",
    "co2_canada": "de8d2cac911d2a8e3ce5addacbaed8e0",
    "construction": "fb0347dc9fd353b11b35e99f7d531f13",
    "debt_ireland": "a5a9e752c338d2ffcceb614bb2064cc9",
    "gdp_argentina": "694212b5682ebd808d740ffd83d4bc16",
    "gdp_croatia": "4f902ba68bf710fa245e5eb0ab35fea7",
    "gdp_iran": "889e9fc6292125189fd3188396167431",
    "gdp_japan": "17026e80ab363d9f668d69900824d9ae",
    "global_co2": "7c8edd8887f51a6f841cc9d806ab4e56",
    "homeruns": "987bbab63e2c72acba1c07325303720c",
    "jfk_passengers": "9655295214078f2a45a4c18e6c4e6d0d",
    "lga_passengers": "3e7bf55fac17f59b400f8a558d3f0337",
    "nile": "5b08800e3ec692bfa5385b978658199b",
    "ozone": "348b1f85c3ec3da3b8989afe04c33b80",
    "quality_control_1": "fcfd5b0323a0dbd499c22b32c77f6a43",
    "quality_control_2": "919a55440bd00d635db80fe83e921c7d",
    "quality_control_3": "94f55ddedd03197bc3e660f6e1d840ee",
    "quality_control_4": "1efedb9a52cd0b9a9250cf9781c5f7ef",
    "quality_control_5": "2ebb10acafae18ebabf0217218717970",
    "rail_lines": "fa7d19c61264f0d6b9d74cd145a50012",
    "seatbelts": "976ef4318e7b6381ff37dd4ac8029718",
    "shanghai_license": "b4ac173eb6c0a1a4d10268abc109eda1",
    "uk_coal_employ": "a7c72746e46d6e09f516bd87e0e68bef",
    "unemployment_nl": "26d8c0359de7f733a6fb51d4d60b5af6",
    "us_population": "77037fc5ff0338516a56ae686aa4dcba",
    "usd_isk": "5cac2807a0e280c8ffd7321662e339ac",
    "well_log": "7c80d2cbd5864b923e6a653aad115de6",
}
MARGIN = 5


def load_tcpd(folder):
    """The 31 single-valued series as a dict name -> {"y": values, "marks": {annotator: change points}}."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = fetch(BASE + "annotations.json", folder / "annotations.json", ANNOTATIONS_MD5)
    annotations = json.loads(path.read_text())
    out = {}
    for name, md5 in MD5.items():
        path = fetch(BASE + f"datasets/{name}/{name}.json", folder / f"{name}.json", md5)
        y = np.array([np.nan if v is None else v for v in json.loads(path.read_text())["series"][0]["raw"]], float)
        gaps = np.isnan(y)
        if gaps.any():
            y[gaps] = np.interp(np.flatnonzero(gaps), np.flatnonzero(~gaps), y[~gaps])
        out[name] = {"y": y, "marks": {k: sorted(v) for k, v in annotations[name].items()}}
    return out


# --- scores -------------------------------------------------------------------------------------------------------


def _with_start(points):
    return sorted({0, *[int(p) for p in points]})


def true_positives(truth, found, margin=MARGIN):
    """How many of the points in `truth` have a detection within `margin`, each detection used for one point only."""
    free, hits = sorted(found), 0
    for tau in sorted(truth):
        for k, x in enumerate(free):
            if x > tau + margin:
                break
            if abs(x - tau) <= margin:
                hits += 1
                del free[k]
                break
    return hits


def f1_score(marks, found, margin=MARGIN):
    """The benchmark's F1: precision against the union of the annotators, recall averaged over the annotators."""
    found = _with_start(found)
    sets = [_with_start(m) for m in marks.values()]
    union = sorted(set().union(*sets))
    precision = true_positives(union, found, margin) / len(found)
    recall = float(np.mean([true_positives(s, found, margin) / len(s) for s in sets]))
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def _segments(points, length):
    cuts = [*_with_start(points), length]
    return [set(range(a, b)) for a, b in itertools.pairwise(cuts) if b > a]


def cover_score(marks, found, length):
    """The segmentation covering metric: how well the detected segments cover each annotator's, averaged."""
    mine = _segments(found, length)
    scores = []
    for m in marks.values():
        theirs = _segments(m, length)
        total = sum(len(a) * max(len(a & b) / len(a | b) for b in mine) for a in theirs)
        scores.append(total / length)
    return float(np.mean(scores))


def score(marks, found, length):
    return {"f1": f1_score(marks, found), "cover": cover_score(marks, found, length)}


# --- detectors ----------------------------------------------------------------------------------------------------


def noise_scale(y):
    """The noise's standard deviation, from the differences of neighbours (a shift of level hardly touches them)."""
    d = np.diff(y)
    scale = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)
    return max(float(scale), 1e-8 * (np.abs(y).max() + 1), 1e-12)


def cusum(y, threshold=5.0, drift=0.5, warmup=10):
    """Two-sided CUSUM for a change of the mean. The mean is taken from the first `warmup` steps of each stretch, the
    noise scale from the whole series. When the sum passes `threshold` the change is placed where the stretch so far
    splits best into two levels, and the next stretch starts after the alarm."""
    z = np.asarray(y, float) / noise_scale(y)
    found, start = [], 0
    while start + warmup < len(z):
        mean = z[start : start + warmup].mean()
        up = down = 0.0
        for t in range(start + warmup, len(z)):
            up, down = max(0.0, up + z[t] - mean - drift), max(0.0, down - z[t] + mean - drift)
            if up > threshold or down > threshold:
                part = z[start : t + 1]
                ahead, behind = np.cumsum(part), np.cumsum(part[::-1])[::-1]
                k = np.arange(1, len(part))
                gain = ahead[:-1] ** 2 / k + behind[1:] ** 2 / (len(part) - k)  # the larger, the better the split
                found.append(start + 1 + int(gain.argmax()))
                start = t + 1
                break
        else:
            break
    return sorted(set(found))


def pelt(y, penalty=3.0, cost="mean", min_size=3):
    """Optimal segmentation by PELT (Killick and others, 2012): the cut points that minimise the cost of the segments
    plus `penalty * log(n)` for each cut. The cost is a normal model with a known variance ("mean": only the level may
    change) or with its own mean and variance ("meanvar")."""
    y = np.asarray(y, float)
    n, sigma = len(y), noise_scale(y)
    s1, s2 = np.r_[0.0, np.cumsum(y)], np.r_[0.0, np.cumsum(y**2)]
    floor = (0.2 * sigma) ** 2

    def segment(a, b):
        m = b - a
        ss = max(s2[b] - s2[a] - (s1[b] - s1[a]) ** 2 / m, 0.0)
        return ss / sigma**2 if cost == "mean" else m * (1 + np.log(max(ss / m, floor)))

    beta = penalty * np.log(n)
    best, last = np.full(n + 1, np.inf), np.zeros(n + 1, int)
    best[0] = -beta
    candidates = [0]
    for t in range(min_size, n + 1):
        options = [(best[a] + segment(a, t) + beta, a) for a in candidates if t - a >= min_size]
        if options:
            best[t], last[t] = min(options)
            candidates = [a for a in candidates if best[a] + segment(a, t) <= best[t]]
        candidates.append(t - min_size + 1)
    cuts, t = [], n
    while t > 0:
        t = int(last[t])
        if t > 0:
            cuts.append(t)
    return sorted(cuts)


def bocpd_scores(y, hazard=1 / 100, lag=5):
    """Bayesian online change-point detection (Adams and MacKay, 2007) with a normal model of unknown mean and variance.
    The score of step j is the posterior probability, `lag` steps later, that a new stretch began within two steps of
    j (the probability is spread over neighbouring steps, so it is added up)."""
    z = np.asarray(y, float)
    z = (z - np.median(z)) / noise_scale(z)
    n = len(z)
    mu0, kappa0, alpha0, beta0 = 0.0, 0.01, 1.0, 1.0
    mean = np.array([(kappa0 * mu0 + z[0]) / (kappa0 + 1)])
    kappa = np.array([kappa0 + 1])
    alpha = np.array([alpha0 + 0.5])
    beta = np.array([beta0 + kappa0 * (z[0] - mu0) ** 2 / (2 * (kappa0 + 1))])
    prob = np.array([1.0])
    runs = np.zeros((n, n + 1))
    runs[0, 1] = 1.0
    for t in range(1, n):
        scale2 = beta * (kappa + 1) / (alpha * kappa)
        nu = 2 * alpha
        logp = (
            gammaln((nu + 1) / 2)
            - gammaln(nu / 2)
            - 0.5 * np.log(nu * np.pi * scale2)
            - (nu + 1) / 2 * np.log1p((z[t] - mean) ** 2 / (nu * scale2))
        )
        weight = prob * np.exp(logp - logp.max())
        grown, change = weight * (1 - hazard), weight.sum() * hazard
        prob = np.r_[change, grown]
        prob /= prob.sum()
        old = (mean, kappa, alpha, beta)
        mean = np.r_[(kappa0 * mu0 + z[t]) / (kappa0 + 1), (old[1] * old[0] + z[t]) / (old[1] + 1)]
        beta = np.r_[
            beta0 + kappa0 * (z[t] - mu0) ** 2 / (2 * (kappa0 + 1)),
            old[3] + old[1] * (z[t] - old[0]) ** 2 / (2 * (old[1] + 1)),
        ]
        kappa = np.r_[kappa0 + 1, old[1] + 1]
        alpha = np.r_[alpha0 + 0.5, old[2] + 0.5]
        runs[t, 1 : len(prob) + 1] = prob
    scores = np.zeros(n)
    for j in range(1, n):
        t = min(j + lag, n - 1)
        scores[j] = runs[t, t - j + 1]
    return np.minimum(np.convolve(scores, np.ones(5), mode="same"), 1.0)


def peaks(scores, threshold, gap=MARGIN):
    """The steps whose score is above `threshold` and the highest within `gap` steps on either side."""
    scores = np.asarray(scores, float)
    found = []
    for t in np.flatnonzero(scores >= threshold):
        low, high = max(0, t - gap), min(len(scores), t + gap + 1)
        if scores[t] >= scores[low:high].max() and (not found or t - found[-1] > gap):
            found.append(int(t))
    return [t for t in found if t > 0]


def bocpd(y, hazard=1 / 100, threshold=0.5, lag=5):
    return peaks(bocpd_scores(y, hazard, lag), threshold)


# --- made-up series, and a network trained on them -----------------------------------------------------------------

KINDS = ("mean", "variance", "both", "slope")


def _places(rng, n, count, gap=20):
    cuts = []
    for _ in range(50 * max(count, 1)):
        if len(cuts) == count:
            break
        c = int(rng.integers(15, n - 15))
        if all(abs(c - other) > gap for other in cuts):
            cuts.append(c)
    return sorted(cuts)


def _noise(rng, n):
    noise = rng.standard_normal(n)
    if rng.random() < 0.2:
        noise = rng.standard_t(rng.integers(3, 7), n) / 1.5
    if rng.random() < 0.5:
        phi = rng.uniform(0.1, 0.7)
        for t in range(1, n):
            noise[t] += phi * noise[t - 1]
        noise *= np.sqrt(1 - phi**2)
    return noise


def make_series(rng, kinds=KINDS, length=None, changes=None):
    """A made-up series with change points of known place and kind: the level, the spread or the slope changes, on top
    of noise that may be autocorrelated or heavy-tailed, and sometimes a seasonal wave, a slow trend or outliers.
    Returns the series, the places where a new stretch starts, and the kind of change at each."""
    n = int(length or rng.integers(60, 600))
    count = int(changes if changes is not None else rng.choice([0, 1, 2, 3, 4, 5], p=[0.2, 0.25, 0.2, 0.15, 0.1, 0.1]))
    cuts = _places(rng, n, count)
    level, spread = np.zeros(n), np.ones(n)
    now, scale, tilt, end = 0.0, 1.0, 0.0, 0.0
    kinds_at, edges = [], [0, *cuts, n]
    for k, (start, stop) in enumerate(itertools.pairwise(edges)):
        if k > 0:
            kinds_at.append(str(rng.choice(kinds)))
            if kinds_at[-1] in ("mean", "both"):
                now += rng.choice([-1, 1]) * np.exp(rng.uniform(0.0, np.log(6.0)))
            if kinds_at[-1] in ("variance", "both"):
                scale *= np.exp(rng.choice([-1, 1]) * rng.uniform(np.log(1.6), np.log(4.0)))
            if kinds_at[-1] == "slope":
                tilt = rng.choice([-1, 1]) * np.exp(rng.uniform(np.log(0.01), np.log(0.1)))
        ramp = end + tilt * np.arange(1, stop - start + 1)
        level[start:stop], spread[start:stop] = now + ramp, scale
        end = float(ramp[-1])
    y = level + spread * _noise(rng, n)
    if rng.random() < 0.3:
        y = y + rng.uniform(0.3, 2.0) * np.sin(2 * np.pi * np.arange(n) / rng.uniform(7, 60) + rng.uniform(0, 6.3))
    if rng.random() < 0.3:
        y = y + rng.uniform(-2, 2) * np.linspace(0, 1, n)
    if rng.random() < 0.3:
        y = y + (rng.random(n) < 0.01) * rng.choice([-1, 1], n) * rng.uniform(5, 10)
    return y * np.exp(rng.uniform(-3, 3)) + rng.uniform(-50, 50), cuts, kinds_at


class Detector(nn.Module):
    """A fully convolutional network: dilated convolutions with residual connections, each step of a series looking
    about 130 steps either way, giving for every step the chance that a new stretch starts there."""

    def __init__(self, width=32, dilations=(1, 2, 4, 8, 16, 32)):
        super().__init__()
        self.start = nn.Conv1d(2, width, 5, padding=2)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Conv1d(width, width, 3, padding=d, dilation=d), nn.GELU(), nn.Conv1d(width, width, 1))
            for d in dilations
        )
        self.norms = nn.ModuleList(nn.GroupNorm(4, width) for _ in dilations)
        self.end = nn.Conv1d(width, 1, 1)

    def forward(self, x):
        h = self.start(x)
        for block, norm in zip(self.blocks, self.norms, strict=True):
            h = h + block(norm(h))
        return self.end(h).squeeze(1)


def network_input(y):
    """Two channels: the series standardised, and its steps in units of the noise (so a jump stands out)."""
    y = np.asarray(y, float)
    z = (y - y.mean()) / (y.std() + 1e-12)
    d = np.clip(np.r_[0.0, np.diff(y)] / noise_scale(y), -20, 20) / 4
    return np.stack([np.clip(z, -10, 10), d])


def network_target(length, cuts, spread=1.5):
    t = np.zeros(length)
    for c in cuts:
        near = np.arange(max(0, c - 4), min(length, c + 5))
        t[near] = np.maximum(t[near], np.exp(-((near - c) ** 2) / (2 * spread**2)))
    return t


def make_batch(rng, size, kinds=KINDS):
    series = [make_series(rng, kinds) for _ in range(size)]
    length = max(len(y) for y, _, _ in series)
    x, target, mask = np.zeros((size, 2, length)), np.zeros((size, length)), np.zeros((size, length))
    for i, (y, cuts, _) in enumerate(series):
        x[i, :, : len(y)] = network_input(y)
        target[i, : len(y)], mask[i, : len(y)] = network_target(len(y), cuts), 1
    return torch.tensor(x, dtype=torch.float32), torch.tensor(target, dtype=torch.float32), torch.tensor(mask)


def train_detector(steps=3000, batch=32, seed=0, width=32, rate=2e-3, kinds=KINDS, report=print):
    """Train a `Detector` on freshly made series at every step (it never sees the same series twice)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Detector(width)
    optimiser = torch.optim.AdamW(net.parameters(), rate, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, rate, total_steps=steps)
    began, running = time.time(), None
    for step in range(1, steps + 1):
        x, target, mask = make_batch(rng, batch, kinds)
        loss = (
            nn.functional.binary_cross_entropy_with_logits(
                net(x), target, weight=mask * (1 + 9 * target), reduction="sum"
            )
            / mask.sum()
        )
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
        running = loss.item() if running is None else 0.98 * running + 0.02 * loss.item()
        if step % 250 == 0:
            report(f"step {step}/{steps} loss {running:.4f} {time.time() - began:.0f}s")
    net.eval()
    return net


def network_scores(net, y):
    with torch.no_grad():
        return torch.sigmoid(net(torch.tensor(network_input(y)[None], dtype=torch.float32)))[0].numpy()


def learned(net, y, threshold=0.5):
    return peaks(network_scores(net, y), threshold)


# --- running a detector with settings, over many series --------------------------------------------------------------

GRIDS = {
    "CUSUM": [{"threshold": h} for h in (3, 5, 8, 12, 20, 30, 50, 80, 130, 200, 350)],
    "PELT, level only": [{"penalty": b, "cost": "mean"} for b in (0.5, 1, 2, 3, 5, 8, 12, 20, 30, 50, 80)],
    "PELT, level and spread": [{"penalty": b, "cost": "meanvar"} for b in (0.5, 1, 2, 3, 5, 8, 12, 20, 30, 50, 80)],
    "Bayesian online": [
        {"hazard": 1 / lam, "threshold": th}
        for lam in (30, 100, 300, 1000, 3000)
        for th in (0.2, 0.35, 0.5, 0.7, 0.85, 0.95, 0.99)
    ],
    "network": [{"threshold": th} for th in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)],
}
METHODS = tuple(GRIDS)


def detect(method, y, settings, net=None):
    if method == "CUSUM":
        return cusum(y, **settings)
    if method.startswith("PELT"):
        return pelt(y, **settings)
    if method == "Bayesian online":
        return bocpd(y, **settings)
    if method == "network":
        return learned(net, y, **settings)
    raise ValueError(method)


def scores_by_settings(method, series, net=None):
    """The F1 and covering score of every setting in the method's grid on every series: arrays (settings, series, 2)."""
    out = np.zeros((len(GRIDS[method]), len(series), 2))
    for i, settings in enumerate(GRIDS[method]):
        for j, item in enumerate(series):
            result = score(item["marks"], detect(method, item["y"], settings, net), len(item["y"]))
            out[i, j] = result["f1"], result["cover"]
    return out


def synthetic_set(seed=12345, count=200, **options):
    rng = np.random.default_rng(seed)
    made = [make_series(rng, **options) for _ in range(count)]
    return [{"y": y, "marks": {"made up": cuts}, "kinds": kinds} for y, cuts, kinds in made]


def shift_set(delta, seed=777, count=60, length=200):
    """Plain noise with the level moving by `delta` noise units in the middle: the easiest case, at known strength."""
    rng = np.random.default_rng(seed)
    return [
        {
            "y": rng.standard_normal(length) + delta * (np.arange(length) >= length // 2),
            "marks": {"made up": [length // 2]},
        }
        for _ in range(count)
    ]


def trained(folder, seed, steps=3000, report=print):
    """The network of this seed, trained now or read back from `folder`."""
    path = Path(folder) / f"network-seed{seed}.pt"
    net = Detector()
    if path.exists():
        net.load_state_dict(torch.load(path))
        return net.eval()
    net = train_detector(steps=steps, seed=seed, report=report)
    torch.save(net.state_dict(), path)
    return net


def _file(folder, kind, method, which=None, seed=None, extension="npy"):
    parts = [kind, method] + ([which] if which else []) + ([f"seed{seed}"] if seed is not None else [])
    return Path(folder) / ("-".join(parts).replace(" ", "_").replace(",", "") + "." + extension)


def grid_scores(folder, method, which, net=None, seed=None):
    """`scores_by_settings` for the method on the made-up validation series ("synthetic") or on the TCPD ("tcpd"),
    kept in `folder`."""
    path = _file(folder, "grid", method, which, seed)
    if path.exists():
        return np.load(path)
    series = synthetic_set() if which == "synthetic" else list(load_tcpd(folder).values())
    out = scores_by_settings(method, series, net)
    np.save(path, out)
    return out


def best_setting(synthetic):
    """The index of the setting with the best mean F1 on the made-up series (the default, chosen with no real data)."""
    return int(synthetic[..., 0].mean(1).argmax())


def stress(folder, method, settings, net=None, seed=None, report=print):
    """How one detector with fixed settings does on made-up series of known kind and strength: F1 for each kind of
    change (two changes per series), the mean number of detections on series with none, and the share of a single
    shift of the level found within the margin, for shifts of 0.5 to 6 noise units."""
    path = _file(folder, "stress", method, None, seed, "json")
    if path.exists():
        return json.loads(path.read_text())
    out = {"kind": {}, "shift": {}}
    for kind in KINDS[:2] + KINDS[3:]:
        part = synthetic_set(seed=4000 + KINDS.index(kind), count=100, kinds=(kind,), changes=2, length=250)
        out["kind"][kind] = float(np.mean([f1_score(i["marks"], detect(method, i["y"], settings, net)) for i in part]))
    quiet = synthetic_set(seed=5000, count=100, changes=0, length=250)
    out["quiet"] = float(np.mean([len(detect(method, i["y"], settings, net)) for i in quiet]))
    for delta in (0.5, 1, 1.5, 2, 3, 4, 6):
        part = shift_set(delta)
        found = [detect(method, i["y"], settings, net) for i in part]
        out["shift"][str(delta)] = float(np.mean([any(abs(x - 100) <= MARGIN for x in f) for f in found]))
    path.write_text(json.dumps(out))
    report(f"stress {method} {settings} {out}")
    return out


def leave_one_out(real):
    """The scores per series when the setting is picked for each series on all the others (by mean F1): what a user
    with annotated series of their own would get. `real` is the array from `scores_by_settings`."""
    out = np.zeros(real.shape[1:])
    for j in range(real.shape[1]):
        others = np.delete(real[..., 0], j, axis=1).mean(1)
        out[j] = real[int(others.argmax()), j]
    return out


def load_results(folder, seeds=range(5)):
    """Everything the chapter's runs left in `folder`: the grids' scores on made-up and real series and the stress
    tests (for the network, one of each per seed), and the trained networks."""
    out = {"synthetic": {}, "tcpd": {}, "stress": {}}
    for method in METHODS[:-1]:
        for which in ("synthetic", "tcpd"):
            out[which][method] = np.load(_file(folder, "grid", method, which))
        out["stress"][method] = json.loads(_file(folder, "stress", method, None, None, "json").read_text())
    for which in ("synthetic", "tcpd"):
        out[which]["network"] = [np.load(_file(folder, "grid", "network", which, k)) for k in seeds]
    out["stress"]["network"] = [
        json.loads(_file(folder, "stress", "network", None, k, "json").read_text()) for k in seeds
    ]
    out["nets"] = [trained(folder, k) for k in seeds]
    return out
