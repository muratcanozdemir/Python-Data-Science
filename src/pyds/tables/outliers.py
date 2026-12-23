"""Finding the odd row in a table with nobody to say which rows are odd: 2008 to today.

The tables are twenty of the "classical" data sets of ADBench (Han and others, 2022), each a table of numbers in which a
minority of rows are anomalies: usually a rare class of a classification problem, kept apart as the odd one out. The
labels are used only to score. Every method fits on rows with no labels (anomalies are among them, as they would be in
real use) and scores rows it has not seen; the score is the area under the ROC curve and the average precision.

The old methods are Isolation Forest (2008), local outlier factor (2000), the distance to the k-th neighbour (2000) and
a small autoencoder, which is the neural way of 2016 to 2019. The new one uses TabPFN v2, a transformer that has
learned, from millions of made-up tables, how to predict one column from the others without training on the
table at hand. Chained over the columns, those predictions are a density: the probability of a row is the product of
the probability of each value given the ones before it, and the odd rows are the improbable ones.
"""

import time

import numpy as np
import torch
from scipy.stats import gaussian_kde
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from torch import nn

from pyds.core.data import fetch

COMMIT = "3dac8221081e190f157d78e93bfa8867f90d0965"
URL = "https://raw.githubusercontent.com/Minqi824/ADBench/" + COMMIT + "/adbench/datasets/Classical/{name}"
FILES = {
    "2_annthyroid.npz": "74ef1a81e5ea99f8f4301955ac098dcb",
    "4_breastw.npz": "96e58457dfc23008bed3c92aa588508f",
    "6_cardio.npz": "3724aeab845964e929fd8d3d95475490",
    "7_Cardiotocography.npz": "4c2320f92ae5cddb53fc257d827f488c",
    "18_Ionosphere.npz": "94f5d86d158c4d7b22d980c0e0960a5f",
    "20_letter.npz": "318aba5ebfad6434caad90f32e95c90e",
    "23_mammography.npz": "9334c15017223999eb2cbd0458ec1874",
    "27_PageBlocks.npz": "8b3450949bffc8ea4d250ecf0d0d7dee",
    "28_pendigits.npz": "fbb543e7858febad363f41067c2e68d2",
    "29_Pima.npz": "1c0428080e2b119176eab5c41ddf8759",
    "30_satellite.npz": "8a6ac72b1cdc1174f255af1400ac6f2f",
    "31_satimage-2.npz": "85cd4e8f2a893332e6c770af3a58cf23",
    "37_Stamps.npz": "3cb876b34ad5b70e59a4f98e8b463f28",
    "38_thyroid.npz": "92ecac40ecc0e8a721a7f22aea27968a",
    "39_vertebral.npz": "8ae9ac06c4acb82e1dc65b873e85ebea",
    "40_vowels.npz": "340f95495f1dbb028ff01178074718de",
    "41_Waveform.npz": "d161d021b16af3e87ce8c48e6bf9ab70",
    "43_WDBC.npz": "00be8f7a21c461d68152a9db0b16875c",
    "44_Wilt.npz": "87b6945a02fd23a290365606105333df",
    "47_yeast.npz": "0949fba2331639eb47b6889dcd6ff764",
}
# (repository, file, commit): TabPFN v2's regression weights, at a fixed commit so a later upload changes nothing
TABPFN_REGRESSOR = (
    "Prior-Labs/TabPFN-v2-reg",
    "tabpfn-v2-regressor.ckpt",
    "02a44705ff7790b50cded404bc59adb94da456a1",
)
MAX_TRAIN, MAX_TEST = 800, 400


def load_dataset(folder, name):
    """Download one table once and check it; return its rows (n, d) and 0/1 anomaly labels."""
    from pathlib import Path

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    z = np.load(fetch(URL.format(name=name), folder / name, FILES[name]))
    return z["X"].astype(float), z["y"].astype(int)


def split(X, y, seed):
    """A stratified split into rows to fit on and rows to score, both capped, with the same share of anomalies."""
    fit_x, test_x, fit_y, test_y = train_test_split(X, y, test_size=0.4, stratify=y, random_state=seed)
    rng = np.random.default_rng(seed)
    if len(fit_x) > MAX_TRAIN:
        keep = rng.choice(len(fit_x), MAX_TRAIN, replace=False)
        fit_x, fit_y = fit_x[keep], fit_y[keep]
    if len(test_x) > MAX_TEST:
        keep, _ = train_test_split(np.arange(len(test_x)), train_size=MAX_TEST, stratify=test_y, random_state=seed)
        test_x, test_y = test_x[keep], test_y[keep]
    mean, spread = fit_x.mean(0), fit_x.std(0)
    spread[spread == 0] = 1.0
    return (fit_x - mean) / spread, (test_x - mean) / spread, fit_y, test_y


def scores_of(test_y, score):
    """The two numbers an anomaly detector is judged by; higher scores must mean more anomalous."""
    return {"auroc": roc_auc_score(test_y, score), "ap": average_precision_score(test_y, score)}


# ----- the older detectors, each returning one score per row (higher is odder) -----


def isolation_forest(fit_x, test_x, seed):
    return -IsolationForest(n_estimators=200, random_state=seed).fit(fit_x).score_samples(test_x)


def local_outlier_factor(fit_x, test_x, seed, neighbours=20):
    k = min(neighbours, len(fit_x) - 1)
    return -LocalOutlierFactor(n_neighbors=k, novelty=True).fit(fit_x).score_samples(test_x)


def knn_distance(fit_x, test_x, seed, neighbours=5):
    k = min(neighbours, len(fit_x))
    distances, _ = NearestNeighbors(n_neighbors=k).fit(fit_x).kneighbors(test_x)
    return distances[:, -1]


def autoencoder(fit_x, test_x, seed, epochs=200, lr=1e-3):
    """A small network that squeezes each row through a bottleneck; a row it cannot rebuild is odd."""
    torch.manual_seed(seed)
    d = fit_x.shape[1]
    inner, middle = max(4, d), max(2, d // 3)
    model = nn.Sequential(
        nn.Linear(d, inner),
        nn.ReLU(),
        nn.Linear(inner, middle),
        nn.ReLU(),
        nn.Linear(middle, inner),
        nn.ReLU(),
        nn.Linear(inner, d),
    )
    x = torch.as_tensor(fit_x, dtype=torch.float32)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for batch in torch.randperm(len(x), generator=generator).split(128):
            loss = ((model(x[batch]) - x[batch]) ** 2).mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    with torch.no_grad():
        t = torch.as_tensor(test_x, dtype=torch.float32)
        return ((model(t) - t) ** 2).mean(1).numpy()


# ----- TabPFN as a density over the columns -----


def load_regressor(n_estimators=2, device="cpu"):
    """TabPFN v2 as a regressor, at its published weights."""
    import sklearn.utils._dataframe as frames
    from huggingface_hub import hf_hub_download

    if not hasattr(frames, "is_pandas_df"):  # removed in scikit-learn 1.10, still imported by tabpfn 10.3.0
        frames.is_pandas_df = lambda x: frames.is_pandas_df_or_series(x) and hasattr(x, "columns")
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    return TabPFNRegressor.create_default_for_version(
        ModelVersion.V2,
        model_path=hf_hub_download(*TABPFN_REGRESSOR[:2], revision=TABPFN_REGRESSOR[2]),
        device=device,
        n_estimators=n_estimators,
        random_state=0,
        ignore_pretraining_limits=True,
    )


def constant_surprise(value, test_column, n):
    """Minus the log-probability of a column that never varied among the `n` rows fitted.

    A value that was always seen costs nothing; any other costs log(n + 1), the probability 1/(n + 1) that a rule
    of succession gives to something never seen in n tries.
    """
    return np.where(test_column == value, 0.0, np.log(n + 1))


def first_column_surprise(fit_column, test_column):
    """Minus the log of a kernel density estimate; a column that never varies is handled by `constant_surprise`."""
    if np.ptp(fit_column) == 0:
        return constant_surprise(fit_column[0], test_column, len(fit_column))
    return -np.log(np.maximum(gaussian_kde(fit_column)(test_column), 1e-12))


def tabpfn_density(fit_x, test_x, seed, make_regressor=load_regressor, log=None):
    """Minus the log-probability of each row, from TabPFN's prediction of each column from the ones before it.

    The columns are put in a random order (set by `seed`). The first column has nothing before it, so its density is a
    kernel estimate on the rows fitted. Every other column is predicted from the columns before it, and TabPFN's answer
    is a whole distribution, from which the probability of the value actually seen is read.
    """
    d = fit_x.shape[1]
    order = np.random.default_rng(seed).permutation(d)
    fit_x, test_x = fit_x[:, order], test_x[:, order]
    total = first_column_surprise(fit_x[:, 0], test_x[:, 0])
    started = time.time()
    for j in range(1, d):
        if np.ptp(fit_x[:, j]) == 0:  # nothing to predict: TabPFN's output distribution needs two bars at least
            total = total + constant_surprise(fit_x[0, j], test_x[:, j], len(fit_x))
            continue
        model = make_regressor()
        model.fit(fit_x[:, :j], fit_x[:, j])
        out = model.predict(test_x[:, :j], output_type="full")
        target = torch.as_tensor(test_x[:, j], dtype=torch.float32)
        total = total + out["criterion"](out["logits"], target).numpy()  # the loss of a bar distribution is -log p
        if log:
            log(f"  column {j + 1}/{d} ({time.time() - started:.0f} s)")
    return total


DETECTORS = {
    "Isolation Forest": isolation_forest,
    "local outlier factor": local_outlier_factor,
    "k-th neighbour distance": knn_distance,
    "autoencoder": autoencoder,
}
