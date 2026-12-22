"""Collaborative filtering. In every ratings matrix, 0 means "not rated"."""

import zipfile

import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds
from sklearn.metrics.pairwise import cosine_similarity

from pyds.core.data import fetch

URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
MD5 = "0e33842e24a9c977be4e0107933c0723"
SHAPE = (943, 1682)


def fetch_movielens(path):
    """Download MovieLens 100K once, and refuse a file with the wrong checksum."""
    return fetch(URL, path, MD5)


def ratings_matrix(archive, name, shape=SHAPE):
    with zipfile.ZipFile(archive) as z, z.open(f"ml-100k/{name}") as f:
        r = pd.read_csv(f, sep="\t", names=["user", "item", "rating", "time"])
    matrix = np.zeros(shape)
    matrix[r["user"] - 1, r["item"] - 1] = r["rating"]
    return matrix


def user_means(train):
    """Each user's average rating. Users with no ratings get the overall average."""
    rated = train > 0
    counts = rated.sum(axis=1)
    overall = train.sum() / max(rated.sum(), 1)
    return np.where(counts > 0, train.sum(axis=1) / np.maximum(counts, 1), overall)


def centre(train):
    """Ratings minus the user's average, leaving unrated cells at 0."""
    return np.where(train > 0, train - user_means(train)[:, None], 0.0)


def predict_mean(train):
    return np.repeat(user_means(train)[:, None], train.shape[1], axis=1)


def predict_user_based(train):
    centred, rated = centre(train), train > 0
    similarity = cosine_similarity(centred)
    offsets = similarity @ centred / np.maximum(np.abs(similarity) @ rated, 1e-9)
    return np.clip(predict_mean(train) + offsets, 1, 5)


def predict_item_based(train):
    centred, rated = centre(train), train > 0
    similarity = cosine_similarity(centred.T)
    offsets = centred @ similarity / np.maximum(rated @ np.abs(similarity), 1e-9)
    return np.clip(predict_mean(train) + offsets, 1, 5)


def predict_svd(train, factors=20):
    # A fixed starting vector makes ARPACK give the same answer on every run.
    start = np.random.default_rng(0).uniform(-1, 1, min(train.shape))
    u, s, vt = svds(centre(train), k=factors, v0=start)
    return np.clip(predict_mean(train) + u @ np.diag(s) @ vt, 1, 5)


def rmse(prediction, test):
    """Root mean squared error over the ratings present in `test`."""
    seen = test > 0
    return float(np.sqrt(np.mean((prediction[seen] - test[seen]) ** 2)))


def rmse_gap(first, second, test, repeats=2000, seed=0):
    """95% interval for rmse(first) - rmse(second), from resampling users with replacement.

    Both predictions are scored on the same resampled users. An interval that includes zero means they cannot be
    told apart.
    """
    seen = test > 0
    counts = seen.sum(axis=1)
    errors = [np.where(seen, (p - test) ** 2, 0).sum(axis=1) for p in (first, second)]
    drawn = np.random.default_rng(seed).integers(0, len(test), (repeats, len(test)))
    total = counts[drawn].sum(axis=1)
    gaps = np.sqrt(errors[0][drawn].sum(axis=1) / total) - np.sqrt(errors[1][drawn].sum(axis=1) / total)
    return np.quantile(gaps, [0.025, 0.975])


# --- Where it went next: factorisation with biases ---------------------------------


def holdout(train, per_user=10, seed=0):
    """Move up to `per_user` ratings of each user into a validation matrix, for choosing settings."""
    rng = np.random.default_rng(seed)
    fit, valid = train.copy(), np.zeros_like(train)
    for user, row in enumerate(train):
        rated = np.flatnonzero(row)
        if len(rated) > per_user:
            chosen = rng.choice(rated, per_user, replace=False)
            valid[user, chosen] = row[chosen]
            fit[user, chosen] = 0
    return fit, valid


def _solve_side(ratings, rated, mean, other_bias, other_factors, reg):
    """Ridge regression for each row's bias and factors, holding the other side fixed."""
    width = other_factors.shape[1] + 1
    design = np.hstack([np.ones((len(other_factors), 1)), other_factors])
    solution = np.zeros((len(ratings), width))
    for row, seen in enumerate(rated):
        a = design[seen]
        target = ratings[row, seen] - mean - other_bias[seen]
        solution[row] = np.linalg.solve(a.T @ a + reg * np.eye(width), a.T @ target)
    return solution[:, 0], solution[:, 1:]


def predict_biased_mf(train, factors=10, reg=5.0, sweeps=15, seed=0):
    """rating = mean + user bias + item bias + user factors . item factors, fitted by alternating least squares."""
    rated = train > 0
    mean = train[rated].mean()
    item_bias = np.zeros(train.shape[1])
    item_factors = np.random.default_rng(seed).normal(0, 0.1, (train.shape[1], factors))
    for _ in range(sweeps):
        user_bias, user_factors = _solve_side(train, rated, mean, item_bias, item_factors, reg)
        item_bias, item_factors = _solve_side(train.T, rated.T, mean, user_bias, user_factors, reg)
    prediction = mean + user_bias[:, None] + item_bias[None, :] + user_factors @ item_factors.T
    return np.clip(prediction, 1, 5)


def tune(train, predict, grid):
    """Pick the settings from `grid` (a list of dicts) with the best validation RMSE."""
    fit, valid = holdout(train)
    scores = [rmse(predict(fit, **settings), valid) for settings in grid]
    return grid[int(np.argmin(scores))]
