"""Collaborative filtering. In every ratings matrix, 0 means "not rated"."""

import hashlib
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds
from sklearn.metrics.pairwise import cosine_similarity

URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
MD5 = "0e33842e24a9c977be4e0107933c0723"
SHAPE = (943, 1682)


def fetch_movielens(path):
    """Download MovieLens 100K once, and refuse a file with the wrong checksum."""
    path = Path(path)
    if not path.exists():
        urllib.request.urlretrieve(URL, path)
    if hashlib.md5(path.read_bytes()).hexdigest() != MD5:
        raise ValueError(f"{path} is not the published ml-100k.zip")
    return path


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
