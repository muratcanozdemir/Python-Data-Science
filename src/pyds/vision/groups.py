"""Finding groups in images nobody labelled: clustering as done in 1996, in 2016 and today.

Three things vary and are crossed: what each image is turned into (its pixels, the code of an autoencoder trained on
the images, the output of a frozen DINOv2), how the groups are then found (k-means, Ward's agglomerative clustering,
DBSCAN, HDBSCAN), and, for the density methods, whether the one setting that matters is chosen without the labels or
with them. The labels are used only to score.

The images are EuroSAT's, whose ten land uses give a ground truth to compare the groups with.
"""

import time

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import DBSCAN, HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import NearestNeighbors
from torch import nn
from torch.nn import functional as F


def sample(labels, per_class, seed):
    """Indices of `per_class` images of each class, sorted."""
    rng = np.random.default_rng(seed)
    return np.sort(
        np.concatenate([rng.permutation(np.flatnonzero(labels == k))[:per_class] for k in np.unique(labels)])
    )


def pixel_components(images, components, seed=0):
    """Each image's pixels, scaled to 0-1, reduced to their first principal components."""
    flat = images.reshape(len(images), -1).astype(np.float32) / 255
    return PCA(components, random_state=seed).fit_transform(flat)


def reduce(x, components, seed=0):
    """Principal components of already-computed features, scaled to unit length so that distance is angle."""
    x = x - x.mean(axis=0)
    return PCA(components, random_state=seed).fit_transform(x / np.linalg.norm(x, axis=1, keepdims=True))


# ----- how to score a grouping -----


def accuracy_of_matching(truth, predicted):
    """Share of images in the group that best matches their class, groups and classes matched one to one."""
    mask = predicted >= 0
    classes, groups = np.unique(truth), np.unique(predicted[mask])
    table = np.array([[np.sum((truth == c) & (predicted == g)) for g in groups] for c in classes])
    rows, cols = linear_sum_assignment(-table)
    return float(table[rows, cols].sum() / len(truth))


def score(truth, predicted):
    """Adjusted Rand index (noise counted as one more group), the same on clustered images only, NMI, noise share.

    The first one is the honest one: a method that calls most images noise cannot score well. The second shows what
    the clusters it did form are worth, and is only meaningful beside the noise share.
    """
    kept = predicted >= 0
    return {
        "ari": adjusted_rand_score(truth, predicted),
        "ari clustered": adjusted_rand_score(truth[kept], predicted[kept]) if kept.sum() > 1 else 0.0,
        "nmi": normalized_mutual_info_score(truth, predicted),
        "noise": float(1 - kept.mean()),
        "clusters": len(np.unique(predicted[kept])),
        "matching accuracy": accuracy_of_matching(truth, predicted),
    }


# ----- the classical methods -----


def kmeans(x, k, seed):
    return KMeans(k, n_init=10, random_state=seed).fit_predict(x)


def ward(x, k):
    return AgglomerativeClustering(k, linkage="ward").fit_predict(x)


def k_distance(x, k):
    """Each point's distance to its k-th nearest neighbour, sorted: the curve DBSCAN's authors read eps from."""
    distances, _ = NearestNeighbors(n_neighbors=k + 1).fit(x).kneighbors(x)
    return np.sort(distances[:, k])


def knee(curve):
    """Where a sorted rising curve bends most: its largest distance below the line from first to last point."""
    n = len(curve)
    line = curve[0] + (curve[-1] - curve[0]) * np.arange(n) / (n - 1)
    return float(curve[np.argmax(line - curve)])


def dbscan_by_knee(x, min_samples):
    """DBSCAN with eps read off the k-distance curve, with no labels, as Ester et al. (1996) suggested."""
    eps = knee(k_distance(x, min_samples))
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(x), eps


def dbscan_sweep(x, truth, min_samples, scales=None):
    """DBSCAN at eps around the knee: (eps, scores) for each, to show how narrow the useful range is."""
    scales = np.geomspace(0.3, 3.0, 13) if scales is None else scales
    centre = knee(k_distance(x, min_samples))
    out = []
    for scale in scales:
        predicted = DBSCAN(eps=centre * scale, min_samples=min_samples).fit_predict(x)
        out.append((centre * scale, score(truth, predicted)))
    return out


def hdbscan(x, min_cluster_size, min_samples=None):
    return HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples).fit_predict(x)


# ----- a convolutional autoencoder, and deep embedded clustering on top of it -----


class AutoEncoder(nn.Module):
    def __init__(self, dim=32, width=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, width, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(width, 2 * width, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(2 * width, 4 * width, 3, 2, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(4 * width * 64, dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(dim, 4 * width * 64),
            nn.ReLU(),
            nn.Unflatten(1, (4 * width, 8, 8)),
            nn.ConvTranspose2d(4 * width, 2 * width, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(2 * width, width, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(width, 3, 4, 2, 1),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def pixels(images):
    """Images as floats in 0-1, channels first, for the autoencoder (which needs no colour scaling)."""
    return torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2).float() / 255


def train_autoencoder(images, seed, epochs=20, dim=32, batch=128, lr=2e-3, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = AutoEncoder(dim)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    started = time.time()
    for epoch in range(epochs):
        total = 0.0
        order = rng.permutation(len(images))
        for start in range(0, len(order), batch):
            x = pixels(images[order[start : start + batch]])
            loss = F.mse_loss(model(x), x)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item() * len(x)
        log(
            f"autoencoder seed {seed} epoch {epoch + 1}/{epochs}: loss {total / len(order):.5f}  "
            f"({time.time() - started:.0f} s)"
        )
    return model


@torch.no_grad()
def encode(model, images, batch=512):
    model.eval()
    return torch.cat([model.encoder(pixels(images[i : i + batch])) for i in range(0, len(images), batch)]).numpy()


def soft_assign(codes, centres, alpha=1.0):
    """Student's t similarity of each code to each centre, normalised: DEC's soft cluster membership."""
    q = (1 + torch.cdist(codes, centres) ** 2 / alpha) ** (-(alpha + 1) / 2)
    return q / q.sum(1, keepdim=True)


def sharpen(q):
    """DEC's target: the soft assignment squared, divided by cluster size, so confident points count for more."""
    p = q**2 / q.sum(0)
    return p / p.sum(1, keepdim=True)


def deep_embedded_clustering(model, images, k, seed, epochs=10, batch=256, lr=1e-4, log=print):
    """DEC (Xie et al., 2016): start from k-means on the autoencoder's codes, then pull the encoder and the centres
    towards a sharpened version of their own assignments. Returns the refined codes and the labels it ends with."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    codes = encode(model, images)
    centres = nn.Parameter(torch.tensor(KMeans(k, n_init=10, random_state=seed).fit(codes).cluster_centers_).float())
    optimiser = torch.optim.Adam([*model.encoder.parameters(), centres], lr=lr)
    started = time.time()
    for epoch in range(epochs):
        model.eval()
        with torch.no_grad():
            target = sharpen(soft_assign(torch.from_numpy(encode(model, images)), centres))
        model.train()
        order = rng.permutation(len(images))
        total = 0.0
        for start in range(0, len(order), batch):
            idx = order[start : start + batch]
            q = soft_assign(model.encoder(pixels(images[idx])), centres)
            loss = F.kl_div(q.log(), target[idx], reduction="batchmean")
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item() * len(idx)
        log(
            f"DEC seed {seed} epoch {epoch + 1}/{epochs}: loss {total / len(order):.5f}  "
            f"({time.time() - started:.0f} s)"
        )
    codes = encode(model, images)
    with torch.no_grad():
        labels = soft_assign(torch.from_numpy(codes), centres).argmax(1).numpy()
    return codes, labels


def dino_features(images, path, log=print):
    """DINOv2-small's class token and mean patch token for every image, computed once and kept in `path`."""
    from pathlib import Path

    from pyds.vision.fewlabels import apply, enlarge, features, load_dinov2

    path = Path(path)
    if path.exists():
        return np.load(path)
    backbone = load_dinov2().eval()
    started, parts = time.time(), []
    for start in range(0, len(images), 1000):
        parts.append(apply(lambda x: features(backbone, x), images[start : start + 1000], prepare=enlarge))
        log(f"DINOv2 encoded {min(start + 1000, len(images))}/{len(images)} ({time.time() - started:.0f} s)")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.concatenate(parts))
    return np.load(path)
