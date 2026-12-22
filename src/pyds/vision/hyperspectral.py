"""Naming what each pixel of an aerial hyperspectral image is, with the methods of 2015 to today.

The scene is Pavia University: 610 x 340 pixels of 1.3 m, 103 spectral bands from the ROSIS sensor, and 42,776 pixels
labelled with one of nine covers. It was provided by Paolo Gamba (University of Pavia) and is shared for research; no
licence is stated, so it is downloaded and never copied into this repository.

Every method gets the same training pixels and is scored on the same test pixels. There are two ways to choose them.
`random_split` picks training pixels anywhere, as most papers of 2015 and 2016 did: a test pixel then usually has a
training pixel next door, and the windows the two are read through overlap. `disjoint_split` takes each cover's
training pixels from one end of its area and drops every test pixel whose window could share a pixel with a training
window.
"""

import json
import math
import resource
import time
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from scipy.ndimage import maximum_filter
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from torch import nn
from torch.nn import functional as F

from pyds.core.data import fetch
from pyds.language.longmem import MambaBlock

MIRROR = "https://huggingface.co/datasets/danaroth/pavia/resolve/8582000f3769db8e19720efabd0692ad2edfde41/"
FILES = {"PaviaU.mat": "165a3c7488995f54a19add47c7eed4cd", "PaviaU_gt.mat": "b8c3ba44b077c26e24220463aa855bd3"}
CLASSES = (
    "asphalt",
    "meadows",
    "gravel",
    "trees",
    "metal sheets",
    "bare soil",
    "bitumen",
    "bricks",
    "shadows",
)
WINDOW = 9  # pixels on a side of the neighbourhood every spatial method reads
PER_CLASS = 200  # training pixels of each cover, the common choice of 2016
COMPONENTS = 30  # principal components kept for the methods that do not read all 103 bands


def load_pavia(folder):
    """Download once and check, then return the cube (rows, columns, bands) and the labels (0 is unlabelled)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = [fetch(MIRROR + name, folder / name, md5) for name, md5 in FILES.items()]
    cube = loadmat(paths[0])["paviaU"].astype(np.float32)
    labels = loadmat(paths[1])["paviaU_gt"].astype(np.int64)
    return cube, labels


def standardise(cube):
    """Each band to mean 0 and spread 1 over the whole image (no labels are used)."""
    flat = cube.reshape(-1, cube.shape[-1])
    return (cube - flat.mean(axis=0)) / (flat.std(axis=0) + 1e-6)


def components(cube, n=COMPONENTS):
    """The first `n` principal components of all pixels, scaled so the first has spread 1."""
    flat = cube.reshape(-1, cube.shape[-1])
    out = PCA(n, svd_solver="full").fit_transform(flat)
    return (out / out[:, 0].std()).astype(np.float32).reshape(*cube.shape[:2], n)


# ---------------------------------------------------------------- choosing the pixels


def random_split(labels, seed, per_class=PER_CLASS):
    """Training pixels of each cover anywhere in the scene. Returns boolean masks (train, test)."""
    rng = np.random.default_rng(seed)
    train = np.zeros(labels.shape, bool)
    for c in range(1, labels.max() + 1):
        rows, cols = np.nonzero(labels == c)
        pick = rng.choice(len(rows), min(per_class, len(rows) // 3), replace=False)
        train[rows[pick], cols[pick]] = True
    return train, (labels > 0) & ~train


def disjoint_split(labels, seed, per_class=PER_CLASS, window=WINDOW):
    """Training pixels of each cover in one stretch of its area, and no test window touching a training window.

    A cover's pixels are put in order along the rows or the columns (the seed says which way), and a run of
    neighbours in that order, starting at a random place, is the training set. A pixel is tested only if it is at
    least `window` pixels from every training pixel, so the two windows have nothing in common.
    """
    rng = np.random.default_rng(seed)
    train = np.zeros(labels.shape, bool)
    for c in range(1, labels.max() + 1):
        rows, cols = np.nonzero(labels == c)
        along = (rows, cols, -rows, -cols)[seed % 4]
        order = np.lexsort((cols, rows, along))
        count = min(per_class, len(rows) // 3)
        pick = order[(rng.integers(len(rows)) + np.arange(count)) % len(rows)]
        train[rows[pick], cols[pick]] = True
    near = maximum_filter(train, 2 * (window - 1) + 1, mode="constant")
    return train, (labels > 0) & ~near


SPLITS = {"random": random_split, "disjoint": disjoint_split}


def overlap_share(train, test, window=WINDOW):
    """Share of test pixels whose window has at least one pixel in common with a training window."""
    near = maximum_filter(train, 2 * (window - 1) + 1, mode="constant")
    return float(near[test].mean())


def scores(truth, predicted, classes=9):
    """Overall accuracy, average of the per-cover accuracies, Cohen's kappa, and the per-cover accuracies."""
    table = np.zeros((classes, classes))
    np.add.at(table, (truth, predicted), 1)
    total = table.sum()
    overall = np.trace(table) / total
    chance = (table.sum(0) * table.sum(1)).sum() / total**2
    per_class = np.diag(table) / np.maximum(table.sum(1), 1)
    return {
        "OA": float(overall),
        "AA": float(per_class[table.sum(1) > 0].mean()),
        "kappa": float((overall - chance) / (1 - chance)),
        "per_class": per_class.tolist(),
    }


class Windows:
    """Cuts the `window` x `window` neighbourhood of any pixel, mirroring the image at its edges."""

    def __init__(self, image, window=WINDOW):
        self.half, self.window = window // 2, window
        padded = np.pad(image, ((self.half, self.half), (self.half, self.half), (0, 0)), mode="reflect")
        self.image = torch.from_numpy(np.ascontiguousarray(padded, dtype=np.float32)).permute(2, 0, 1)

    def __call__(self, pixels):
        """`pixels` is (n, 2) of row and column. Returns (n, bands, window, window)."""
        offset = torch.arange(self.window)
        rows = torch.as_tensor(pixels[:, 0])[:, None, None] + offset[None, :, None]
        cols = torch.as_tensor(pixels[:, 1])[:, None, None] + offset[None, None, :]
        return self.image[:, rows, cols].permute(1, 0, 2, 3)


# ---------------------------------------------------------------- the networks


class Spectrum(nn.Module):
    """2015: convolutions along one pixel's spectrum (after Hu et al.). Sees no neighbours."""

    def __init__(self, bands, classes):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(1, 20, 11), nn.ReLU(), nn.MaxPool1d(3), nn.Conv1d(20, 20, 11), nn.ReLU(), nn.MaxPool1d(3)
        )
        length = ((bands - 10) // 3 - 10) // 3
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(20 * length, 100), nn.ReLU(), nn.Linear(100, classes))

    def forward(self, x):
        centre = x[:, :, x.shape[2] // 2, x.shape[3] // 2]
        return self.head(self.body(centre[:, None]))


class Flat(nn.Module):
    """2015: a 2D convolutional network on the window, bands as channels (after Makantasis et al.)."""

    def __init__(self, bands, classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(bands, 90, 3),
            nn.ReLU(),
            nn.Conv2d(90, 270, 3),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(270 * (WINDOW - 4) ** 2, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, classes),
        )

    def forward(self, x):
        return self.net(x)


class Cube(nn.Module):
    """2016: 3D convolutions, over bands and space together (after Chen et al.)."""

    def __init__(self, bands, classes):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv3d(1, 8, (7, 3, 3)),
            nn.ReLU(),
            nn.MaxPool3d((2, 1, 1)),
            nn.Conv3d(8, 16, (5, 3, 3)),
            nn.ReLU(),
            nn.MaxPool3d((2, 1, 1)),
        )
        depth = ((bands - 6) // 2 - 4) // 2
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.5), nn.Linear(16 * depth * (WINDOW - 4) ** 2, classes))

    def forward(self, x):
        return self.head(self.body(x[:, None]))


class Hybrid(nn.Module):
    """2019: three 3D convolutions, then a 2D one (HybridSN, Roy et al.), cut to a 9 x 9 window."""

    def __init__(self, bands, classes):
        super().__init__()
        self.cubes = nn.Sequential(
            nn.Conv3d(1, 8, (7, 3, 3)),
            nn.ReLU(),
            nn.Conv3d(8, 16, (5, 3, 3)),
            nn.ReLU(),
            nn.Conv3d(16, 32, (3, 3, 3), padding=(0, 1, 1)),
            nn.ReLU(),
        )
        self.flat = nn.Sequential(nn.Conv2d(32 * (bands - 12), 64, 3), nn.ReLU())
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * (WINDOW - 6) ** 2, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, classes),
        )

    def forward(self, x):
        y = self.cubes(x[:, None])
        return self.head(self.flat(y.flatten(1, 2)))


class Residual(nn.Module):
    def __init__(self, conv, norm, channels, kernel):
        super().__init__()
        pad = tuple(k // 2 for k in kernel)
        self.net = nn.Sequential(
            conv(channels, channels, kernel, padding=pad),
            norm(channels),
            nn.ReLU(),
            conv(channels, channels, kernel, padding=pad),
            norm(channels),
        )

    def forward(self, x):
        return F.relu(x + self.net(x))


class SpectralSpatial(nn.Module):
    """2018: residual blocks along the spectrum, then residual blocks over space (SSRN, Zhong et al.)."""

    def __init__(self, bands, classes):
        super().__init__()
        depth = (bands - 7) // 2 + 1
        self.spectral = nn.Sequential(
            nn.Conv3d(1, 24, (7, 1, 1), stride=(2, 1, 1)),
            nn.BatchNorm3d(24),
            nn.ReLU(),
            Residual(nn.Conv3d, nn.BatchNorm3d, 24, (7, 1, 1)),
            Residual(nn.Conv3d, nn.BatchNorm3d, 24, (7, 1, 1)),
            nn.Conv3d(24, 128, (depth, 1, 1)),
            nn.BatchNorm3d(128),
            nn.ReLU(),
        )
        self.join = nn.Sequential(nn.Conv2d(128, 24, 3), nn.BatchNorm2d(24), nn.ReLU())
        self.spatial = nn.Sequential(
            Residual(nn.Conv2d, nn.BatchNorm2d, 24, (3, 3)), Residual(nn.Conv2d, nn.BatchNorm2d, 24, (3, 3))
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.5), nn.Linear(24, classes))

    def forward(self, x):
        y = self.spectral(x[:, None]).squeeze(2)
        return self.head(self.spatial(self.join(y)))


class Tokens(nn.Module):
    """2022: a small convolutional front, a few learned tokens, one Transformer layer (SSFTT, Sun et al.)."""

    def __init__(self, bands, classes, tokens=4, width=64):
        super().__init__()
        self.cubes = nn.Sequential(nn.Conv3d(1, 8, 3), nn.BatchNorm3d(8), nn.ReLU())
        self.flat = nn.Sequential(nn.Conv2d(8 * (bands - 2), width, 3), nn.BatchNorm2d(width), nn.ReLU())
        self.pick = nn.Linear(width, tokens, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.class_token = nn.Parameter(torch.zeros(1, 1, width))
        self.position = nn.Parameter(torch.randn(1, tokens + 1, width) * 0.02)
        self.layer = nn.TransformerEncoderLayer(width, 8, 8, 0.1, "gelu", batch_first=True, norm_first=True)
        self.head = nn.Linear(width, classes)

    def forward(self, x):
        y = self.flat(self.cubes(x[:, None]).flatten(1, 2)).flatten(2).transpose(1, 2)  # (n, pixels, width)
        where = self.pick(y).softmax(dim=1)  # which pixels each token gathers from
        tokens = where.transpose(1, 2) @ self.value(y)
        tokens = torch.cat([self.class_token.expand(len(x), -1, -1), tokens], dim=1) + self.position
        return self.head(self.layer(tokens)[:, 0])


class StateSpace(nn.Module):
    """2024: the window read pixel by pixel, forwards and backwards, by selective state-space layers (Mamba).

    A small model in the spirit of MambaHSI (Li et al.), not a copy of it.
    """

    def __init__(self, bands, classes, width=32):
        super().__init__()
        self.embed = nn.Linear(bands, width)
        self.position = nn.Parameter(torch.randn(1, WINDOW**2, width) * 0.02)
        self.forwards = MambaBlock(width, state=8)
        self.backwards = MambaBlock(width, state=8)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, classes))

    def forward(self, x):
        y = self.embed(x.flatten(2).transpose(1, 2)) + self.position
        y = self.forwards(y) + self.backwards(y.flip(1)).flip(1)
        middle = y.shape[1] // 2
        return self.head(y[:, middle] + y.mean(dim=1))


# name: (year, network, what it reads: "bands" for all 103, "pca" for the principal components)
NETWORKS = {
    "1D CNN": (2015, Spectrum, "bands"),
    "2D CNN": (2015, Flat, "pca"),
    "3D CNN": (2016, Cube, "pca"),
    "SSRN": (2018, SpectralSpatial, "pca"),
    "HybridSN": (2019, Hybrid, "pca"),
    "SSFTT": (2022, Tokens, "pca"),
    "Mamba": (2024, StateSpace, "pca"),
}


def turn(x, generator):
    """Flip and rotate each window at random: the cover does not change with the direction of flight."""
    flip = torch.rand(len(x), generator=generator) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    quarter = torch.randint(4, (len(x),), generator=generator)
    out = x.clone()
    for k in range(1, 4):
        out[quarter == k] = torch.rot90(x[quarter == k], k, (2, 3))
    return out


def train_network(network, windows, pixels, classes, *, epochs, seed, augment=False, batch=64, rate=1e-3):
    """The one recipe every network gets: AdamW, a cosine fall of the step size, a fixed number of epochs."""
    g = torch.Generator().manual_seed(seed)
    x, y = windows(pixels), torch.as_tensor(classes)
    steps = epochs * math.ceil(len(y) / batch)
    optimiser = torch.optim.AdamW(network.parameters(), lr=rate, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps)
    network.train()
    for _ in range(epochs):
        for picked in torch.randperm(len(y), generator=g).split(batch):
            if len(picked) < 2:  # batch normalisation needs two
                continue
            inputs = turn(x[picked], g) if augment else x[picked]
            loss = F.cross_entropy(network(inputs), y[picked])
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            schedule.step()
    return network.eval()


@torch.inference_mode()
def predict_network(network, windows, pixels, batch=512):
    return np.concatenate(
        [network(windows(pixels[i : i + batch])).argmax(1).numpy() for i in range(0, len(pixels), batch)]
    )


# ---------------------------------------------------------------- the rest


def predict_position(train_pixels, train_classes, pixels):
    """Not a way to classify anything: give a pixel the cover of the nearest training pixel, ignoring the image."""
    return KNeighborsClassifier(1).fit(train_pixels, train_classes).predict(pixels)


def predict_svm(spectra, train_pixels, train_classes, pixels, grid=None):
    """Before deep learning: an RBF support-vector machine on one pixel's spectrum, set by 3-fold on training."""
    grid = grid or {"C": [10, 100, 1000], "gamma": [0.001, 0.01, 0.1]}
    search = GridSearchCV(SVC(cache_size=500), grid, cv=3)
    search.fit(spectra[train_pixels[:, 0], train_pixels[:, 1]], train_classes)
    return search.predict(spectra[pixels[:, 0], pixels[:, 1]])


class Scene:
    """The image in the forms the methods read, the labels, and a folder that keeps finished runs."""

    def __init__(self, cube, labels, folder=None, window=WINDOW):
        self.labels = labels
        self.bands = standardise(cube).astype(np.float32)
        self.pca = components(self.bands)
        self.windows = {"bands": Windows(self.bands, window), "pca": Windows(self.pca, window)}
        self.folder = Path(folder) if folder else None

    def split(self, protocol, seed, per_class=PER_CLASS):
        """Pixel positions and classes (from 0) for training and testing."""
        train, test = SPLITS[protocol](self.labels, seed, per_class)
        a, b = np.argwhere(train), np.argwhere(test)
        return a, self.labels[train] - 1, b, self.labels[test] - 1

    def predictions(self, method, protocol, seed, *, epochs=60, per_class=PER_CLASS):
        """The class given to each test pixel by a finished run, as an image with -1 everywhere else."""
        tag = f"{method}-{protocol}-{seed}-{per_class}-{epochs}".replace(" ", "_")
        _, _, test, _ = self.split(protocol, seed, per_class)
        image = np.full(self.labels.shape, -1)
        image[test[:, 0], test[:, 1]] = np.load(self.folder / f"{tag}.npy")
        return image

    def run(self, method, protocol, seed, *, epochs=60, per_class=PER_CLASS, augment=False, features=None):
        """Train one method on one split and score it, or read the result if this run was already made."""
        tag = f"{method}{'+turns' if augment else ''}-{protocol}-{seed}-{per_class}-{epochs}".replace(" ", "_")
        path = self.folder / f"{tag}.json" if self.folder else None
        if path and path.exists():
            return json.loads(path.read_text())
        train, y, test, truth = self.split(protocol, seed, per_class)
        started = time.time()
        if method == "position only":
            predicted = predict_position(train, y, test)
        elif method == "SVM":
            predicted = predict_svm(self.bands, train, y, test)
        elif features is not None:
            predicted = predict_features(features, train, y, test, seed=seed)
        else:
            _, build, reads = NETWORKS[method]
            torch.manual_seed(seed)
            network = build(self.windows[reads].image.shape[0], len(CLASSES))
            train_network(network, self.windows[reads], train, y, epochs=epochs, seed=seed, augment=augment)
            predicted = predict_network(network, self.windows[reads], test)
        result = scores(truth, predicted) | {"seconds": time.time() - started, "tested": len(truth)}
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path.with_suffix(".npy"), predicted.astype(np.uint8))  # for drawing maps
            path.write_text(json.dumps(result))
        return result


def run_all(scene, jobs, log=None):
    """Make every run in `jobs` (dictionaries of `Scene.run` arguments), writing one line of progress for each.

    The time left is guessed from the runs made so far in this call, so it is rough while the methods differ.
    """
    results, started = [], time.time()
    for i, job in enumerate(jobs, 1):
        result = scene.run(**job)
        results.append({k: v for k, v in job.items() if k != "features"} | result)
        if log:
            spent = time.time() - started
            line = (
                f"{time.strftime('%H:%M:%S')} {i}/{len(jobs)} {job['method']} {job['protocol']} seed {job['seed']}"
                f"{' turns' if job.get('augment') else ''}: OA {result['OA']:.4f}, this run {result['seconds']:.0f} s,"
                f" about {spent / i * (len(jobs) - i) / 60:.0f} min left, {torch.get_num_threads()} threads,"
                f" peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB"
            )
            with open(log, "a") as f:
                f.write(line + "\n")
    return results


def every_labelled(scene, windows, encode, path=None, batch=64, log=None):
    """`encode` applied to the window of every labelled pixel, kept in `path` so that it is done once.

    Returns (rows, columns, width), zero where there is no label. No label is used.
    """
    if path and Path(path).exists():
        table = np.load(path)
    else:
        pixels = np.argwhere(scene.labels > 0)
        out, started = [], time.time()
        with torch.inference_mode():
            for i in range(0, len(pixels), batch):
                out.append(encode(windows(pixels[i : i + batch])).numpy().astype(np.float16))
                if log and i // batch % 50 == 0:
                    left = (time.time() - started) / (i + batch) * (len(pixels) - i - batch)
                    with open(log, "a") as f:
                        f.write(f"{time.strftime('%H:%M:%S')} features {i}/{len(pixels)}, {left / 60:.0f} min left\n")
        table = np.concatenate(out)
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            np.save(path, table)
    full = np.zeros((*scene.labels.shape, table.shape[1]), np.float16)
    full[scene.labels > 0] = table
    return full


def general_features(scene, backbone, path=None, side=56, batch=64, log=None):
    """Features from a vision model trained on ordinary photographs, without training it.

    It is shown the first three principal components of the pixel's window as if they were red, green and blue.
    """
    from pyds.vision.fewlabels import MEAN, STD, features

    low, high = np.percentile(scene.pca[..., :3], (1, 99), axis=(0, 1))
    colour = np.clip((scene.pca[..., :3] - low) / (high - low), 0, 1)
    windows = Windows(colour.astype(np.float32), scene.windows["pca"].window)
    mean, std = torch.tensor(MEAN)[:, None, None], torch.tensor(STD)[:, None, None]

    def encode(x):
        backbone.eval()
        return features(backbone, (F.interpolate(x, size=side, mode="bilinear") - mean) / std)

    return every_labelled(scene, windows, encode, path, batch, log)


def hyperspectral_features(scene, cube, encoder, path=None, batch=32, log=None):
    """Features from the HyperSIGMA spatial encoder, without training it.

    It is shown what the other window methods see, the same 9 x 9 pixels, enlarged to the 64 x 64 it was pretrained
    on: the first 100 of the 103 bands, scaled as in its pretraining.
    """
    from pyds.vision.hypersigma import BANDS, SCALE, SIDE

    windows = Windows(cube[..., :BANDS] / SCALE, scene.windows["pca"].window)

    def encode(x):
        return encoder(F.interpolate(x, size=SIDE, mode="bilinear"))

    return every_labelled(scene, windows, encode, path, batch, log)


def predict_features(features, train_pixels, train_classes, pixels, *, seed, epochs=200):
    """A linear classifier on frozen features: `features` is (rows, columns, width) for every pixel."""
    x = torch.from_numpy(features[train_pixels[:, 0], train_pixels[:, 1]].astype(np.float32))
    mean, spread = x.mean(0), x.std(0) + 1e-6
    torch.manual_seed(seed)
    head = nn.Linear(x.shape[1], len(CLASSES))
    optimiser = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.1)
    y = torch.as_tensor(train_classes)
    for _ in range(epochs):
        for picked in torch.randperm(len(y)).split(64):
            loss = F.cross_entropy(head((x[picked] - mean) / spread), y[picked])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    with torch.inference_mode():
        x = torch.from_numpy(features[pixels[:, 0], pixels[:, 1]].astype(np.float32))
        return head((x - mean) / spread).argmax(1).numpy()
