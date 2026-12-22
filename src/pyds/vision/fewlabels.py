"""Land use from satellite images when few of them are labelled: three ways to use the labels.

EuroSAT (Helber et al., 2019): 27,000 Sentinel-2 images of 64x64 pixels in ten classes, MIT licence,
https://zenodo.org/records/7711810. DINOv2 (Oquab et al., 2023): a vision Transformer pretrained without labels,
Apache-2.0 licence, https://huggingface.co/facebook/dinov2-small.
"""

import io
import itertools
import zipfile
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from pyds.core.data import fetch

URL = "https://zenodo.org/api/records/7711810/files/EuroSAT_RGB.zip/content"
MD5 = "f46e308c4d50d4bf32fedad2d3d62f3b"
BACKBONE = "facebook/dinov2-small"
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
SIDE = 112  # what DINOv2 is shown: 8x8 patches of 14 pixels
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # the colour scaling DINOv2 was trained with


def load_eurosat(folder):
    """Download once and check, then return images (n, 64, 64, 3), labels and class names."""
    from PIL import Image

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = fetch(URL, folder / "EuroSAT_RGB.zip", MD5)
    with zipfile.ZipFile(path) as archive:
        names = sorted(n for n in archive.namelist() if n.endswith(".jpg"))
        images = np.stack([np.array(Image.open(io.BytesIO(archive.read(n))).convert("RGB")) for n in names])
    kinds = [n.split("/")[-2] for n in names]
    classes = sorted(set(kinds))
    return images, np.array([classes.index(k) for k in kinds]), classes


def hold_out(labels, per_class, seed=0):
    """Split the indices into (the rest, a test set with `per_class` of each class)."""
    rng = np.random.default_rng(seed)
    test = np.concatenate([rng.permutation(np.flatnonzero(labels == k))[:per_class] for k in np.unique(labels)])
    return np.setdiff1d(np.arange(len(labels)), test), np.sort(test)


def labelled(labels, pool, per_class, seed):
    """`per_class` of each class from the pool. For one seed, a smaller draw is part of every larger one."""
    rng = np.random.default_rng(seed)
    chosen = []
    for k in np.unique(labels):
        members = rng.permutation(pool[labels[pool] == k])
        if len(members) < per_class:
            raise ValueError(f"class {k} has only {len(members)} images to draw from")
        chosen.append(members[:per_class])
    return np.concatenate(chosen)


def to_tensor(images):
    """Bytes (n, height, width, 3) to floats (n, 3, height, width), colours scaled."""
    x = torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2).float() / 255
    return (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]


def enlarge(x, side=SIDE):
    return F.interpolate(x, size=(side, side), mode="bicubic", align_corners=False)


def augment(x, generator):
    """One random quarter turn and mirroring per image: seen from above, no direction is up."""
    turns = torch.randint(4, (len(x),), generator=generator)
    flips = torch.randint(2, (len(x),), generator=generator).bool()
    out = x.clone()
    for turn in range(1, 4):
        out[turns == turn] = torch.rot90(x[turns == turn], turn, (2, 3))
    out[flips] = out[flips].flip(3)
    return out


def scratch_cnn(classes, width=32):
    """Four convolution blocks, each halving the image, then an average over what is left."""

    def block(inputs, outputs):
        return nn.Sequential(
            nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
            nn.BatchNorm2d(outputs),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

    widths = (3, width, 2 * width, 4 * width, 8 * width)
    blocks = [block(a, b) for a, b in itertools.pairwise(widths)]
    return nn.Sequential(*blocks, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(widths[-1], classes))


def load_dinov2():
    from transformers import AutoModel

    return AutoModel.from_pretrained(BACKBONE, revision=REVISION)


def features(backbone, x):
    """The class token and the average patch token, side by side."""
    tokens = backbone(x).last_hidden_state
    return torch.cat([tokens[:, 0], tokens[:, 1:].mean(dim=1)], dim=1)


class Classifier(nn.Module):
    """The backbone with one new linear layer on top, the whole of it to be trained."""

    def __init__(self, backbone, classes):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(2 * backbone.config.hidden_size, classes)

    def forward(self, x):
        return self.head(features(self.backbone, x))


def train(model, images, labels, steps, groups, batch, seed, prepare=lambda x: x):
    """`steps` batches under AdamW, the learning rate rising and then falling to nothing.

    `groups` is a list of (parameters, peak learning rate). `prepare` turns an augmented batch into model input.
    """
    generator = torch.Generator().manual_seed(seed)
    optimiser = torch.optim.AdamW([{"params": list(p), "lr": rate} for p, rate in groups], weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, [rate for _, rate in groups], total_steps=steps)
    y = torch.from_numpy(labels)
    queue = torch.empty(0, dtype=torch.long)
    model.train()
    for _ in range(steps):
        while len(queue) < batch:
            queue = torch.cat([queue, torch.randperm(len(y), generator=generator)])
        index, queue = queue[:batch], queue[batch:]
        x = prepare(augment(to_tensor(images[index.numpy()]), generator))
        optimiser.zero_grad()
        F.cross_entropy(model(x), y[index]).backward()
        optimiser.step()
        schedule.step()
    return model


def apply(function, images, prepare=lambda x: x, batch=128):
    """`function` of every image, in order, without training anything."""
    with torch.inference_mode():
        parts = [function(prepare(to_tensor(images[i : i + batch]))) for i in range(0, len(images), batch)]
    return torch.cat(parts).numpy()


def fit_probe(x, y, penalties=(1e4, 1e3, 1e2, 1e1, 1.0)):
    """Logistic regression on fixed features, its penalty chosen by cross-validation on the labelled images only."""
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    search = GridSearchCV(model, {"logisticregression__alpha": list(penalties)}, cv=folds)
    return search.fit(x, y)
