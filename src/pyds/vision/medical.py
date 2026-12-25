"""Medical images when few of them are labelled: a small network trained from scratch against a frozen DINOv2.

Five tasks from MedMNIST+ (Yang and others, 2023; CC BY 4.0, https://zenodo.org/records/10519652), one for each kind of
image: breast ultrasound, children's chest X-rays, retinal photographs, abdominal CT and blood-cell microscopy. The
sixth task of the collection that could have been a good one, dermatology, is under a non-commercial licence and is not
used. DINOv2 (Oquab and others, 2023) has never been trained on any of these kinds of image.

The images are read at 224 pixels. A pool of up to 2,000 training images and a test set of up to 2,000 test images are
fixed for each task; what is kept for the runs is the output of DINOv2 on them and a copy at 64 pixels.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F

from pyds.core.data import fetch
from pyds.vision.fewlabels import apply, features, load_dinov2, scratch_cnn, to_tensor

RECORD = "https://zenodo.org/records/10519652/files/"
DATASETS = {
    "breastmnist": {
        "images": "breast ultrasound",
        "task": "malignant, or normal or benign",
        "md5": "b56378a6eefa9fed602bb16d192d4c8b",
    },
    "pneumoniamnist": {
        "images": "children's chest X-ray",
        "task": "pneumonia, or not",
        "md5": "d6a3c71de1b945ea11211b03746c1fe1",
    },
    "retinamnist": {
        "images": "retinal photograph",
        "task": "five grades of diabetic retinopathy",
        "md5": "eae7e3b6f3fcbda4ae613ebdcbe35348",
    },
    "organcmnist": {
        "images": "abdominal CT slice",
        "task": "which of eleven organs",
        "md5": "050f5e875dc056f6768abf94ec9995d1",
    },
    "bloodmnist": {
        "images": "blood-cell microscopy",
        "task": "which of eight cell types",
        "md5": "b718ff6835fcbdb22ba9eacccd7b2601",
    },
}
POOL, TEST = 2000, 2000
SIDE = 64
BUDGETS = (3, 10, 30, 100)  # labelled images of each class


def rgb(images):
    """Grey images (n, height, width) to (n, height, width, 3)."""
    return np.repeat(images[..., None], 3, axis=-1) if images.ndim == 3 else images


def shrink(images, side=SIDE):
    x = torch.from_numpy(rgb(images)).permute(0, 3, 1, 2).float()
    return F.interpolate(x, size=(side, side), mode="area").round().byte().permute(0, 2, 3, 1).numpy()


def prepare(folder, name, report=print):
    """The pool and test images of one task as 64-pixel copies and DINOv2 features, computed once and kept."""
    folder = Path(folder)
    path = folder / f"prepared-{name}.npz"
    if path.exists():
        return dict(np.load(path))
    folder.mkdir(parents=True, exist_ok=True)
    raw = np.load(fetch(f"{RECORD}{name}_224.npz?download=1", folder / f"{name}_224.npz", DATASETS[name]["md5"]))
    pool = np.sort(np.random.default_rng(0).permutation(len(raw["train_labels"]))[:POOL])
    test = np.sort(np.random.default_rng(1).permutation(len(raw["test_labels"]))[:TEST])
    out = {
        "pool_labels": raw["train_labels"][pool, 0].astype(int),
        "test_labels": raw["test_labels"][test, 0].astype(int),
    }
    backbone = load_dinov2().eval()
    began = time.time()
    for part, images in (("pool", raw["train_images"][pool]), ("test", raw["test_images"][test])):
        out[f"{part}_small"] = shrink(images)
        parts = []
        for start in range(0, len(images), 250):
            parts.append(apply(lambda x: features(backbone, x), rgb(images[start : start + 250]), batch=50))
            done = min(start + 250, len(images))
            report(f"{name} {part}: {done}/{len(images)} images encoded, {time.time() - began:.0f} s")
        out[f"{part}_features"] = np.concatenate(parts)
    np.savez_compressed(path, **out)
    (folder / f"{name}_224.npz").unlink()  # the large download is not needed again
    return out


def draw(labels, per_class, seed):
    """Up to `per_class` images of each class, drawn at random (all of a class if it has fewer)."""
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(np.flatnonzero(labels == k))[:per_class] for k in np.unique(labels)])


def train_scratch(images, labels, classes, steps=300, batch=32, seed=0, rate=2e-3):
    """A small convolutional network trained from a random start, with random mirroring and shifts of up to 4 pixels."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    x, y = to_tensor(images), torch.from_numpy(labels)
    model = scratch_cnn(classes)
    optimiser = torch.optim.AdamW(model.parameters(), rate, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, rate, total_steps=steps)
    model.train()
    for _ in range(steps):
        index = torch.randint(len(y), (min(batch, len(y)),), generator=generator)
        part = F.pad(x[index], (4, 4, 4, 4), mode="reflect")
        shifts = torch.randint(0, 9, (len(index), 2), generator=generator)
        part = torch.stack([p[:, a : a + SIDE, b : b + SIDE] for p, (a, b) in zip(part, shifts.tolist(), strict=True)])
        flip = torch.rand(len(index), generator=generator) < 0.5
        part[flip] = part[flip].flip(3)
        optimiser.zero_grad()
        F.cross_entropy(model(part), y[index]).backward()
        optimiser.step()
        schedule.step()
    return model.eval()


def predict_scratch(model, images):
    logits = apply(model, images)
    e = np.exp(logits - logits.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def fit_probe(x, y, penalties=(1e4, 1e3, 1e2, 1e1, 1.0, 0.1)):
    """Logistic regression on fixed features, its penalty (`alpha`, the inverse of the usual `C`) chosen by
    cross-validation on the labelled images only."""
    folds = StratifiedKFold(min(5, int(np.bincount(y).min())), shuffle=True, random_state=0)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    return GridSearchCV(model, {"logisticregression__alpha": list(penalties)}, cv=folds, scoring="neg_log_loss").fit(
        x, y
    )


def pixels(images, side=16):
    return shrink(images, side).reshape(len(images), -1).astype(np.float32)


def score(labels, probabilities):
    """Macro one-against-rest AUROC and balanced accuracy."""
    classes = probabilities.shape[1]
    auroc = (
        roc_auc_score(labels, probabilities[:, 1])
        if classes == 2
        else roc_auc_score(labels, probabilities, multi_class="ovr", average="macro", labels=list(range(classes)))
    )
    return {"auroc": float(auroc), "balanced_accuracy": float(balanced_accuracy_score(labels, probabilities.argmax(1)))}


def one_run(spec, folder, report=print):
    """One method on one task with one draw of labels, kept as JSON. `spec`: dataset, method (scratch, probe or
    pixels), per_class (a number, or "all" for the whole pool) and seed."""
    folder = Path(folder)
    path = folder / "runs" / f"{spec['dataset']}-{spec['method']}-{spec['per_class']}-seed{spec['seed']}.json"
    if path.exists():
        return json.loads(path.read_text())
    path.parent.mkdir(exist_ok=True)
    data = prepare(folder, spec["dataset"], report)
    y, test_y = data["pool_labels"], data["test_labels"]
    classes = int(y.max()) + 1
    index = np.arange(len(y)) if spec["per_class"] == "all" else draw(y, spec["per_class"], spec["seed"])
    began = time.time()
    if spec["method"] == "scratch":
        model = train_scratch(data["pool_small"][index], y[index], classes, seed=spec["seed"])
        probabilities = predict_scratch(model, data["test_small"])
    elif spec["method"] == "probe":
        probabilities = fit_probe(data["pool_features"][index], y[index]).predict_proba(data["test_features"])
    elif spec["method"] == "pixels":
        probabilities = fit_probe(pixels(data["pool_small"][index]), y[index]).predict_proba(pixels(data["test_small"]))
    else:
        raise ValueError(spec["method"])
    result = {**spec, "labelled": len(index), **score(test_y, probabilities), "seconds": time.time() - began}
    path.write_text(json.dumps(result))
    report(f"{spec} {result['labelled']} labels: AUROC {result['auroc']:.3f}, {result['seconds']:.0f} s")
    return result
