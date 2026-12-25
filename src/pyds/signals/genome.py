"""Reading DNA: counting short words, a small convolutional network, and a pretrained DNA language model.

The tasks come from the curated copy of Genomic Benchmarks (Grešová, Martinek, Čechák, Šimeček and Alexiou, "Genomic
benchmarks: a collection of datasets for genomic sequence classification", BMC Genomic Data, 2023; the curated copy is
CC BY 4.0): is this stretch of the human genome a promoter, an enhancer, or open chromatin? The pretrained model is
HyenaDNA (Nguyen and others, "HyenaDNA: long-range genomic sequence modeling at single nucleotide resolution", 2023;
BSD-3-Clause), read one letter at a time.
"""

import copy
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn

DATASET, DATASET_REVISION = "genomic-benchmarks/genomic-benchmarks", "b34495fb23f26518c74eec4af66295c63331f3f1"
TASKS = ("human_nontata_promoters", "human_enhancers_cohn", "human_ocr_ensembl")
HYENA = {  # name: (repository, commit)
    "tiny": ("LongSafari/hyenadna-tiny-1k-seqlen-hf", "e8c1effa8673814e257e627d2e1eda9ea5a373f6"),
    "small": ("LongSafari/hyenadna-small-32k-seqlen-hf", "8fe770c78eb13fe33bf81501612faeddf4d6f331"),
}
LETTERS = "ACGTN"
LENGTH = 512  # letters read; longer sequences are cut, shorter ones padded
PAD = 5  # the code of a padding position (the letters are 0 to 4)
HYENA_OFFSET, HYENA_PAD = 7, 4  # HyenaDNA numbers its letters from 7, and pads with 4


def load_task(folder, name, split):
    """Sequences (as codes 0 to 4, padded with PAD to the longest, at most LENGTH) and 0/1 labels of one split."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(DATASET, f"v1/{name}/{name}_{split}.csv.gz", repo_type="dataset", revision=DATASET_REVISION)
    table = pd.read_csv(path)
    return encode(table.seq.tolist(), min(LENGTH, int(table.seq.str.len().max()))), table.label.to_numpy(np.int64)


def encode(sequences, length=LENGTH):
    """Letters to codes: A, C, G, T are 0 to 3, anything else (N) is 4, and the rest of a short sequence is PAD."""
    table = np.full(256, 4, np.uint8)
    for code, letter in enumerate("ACGT"):
        table[ord(letter)] = table[ord(letter.lower())] = code
    codes = np.full((len(sequences), length), PAD, np.uint8)
    for row, sequence in enumerate(sequences):
        raw = np.frombuffer(sequence[:length].encode("ascii"), np.uint8)
        codes[row, : len(raw)] = table[raw]
    return codes


def subsample(codes, labels, count, seed):
    """`count` sequences drawn at random, the same for every method given the seed."""
    pick = np.random.default_rng(seed).permutation(len(codes))[:count]
    return codes[pick], labels[pick]


# --- Counting words -------------------------------------------------------------------


def word_counts(codes, k):
    """How often each of the 4**k words of k letters starts in each sequence, as a share of its positions.

    A word that touches an N or a padding position is not counted.
    """
    count = codes.shape[1] - k + 1
    word = np.zeros((len(codes), count), np.int64)
    valid = np.ones((len(codes), count), bool)
    for offset in range(k):
        part = codes[:, offset : offset + count].astype(np.int64)
        valid &= part < 4
        word = word * 4 + np.minimum(part, 3)
    out = np.zeros((len(codes), 4**k), np.float32)
    rows = np.repeat(np.arange(len(codes)), count).reshape(len(codes), count)
    np.add.at(out, (rows[valid], word[valid]), 1.0)
    return out / np.maximum(valid.sum(1, keepdims=True), 1)


def word_features(codes, sizes=(1, 2, 3, 4, 5)):
    return np.hstack([word_counts(codes, k) for k in sizes])


def fit_words(train_codes, train_labels, sizes=(1, 2, 3, 4, 5), strength=0.05):
    """Logistic regression on word shares: returns a function from sequences to the probability of the 1 class."""
    scaler = StandardScaler().fit(word_features(train_codes, sizes))
    model = LogisticRegression(C=strength, max_iter=500).fit(
        scaler.transform(word_features(train_codes, sizes)), train_labels
    )
    return lambda codes: model.predict_proba(scaler.transform(word_features(codes, sizes)))[:, 1]


# --- A small convolutional network ----------------------------------------------------


class ConvNet(nn.Module):
    """Three convolutions over one-hot letters, then the strongest and the average response of each filter."""

    def __init__(self, filters=64, dropout=0.3):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(4, filters, 9, padding=4),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(filters, 2 * filters, 7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(2 * filters, 2 * filters, 5, padding=2),
            nn.ReLU(),
        )
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(4 * filters, 2)

    def forward(self, codes):
        one_hot = F.one_hot(codes.long().clamp(max=4), 5)  # N and padding come out as all zeros below
        letters = one_hot[..., :4].transpose(1, 2).float()
        x = self.layers(letters)
        return self.out(self.drop(torch.cat([x.amax(-1), x.mean(-1)], dim=1)))


# --- HyenaDNA -------------------------------------------------------------------------


def load_hyena(name="tiny"):
    """The pretrained backbone. Its modelling code ships with the weights, so it is fetched at a pinned commit."""
    from transformers import AutoModel

    repository, revision = HYENA[name]
    return AutoModel.from_pretrained(repository, revision=revision, trust_remote_code=True)


class HyenaClassifier(nn.Module):
    """HyenaDNA's backbone, the average of its output over the real letters, and a new layer that picks a class."""

    def __init__(self, backbone, dropout=0.1):
        super().__init__()
        self.backbone = backbone
        width = backbone.config.d_model
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(width, 2)

    def features(self, codes):
        real = codes < PAD
        ids = torch.where(real, codes.long() + HYENA_OFFSET, torch.full_like(codes, HYENA_PAD, dtype=torch.long))
        hidden = self.backbone(ids)[0]
        return (hidden * real[..., None]).sum(1) / real.sum(1, keepdim=True).clamp(min=1)

    def forward(self, codes):
        return self.out(self.drop(self.features(codes)))


# --- One training recipe for the two networks -----------------------------------------


@torch.inference_mode()
def predict(model, codes, batch=256):
    """The probability of class 1 for each sequence."""
    model.eval()
    out = []
    for start in range(0, len(codes), batch):
        logits = model(torch.from_numpy(codes[start : start + batch]))
        out.append(logits.softmax(-1)[:, 1])
    return torch.cat(out).numpy()


def train(model, codes, labels, valid, *, epochs, rate, batch=64, seed=0, report=None, parameters=None):
    """Train for a fixed number of epochs and keep the weights that scored best on the validation sequences.

    `valid` is a pair (codes, labels). The learning rate warms up over the first twentieth of the updates, then
    falls along a half cosine. `parameters` lets a caller train only part of the model.
    """
    torch.manual_seed(seed)
    draw = np.random.default_rng(seed)
    steps = epochs * math.ceil(len(codes) / batch)
    optimiser = torch.optim.AdamW(parameters if parameters is not None else model.parameters(), rate, weight_decay=0.01)
    warm = max(1, steps // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser,
        lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))),
    )
    best, kept, started = -1.0, None, time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        order = draw.permutation(len(codes))
        for start in range(0, len(order), batch):
            pick = order[start : start + batch]
            loss = F.cross_entropy(model(torch.from_numpy(codes[pick])), torch.from_numpy(labels[pick]))
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            schedule.step()
        score = roc_auc_score(valid[1], predict(model, valid[0]))
        if score > best or kept is None:
            best, kept = score, copy.deepcopy(model.state_dict())
        if report:
            report(epoch, epochs, score, time.perf_counter() - started)
    model.load_state_dict(kept)
    return best


def split_validation(codes, labels, share=0.15, seed=0):
    """Set a share of the training sequences aside to choose the best epoch."""
    order = np.random.default_rng(seed).permutation(len(codes))
    cut = int(len(codes) * (1 - share))
    return (codes[order[:cut]], labels[order[:cut]]), (codes[order[cut:]], labels[order[cut:]])


def scores(truth, probability):
    """Accuracy and area under the ROC curve."""
    return {"accuracy": float(((probability > 0.5) == truth).mean()), "auroc": float(roc_auc_score(truth, probability))}


@torch.inference_mode()
def frozen_features(backbone, codes, batch=128):
    """What the pretrained model makes of each sequence, averaged over its letters, with nothing trained."""
    model = HyenaClassifier(backbone).eval()
    return torch.cat(
        [model.features(torch.from_numpy(codes[i : i + batch])) for i in range(0, len(codes), batch)]
    ).numpy()


def run_key(spec):
    return "{task}-{method}-n{n}-seed{seed}-rate{rate:g}-epochs{epochs}".format(**spec)


def one_run(spec, folder, data, hyena=None, report=None):
    """Fit one method on `spec['n']` training sequences, score it on the test split, and write the result to a file.

    `data` is (train codes, train labels, test codes, test labels). A run already written is not repeated. `hyena`
    gives a fresh copy of the pretrained backbone each time it is called.
    """
    import json

    path = Path(folder) / f"{run_key(spec)}.json"
    if path.exists():
        return json.loads(path.read_text())
    Path(folder).mkdir(parents=True, exist_ok=True)
    train_codes, train_labels, test_codes, test_labels = data
    codes, labels = subsample(train_codes, train_labels, spec["n"], spec["seed"])
    started, method, valid = time.perf_counter(), spec["method"], None
    if method == "words":
        probability, weights = fit_words(codes, labels)(test_codes), None
    elif method == "frozen":
        (fit_codes, fit_labels), (check_codes, check_labels) = split_validation(codes, labels, seed=spec["seed"])
        backbone = hyena()
        fit_features, check_features = frozen_features(backbone, fit_codes), frozen_features(backbone, check_codes)
        cached = Path(folder) / f"frozen-{spec['task']}-test.npy"  # the backbone is fixed, so this is made once
        if not cached.exists():
            np.save(cached, frozen_features(backbone, test_codes))
        scaler = StandardScaler().fit(fit_features)
        model = LogisticRegression(C=spec.get("C", 0.1), max_iter=1000).fit(scaler.transform(fit_features), fit_labels)
        valid = float(roc_auc_score(check_labels, model.predict_proba(scaler.transform(check_features))[:, 1]))
        probability = model.predict_proba(scaler.transform(np.load(cached)))[:, 1]
        weights = None
    else:
        torch.manual_seed(spec["seed"])
        if method == "conv":
            network = ConvNet()
        else:
            backbone = hyena()
            if method == "hyena-random":  # same network, pretraining thrown away
                backbone = type(backbone)(backbone.config)
            network = HyenaClassifier(backbone)
        fit, check = split_validation(codes, labels, seed=spec["seed"])
        valid = train(network, *fit, check, epochs=spec["epochs"], rate=spec["rate"], seed=spec["seed"], report=report)
        probability, weights = predict(network, test_codes), sum(p.numel() for p in network.parameters())
    result = {
        **spec,
        **scores(test_labels, probability),
        "valid_auroc": valid,
        "weights": weights,
        "seconds": time.perf_counter() - started,
    }
    path.write_text(json.dumps(result))
    return result
