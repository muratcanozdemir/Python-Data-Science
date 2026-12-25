"""Predicting a molecule's properties: fingerprints and trees, a graph network, and a pretrained chemistry model.

The tasks are six of the 22 in the ADMET benchmark group of the Therapeutics Data Commons (Huang and others,
"Therapeutics Data Commons: machine learning datasets and tasks for drug discovery and development", NeurIPS
Datasets and Benchmarks, 2021): how well a molecule crosses the gut wall (Caco-2), how fatty it is, how well it
dissolves, whether it crosses the blood-brain barrier, whether it blocks the hERG heart channel, and whether it
causes mutations (Ames). The group's test molecules are chosen by scaffold, so they are built around ring systems the
training molecules do not contain. The pretrained model is MoLFormer-XL (Ross and others, "Large-scale chemical
language representations capture molecular structure and properties", Nature Machine Intelligence, 2022;
Apache-2.0), trained on a billion molecules written as SMILES strings.
"""

import copy
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn

DATASET, DATASET_REVISION = "bisectgroup/TDC_ADMET", "967ac3ace2d1bb99b60f0062bf75b20a8a8d5674"
MOLFORMER = ("ibm-research/MoLFormer-XL-both-10pct", "361063d0ad524ef77cf39b08469f6be770dc550f")
TASKS = {  # name: kind
    "caco2_wang": "regression",
    "lipophilicity_astrazeneca": "regression",
    "solubility_aqsoldb": "regression",
    "bbb_martins": "classification",
    "herg": "classification",
    "ames": "classification",
}
METRIC = {"regression": "MAE", "classification": "AUROC"}
ELEMENTS = ("C", "N", "O", "S", "F", "Cl", "Br", "I", "P")
ATOM_SIZE, BOND_SIZE = 30, 6


# --- Data -----------------------------------------------------------------------------


def load_task(name):
    """(train+validation molecules, their values), (test molecules, their values), as SMILES strings and floats.

    A molecule that RDKit cannot read is dropped (two test molecules of the solubility task have an impossible valence).
    """
    from huggingface_hub import hf_hub_download
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    out = []
    for split in ("train_val", "test"):
        path = hf_hub_download(
            DATASET, f"admet_group/{name}/{split}.csv", repo_type="dataset", revision=DATASET_REVISION
        )
        table = pd.read_csv(path)
        table = table[[Chem.MolFromSmiles(s) is not None for s in table.Drug]]
        out.append((table.Drug.tolist(), table.Y.to_numpy(np.float64)))
    return out[0], out[1]


def scaffold_split(smiles, seed, share=0.2):
    """Indices of (train, validation): whole scaffolds, in a random order, go to validation until it holds `share`."""
    from rdkit.Chem.Scaffolds import MurckoScaffold

    groups = {}
    for i, s in enumerate(smiles):
        groups.setdefault(MurckoScaffold.MurckoScaffoldSmiles(smiles=s, includeChirality=False), []).append(i)
    order = np.random.default_rng(seed).permutation(len(groups))
    keys = list(groups)
    valid = []
    for k in order:
        if len(valid) >= share * len(smiles):
            break
        valid += groups[keys[k]]
    chosen = set(valid)
    return np.array([i for i in range(len(smiles)) if i not in chosen]), np.array(sorted(valid))


def score(kind, truth, prediction):
    """MAE for a regression (lower is better), area under the ROC curve for a classification (higher is better)."""
    return float(mean_absolute_error(truth, prediction) if kind == "regression" else roc_auc_score(truth, prediction))


# --- Fingerprints and descriptors -----------------------------------------------------


def morgan_counts(smiles, radius=2, bits=2048):
    """How often each hashed neighbourhood of radius up to `radius` appears in each molecule (ECFP4 counts)."""
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits)
    return np.stack([generator.GetCountFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in smiles]).astype(np.float32)


def descriptors(smiles):
    """RDKit's two-dimensional descriptors (weight, polar surface, counts of groups and so on), made finite."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    rows = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        rows.append([f(mol) for _, f in Descriptors.descList])
    x = np.nan_to_num(np.array(rows, np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(x, -1e6, 1e6).astype(np.float32)


def fit_trees(kind, x_train, y_train, x_valid, y_valid, seed, rounds=400):
    """Gradient-boosted trees; the number of rounds is the one that scores best on the validation molecules."""
    if kind == "regression":
        model = HistGradientBoostingRegressor(max_iter=rounds, learning_rate=0.05, random_state=seed).fit(
            x_train, y_train
        )
        staged = [score(kind, y_valid, p) for p in model.staged_predict(x_valid)]
        best = int(np.argmin(staged)) + 1
        return lambda x: list(model.staged_predict(x))[best - 1], staged[best - 1]
    model = HistGradientBoostingClassifier(max_iter=rounds, learning_rate=0.05, random_state=seed).fit(x_train, y_train)
    staged = [score(kind, y_valid, p[:, 1]) for p in model.staged_predict_proba(x_valid)]
    best = int(np.argmax(staged)) + 1
    return lambda x: list(model.staged_predict_proba(x))[best - 1][:, 1], staged[best - 1]


# --- A graph network ------------------------------------------------------------------


def graph_of(smiles):
    """Atoms as rows of features, and each bond as two directed edges with their own features."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    hybrids = (Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3)
    atoms = np.zeros((mol.GetNumAtoms(), ATOM_SIZE), np.float32)
    for a in mol.GetAtoms():
        row = atoms[a.GetIdx()]
        symbol = a.GetSymbol()
        row[ELEMENTS.index(symbol) if symbol in ELEMENTS else len(ELEMENTS)] = 1
        row[10 + min(a.GetDegree(), 5)] = 1
        row[16 + {-1: 0, 0: 1, 1: 2}.get(a.GetFormalCharge(), 1)] = 1
        row[19 + (hybrids.index(a.GetHybridization()) if a.GetHybridization() in hybrids else 3)] = 1
        row[23] = a.GetIsAromatic()
        row[24 + min(a.GetTotalNumHs(), 4)] = 1
        row[29] = a.IsInRing()
    kinds = (Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC)
    edges, features = [], []
    for b in mol.GetBonds():
        feature = np.zeros(BOND_SIZE, np.float32)
        feature[kinds.index(b.GetBondType()) if b.GetBondType() in kinds else 0] = 1
        feature[4], feature[5] = b.GetIsConjugated(), b.IsInRing()
        for i, j in ((b.GetBeginAtomIdx(), b.GetEndAtomIdx()), (b.GetEndAtomIdx(), b.GetBeginAtomIdx())):
            edges.append((i, j))
            features.append(feature)
    return atoms, np.array(edges, np.int64).reshape(-1, 2), np.array(features, np.float32).reshape(-1, BOND_SIZE)


def collate(graphs):
    """Stack graphs into one big disconnected graph, with the index of the molecule each atom belongs to."""
    offset, atoms, edges, bonds, owner = 0, [], [], [], []
    for k, (a, e, b) in enumerate(graphs):
        atoms.append(a)
        edges.append(e + offset)
        bonds.append(b)
        owner.append(np.full(len(a), k))
        offset += len(a)
    return (
        torch.from_numpy(np.concatenate(atoms)),
        torch.from_numpy(np.concatenate(edges)).T,
        torch.from_numpy(np.concatenate(bonds)),
        torch.from_numpy(np.concatenate(owner)),
        len(graphs),
    )


class GraphNet(nn.Module):
    """Message passing: each atom adds up what its neighbours say (through the bond between them), then updates."""

    def __init__(self, width=128, layers=4, dropout=0.1):
        super().__init__()
        self.start = nn.Linear(ATOM_SIZE, width)
        self.bond = nn.ModuleList(nn.Linear(BOND_SIZE, width) for _ in range(layers))
        self.update = nn.ModuleList(
            nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width)) for _ in range(layers)
        )
        self.norm = nn.ModuleList(nn.LayerNorm(width) for _ in range(layers))
        self.drop = nn.Dropout(dropout)
        self.out = nn.Sequential(nn.Linear(2 * width, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, batch):
        atoms, edges, bonds, owner, count = batch
        h = self.start(atoms)
        for bond, update, norm in zip(self.bond, self.update, self.norm, strict=True):
            message = F.relu(h[edges[0]] + bond(bonds))
            summed = torch.zeros_like(h).index_add_(0, edges[1], message)
            h = norm(h + self.drop(update(h + summed)))
        total = torch.zeros(count, h.shape[1]).index_add_(0, owner, h)
        mean = total / torch.bincount(owner, minlength=count).clamp(min=1)[:, None]
        return self.out(torch.cat([total / 30.0, mean], dim=1))[:, 0]


# --- Training any network on molecules ------------------------------------------------


def predict(model, inputs, make_batch, batch=128):
    model.eval()
    out = []
    with torch.inference_mode():
        for start in range(0, len(inputs), batch):
            out.append(model(make_batch(inputs[start : start + batch])))
    return torch.cat(out).numpy()


def train(model, kind, inputs, y, valid_inputs, valid_y, make_batch, *, epochs, rate, batch=32, seed=0, report=None):
    """Train for a fixed number of epochs; keep the weights that scored best on the validation molecules.

    A regression is learned on standardised values; the function returned maps inputs to predictions in the
    original units (a regression) or probabilities (a classification).
    """
    torch.manual_seed(seed)
    draw = np.random.default_rng(seed)
    centre, spread = (y.mean(), y.std() + 1e-9) if kind == "regression" else (0.0, 1.0)
    target = torch.from_numpy(((y - centre) / spread).astype(np.float32))
    optimiser = torch.optim.AdamW(model.parameters(), rate, weight_decay=0.01)
    steps = epochs * math.ceil(len(inputs) / batch)
    warm = max(1, steps // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser,
        lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))),
    )
    loss_of = F.mse_loss if kind == "regression" else F.binary_cross_entropy_with_logits

    def predictions(items):
        raw = predict(model, items, make_batch)
        return raw * spread + centre if kind == "regression" else 1 / (1 + np.exp(-raw))

    best, kept, started = None, None, time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        order = draw.permutation(len(inputs))
        for start in range(0, len(order), batch):
            pick = order[start : start + batch]
            loss = loss_of(model(make_batch([inputs[i] for i in pick])), target[pick])
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            schedule.step()
        value = score(kind, valid_y, predictions(valid_inputs))
        if best is None or (value < best if kind == "regression" else value > best):
            best, kept = value, copy.deepcopy(model.state_dict())
        if report:
            report(epoch, epochs, value, time.perf_counter() - started)
    model.load_state_dict(kept)
    return predictions, best


# --- MoLFormer ------------------------------------------------------------------------


def load_molformer():
    """Tokeniser and model. The modelling code ships with the weights, so it is fetched at a pinned commit."""
    from transformers import AutoModel, AutoTokenizer

    repository, revision = MOLFORMER
    tokeniser = AutoTokenizer.from_pretrained(repository, revision=revision, trust_remote_code=True)
    model = AutoModel.from_pretrained(repository, revision=revision, deterministic_eval=True, trust_remote_code=True)
    return tokeniser, model


def pooled(model, tokeniser, smiles):
    """One vector per molecule: the average of the model's output over the molecule's tokens."""
    batch = tokeniser(smiles, padding=True, return_tensors="pt", truncation=True, max_length=200)
    hidden = model(**batch).last_hidden_state
    mask = batch["attention_mask"][..., None].float()
    return (hidden * mask).sum(1) / mask.sum(1)


@torch.inference_mode()
def molformer_embeddings(smiles, path, batch=32, report=None):
    """MoLFormer's vectors for `smiles`, kept at `path` once made (short molecules together, so little is padded)."""
    path = Path(path)
    if path.exists():
        return np.load(path)
    tokeniser, model = load_molformer()
    model.eval()
    order = np.argsort([len(s) for s in smiles])
    out = np.zeros((len(smiles), model.config.hidden_size), np.float32)
    started = time.perf_counter()
    for start in range(0, len(order), batch):
        pick = order[start : start + batch]
        out[pick] = pooled(model, tokeniser, [smiles[i] for i in pick]).numpy()
        if report:
            report(start + len(pick), len(smiles), time.perf_counter() - started)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, out)
    return out


class MolformerRegressor(nn.Module):
    """MoLFormer with a new layer on its averaged output, all of it trained."""

    def __init__(self, model, tokeniser, dropout=0.1):
        super().__init__()
        self.model, self.tokeniser = model, tokeniser
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(model.config.hidden_size, 1)

    def forward(self, smiles):
        return self.out(self.drop(pooled(self.model, self.tokeniser, smiles)))[:, 0]


def probe(kind, x_train, y_train, x_valid, y_valid):
    """Ridge regression or logistic regression on vectors, the strength chosen on the validation molecules."""
    scaler = StandardScaler().fit(x_train)
    a, b = scaler.transform(x_train), scaler.transform(x_valid)
    best = None
    for strength in (1.0, 10.0, 100.0, 1000.0, 10000.0):
        if kind == "regression":
            model = Ridge(alpha=strength).fit(a, y_train)
            value, predict_fn = score(kind, y_valid, model.predict(b)), model.predict
        else:
            model = LogisticRegression(C=1.0 / strength, max_iter=2000).fit(a, y_train)
            value, predict_fn = (
                score(kind, y_valid, model.predict_proba(b)[:, 1]),
                lambda z, m=model: m.predict_proba(z)[:, 1],
            )
        better = best is None or (value < best[0] if kind == "regression" else value > best[0])
        if better:
            best = (value, predict_fn)
    return (lambda x: best[1](scaler.transform(x))), best[0]


# --- One run --------------------------------------------------------------------------


def run_key(spec):
    return "{task}-{method}-seed{seed}-rate{rate:g}-epochs{epochs}".format(**spec)


def one_run(spec, folder, data, embeddings=None, tuned=None, report=None):
    """Fit one method on one task with one split of the training molecules, score the test molecules, write a file.

    `data` is ((train+validation molecules, values), (test molecules, values)). `embeddings` is MoLFormer's vectors
    for the train+validation and then the test molecules; `tuned` gives a new (tokeniser, model) each time it is
    called. A run already written is not repeated.
    """
    import json

    path = Path(folder) / f"{run_key(spec)}.json"
    if path.exists():
        return json.loads(path.read_text())
    Path(folder).mkdir(parents=True, exist_ok=True)
    kind = TASKS[spec["task"]] if spec["task"] in TASKS else spec.get("kind", "regression")
    (smiles, y), (test_smiles, test_y) = data
    train_i, valid_i = scaffold_split(smiles, spec["seed"])
    started, method = time.perf_counter(), spec["method"]
    pick = lambda items, index: [items[i] for i in index]  # noqa: E731
    if method == "mean":
        guess = float(y[train_i].mean())
        predictions, valid = (
            (lambda _: np.full(len(test_y), guess)),
            score(kind, y[valid_i], np.full(len(valid_i), guess)),
        )
        weights = None
    elif method in ("fingerprints", "descriptors"):
        make = morgan_counts if method == "fingerprints" else descriptors
        x, x_test = make(smiles), make(test_smiles)
        predictions, valid = fit_trees(kind, x[train_i], y[train_i], x[valid_i], y[valid_i], spec["seed"])
        predictions, weights = (lambda _, f=predictions: f(x_test)), None
    elif method == "molformer-frozen":
        x, x_test = embeddings
        predictions, valid = probe(kind, x[train_i], y[train_i], x[valid_i], y[valid_i])
        predictions, weights = (lambda _, f=predictions: f(x_test)), None
    else:
        torch.manual_seed(spec["seed"])
        if method == "graph":
            graphs = [graph_of(s) for s in smiles]
            network, make_batch = GraphNet(), collate
            inputs, valid_inputs, test_inputs = (
                pick(graphs, train_i),
                pick(graphs, valid_i),
                [graph_of(s) for s in test_smiles],
            )
        else:
            tokeniser, model = tuned()
            network, make_batch = MolformerRegressor(model, tokeniser), (lambda items: items)
            inputs, valid_inputs, test_inputs = pick(smiles, train_i), pick(smiles, valid_i), test_smiles
        fitted, valid = train(
            network,
            kind,
            inputs,
            y[train_i],
            valid_inputs,
            y[valid_i],
            make_batch,
            epochs=spec["epochs"],
            rate=spec["rate"],
            seed=spec["seed"],
            report=report,
        )
        predictions, weights = (lambda _, f=fitted: f(test_inputs)), sum(p.numel() for p in network.parameters())
    result = {
        **spec,
        "kind": kind,
        "test": score(kind, test_y, predictions(None)),
        "valid": float(valid),
        "weights": weights,
        "seconds": time.perf_counter() - started,
    }
    path.write_text(json.dumps(result))
    return result
