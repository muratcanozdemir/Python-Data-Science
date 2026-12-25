from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from pyds.tables import molecules as m

RINGS = ["c1ccccc1", "C1CCCCC1", "c1ccncc1", "C1CCOC1", "c1ccsc1"]
GROUPS = ["", "C", "O", "N", "CC", "OC", "C(=O)O", "Cl"]
SMILES = [ring + group for ring in RINGS for group in GROUPS]


def hetero(smiles):
    """The number of nitrogen, oxygen and sulphur atoms (a property a graph can count)."""
    return np.array([sum(s.lower().count(c) for c in "nos") for s in smiles], np.float64)


def test_scaffold_split_keeps_whole_scaffolds_together_and_is_repeatable():
    from rdkit.Chem.Scaffolds import MurckoScaffold

    train, valid = m.scaffold_split(SMILES, seed=1, share=0.25)
    scaffold = lambda i: MurckoScaffold.MurckoScaffoldSmiles(smiles=SMILES[i])  # noqa: E731
    assert not {scaffold(i) for i in train} & {scaffold(i) for i in valid}
    assert len(train) + len(valid) == len(SMILES) and len(valid) >= 0.25 * len(SMILES)
    again = m.scaffold_split(SMILES, seed=1, share=0.25)
    assert np.array_equal(train, again[0]) and np.array_equal(valid, again[1])
    assert not np.array_equal(valid, m.scaffold_split(SMILES, seed=2, share=0.25)[1])


def test_fingerprints_and_descriptors_have_one_row_per_molecule():
    counts = m.morgan_counts(["CCO", "c1ccccc1"], bits=64)
    assert counts.shape == (2, 64) and counts.sum() > 0
    assert m.morgan_counts(["CCO"], bits=64).tolist() == counts[:1].tolist()
    d = m.descriptors(["CCO", "c1ccccc1"])
    assert d.shape[0] == 2 and np.isfinite(d).all() and d.shape[1] > 100


def test_a_graph_has_an_atom_per_row_and_two_edges_per_bond():
    atoms, edges, bonds = m.graph_of("CCO")
    assert atoms.shape == (3, m.ATOM_SIZE) and edges.shape == (4, 2) and bonds.shape == (4, m.BOND_SIZE)
    assert atoms[2, 2] == 1  # the oxygen is the third element in the list


def test_graph_network_learns_to_count_heteroatoms():
    graphs = [m.graph_of(s) for s in SMILES]
    y = hetero(SMILES)
    train, valid = m.scaffold_split(SMILES, seed=0, share=0.25)
    model = m.GraphNet(width=32, layers=2)
    fitted, best = m.train(
        model,
        "regression",
        [graphs[i] for i in train],
        y[train],
        [graphs[i] for i in valid],
        y[valid],
        m.collate,
        epochs=60,
        rate=3e-3,
        batch=8,
    )
    assert best < np.abs(y[valid] - y[train].mean()).mean()  # better than guessing the mean
    assert fitted([graphs[i] for i in valid]).shape == (len(valid),)


def test_trees_and_probe_find_a_simple_rule():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 5)).astype(np.float32)
    y = (x[:, 0] > 0).astype(float)
    f, auroc = m.fit_trees("classification", x[:150], y[:150], x[150:], y[150:], seed=0, rounds=30)
    assert auroc > 0.9 and f(x[150:]).shape == (50,)
    g, valid = m.probe("regression", x[:150], x[:150, 1] * 2, x[150:], x[150:, 1] * 2)
    assert valid < 0.1 and g(x[150:]).shape == (50,)


class FakeTokeniser:
    def __call__(self, smiles, padding=True, return_tensors="pt", truncation=True, max_length=200):
        width = max(len(s) for s in smiles)
        ids = torch.zeros(len(smiles), width, dtype=torch.long)
        mask = torch.zeros(len(smiles), width, dtype=torch.long)
        for row, s in enumerate(smiles):
            ids[row, : len(s)] = torch.tensor([ord(c) % 50 + 1 for c in s])
            mask[row, : len(s)] = 1
        return {"input_ids": ids, "attention_mask": mask}


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=8)
        self.embed = nn.Embedding(60, 8)

    def forward(self, input_ids, attention_mask=None):
        return SimpleNamespace(last_hidden_state=self.embed(input_ids))


def test_every_method_runs_is_written_once_and_is_not_repeated(tmp_path):
    y = hetero(SMILES)
    data = ((SMILES[:32], y[:32]), (SMILES[32:], y[32:]))
    vectors = np.random.default_rng(0).normal(size=(40, 8)).astype(np.float32)
    for method, epochs in (
        ("mean", 0),
        ("fingerprints", 0),
        ("descriptors", 0),
        ("molformer-frozen", 0),
        ("graph", 2),
        ("molformer-tuned", 2),
    ):
        spec = {"task": "toy", "kind": "regression", "method": method, "seed": 0, "rate": 1e-3, "epochs": epochs}
        first = m.one_run(spec, tmp_path, data, (vectors[:32], vectors[32:]), lambda: (FakeTokeniser(), FakeModel()))
        assert first["test"] >= 0 and first["kind"] == "regression"
        assert m.one_run(spec, tmp_path, None) == first  # read back, nothing trained
