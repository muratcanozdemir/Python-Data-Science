import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from pyds.language import distill as d

SIZE = d.VOCABULARY + 1


def test_vocabulary_map_names_the_commonest_and_pools_the_rest():
    tokens = np.array([7] * 50 + [3] * 20 + [9] * 5 + [4], np.uint16)
    mapping = d.vocabulary_map(tokens, size=2, universe=12)
    assert mapping[7] == 0 and mapping[3] == 1  # most common first
    assert mapping[9] == 2 and mapping[4] == 2 and mapping[0] == 2  # everything else is "other"


def test_windows_share_one_token_and_drop_the_ragged_end():
    windows = d.windows_of(np.arange(10), context=4)
    assert windows.tolist() == [[0, 1, 2, 3, 4], [4, 5, 6, 7, 8]]


def test_soft_loss_with_a_certain_teacher_is_the_ordinary_loss():
    logits = torch.randn(2, 3, 6)
    truth = torch.randint(0, 6, (2, 3))
    index = torch.cat([truth[..., None], torch.zeros(2, 3, 1, dtype=torch.long)], -1)
    prob = torch.cat([torch.ones(2, 3, 1), torch.zeros(2, 3, 1)], -1)
    assert d.soft_loss(logits, index, prob).item() == pytest.approx(
        F.cross_entropy(logits.flatten(0, 1), truth.flatten()).item(), rel=1e-5
    )


def test_soft_loss_is_smallest_when_the_student_says_what_the_teacher_says():
    prob = torch.tensor([[[0.6, 0.3]]])  # and 0.1 left over for everything else
    index = torch.tensor([[[0, 1]]])
    right = torch.log(torch.tensor([[[0.6, 0.3, 0.05, 0.05]]]))
    wrong = torch.log(torch.tensor([[[0.1, 0.1, 0.4, 0.4]]]))
    assert d.soft_loss(right, index, prob) < d.soft_loss(wrong, index, prob)


def test_trigram_is_a_distribution_and_learns_a_repeating_pattern():
    pattern = np.tile(np.array([0, 1, 2, 3]), 200)
    model = d.Trigram(pattern, size=6)
    for u, v in [(0, 1), (1, 2), (3, 0)]:
        assert sum(model.probability(u, v, w) for w in range(6)) == pytest.approx(1.0, abs=1e-9)
    assert model.probability(0, 1, 2) > 0.9
    assert model.probability(0, 1, 5) < 0.05
    mapping = np.arange(6)
    assert model.bits(pattern[None, :40], mapping) < 0.5


def tiny_teacher(size):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Embedding(size, size)

        def forward(self, ids):
            return SimpleNamespace(logits=self.table(ids))

    return Model().eval()


def test_the_teacher_is_asked_once_and_resumes(tmp_path):
    rng = np.random.default_rng(0)
    mapping = np.minimum(np.arange(60), d.VOCABULARY).astype(np.uint16)
    windows = rng.integers(0, 60, (5, 9)).astype(np.uint16)
    model = tiny_teacher(60)
    first = d.ask_teacher("pythia-70m", windows, mapping, tmp_path, model=model, top=4, batch=2)
    assert first["index"].shape == (5, 8, 4)
    assert np.all(np.asarray(first["prob"], np.float32).sum(-1) <= 1.0 + 1e-2)
    bits = d.teacher_bits(first)
    assert 0 < bits < math.log2(60) + 1  # a random table is no better than a little worse than guessing
    again = d.ask_teacher("pythia-70m", windows, mapping, tmp_path, model=None, top=4, batch=2)  # nothing to redo
    assert np.array_equal(again["index"], first["index"])


def test_training_lowers_the_validation_score_and_a_teacher_can_be_used():
    rng = np.random.default_rng(0)
    tokens = np.tile(np.arange(20, dtype=np.uint16), 400)
    mapping = np.minimum(np.arange(30), d.VOCABULARY).astype(np.uint16)
    windows = d.windows_of(tokens, context=d.CONTEXT)
    valid = windows[:4]
    model = d.student(32, 1)
    before = d.score(model, valid, mapping)
    index = rng.integers(0, 20, (len(windows), d.CONTEXT, 3)).astype(np.uint16)
    answers = {"index": index, "prob": np.full(index.shape, 0.3, np.float16)}
    history = d.train(model, windows, mapping, valid, steps=30, batch=4, rate=3e-3, seed=0, answers=answers, every=15)
    assert history[-1]["valid"] < before
    assert d.weights(model) > 0


def test_a_run_is_written_once_and_not_repeated(tmp_path):
    tokens = np.tile(np.arange(20, dtype=np.uint16), 300)
    mapping = np.minimum(np.arange(30), d.VOCABULARY).astype(np.uint16)
    windows = d.windows_of(tokens, context=d.CONTEXT)
    spec = {
        "tokens": 3 * d.CONTEXT,
        "seed": 0,
        "rate": 3e-3,
        "steps": 4,
        "batch": 2,
        "width": 16,
        "layers": 1,
        "every": 2,
    }
    first = d.one_run(spec, tmp_path, windows, mapping, windows[:2], windows[2:4])
    assert (tmp_path / f"{d.run_key(spec)}.json").exists()
    assert first["weights"] > 0 and first["test_bits"] > 0
    assert d.one_run(spec, tmp_path, None, None, None, None) == first  # read back, nothing trained
