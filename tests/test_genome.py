from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from pyds.signals import genome as g


def planted(count=200, length=40, seed=0):
    """Random letters, and in the sequences of class 1 a fixed word of six letters somewhere inside."""
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, 4, (count, length)).astype(np.uint8)
    labels = (np.arange(count) % 2).astype(np.int64)
    for row in np.flatnonzero(labels):
        start = rng.integers(0, length - 6)
        codes[row, start : start + 6] = [0, 1, 2, 3, 0, 1]
    return codes, labels


def test_encode_codes_letters_and_pads_short_sequences():
    codes = g.encode(["ACGT", "acNg", "AC"], length=5)
    assert codes.tolist() == [[0, 1, 2, 3, g.PAD], [0, 1, 4, 2, g.PAD], [0, 1, g.PAD, g.PAD, g.PAD]]


def test_encode_cuts_long_sequences():
    assert g.encode(["ACGTACGT"], length=3).tolist() == [[0, 1, 2]]


def test_word_counts_are_shares_and_skip_unknown_letters():
    codes = np.array([[0, 0, 0, 0, 4, 1]], np.uint8)
    one = g.word_counts(codes, 1)[0]
    assert np.allclose(one[:2], [0.8, 0.2]) and np.isclose(one.sum(), 1.0)  # the N is not counted
    two = g.word_counts(codes, 2)[0]
    assert np.isclose(two[0], 1.0)  # three AA; the two words that touch the N are dropped


def test_subsample_is_repeatable_and_keeps_pairs_together():
    codes, labels = planted()
    a = g.subsample(codes, labels, 50, seed=3)
    b = g.subsample(codes, labels, 50, seed=3)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert len(a[0]) == 50 and not np.array_equal(a[0], g.subsample(codes, labels, 50, seed=4)[0])


def test_logistic_regression_on_words_finds_a_planted_word():
    codes, labels = planted(600)
    predict = g.fit_words(codes[:400], labels[:400], sizes=(3, 4, 5, 6), strength=1.0)
    assert g.scores(labels[400:], predict(codes[400:]))["auroc"] > 0.9


def test_convnet_learns_a_planted_word_and_keeps_its_best_epoch():
    codes, labels = planted(400)
    torch.manual_seed(0)
    net = g.ConvNet(filters=8)
    best = g.train(net, codes[:300], labels[:300], (codes[300:], labels[300:]), epochs=8, rate=5e-3, batch=32)
    assert best > 0.9
    assert g.scores(labels[300:], g.predict(net, codes[300:]))["auroc"] > 0.9


class FakeBackbone(nn.Module):
    """Stands in for HyenaDNA: an embedding of the letters, in the same call shape (ids -> (hidden,))."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(12, config.d_model)

    def forward(self, ids):
        return (self.embed(ids),)


def fake_hyena():
    return FakeBackbone(SimpleNamespace(d_model=8))


def test_hyena_classifier_averages_over_real_letters_only():
    model = g.HyenaClassifier(fake_hyena()).eval()
    codes = torch.tensor([[0, 1, g.PAD, g.PAD], [0, 1, 2, 3]], dtype=torch.uint8)
    one = model.features(codes[:1])
    assert torch.allclose(one[0], model.features(torch.tensor([[0, 1]], dtype=torch.uint8))[0], atol=1e-6)
    assert model(codes).shape == (2, 2)


def test_every_method_runs_is_written_once_and_is_not_repeated(tmp_path):
    codes, labels = planted(240)
    data = (codes[:160], labels[:160], codes[160:], labels[160:])
    for method in ("words", "conv", "hyena", "hyena-random", "frozen"):
        spec = {"task": "toy", "method": method, "n": 120, "seed": 0, "rate": 5e-3, "epochs": 2}
        first = g.one_run(spec, tmp_path, data, fake_hyena)
        assert 0 <= first["accuracy"] <= 1 and 0 <= first["auroc"] <= 1
        assert g.one_run(spec, tmp_path, None, None) == first  # read back, nothing trained
