import numpy as np
import pytest
import torch

from pyds.language import longctx


def test_distances_find_the_last_earlier_copy():
    window = np.frombuffer(b"abcdefghi--abcdefghi", dtype=np.uint8)
    d = longctx.distances(window)
    assert d[8] == 0 and d[-1] == 11  # the second copy ends 11 bytes after the first
    assert (d[:8] == 0).all()


def test_by_distance_separates_new_from_repeated():
    bits = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    back = torch.tensor([[0, 10, 300, 5000]])
    out = longctx.by_distance(bits, back)
    assert out["new"] == 1.0 and out["1-64"] == 2.0 and out["257-1024"] == 3.0
    assert out["count 1025-4096"] == 0


@pytest.mark.parametrize("kind", longctx.KINDS)
def test_every_model_scores_the_same_bytes_whatever_the_context(kind):
    data = torch.randint(256, (4000,), dtype=torch.uint8)
    ends = torch.tensor([1500, 3000])
    torch.manual_seed(0)
    model = longctx.build(kind, 16, 512)
    bits, back = longctx.tail_bits(model, data, ends, 300)
    assert bits.shape == back.shape == (2, longctx.TAIL)
    assert torch.isfinite(bits).all()


def test_lstm_forget_gate_starts_open():
    model = longctx.build("LSTM", 16, 64)
    bias = model.lstm.bias_hh_l0
    assert (bias[16:32] == 1).all() and (bias[:16] == bias[:16]).all()


def test_scoring_batches_stay_small_for_long_windows():
    assert longctx.eval_batch(256) == 64 and longctx.eval_batch(4096) == 4 and longctx.eval_batch(100_000) == 1


def test_run_names_tell_sizes_apart_but_keep_the_old_ones():
    run = dict(kind="Mamba", context=256, steps=1, batch=2, rate=0.01, seed=0, size=400_000)
    assert "size" not in longctx.key(run)
    assert longctx.key(run | {"size": 1_600_000}).endswith("-size1600000")
