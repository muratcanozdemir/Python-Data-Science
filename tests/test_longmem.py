import pytest
import torch

from pyds.language import longmem


def test_questions_have_one_right_answer_hidden_earlier():
    ids, where, answers = longmem.make_batch(64, 80, pairs=4, questions=4, generator=torch.Generator().manual_seed(0))
    assert ids.shape == (64, 80)
    for row, answer_row in zip(ids, answers, strict=True):
        head = row[: 80 - 12]
        for position, answer in zip(where, answer_row, strict=True):
            key = row[position].item()
            places = (head[0::2] == key).nonzero().flatten() * 2
            assert len(places) == 1  # keys are distinct, so the answer is unambiguous
            assert head[places[0] + 1] == answer == row[position + 1]


def test_too_short_a_sequence_is_refused():
    with pytest.raises(ValueError):
        longmem.make_batch(2, 16, pairs=4, questions=4)


@pytest.mark.parametrize("length", [1, 31, 32, 33, 100])
def test_fast_scan_matches_the_step_by_step_one(length):
    torch.manual_seed(0)
    decay = -torch.rand(2, length, 3, 4) * 3
    drive = torch.randn(2, length, 3, 4)
    assert torch.allclose(longmem.scan(decay, drive), longmem.scan_slowly(decay, drive), atol=1e-5)


@pytest.mark.parametrize("kind", longmem.KINDS)
def test_no_position_sees_the_future(kind):
    torch.manual_seed(0)
    model = longmem.build(kind, 16, 40).eval()
    ids = torch.randint(longmem.VOCABULARY, (1, 40))
    changed = ids.clone()
    changed[0, 30] = (ids[0, 30] + 1) % longmem.VOCABULARY
    assert torch.allclose(model(ids)[0][:, :30], model(changed)[0][:, :30], atol=1e-5)


@pytest.mark.parametrize("kind", longmem.KINDS)
def test_a_few_steps_run_and_gradients_reach_every_weight(kind):
    model, history = longmem.train(kind, 16, 48, steps=2, rate=1e-3, batch_tokens=256, every=1)
    assert len(history) == 2
    model.zero_grad()
    ids, where, answers = longmem.make_batch(8, 48)
    longmem.torch.nn.functional.cross_entropy(
        model(ids)[0][:, where, 16:32].reshape(-1, 16), (answers - 16).reshape(-1)
    ).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_memory_grows_with_length_only_for_the_transformer():
    sizes = {k: [longmem.memory_floats(k, 32, n) for n in (100, 1000)] for k in longmem.KINDS}
    assert sizes["LSTM"][0] == sizes["LSTM"][1]
    assert sizes["Mamba"][0] == sizes["Mamba"][1]
    assert sizes["Transformer"][1] == 10 * sizes["Transformer"][0]
