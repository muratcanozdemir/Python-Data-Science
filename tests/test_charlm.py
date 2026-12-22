import json
import zipfile

import numpy as np
import pytest
import torch

from pyds.language import charlm


def small(kind):
    torch.manual_seed(0)
    return charlm.build(kind, 16, 12).eval()


def test_rotation_keeps_lengths_and_dot_products_depend_on_distance_only():
    torch.manual_seed(0)
    a, b = torch.randn(1, 8), torch.randn(1, 8)

    def turned(x, position):
        return charlm.rotate(x, position)

    assert turned(a, 5).norm() == pytest.approx(a.norm().item(), rel=1e-5)
    near = (turned(a, 2) * turned(b, 5)).sum().item()
    far = (turned(a, 102) * turned(b, 105)).sum().item()
    assert near == pytest.approx(far, abs=1e-4)


@pytest.mark.parametrize("kind", charlm.KINDS)
def test_no_position_sees_the_future(kind):
    model = small(kind)
    ids = torch.randint(256, (1, 12))
    changed = ids.clone()
    changed[0, 8] = (ids[0, 8] + 1) % 256
    assert torch.allclose(model(ids)[0][:, :8], model(changed)[0][:, :8], atol=1e-5)


@pytest.mark.parametrize("kind", charlm.KINDS)
def test_one_character_at_a_time_matches_reading_the_window_at_once(kind):
    model = small(kind)
    ids = torch.randint(256, (2, 12))
    state, pieces = None, []
    for i in range(12):
        logits, state = model(ids[:, i : i + 1], state)
        pieces.append(logits)
    assert torch.allclose(torch.cat(pieces, 1), model(ids)[0], atol=1e-5)


def test_cache_holds_no_more_than_one_window():
    model = small("Transformer")
    state = None
    for i in range(30):
        _, state = model(torch.tensor([[i]]), state)
    keys, _, seen = state[0]
    assert keys.shape[2] == 11
    assert seen == 30


def test_cache_takes_one_character_at_a_time():
    model = small("Transformer")
    _, state = model(torch.tensor([[1, 2]]))
    with pytest.raises(ValueError, match="one character"):
        model(torch.tensor([[3, 4]]), state)


@pytest.mark.parametrize("kind", charlm.KINDS)
def test_generation_is_the_same_with_and_without_the_cache(kind):
    model = small(kind)
    prompt = b"hello"  # short enough that the window never slides
    cached = charlm.generate(model, prompt, 7, seed=3)
    assert cached.startswith(prompt)
    assert len(cached) == len(prompt) + 7
    assert cached == charlm.generate(model, prompt, 7, seed=3, cache=False)


@pytest.mark.parametrize("kind", charlm.KINDS)
def test_width_for_comes_close_to_the_target(kind):
    width = charlm.width_for(kind, 1_000_000)
    assert width % 8 == 0
    assert 0.8 < charlm.weights(charlm.build(kind, width, 256)) / 1_000_000 < 1.25


def test_bits_of_a_model_that_knows_nothing_is_eight():
    model = small("LSTM")
    for p in model.parameters():
        torch.nn.init.zeros_(p)
    scores = charlm.bits(model, torch.zeros(100, dtype=torch.uint8), windows=5, context=12, batch=2)
    assert scores.tolist() == pytest.approx([8.0] * 5)


def test_training_learns_a_repeating_text_and_keeps_the_best_weights():
    torch.manual_seed(0)
    data = torch.tensor(list(b"abcd" * 200), dtype=torch.uint8)
    model = charlm.build("Transformer", 32, 16)
    seen = []
    history = charlm.train(
        model,
        data,
        data,
        context=16,
        batch=8,
        steps=30,
        rate=1e-2,
        every=10,
        seed=0,
        windows=8,
        report=lambda *a: seen.append(a),
    )
    assert [h["step"] for h in history] == [10, 20, 30]
    assert len(seen) == 3
    best = min(h["valid"] for h in history)
    assert best < 1
    assert charlm.bits(model, data, 8, 16).mean().item() == pytest.approx(best, abs=1e-5)


def test_run_is_written_once_and_read_back(tmp_path):
    corpus = tmp_path / "enwik8.zip"
    with zipfile.ZipFile(corpus, "w") as archive:
        archive.writestr("enwik8", b"the cat sat on the mat. " * 200)
    run = {
        "kind": "LSTM",
        "size": 20_000,
        "megabytes": 1,
        "seed": 0,
        "rate": 1e-2,
        "steps": 4,
        "batch": 4,
        "context": 16,
        "every": 2,
        "split": (3000, 4000),
        "windows": 4,
        "test_windows": 6,
    }
    threads = torch.get_num_threads()
    first, second = charlm.run_all([run, run | {"seed": 1}], corpus, tmp_path / "out", threads=threads)
    assert (first["seed"], second["seed"]) == (0, 1)
    assert len(first["test_windows_bits"]) == 6
    assert first["test"] == pytest.approx(np.mean(first["test_windows_bits"]), abs=1e-3)
    ids = torch.tensor([list(b"the cat ")])
    loaded = charlm.load_model(first, tmp_path / "out")
    assert loaded(ids)[0].shape == (1, 8, 256)
    written = tmp_path / "out" / f"{charlm.key(run)}.json"
    written.write_text(json.dumps(first | {"test": -1}))
    assert charlm.one_run(run, corpus, tmp_path / "out", threads)["test"] == -1


def test_gap_interval():
    mean, low, high = charlm.gap_interval([2.0, 3.0, 4.0], [1.0, 2.0, 3.0])
    assert (mean, low, high) == pytest.approx((1.0, 1.0, 1.0))


def test_counting_agrees_with_the_plain_version_it_replaces():
    pytest.importorskip("keras")
    from pyds.language import text

    rng = np.random.default_rng(0)
    train, held_out = rng.integers(0, 4, 500), rng.integers(0, 4, 101)
    context, windows = 8, 5
    scores = charlm.count_bits(train, held_out, windows, context)
    starts = np.linspace(0, len(held_out) - context - 1, windows).astype(int)
    positions = (starts[:, None] + np.arange(context // 2, context) + 1).ravel()
    p = text.ngram_probabilities(train, held_out, positions, charlm.VOCABULARY)
    assert scores == pytest.approx(-np.log2(p).reshape(windows, -1).mean(1))
