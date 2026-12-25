import numpy as np
import torch

from pyds.language import charlm
from pyds.language import squeeze as q


def lstm():
    torch.manual_seed(0)
    return charlm.LSTM(256, 16)


def test_the_coder_gets_the_bytes_back_in_about_the_size_the_model_promises():
    data = bytes(np.random.default_rng(0).integers(0, 40, 400).astype(np.uint8))
    blob, ideal = q.encode(data, lstm())
    assert q.decode(blob, len(data), lstm()) == data
    assert ideal / 8 <= len(blob) <= ideal / 8 + 4


def test_the_coder_handles_an_empty_input_and_one_byte():
    for data in (b"", b"\xff"):
        blob, _ = q.encode(data, lstm())
        assert q.decode(blob, len(data), lstm()) == data


def test_classical_sizes_and_a_dictionary_help_on_repeated_text():
    text = b"the quick brown fox jumps over the lazy dog. " * 4000
    dictionary = q.train_dictionary(text, 2048, chunk=512)
    sizes = q.classical_sizes(text[:2000], dictionary)
    assert set(sizes) == {"gzip -9", "bzip2 -9", "xz -9e", "zstd -22", "zstd -22 + dictionary"}
    assert sizes["zstd -22 + dictionary"] < sizes["zstd -22"] < 2000


def test_byte_costs_cover_every_byte_and_match_a_direct_sum():
    model = lstm()
    data = torch.randint(0, 256, (1000,), dtype=torch.uint8)
    costs = q.byte_costs(model, data, batch=4)
    assert costs.shape == (1000,) and costs[0] == 8.0 and (costs[1:] > 0).all()
    window = data[:257].long()[None]
    logits = model(window[:, :-1])[0][0]
    direct = (torch.nn.functional.cross_entropy(logits, window[0, 1:], reduction="none") / q.LOG2).detach().numpy()
    assert np.allclose(costs[1:257], direct, atol=1e-4)


def test_count_costs_learn_a_repeating_text():
    train = np.frombuffer(b"abcdefgh" * 500, dtype=np.uint8)
    cost = q.count_costs(train, train[:200], order=3)
    assert cost.shape == (200,) and cost[10:].mean() < 0.5


def test_quantised_models_stay_close_and_the_original_is_untouched():
    model = lstm()
    before = model.out.weight.clone()
    half, eight = q.quantise(model, 16), q.quantise(model, 8)
    assert torch.equal(model.out.weight, before)
    assert (half.out.weight - before).abs().max() < 2e-3
    assert (half.out.weight - before).abs().max() < (eight.out.weight - before).abs().max() < 0.05


def test_checkpoints_choose_the_best_validation_score(tmp_path):
    def result(seed, valid):
        return {
            "kind": "LSTM",
            "size": 100,
            "megabytes": 16,
            "steps": 3000,
            "seed": seed,
            "history": [{"valid": valid}],
        }

    for seed, valid in ((0, 2.0), (1, 1.9), (2, 2.1)):
        (tmp_path / f"{seed}.json").write_text(__import__("json").dumps(result(seed, valid)))
    assert q.checkpoints(tmp_path)[("LSTM", 100)]["seed"] == 1
