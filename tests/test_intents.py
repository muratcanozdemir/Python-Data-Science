import hashlib

import numpy as np
import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from pyds.language import intents

WORDS = ["card", "lost", "my", "i", "rate", "exchange", "what", "is", "the"]


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    """Stands in for the pretrained encoder: a few words and random weights, so no download."""
    vocabulary = tmp_path / "vocab.txt"
    vocabulary.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]))
    tokenizer = BertTokenizerFast(str(vocabulary))

    def load():
        torch.manual_seed(0)
        config = BertConfig(
            vocab_size=len(tokenizer),
            hidden_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=32,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
        )
        return tokenizer, BertModel(config).eval()

    monkeypatch.setattr(intents, "load_encoder", load)
    return load


TEXTS = ["i lost my card", "my card is lost", "what is the exchange rate", "the rate"] * 8
LABELS = np.array([0, 0, 1, 1] * 8)


def test_load_banking77(tmp_path, monkeypatch):
    for split in ("train", "test"):
        path = tmp_path / f"{split}.csv"
        path.write_text('text,category\n"Lost, my card?",lost_card\n', encoding="utf-8")
        monkeypatch.setitem(intents.MD5, split, hashlib.md5(path.read_bytes()).hexdigest())
    splits = intents.load_banking77(tmp_path)
    assert splits["test"][0] == ["Lost, my card?"]
    assert splits["train"][1].tolist() == ["lost_card"]


def test_plain():
    assert intents.plain("  Where's my CARD?! ") == intents.plain("where s my card")


def test_tfidf_learns():
    model = intents.tfidf(1e-3).fit(TEXTS, LABELS)
    assert (model.predict(TEXTS) == LABELS).all()


def test_padding_does_not_change_an_embedding(tiny):
    tokenizer, encoder = tiny()
    with torch.inference_mode():
        alone = intents.embed(tokenizer, encoder, ["my card"])
        padded = intents.embed(tokenizer, encoder, ["my card", "what is the exchange rate"])
    torch.testing.assert_close(alone[0], padded[0])


def test_lora_starts_unchanged_and_merges_exactly(tiny):
    tokenizer, encoder = tiny()
    batch = tokenizer(["i lost my card"], return_tensors="pt")
    with torch.no_grad():
        before = encoder(**batch).last_hidden_state
        intents.add_lora(encoder, rank=2, scale=4)
        torch.testing.assert_close(encoder(**batch).last_hidden_state, before)

        trainable = [name for name, p in encoder.named_parameters() if p.requires_grad]
        assert len(trainable) == 2 * 3 * 2  # down and up, on three projections, in two layers
        assert all(name.endswith((".down", ".up")) for name in trainable)

        for p in encoder.parameters():
            if p.requires_grad:
                p.add_(0.1)
        changed = encoder(**batch).last_hidden_state
        assert not torch.allclose(changed, before)
        intents.merge_lora(encoder)
        torch.testing.assert_close(encoder(**batch).last_hidden_state, changed)
    assert not any("down" in name for name, _ in encoder.named_parameters())


def test_train_lora(tiny):
    seen = []
    model = intents.train_lora(TEXTS, LABELS, 2, 8, 1e-2, seed=0, batch=8, log=lambda epoch, m: seen.append(epoch))
    assert seen == list(range(1, 9))
    assert (intents.predict(model, TEXTS) == LABELS).mean() > 0.9


def test_latencies_restores_threads():
    before = torch.get_num_threads()
    seen = []
    seconds = intents.latencies(lambda t: seen.append(torch.get_num_threads()), ["a", "b", "c"], warmup=1)
    assert len(seconds) == 3 and (seconds >= 0).all()
    assert set(seen) == {1}
    assert torch.get_num_threads() == before


def test_difference_interval():
    right = np.array([True] * 80 + [False] * 20)
    low, high = intents.difference_interval(right, right)
    assert low == high == 0
    low, high = intents.difference_interval(right, np.zeros(100, bool))
    assert 0.7 < low < 0.8 < high < 0.9
