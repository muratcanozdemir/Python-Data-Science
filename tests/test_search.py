import hashlib
import zipfile

import numpy as np
import pytest
import torch
from transformers import BertConfig, BertForSequenceClassification, BertModel, BertTokenizerFast

from pyds.language import search

DOCUMENTS = ["the heart pumps blood", "the liver filters blood", "blood blood blood and more about the heart"]


def test_load_scifact(tmp_path, monkeypatch):
    path = tmp_path / "scifact.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("scifact/corpus.jsonl", '{"_id": "d1", "title": "Hearts", "text": "They pump."}\n')
        archive.writestr("scifact/queries.jsonl", '{"_id": "q1", "text": "Hearts pump."}\n')
        for split, score in [("train", 1), ("test", 0)]:
            archive.writestr(f"scifact/qrels/{split}.tsv", f"query-id\tcorpus-id\tscore\nq1\td1\t{score}\n")
    monkeypatch.setattr(search, "MD5", hashlib.md5(path.read_bytes()).hexdigest())
    documents, ids, splits = search.load_scifact(tmp_path)
    assert documents == ["Hearts They pump."] and ids == ["d1"]
    assert splits["train"] == (["Hearts pump."], [{"d1"}])
    assert splits["test"] == ([], [])  # a score of 0 is not relevant


def test_bm25_prefers_the_rare_word():
    model = search.BM25(DOCUMENTS)
    assert model.search("liver", k=1).tolist() == [1]
    assert model.scores("nothing here matches xyz").max() == 0
    # repeats count, but each less than the one before
    repeats = search.BM25(["blood", "blood blood", "blood blood blood", "other"], b=0).scores("blood")
    assert 0 < repeats[2] - repeats[1] < repeats[1] - repeats[0]


def test_bm25_matches_the_formula():
    scores = search.BM25(["a b", "b c"], k1=1.2, b=0.75).scores("a")
    idf = np.log1p((2 - 1 + 0.5) / (1 + 0.5))
    assert scores == pytest.approx([idf / (1 + 1.2), 0])


def test_fuse_and_reorder():
    fused = search.fuse([np.array([1, 2, 3]), np.array([2, 4, 1])], k=3)
    assert fused.tolist() == [2, 1, 4]
    assert search.reorder(np.array([5, 6, 7, 8]), [0.1, 0.9]).tolist() == [6, 5, 7, 8]


def test_measures():
    found, relevant = ["a", "x", "b"], {"a", "b"}
    assert search.ndcg(found, relevant) == pytest.approx((1 + 1 / np.log2(4)) / (1 + 1 / np.log2(3)))
    assert search.recall(found, relevant, k=2) == 0.5
    assert search.reciprocal_rank(["x", "a"], relevant) == 0.5
    assert search.reciprocal_rank(["x"], relevant) == 0
    scores = search.evaluate([np.array([0, 1])], ["a", "x"], [{"a"}])
    assert scores["nDCG@10"].tolist() == [1.0]


@pytest.fixture
def tiny(tmp_path):
    """A few words and random weights, so no download."""
    vocabulary = tmp_path / "vocab.txt"
    words = sorted({w for d in DOCUMENTS for w in d.split()})
    vocabulary.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words]))
    torch.manual_seed(0)
    config = BertConfig(
        vocab_size=len(words) + 5, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, num_labels=1
    )
    return BertTokenizerFast(str(vocabulary)), config


@pytest.mark.parametrize("pooling", ["mean", "first"])
def test_encoder_keeps_order_and_ignores_padding(tiny, pooling):
    tokenizer, config = tiny
    encoder = search.Encoder(tokenizer, BertModel(config), pooling, "", 16)
    together = encoder.documents(DOCUMENTS, batch=2)
    alone = np.concatenate([encoder([d]) for d in DOCUMENTS])
    np.testing.assert_allclose(together, alone, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(together, axis=1), 1, atol=1e-6)


def test_reranker_scores_each_pair(tiny):
    tokenizer, config = tiny
    rerank = search.Reranker(tokenizer, BertForSequenceClassification(config), length=16)
    scores = rerank("heart blood", DOCUMENTS, batch=2)
    assert scores.shape == (3,)
    np.testing.assert_allclose(scores[2], rerank("heart blood", DOCUMENTS[2:])[0], atol=1e-6)
