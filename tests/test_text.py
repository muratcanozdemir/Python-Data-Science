import numpy as np

from pyds.text import build_corpus, build_lstm, generate, sample_index, vectorise


def test_corpus_drops_links_and_escapes():
    assert build_corpus(["hello", "see http://x", "a &gt b", "world"]) == "hello world"


def test_every_row_has_its_target():
    # the 2019 version only ever set the target of the last row
    X, y, chars = vectorise("abcabcabcabc", length=3, step=1)
    assert (y.sum(axis=1) == 1).all()
    assert (X.sum(axis=2) == 1).all()
    assert chars[y[0].argmax()] == "a"
    assert "".join(chars[i] for i in X[1].argmax(axis=1)) == "bca"


def test_low_temperature_picks_the_most_likely():
    rng = np.random.default_rng(0)
    assert {sample_index([0.2, 0.5, 0.3], 0.01, rng) for _ in range(50)} == {1}
    assert {sample_index([0.2, 0.5, 0.3], 1.0, rng) for _ in range(200)} == {0, 1, 2}


def test_generate_extends_the_seed():
    model = build_lstm(length=4, vocabulary=3, units=4)
    out = generate(model, ["a", "b", "c"], "abca", length=5, rng=np.random.default_rng(0))
    assert out.startswith("abca")
    assert len(out) == 9
    assert set(out) <= set("abc")
