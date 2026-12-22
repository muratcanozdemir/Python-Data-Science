import numpy as np
import pytest

from pyds.language.text import (
    bits_per_character,
    build_corpus,
    build_lstm,
    build_transformer,
    encode,
    generate,
    ngram_probabilities,
    sample_index,
    vectorise,
    windows,
)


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


def test_windows_targets_are_inputs_shifted_by_one():
    x, y = windows(np.arange(10), length=4, step=3)
    np.testing.assert_array_equal(x, [[0, 1, 2, 3], [3, 4, 5, 6]])
    np.testing.assert_array_equal(y, x + 1)


def test_transformer_cannot_see_the_future():
    model = build_transformer(length=8, vocabulary=5, width=16, heads=2, blocks=2)
    first = np.array([[0, 1, 2, 3, 4, 0, 1, 2]])
    second = first.copy()
    second[0, 5:] = [4, 4, 4]
    a, b = model.predict(first, verbose=0), model.predict(second, verbose=0)
    np.testing.assert_allclose(a[0, :5], b[0, :5], atol=1e-6)
    assert not np.allclose(a[0, 5:], b[0, 5:])


def test_ngram_learns_a_repeating_pattern():
    chars = ["a", "b", "c"]
    train, test = encode("abc" * 50, chars), encode("abc" * 5, chars)
    p = ngram_probabilities(train, test, range(5, 15), vocabulary=3, order=3)
    assert bits_per_character(p) < 0.1


def test_bits_per_character():
    assert bits_per_character([0.5, 0.25]) == pytest.approx(1.5)


def test_generate_works_with_the_transformer_too():
    model = build_transformer(length=6, vocabulary=3, width=8, heads=2, blocks=1)
    out = generate(model, ["a", "b", "c"], "abcabc", length=4, rng=np.random.default_rng(0))
    assert len(out) == 10
    assert set(out) <= set("abc")


def test_a_slice_keeps_the_full_alphabet():
    x, y, chars = vectorise("aaaaaa", length=3, step=1, chars=["a", "b", "c"])
    assert chars == ["a", "b", "c"]
    assert x.shape[2] == y.shape[1] == 3
