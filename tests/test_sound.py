import numpy as np
import pytest

from pyds.signals import sound as s


def tones(n=12, seed=0):
    """Clips that are each a different mix of three tones that start and stop at different times, as int16."""
    rng = np.random.default_rng(seed)
    t = np.arange(s.CLIP) / s.RATE
    out = []
    for _ in range(n):
        x = np.zeros(s.CLIP, np.float32)
        for _ in range(3):
            start = rng.uniform(0, 0.6)
            f = rng.uniform(300, 3000)
            x += np.sin(2 * np.pi * f * t) * ((t > start) & (t < start + 0.3)) * rng.uniform(0.1, 0.3)
        out.append(x)
    return (np.stack(out) * 32768).astype(np.int16)


def test_twelve_classes_follow_the_hugging_face_order():
    out = s.twelve(np.array([0, 9, 10, 19, 34, 35]))
    assert out.tolist() == [0, 9, s.UNKNOWN, s.UNKNOWN, s.UNKNOWN, s.SILENCE]


def test_logmel_shape_and_a_louder_clip_is_a_constant_higher():
    x = s.to_float(tones(2))
    m = s.logmel(x)
    assert m.shape == (2, s.MELS, 101)
    louder = s.logmel(x * 2)
    loud = m > 0  # leave out the near-silent cells, held up by the floor
    assert float((louder - m)[loud].median()) == pytest.approx(np.log(4), abs=0.05)


def test_logmel_in_chunks_is_the_same_as_all_at_once(monkeypatch):
    x = s.to_float(tones(7))
    whole = s.logmel(x)
    monkeypatch.setattr(s, "CHUNK", 3)
    assert np.allclose(s.logmel(x), whole, atol=1e-5)


@pytest.mark.parametrize("kind", s.COPIES)
def test_every_copy_keeps_length_and_changes_the_clip(kind):
    x = s.to_float(tones(1))[0]
    y = s.make_copy(x, kind, np.random.default_rng(0))
    assert y.shape == x.shape
    assert not np.allclose(x, y)


def test_a_quieter_copy_scores_high_on_the_cross_check_and_a_stranger_low():
    x = s.to_float(tones(3))
    copy = np.stack([s.make_copy(c, "quieter", np.random.default_rng(i)) for i, c in enumerate(x)])
    assert (s.alignment_score(x, copy) > 0.9).all()
    assert (s.alignment_score(x, x[[1, 2, 0]]) < 0.5).all()


def test_the_cross_check_score_is_a_correlation_at_every_shift():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1e-4, (20, s.CLIP)).astype(np.float32)
    for clip in x:  # nearly silent but for one burst: what overlaps at a large shift is unlike the whole clip
        at = rng.integers(0, s.CLIP - 1600)
        clip[at : at + 1600] += rng.normal(0, 0.3, 1600).astype(np.float32)
    scores = s.alignment_score(x, np.roll(x, 1, axis=0))
    assert (np.abs(scores) <= 1 + 1e-5).all()
    assert np.allclose(s.alignment_score(x, x), 1, atol=1e-5)


def test_a_band_limited_copy_still_scores_high_on_the_cross_check():
    x = s.to_float(tones(4))
    copy = np.stack([s.make_copy(c, "band-limited", np.random.default_rng(i)) for i, c in enumerate(x)])
    copy[np.abs(copy) < 1e-4] = 0  # as stored in 16 bits
    assert (s.alignment_score(x, copy) > 0.9).all()


def test_fingerprints_find_the_original_of_a_noisy_shifted_copy():
    audio = tones(12)
    x = s.to_float(audio)
    index = s.FingerprintIndex(x)
    copy = np.stack([s.make_copy(c, "shifted", np.random.default_rng(i)) for i, c in enumerate(x)])
    ids, _ = index.query(copy, top=3)
    assert (ids[:, 0] == np.arange(12)).mean() > 0.8


def test_nearest_returns_itself_first():
    v = np.random.default_rng(0).normal(size=(20, 8)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    ids, sims = s.nearest(v, v, top=3)
    assert (ids[:, 0] == np.arange(20)).all()
    assert np.allclose(sims[:, 0], 1, atol=1e-5)


def test_classifier_and_matcher_train_and_embed_unit_vectors():
    audio = tones(16)
    labels = np.arange(16) % 2
    net = s.train_classifier(audio, labels, epochs=1, batch=8)
    assert s.predict(net, audio).shape == (16,)
    matcher = s.train_matcher(audio, epochs=1, batch=8)
    z = s.embed(matcher, audio)
    assert z.shape[0] == 16
    assert np.allclose(np.linalg.norm(z, axis=1), 1, atol=1e-4)


def test_load_speech_refuses_a_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        s.load_speech(tmp_path, "test")


def test_load_speech_balances_classes_cuts_silence_and_rescales(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    rng = np.random.default_rng(0)
    raw = [0] * 6 + [12] * 30 + [35]
    waves = [rng.normal(size=s.CLIP if label != 35 else 3 * s.CLIP) for label in raw]  # unit variance, as stored
    table = pa.table({"input_values": [w.tolist() for w in waves], "labels": [[label] for label in raw]})
    pq.write_table(table, tmp_path / "train-0.parquet", row_group_size=10)
    audio, labels = s.load_speech(tmp_path, "train", limit=48)
    assert np.bincount(labels, minlength=12)[[0, s.UNKNOWN, s.SILENCE]].tolist() == [4, 4, 4]
    assert audio.shape == (12, s.CLIP)
    assert (np.abs(audio.astype(int)).max(axis=1) == 16384).all()  # the same peak, nothing clipped
    everything, _ = s.load_speech(tmp_path, "train")
    assert everything.shape == (len(raw), s.CLIP)
