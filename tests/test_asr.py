import numpy as np
import pytest

from pyds.signals import asr
from pyds.signals import sound as s


def test_add_noise_hits_the_requested_signal_to_noise_ratio():
    rng = np.random.default_rng(0)
    clean = s.to_int16(0.05 * rng.normal(size=(4, s.CLIP)))
    assert asr.add_noise(clean, None) is clean
    for snr in (20, 10, 0):
        noisy = asr.add_noise(clean, snr)
        noise = s.to_float(noisy) - s.to_float(clean)
        measured = 10 * np.log10((s.to_float(clean) ** 2).mean(1) / (noise**2).mean(1))
        assert measured == pytest.approx(snr, abs=0.5)
    assert np.array_equal(asr.add_noise(clean, 10, seed=1), asr.add_noise(clean, 10, seed=1))
    assert not np.array_equal(asr.add_noise(clean, 10, seed=1), asr.add_noise(clean, 10, seed=2))


def test_subset_takes_the_same_number_from_each_class():
    labels = np.repeat(np.arange(12), 50)
    clips = np.arange(len(labels))[:, None]
    x, y = asr.subset(clips, labels, 100)
    assert len(x) == 100 and sorted(np.bincount(y)) == [8] * 8 + [9] * 4
    assert np.array_equal(x[:, 0], np.sort(x[:, 0]))
    assert (labels[x[:, 0]] == y).all()


def test_words_and_classes_of_transcripts():
    assert asr.words_of(" Down.") == ["down"] and asr.words_of("It's  OK!") == ["it's", "ok"]
    assert asr.class_of(" Down.") == s.WORDS.index("down")
    assert asr.class_of(" Go.") == s.WORDS.index("go")
    assert asr.class_of(" ...") == s.SILENCE and asr.class_of("") == s.SILENCE
    assert asr.class_of(" Backward.") == s.UNKNOWN
    assert asr.class_of(" go go") == s.UNKNOWN  # two words is not one command


def test_word_error_rate():
    assert asr.word_error_rate(["down"], [" Down."]) == 0
    assert asr.word_error_rate(["down", "go"], ["up", "go"]) == pytest.approx(0.5)
    assert asr.word_error_rate(["a b c d"], ["a c d"]) == pytest.approx(0.25)  # one deletion
    assert asr.word_error_rate(["a b"], ["a b c d"]) == pytest.approx(1.0)  # two insertions
    assert asr.word_error_rate(["a"], [""]) == 1.0 and asr.word_error_rate([], []) == 0


def test_predict_among_is_restricted_to_the_first_classes():
    class Net:
        def __call__(self, mel):
            out = np.zeros((len(mel), 12), np.float32)
            out[:, 11] = 5  # silence would win among all twelve
            out[:, 3] = 1
            import torch

            return torch.as_tensor(out)

    waves = np.zeros((4, s.CLIP), np.int16)
    assert asr.predict_among(Net(), waves).tolist() == [3] * 4


def test_whisper_conditions_resumes_from_the_cache(tmp_path, monkeypatch):
    calls = []

    def fake_listen(processor, model, waves, batch=16, log_every=10, tag=""):
        calls.append(tag)
        return [" Yes."] * len(waves), np.zeros((len(waves), 10), np.float32)

    monkeypatch.setattr(asr, "load_whisper", lambda: (None, None))
    monkeypatch.setattr(asr, "listen", fake_listen)
    clips = np.zeros((3, s.CLIP), np.int16)
    first = asr.whisper_conditions(clips, tmp_path, snrs=(None, 10))
    again = asr.whisper_conditions(clips, tmp_path, snrs=(None, 10))
    assert len(calls) == 2
    assert first[10][0] == again[10][0] == [" Yes."] * 3 and again[None][1].shape == (3, 10)
