import numpy as np
import pytest

from pyds.signals.bearings import (
    LENGTH,
    ORDERS,
    RATE,
    RECORDINGS,
    SIZES,
    bandpass,
    envelope_spectrum,
    fault_peaks,
    splits,
    to_images,
    windows,
)


def test_forty_recordings_ten_conditions():
    assert len(RECORDINGS) == 40
    assert len({r.number for r in RECORDINGS}) == len({r.md5 for r in RECORDINGS}) == 40
    assert len({r.label for r in RECORDINGS}) == 10
    assert {r.size for r in RECORDINGS if r.fault != "normal"} == set(SIZES)


def test_parts_of_a_recording_share_no_samples():
    signal = np.arange(50_000)
    first, last = windows(signal, stop=0.8), windows(signal, start=0.8)
    assert first.shape[1] == last.shape[1] == LENGTH
    assert first.max() < last.min()


def test_images_fill_the_grey_scale():
    images = to_images(np.random.default_rng(0).standard_normal((3, LENGTH)))
    assert images.shape == (3, 64, 64, 1)
    assert images.min() == 0 and images.max() == 255


def test_envelope_spectrum_finds_the_rate_of_impacts():
    t = np.arange(LENGTH) / RATE
    rate = 100.0  # a high tone that swells and fades this many times a second
    signal = (1 + np.cos(2 * np.pi * rate * t)) * np.sin(2 * np.pi * 3000 * t)
    peak = envelope_spectrum(signal[None])[0].argmax() + 1
    assert abs(peak * RATE / LENGTH - rate) < RATE / LENGTH


@pytest.fixture(scope="module")
def signals():
    """Each recording is a run of its own number, so a window tells which recording it came from."""
    return {r: np.arange(25_000) + 100_000 * r.number for r in RECORDINGS}


def sources(segments):
    return set((segments[:, 0] // 100_000).tolist())


@pytest.mark.parametrize("how", ["load", "size"])
def test_held_out_recordings_never_appear_in_training(signals, how):
    folds = list(splits(signals, how))
    assert len(folds) == (4 if how == "load" else 3)
    for train, train_y, test, test_y, classes in folds:
        assert not sources(train) & sources(test)
        assert set(train_y) == set(test_y) == set(range(len(classes)))
        assert len(classes) == (10 if how == "load" else 3)


def test_unseen_size_means_unseen_bearing(signals):
    by_number = {r.number: r for r in signals}
    for train, _, test, _, _ in splits(signals, "size"):
        assert not {by_number[n].size for n in sources(train)} & {by_number[n].size for n in sources(test)}


def test_later_part_shares_no_samples_but_the_random_split_does(signals):
    ((train, _, test, _, _),) = splits(signals, "later")
    assert not np.intersect1d(train, test).size
    ((train, _, test, _, _),) = splits(signals, "random")
    assert np.intersect1d(train, test).size


@pytest.mark.parametrize(("fault", "column"), [("inner race", 0), ("outer race", 4), ("ball", 8)])
def test_fault_peaks_point_at_the_damaged_part(fault, column):
    t = np.arange(LENGTH) / RATE
    rate = ORDERS[fault] * 1750 / 60
    signal = (1 + np.cos(2 * np.pi * rate * t)) * np.sin(2 * np.pi * 3000 * t)
    noise = 0.01 * np.random.default_rng(0).standard_normal(LENGTH)
    assert fault_peaks((signal + noise)[None], 1750)[0].argmax() == column


def test_bandpass_keeps_only_the_band():
    t = np.arange(LENGTH) / RATE
    inside, outside = np.sin(2 * np.pi * 3000 * t), np.sin(2 * np.pi * 200 * t)
    kept = bandpass((inside + outside)[None], (2000, 3500))[0]
    assert np.abs(kept - inside)[200:-200].max() < 0.05


def test_features_replace_windows_recording_by_recording(signals):
    def number(segments, recording):
        return np.full((len(segments), 1), recording.number)

    for (train, train_y, *_), (plain, plain_y, *_) in zip(
        splits(signals, "size", features=number), splits(signals, "size"), strict=True
    ):
        assert (train[:, 0] == plain[:, 0] // 100_000).all()
        assert (train_y == plain_y).all()


def test_folds_cover_only_the_sizes_present(signals):
    two = {r: s for r, s in signals.items() if r.size in (7, 14)}
    assert len(list(splits(two, "size"))) == 2
