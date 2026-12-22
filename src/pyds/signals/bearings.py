"""Bearing vibration recordings from Case Western Reserve University, and how to split them fairly.

https://engineering.case.edu/bearingdatacenter (drive-end faults and accelerometer, 12,000 samples a second)
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io
from scipy.signal import butter, hilbert, sosfiltfilt

from pyds.core.data import fetch

URL = "https://engineering.case.edu/sites/default/files/{}.mat"
RATE = 12_000
SIDE = 64
LENGTH = SIDE * SIDE  # samples in one window
FAULTS = ("normal", "ball", "inner race", "outer race")
SIZES = (7, 14, 21)  # fault diameter, thousandths of an inch; each size is a different physical bearing
LOADS = (0, 1, 2, 3)  # motor load in horsepower
NOMINAL_RPM = {0: 1797, 1: 1772, 2: 1750, 3: 1730}  # shaft speed at each load

# How often each kind of damage is struck, in multiples of the shaft speed, for the drive-end bearing (SKF 6205-2RS):
# https://engineering.case.edu/bearingdatacenter/bearing-information
ORDERS = {"inner race": 5.4152, "outer race": 3.5848, "ball": 4.7135, "cage": 0.39828}
BANDS = ((500, 2000), (2000, 3500), (3500, 5500), (2000, 5500))  # candidate pass bands in Hz


@dataclass(frozen=True)
class Recording:
    number: int
    fault: str
    size: int  # 0 for the healthy bearing
    load: int
    md5: str

    @property
    def label(self):
        return self.fault if self.fault == "normal" else f"{self.fault} {self.size}"


def _four(first, fault, size, *checksums):
    return [Recording(first + load, fault, size, load, md5) for load, md5 in zip(LOADS, checksums, strict=True)]


RECORDINGS = [
    *_four(
        97,
        "normal",
        0,
        "ee410e7243aefcd8b7120876556464e7",
        "3983dcddead0d4b910ee1e8d3da164b9",
        "edc080a0b4fbc0c2ec8b7f1403372b73",
        "cc57a511b95785c805055d99281ea2bb",
    ),
    *_four(
        105,
        "inner race",
        7,
        "f14821b40412f33018279198da7f9cdc",
        "4abe03d02739813eebc879b20b591968",
        "2bf7a32b6b59aa379d5a4a3c345418f5",
        "ccec995fde6f8865632972804dadfc55",
    ),
    *_four(
        118,
        "ball",
        7,
        "ff0f20588edc64140ae33888fcf1114a",
        "ba784233ebbe424e31bb35c5523413cd",
        "89fbf0d771512d848972fd574d3923e8",
        "7715250229a6d47910d12be7e1970e70",
    ),
    *_four(
        130,
        "outer race",
        7,
        "e45f73f65cc3de4482d28d758503f2c1",
        "8053f13c15bb8891dd7586466e72fb34",
        "cf1a7ab3e14564be490c7c27bfafed78",
        "796a8db507869acf5e0b880d0925f693",
    ),
    *_four(
        169,
        "inner race",
        14,
        "09e41b26825d87e03908add7f01d21aa",
        "3b6eb7ba1276995006d2754a821cbe54",
        "22a48a1c32a58fe320cef89119b8b0d9",
        "5acfb2d067d71a084272b832246c3ae9",
    ),
    *_four(
        185,
        "ball",
        14,
        "e9121cec5988ffd8b33b855371e03ba5",
        "29d343340eba96cc3ce4777a3952a30b",
        "4f290b5d8f16d466c96f665ccdb08b08",
        "04728be1ecfd77e106e0371dedc460bb",
    ),
    *_four(
        197,
        "outer race",
        14,
        "9109c26832e82a904fd8545eebe4c05c",
        "376e134d452b25fcd95c2cf4f5c5b93d",
        "bfe060099052eeb4f3081c80194cc40e",
        "e57c5e90335671a2302ebb8f3c626509",
    ),
    *_four(
        209,
        "inner race",
        21,
        "a6c8deded8d592ded19818d001687abc",
        "fd00ce7a23af6324b1f8aa7784eda37a",
        "49e63eb2b41faf93ff8452d4fffe8773",
        "bf7c1d5702c18f85f54934bbcbb468c0",
    ),
    *_four(
        222,
        "ball",
        21,
        "9e572db7bcdd0690fed770fcd29d07ca",
        "df865596a366f545a4b6f5869bdd1531",
        "b710aabecd66dc21b4f28db4ac968a0a",
        "523ac0bfb09515c73001d3fbb97a4ffd",
    ),
    *_four(
        234,
        "outer race",
        21,
        "e95df8c8a6fc455d9cea5c2ca36fdc38",
        "6d19ac8a0a37e74a19ed6c6dbd150f79",
        "92947302ba4198102894daf7613e5fff",
        "cafb20bc696fc025ef42cf12eaf986e3",
    ),
]


def load_signals(folder):
    """Download what is missing, check it, and return {recording: signal}."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    signals = {}
    for r in RECORDINGS:
        path = fetch(URL.format(r.number), folder / f"{r.number}.mat", r.md5)
        # asked for by name: 99.mat also carries recording 98
        signals[r] = scipy.io.loadmat(path)[f"X{r.number:03d}_DE_time"].ravel()
    return signals


def windows(signal, step=512, start=0.0, stop=1.0):
    """Windows of LENGTH samples, `step` apart, lying wholly inside the given fraction of the recording."""
    part = signal[int(start * len(signal)) : int(stop * len(signal))]
    return np.lib.stride_tricks.sliding_window_view(part, LENGTH)[::step].copy()


def to_images(segments):
    """Each window, stretched to 0..255 and folded row by row into a square (Wen et al., 2018)."""
    low, high = segments.min(axis=1, keepdims=True), segments.max(axis=1, keepdims=True)
    return (255 * (segments - low) / (high - low)).astype(np.uint8).reshape(-1, SIDE, SIDE, 1)


def envelope_spectrum(segments, top=600.0):
    """Frequencies of the repeating impacts, up to `top` Hz: the classical way to read a damaged bearing."""
    envelope = np.abs(hilbert(segments, axis=1))
    envelope -= envelope.mean(axis=1, keepdims=True)
    spectrum = np.abs(np.fft.rfft(envelope, axis=1))[:, 1 : int(top * segments.shape[1] / RATE) + 1]
    return np.log(spectrum / np.linalg.norm(spectrum, axis=1, keepdims=True) + 1e-6)


def fault_peaks(segments, rpm):
    """How far the envelope spectrum stands out where each kind of damage would put it.

    One column for each of the first four harmonics of the inner race, outer race and ball frequencies,
    then the cage frequency and the first two harmonics of the shaft. Each is the log of the highest value
    within 2% (at least one bin) of that frequency, over the median up to 700 Hz.
    """
    envelope = np.abs(hilbert(segments, axis=1))
    spectrum = np.abs(np.fft.rfft(envelope - envelope.mean(axis=1, keepdims=True), axis=1))
    frequency = np.fft.rfftfreq(segments.shape[1], 1 / RATE)
    floor = np.median(spectrum[:, (frequency > 0) & (frequency <= 700)], axis=1)
    orders = [k * ORDERS[fault] for fault in ("inner race", "outer race", "ball") for k in (1, 2, 3, 4)]
    orders += [ORDERS["cage"], 1, 2]
    columns = []
    for order in orders:
        centre = order * rpm / 60
        half = max(0.02 * centre, frequency[1])
        columns.append(spectrum[:, np.abs(frequency - centre) <= half].max(axis=1) / floor)
    return np.log(np.stack(columns, axis=1))


def bandpass(segments, band):
    """Keep only the frequencies between band[0] and band[1] Hz, without shifting anything in time."""
    return sosfiltfilt(butter(4, band, "bandpass", fs=RATE, output="sos"), segments, axis=1)


def splits(signals, how, fault_only=False, seed=0, features=None):
    """Training and test windows, one tuple (train, train labels, test, test labels, classes) per fold.

    how:
      "random": all windows pooled, then split at random. Neighbouring windows overlap, so this leaks.
      "later":  train on the first 80% of every recording, test on the last 20%.
      "load":   test on a motor load not seen in training, each of the four in turn.
      "size":   test on a fault size, and so a physical bearing, not seen in training, each of the three in turn.

    `fault_only` asks which part is damaged (three classes) instead of which of the ten conditions this is.
    "size" always does: there is one healthy bearing and each size is a separate condition.
    `features` turns one recording's windows into what is returned instead of them: features(windows, recording).
    """
    fault_only = fault_only or how == "size"
    chosen = {r: s for r, s in signals.items() if not (fault_only and r.fault == "normal")}
    name = (lambda r: r.fault) if fault_only else (lambda r: r.label)
    classes = sorted({name(r) for r in chosen})

    def gather(recordings, **part):
        x = [windows(chosen[r], **part) for r in recordings]
        y = np.repeat([classes.index(name(r)) for r in recordings], [len(w) for w in x])
        if features:
            x = [features(w, r) for w, r in zip(x, recordings, strict=True)]
        return np.concatenate(x), y

    if how == "random":
        x, y = gather(chosen)
        order = np.random.default_rng(seed).permutation(len(y))
        train, test = np.split(order, [int(0.8 * len(y))])
        yield x[train], y[train], x[test], y[test], classes
    elif how == "later":
        yield *gather(chosen, stop=0.8), *gather(chosen, start=0.8), classes
    elif how in ("load", "size"):
        for held_out in sorted({getattr(r, how) for r in chosen}):
            train = [r for r in chosen if getattr(r, how) != held_out]
            test = [r for r in chosen if getattr(r, how) == held_out]
            yield *gather(train), *gather(test), classes
    else:
        raise ValueError(f"unknown split: {how}")
