"""Compression is prediction: gzip, bzip2, xz and zstd against the networks of chapter 31 used as a model for a coder.

A model that gives the probability of the next byte can compress: an arithmetic coder turns a byte of probability ``p``
into ``-log2(p)`` bits. So the bits per byte a language model scores (chapter 31) are a file size, and the question is
what that size is worth next to a general-purpose compressor, once the model has to be shipped as well. The text is
enwik8 (the first 100 million bytes of English Wikipedia, as in chapters 31 and 32); the LSTMs and Transformers are the
ones trained there. Related: Delétang and others, "Language Modeling Is Compression", 2023.
"""

import bz2
import gzip
import json
import lzma
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import zstandard

from pyds.language import charlm

LOG2 = float(np.log(2))
CONTEXT = 256


# --- The general-purpose compressors -----------------------------------------------------


def train_dictionary(text, size, chunk=16_384):
    """A zstd dictionary of `size` bytes learned from `text` (a bytes object), cut into pieces of `chunk` bytes."""
    pieces = [text[start : start + chunk] for start in range(0, len(text) - chunk + 1, chunk)]
    return zstandard.train_dictionary(size, pieces)


def classical_sizes(data, dictionary=None):
    """Bytes each general-purpose compressor needs for `data` (bytes), at its strongest setting."""
    sizes = {
        "gzip -9": len(gzip.compress(data, 9, mtime=0)),
        "bzip2 -9": len(bz2.compress(data, 9)),
        "xz -9e": len(lzma.compress(data, preset=9 | lzma.PRESET_EXTREME)),
        "zstd -22": len(zstandard.ZstdCompressor(level=22).compress(data)),
    }
    if dictionary is not None:
        sizes["zstd -22 + dictionary"] = len(zstandard.ZstdCompressor(level=22, dict_data=dictionary).compress(data))
    return sizes


# --- Models as a source of probabilities ----------------------------------------------


def checkpoints(folder, megabytes=16, steps=3000):
    """For each (kind, size) the trained network with the best validation score, among those trained on `megabytes`."""
    chosen = {}
    for path in sorted(Path(folder).glob("*.json")):
        result = json.loads(path.read_text())
        if (result["megabytes"], result["steps"]) != (megabytes, steps) or result.get("dropout"):
            continue
        score = result["history"][-1]["valid"]
        name = (result["kind"], result["size"])
        if name not in chosen or score < chosen[name][0]:
            chosen[name] = (score, result)
    return {name: result for name, (_, result) in chosen.items()}


@torch.inference_mode()
def byte_costs(model, data, batch=64, report=None):
    """Bits to code each byte of `data` (a tensor of uint8) from the network's guess given the bytes before it.

    The text is read in windows of 256 bytes that start 128 apart. A window scores only the bytes the one before
    did not, so every byte but the first window's has at least 128 bytes of context behind it.
    """
    model.eval()
    n = len(data)
    starts = list(range(0, n - CONTEXT - 1 + 1, CONTEXT // 2))
    if starts[-1] + CONTEXT < n - 1:
        starts.append(n - CONTEXT - 1)
    costs = np.zeros(n, dtype=np.float32)
    done = 0  # the last byte whose cost is known
    for first in range(0, len(starts), batch):
        part = starts[first : first + batch]
        block = data[torch.tensor(part)[:, None] + torch.arange(CONTEXT + 1)].long()
        loss = F.cross_entropy(model(block[:, :-1])[0].flatten(0, 1), block[:, 1:].flatten(), reduction="none")
        loss = (loss.view(len(part), CONTEXT) / LOG2).numpy()
        for row, start in enumerate(part):
            low = done + 1
            high = start + CONTEXT
            costs[low : high + 1] = loss[row, low - start - 1 :]
            done = high
        if report:
            report(first + len(part), len(starts))
    costs[0] = 8.0  # the first byte has nothing before it
    return costs


def count_costs(train, test, order=5, smoothing=0.05):
    """Bits to code each byte of `test` from counts in `train`: how often it followed the `order - 1` bytes before it.

    It backs off through shorter contexts (the counting model of chapter 31), now scored on every byte.
    """
    train, test = np.asarray(train, dtype=np.int64), np.asarray(test, dtype=np.int64)
    padded = np.concatenate([np.zeros(order - 1, dtype=np.int64), test])
    positions = np.arange(order - 1, len(padded))
    p = np.full(len(positions), 1 / charlm.VOCABULARY)
    before, wanted = np.zeros(len(train), dtype=np.int64), np.zeros(len(positions), dtype=np.int64)
    for size in range(order):
        if size:
            before = before[1:] + (train[: len(train) - size] << 8 * (size - 1))
            wanted += padded[positions - size] << 8 * (size - 1)
        pairs, pair_counts = np.unique(before * charlm.VOCABULARY + train[size:], return_counts=True)
        contexts, context_counts = np.unique(before, return_counts=True)
        seen = charlm._look_up(pairs, pair_counts, wanted * charlm.VOCABULARY + padded[positions])
        total = charlm._look_up(contexts, context_counts, wanted)
        p = (seen + smoothing * charlm.VOCABULARY * p) / (total + smoothing * charlm.VOCABULARY)
    return (-np.log2(p)).astype(np.float32)


def quantise(model, bits):
    """A copy of `model` whose weights are rounded to `bits` bits each (16: half precision; 8: one scale per tensor)."""
    import copy

    model = copy.deepcopy(model)
    with torch.no_grad():
        for p in model.parameters():
            if bits == 16:
                p.copy_(p.half().float())
            else:
                scale = p.abs().max() / (2 ** (bits - 1) - 1)
                p.copy_((p / scale).round().clamp(-(2 ** (bits - 1) - 1), 2 ** (bits - 1) - 1) * scale)
    return model


# --- An arithmetic coder ------------------------------------------------------------------

TOTAL_BITS = 16
FLOOR = 256  # every byte keeps at least one count, so none is ever impossible
WHOLE, HALF, QUARTER = 1 << 32, 1 << 31, 1 << 30


def counts_from(probabilities):
    """Whole-number counts for the 256 bytes from their probabilities. The same numbers at both ends of the coder."""
    return 1 + np.floor(np.asarray(probabilities, dtype=np.float64) * ((1 << TOTAL_BITS) - FLOOR)).astype(np.int64)


class Stepper:
    """An LSTM read one byte at a time: the probabilities of the next byte, then the byte that really came."""

    def __init__(self, model):
        self.model, self.state, self.next_state, self.last = model.eval(), None, None, 10  # the text follows a newline

    @torch.inference_mode()
    def probabilities(self):
        logits, self.next_state = self.model(torch.tensor([[self.last]]), self.state)
        return torch.softmax(logits[0, 0].double(), 0).numpy()

    def advance(self, byte):
        self.last, self.state = byte, self.next_state


def encode(data, model):
    """The compressed bytes of `data` (bytes) with an LSTM as the model, and the ideal size in bits."""
    stepper = Stepper(model)
    low, high, pending, out, ideal = 0, WHOLE - 1, 0, [], 0.0

    def put(bit):
        nonlocal pending
        out.append(bit)
        out.extend([1 - bit] * pending)
        pending = 0

    for byte in data:
        counts = counts_from(stepper.probabilities())
        cumulative = np.concatenate([[0], np.cumsum(counts)])
        total = int(cumulative[-1])
        ideal -= np.log2(counts[byte] / total)
        width = high - low + 1
        high = low + width * int(cumulative[byte + 1]) // total - 1
        low = low + width * int(cumulative[byte]) // total
        while True:
            if high < HALF:
                put(0)
            elif low >= HALF:
                put(1)
                low, high = low - HALF, high - HALF
            elif low >= QUARTER and high < HALF + QUARTER:
                pending += 1
                low, high = low - QUARTER, high - QUARTER
            else:
                break
            low, high = 2 * low, 2 * high + 1
        stepper.advance(byte)
    pending += 1
    put(0 if low < QUARTER else 1)
    out.extend([0] * (-len(out) % 8))
    packed = bytes(int("".join(map(str, out[i : i + 8])), 2) for i in range(0, len(out), 8))
    return packed, float(ideal)


def decode(blob, length, model):
    """The `length` bytes that `encode` turned into `blob`."""
    stepper = Stepper(model)
    bits = "".join(f"{b:08b}" for b in blob)
    position = 0

    def read():
        nonlocal position
        position += 1
        return int(bits[position - 1]) if position <= len(bits) else 0

    value = 0
    for _ in range(32):
        value = 2 * value + read()
    low, high, out = 0, WHOLE - 1, bytearray()
    for _ in range(length):
        counts = counts_from(stepper.probabilities())
        cumulative = np.concatenate([[0], np.cumsum(counts)])
        total = int(cumulative[-1])
        width = high - low + 1
        scaled = ((value - low + 1) * total - 1) // width
        byte = int(np.searchsorted(cumulative, scaled, side="right")) - 1
        high = low + width * int(cumulative[byte + 1]) // total - 1
        low = low + width * int(cumulative[byte]) // total
        while True:
            if high < HALF:
                pass
            elif low >= HALF:
                low, high, value = low - HALF, high - HALF, value - HALF
            elif low >= QUARTER and high < HALF + QUARTER:
                low, high, value = low - QUARTER, high - QUARTER, value - QUARTER
            else:
                break
            low, high, value = 2 * low, 2 * high + 1, 2 * value + read()
        out.append(byte)
        stepper.advance(byte)
    return bytes(out)
