"""Finding the same thing in sound: word classification, copies of a recording, and what each embedding is good for.

The data are one-second clips of people saying a word, from Google's Speech Commands v0.02 (Warden, "Speech Commands: a
dataset for limited-vocabulary speech recognition", 2018; CC BY 4.0). The copy we read is a Hugging Face upload of
the dataset as 16 kHz waveforms (`barto17/speech_commands`)
whose label numbers follow the Hugging Face `google/speech_commands` order:
0-9 are yes, no, up, down, left, right, on, off, stop, go; 10-19 are zero to nine; 20-34 are bed, bird, cat, dog, happy,
house, marvin, sheila, tree, wow, and five more; 35 is silence.
"""

import glob
import logging
import resource
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

LOG = logging.getLogger(__name__)
RATE = 16_000
CLIP = RATE  # samples in a clip: one second
WORDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
UNKNOWN, SILENCE = 10, 11  # classes 0-9 are WORDS; 10 is any other word; 11 is silence
CLASSES = [*WORDS, "other word", "silence"]
HOP, WINDOW, MELS = 160, 400, 40
CHUNK = 512  # clips put through the Fourier transform at once


def load_speech(folder, split, limit=None, seed=0):
    """Waveforms (clips, 16000) as int16 and the 12-way class of each, read from the downloaded parquet shards.

    This copy stores each clip scaled to unit variance, so its loudness is lost; every clip is rescaled to the same
    peak. With `limit`, the same number of clips of each of the 12 classes (fewer if a class runs out). The training
    split holds its silence as a few long noise recordings, so silence clips are one-second cuts from those.
    """
    import pyarrow.parquet as pq

    files = sorted(glob.glob(str(Path(folder) / f"{split}-*.parquet")))
    if not files:
        raise FileNotFoundError(f"no {split} shards in {folder}")
    raw = []
    for path in files:
        raw += [x[0] for x in pq.ParquetFile(path).read(columns=["labels"])["labels"].to_pylist()]
    labels = twelve(np.array(raw))
    rng = np.random.default_rng(seed)
    keep = np.arange(len(labels))
    per = None
    if limit is not None:
        per = limit // len(CLASSES)
        chosen = []
        for c in range(len(CLASSES)):
            of_class = np.flatnonzero(labels == c)
            if c == SILENCE:  # read all of them: they are cut up below
                chosen.append(of_class)
            else:
                chosen.append(rng.choice(of_class, min(per, len(of_class)), replace=False))
        keep = np.sort(np.concatenate(chosen))
    audio, out, noise, start = [], [], [], 0
    for path in files:
        file = pq.ParquetFile(path)
        for group in range(file.num_row_groups):
            size = file.metadata.row_group(group).num_rows
            here = keep[(keep >= start) & (keep < start + size)]
            if len(here):
                column = file.read_row_group(group, columns=["input_values"]).column(0).combine_chunks()
                for i in here:
                    wave = column[int(i - start)].values.to_numpy(zero_copy_only=False).astype(np.float32)
                    if per is not None and labels[i] == SILENCE and len(wave) > CLIP:
                        noise.append(wave)
                    else:
                        audio.append(one_second(wave))
                        out.append(labels[i])
            start += size
    if noise:
        for i in range(per):
            long = noise[i % len(noise)]
            at = rng.integers(len(long) - CLIP)
            audio.append(one_second(long[at : at + CLIP]))
            out.append(SILENCE)
    return np.stack(audio), np.array(out)


def one_second(wave, peak=0.5):
    """A clip cut or padded to one second, its loudest sample at `peak` of full scale, as int16."""
    wave = np.pad(wave, (0, max(0, CLIP - len(wave))))[:CLIP]
    return to_int16(wave * (peak / max(float(np.abs(wave).max()), 1e-8)))


def twelve(raw):
    """The usual twelve-way task: ten command words, any other word, and silence."""
    out = np.full(len(raw), UNKNOWN)
    out[raw < 10] = raw[raw < 10]
    out[raw == 35] = SILENCE
    return out


def to_float(audio):
    return audio.astype(np.float32) / 32768


def to_int16(waves):
    """Back to 16-bit samples, as a file would store them."""
    return np.clip(np.round(np.asarray(waves) * 32768), -32768, 32767).astype(np.int16)


# --- features -------------------------------------------------------------------------------------------------------


def _mel_matrix(n_fft=512, mels=MELS, rate=RATE):
    def hz_to_mel(f):
        return 2595 * np.log10(1 + f / 700)

    edges = 700 * (10 ** (np.linspace(hz_to_mel(60), hz_to_mel(rate / 2), mels + 2) / 2595) - 1)
    bins = np.floor((n_fft + 1) * edges / rate).astype(int)
    matrix = np.zeros((mels, n_fft // 2 + 1), np.float32)
    for m in range(1, mels + 1):
        left, centre, right = bins[m - 1], bins[m], bins[m + 1]
        matrix[m - 1, left:centre] = (np.arange(left, centre) - left) / max(centre - left, 1)
        matrix[m - 1, centre:right] = (right - np.arange(centre, right)) / max(right - centre, 1)
    return torch.from_numpy(matrix)


_MEL = _mel_matrix()


def logmel(waves):
    """Log mel spectrogram of each clip: (clips, 40 mel bands, 101 frames), each clip's loudness left as it is."""
    x = torch.as_tensor(np.asarray(waves, np.float32))
    window = torch.hann_window(WINDOW)
    # a chunk at a time: the transform of 20,000 clips at once needs over 10 GB
    out = torch.empty(len(x), MELS, 1 + x.shape[1] // HOP)
    for i in range(0, len(x), CHUNK):
        spec = torch.stft(x[i : i + CHUNK], 512, HOP, WINDOW, window=window, return_complex=True).abs() ** 2
        out[i : i + CHUNK] = torch.log(_MEL @ spec + 1e-6)
    return out


def mfcc_summary(waves, coefficients=13):
    """Per clip: mean and spread of the first mel-cepstral coefficients over time. The cheap, classical features."""
    mel = logmel(waves)
    k = torch.arange(MELS)
    basis = torch.cos(torch.pi / MELS * (k[None, :] + 0.5) * torch.arange(coefficients)[:, None])
    cep = torch.einsum("cm,bmt->bct", basis, mel)
    return torch.cat([cep.mean(dim=2), cep.std(dim=2)], dim=1).numpy()


# --- planting copies ------------------------------------------------------------------------------------------------

COPIES = ("quieter", "noisy", "shifted", "band-limited", "speed 0.9", "all of the above")


def make_copy(wave, kind, rng):
    """A copy of one float clip as another system would hand it back: the same recording, changed on its way through."""
    x = wave.astype(np.float32).copy()
    if kind in ("quieter", "all of the above"):
        x *= 10 ** (rng.uniform(-18, -6) / 20)
    if kind in ("shifted", "all of the above"):
        x = np.roll(x, int(rng.integers(-3200, 3200)))
    if kind in ("band-limited", "all of the above"):
        spectrum = np.fft.rfft(x)
        spectrum[int(len(spectrum) * rng.uniform(0.35, 0.5)) :] = 0  # nothing above 3-4 kHz
        x = np.fft.irfft(spectrum, len(x)).astype(np.float32)
    if kind == "speed 0.9":
        x = np.interp(np.arange(len(x)) * 0.9, np.arange(len(x)), x, right=0).astype(np.float32)
    if kind in ("noisy", "all of the above"):
        power = max(float(np.mean(x**2)), 1e-10)
        x += rng.normal(0, np.sqrt(power / 10 ** (rng.uniform(5, 15) / 10)), len(x)).astype(np.float32)
    return x


# --- the three ways to represent a clip -----------------------------------------------------------------------------


def peaks(waves, per_frame=1, margin=2):
    """Spectral peaks of each clip, as lists of (frame, band): each frame's loudest mel band, if a local maximum."""
    mel = logmel(waves).numpy()
    out = []
    for m in mel:
        found = []
        for t in range(m.shape[1]):
            for b in np.argsort(m[:, t])[::-1][:per_frame]:
                lo, hi = max(0, b - margin), min(m.shape[0], b + margin + 1)
                if m[b, t] >= m[lo:hi, max(0, t - margin) : t + margin + 1].max() and m[b, t] > m.max() - 8:
                    found.append((t, int(b)))
        out.append(found)
    return out


def hashes(found, fan=5, window=40):
    """Pair each peak with the next few peaks: a hash is (band, other band, frames apart), wherever in the clip."""
    out = []
    for i, (t, b) in enumerate(found):
        for t2, b2 in found[i + 1 : i + 1 + fan]:
            if 0 < t2 - t <= window:
                out.append((b, b2, t2 - t))
    return out


class FingerprintIndex:
    """An inverted index from hash to clips: a lookup counts how many hashes a query shares with each clip."""

    def __init__(self, waves):
        self.table = defaultdict(list)
        for clip, found in enumerate(peaks(waves)):
            for h in set(hashes(found)):
                self.table[h].append(clip)
        self.size = len(waves)

    def query(self, waves, top=10):
        """For each query clip, the `top` clips sharing most hashes, as (ids, counts). Candidates for the next step."""
        ids, counts = [], []
        for found in peaks(waves):
            tally = defaultdict(int)
            for h in set(hashes(found)):
                for clip in self.table.get(h, ()):
                    tally[clip] += 1
            best = sorted(tally.items(), key=lambda kv: -kv[1])[:top]
            best += [(-1, 0)] * (top - len(best))
            ids.append([c for c, _ in best])
            counts.append([n for _, n in best])
        return np.array(ids), np.array(counts)


class Net(nn.Module):
    """A small convolutional network on log mel spectrograms. `embed` gives the vector before the last layer."""

    def __init__(self, classes=12, width=32, dim=64):
        super().__init__()
        layers, channels = [], 1
        for out in (width, width * 2, width * 2):
            layers += [nn.Conv2d(channels, out, 3, padding=1), nn.BatchNorm2d(out), nn.ReLU(), nn.MaxPool2d(2)]
            channels = out
        self.body = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.project = nn.Linear(channels, dim)
        self.head = nn.Linear(dim, classes)

    def embed(self, mel):
        return self.project(self.body(normalise(mel)[:, None]))

    def forward(self, mel):
        return self.head(torch.relu(self.embed(mel)))


def normalise(mel):
    """Each clip's spectrogram minus its own mean, over bands and time: the net sees shape, not loudness."""
    return (mel - mel.mean(dim=(1, 2), keepdim=True)) / (mel.std(dim=(1, 2), keepdim=True) + 1e-3)


def _progress(what, seed, epoch, epochs, started, loss):
    spent = time.time() - started
    LOG.info(
        "%s seed %d: epoch %d/%d, loss %.3f, %.0f s spent, %.0f s left, %d threads, peak memory %.1f GB",
        what, seed, epoch, epochs, loss, spent, spent / epoch * (epochs - epoch),
        torch.get_num_threads(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
    )  # fmt: skip


def train_classifier(waves, labels, epochs=8, seed=0, batch=128):
    """Train the network to name the word. Returns the trained net."""
    torch.manual_seed(seed)
    net = Net()
    mel = logmel(to_float(waves))
    y = torch.as_tensor(labels)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    steps = epochs * (len(y) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps)
    g = torch.Generator().manual_seed(seed)
    started = time.time()
    for epoch in range(1, epochs + 1):
        net.train()
        order = torch.randperm(len(y), generator=g)
        for i in range(len(y) // batch):
            idx = order[i * batch : (i + 1) * batch]
            loss = nn.functional.cross_entropy(net(mel[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        _progress("classifier", seed, epoch, epochs, started, loss.item())
    return net.eval()


def train_matcher(waves, epochs=6, seed=0, batch=128, temperature=0.1):
    """Train the network to put two altered copies of one clip together and other clips apart, without word labels."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net()
    floats = to_float(waves)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    steps = epochs * (len(floats) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps)
    # speed is never shown: it is held back to see if the net generalises
    kinds = [k for k in COPIES if k != "speed 0.9"]
    started = time.time()
    for epoch in range(1, epochs + 1):
        net.train()
        order = rng.permutation(len(floats))
        for i in range(len(floats) // batch):
            idx = order[i * batch : (i + 1) * batch]
            a = logmel(np.stack([make_copy(floats[j], kinds[rng.integers(len(kinds))], rng) for j in idx]))
            b = logmel(np.stack([make_copy(floats[j], kinds[rng.integers(len(kinds))], rng) for j in idx]))
            za = nn.functional.normalize(net.embed(a), dim=1)
            zb = nn.functional.normalize(net.embed(b), dim=1)
            logits = za @ zb.T / temperature
            target = torch.arange(len(idx))
            loss = (nn.functional.cross_entropy(logits, target) + nn.functional.cross_entropy(logits.T, target)) / 2
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        _progress("matcher", seed, epoch, epochs, started, loss.item())
    return net.eval()


@torch.no_grad()
def embed(net, waves, batch=512):
    """Unit-length embedding of each clip."""
    out = [
        nn.functional.normalize(net.embed(logmel(to_float(waves[i : i + batch]))), dim=1)
        for i in range(0, len(waves), batch)
    ]
    return torch.cat(out).numpy()


@torch.no_grad()
def predict(net, waves, batch=512):
    return np.concatenate(
        [net(logmel(to_float(waves[i : i + batch]))).argmax(1).numpy() for i in range(0, len(waves), batch)]
    )


# --- matching -------------------------------------------------------------------------------------------------------


def nearest(index, queries, top=10):
    """The `top` nearest rows of `index` to each query by cosine, as (ids, similarities). Both are unit length."""
    sims = queries @ index.T
    ids = np.argsort(-sims, axis=1)[:, :top]
    return ids, np.take_along_axis(sims, ids, axis=1)


def alignment_score(a, b, max_shift=60):
    """How alike two clips' spectrograms are at the best shift of up to `max_shift` frames: the cross-check.

    The score is the Pearson correlation of the log mel values where the two overlap, so a quieter copy scores as high
    as a loud one, and 1 is the most any pair can score. Everything more than 8 log units (35 dB) below a clip's
    loudest cell counts as equally quiet: otherwise digital silence, or a band cut off altogether, decides the score.
    """
    a, b = (m.maximum(m.amax(dim=(1, 2), keepdim=True) - 8) for m in (logmel(a), logmel(b)))
    best = np.full(len(a), -1.0)
    for shift in range(-max_shift, max_shift + 1, 2):
        x, y = (a[:, :, shift:], b[:, :, : b.shape[2] - shift]) if shift >= 0 else (a[:, :, :shift], b[:, :, -shift:])
        x, y = x - x.mean(dim=(1, 2), keepdim=True), y - y.mean(dim=(1, 2), keepdim=True)
        spread = ((x * x).sum(dim=(1, 2)) * (y * y).sum(dim=(1, 2))).sqrt()
        best = np.maximum(best, ((x * y).sum(dim=(1, 2)) / spread.clamp(min=1e-8)).numpy())
    return best
