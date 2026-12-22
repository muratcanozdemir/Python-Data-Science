"""An LSTM and a Transformer with rotary positions and a key-value cache, for one next-character task."""

import copy
import json
import math
import resource
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

# At high learning rates an LSTM's gradients can shrink to "denormal" numbers, which a CPU handles many times more
# slowly. Counting them as zero changes nothing that matters. It has to be set before PyTorch starts its threads.
torch.set_flush_denormal(True)


class LSTM(nn.Module):
    def __init__(self, vocabulary, width, layers=2, dropout=0.0):
        super().__init__()
        self.embed = nn.Embedding(vocabulary, width)
        self.lstm = nn.LSTM(width, width, layers, batch_first=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(width, vocabulary)

    def forward(self, ids, state=None):
        """Scores for the character after each position, and the running memory to carry on from."""
        x, state = self.lstm(self.embed(ids), state)
        return self.out(self.drop(x)), state


def rotate(x, offset, base=10_000.0):
    """Rotary position embedding: turn each pair of numbers by an angle that grows with position.

    The dot product of a turned query and a turned key then depends only on how far apart they are.
    """
    length, size = x.shape[-2:]
    positions = torch.arange(offset, offset + length, device=x.device, dtype=torch.float32)
    speeds = base ** (-torch.arange(0, size, 2, device=x.device, dtype=torch.float32) / size)
    angles = torch.outer(positions, speeds)
    cos, sin = angles.cos(), angles.sin()
    first, second = x[..., 0::2], x[..., 1::2]
    return torch.stack([first * cos - second * sin, first * sin + second * cos], dim=-1).flatten(-2)


class Block(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm_attention, self.norm_feed = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.join = nn.Linear(width, width, bias=False)
        self.feed = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, past, keep):
        batch, length, width = x.shape
        q, k, v = (
            part.view(batch, length, self.heads, width // self.heads).transpose(1, 2)
            for part in self.qkv(self.norm_attention(x)).chunk(3, dim=-1)
        )
        offset = 0 if past is None else past[2]
        q, k = rotate(q, offset), rotate(k, offset)
        if past is not None:
            if length != 1:
                raise ValueError("with a cache, feed one character at a time")
            k, v = torch.cat([past[0], k], dim=2), torch.cat([past[1], v], dim=2)
        attended = F.scaled_dot_product_attention(
            q, k, v, is_causal=past is None, dropout_p=self.dropout if self.training else 0.0
        )
        x = x + self.drop(self.join(attended.transpose(1, 2).reshape(batch, length, width)))
        x = x + self.drop(self.feed(self.norm_feed(x)))
        # The oldest keys are dropped once the cache holds as much as one window of context.
        return x, (k[:, :, -(keep - 1) :], v[:, :, -(keep - 1) :], offset + length)


class Transformer(nn.Module):
    def __init__(self, vocabulary, width, context, layers=4, heads=4, dropout=0.0):
        super().__init__()
        self.context = context
        self.embed = nn.Embedding(vocabulary, width)
        self.blocks = nn.ModuleList(Block(width, heads, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, vocabulary)

    def forward(self, ids, state=None):
        """Scores for the character after each position. `state` holds each block's keys and values."""
        x = self.embed(ids)
        new = []
        for block, past in zip(self.blocks, state or [None] * len(self.blocks), strict=True):
            x, cache = block(x, past, self.context)
            new.append(cache)
        return self.out(self.norm(x)), new


def weights(model):
    return sum(p.numel() for p in model.parameters())


# --- One corpus, one training recipe --------------------------------------------------

VOCABULARY = 256  # the text is read as bytes
TRAIN_END, VALID_END = 90_000_000, 95_000_000  # the usual 90 / 5 / 5 split of enwik8
KINDS = ("LSTM", "Transformer")


def load_enwik8(path):
    """The first 100 million bytes of English Wikipedia, as a tensor of byte values."""
    with zipfile.ZipFile(path) as archive:
        return torch.frombuffer(bytearray(archive.read("enwik8")), dtype=torch.uint8)


def build(kind, width, context, **kwargs):
    if kind == "LSTM":
        return LSTM(VOCABULARY, width, **kwargs)
    return Transformer(VOCABULARY, width, context, **kwargs)


def width_for(kind, target, context=256):
    """The width, in steps of 8, that brings a model closest to `target` weights."""
    with torch.device("meta"):
        return min(range(8, 1025, 8), key=lambda w: abs(weights(build(kind, w, context)) - target))


def take(data, starts, context):
    """Windows of `context` characters, and the same windows shifted by one: the targets."""
    block = data[starts[:, None] + torch.arange(context + 1)].long()
    return block[:, :-1], block[:, 1:]


@torch.inference_mode()
def bits(model, data, windows, context, batch=64):
    """Bits per character in each of `windows` evenly spaced windows.

    Only the second half of a window is scored, so every scored character has at least half a context behind it,
    and every model is scored on the same characters.
    """
    model.eval()
    starts = torch.linspace(0, len(data) - context - 1, windows).long()
    scores = []
    for part in starts.split(batch):
        x, y = take(data, part, context)
        logits = model(x)[0][:, context // 2 :]
        loss = F.cross_entropy(logits.flatten(0, 1), y[:, context // 2 :].flatten(), reduction="none")
        scores.append(loss.view(len(part), -1).mean(1) / math.log(2))
    return torch.cat(scores)


def train(model, data, valid, *, context, batch, steps, rate, every, seed, windows=256, report=None, eval_batch=64):
    """Train for a fixed number of updates, and keep the weights that did best on the validation text.

    The learning rate warms up over the first twentieth of the updates, then falls along a half cosine.
    """
    draw = torch.Generator().manual_seed(seed)
    optimiser = torch.optim.AdamW(model.parameters(), rate, weight_decay=0.1)
    warm = max(1, steps // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser,
        lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))),
    )
    history, best, kept = [], math.inf, None
    started = time.perf_counter()
    for step in range(1, steps + 1):
        model.train()
        x, y = take(data, torch.randint(len(data) - context - 1, (batch,), generator=draw), context)
        loss = F.cross_entropy(model(x)[0].flatten(0, 1), y.flatten())
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        schedule.step()
        if step % every == 0 or step == steps:
            score = bits(model, valid, windows, context, eval_batch).mean().item()
            history.append({"step": step, "valid": score, "seconds": time.perf_counter() - started})
            if kept is None or score < best:  # something to return even if training diverged
                best, kept = score, copy.deepcopy(model.state_dict())
            if report:
                report(step, score, time.perf_counter() - started)
    model.load_state_dict(kept)
    return history


def key(run):
    name = "{kind}-{size}-{megabytes}mb-seed{seed}-rate{rate:g}-{steps}x{batch}x{context}".format(**run)
    return name + (f"-dropout{run['dropout']:g}" if run.get("dropout") else "")


def one_run(run, corpus, folder, threads):
    """Train one network and write what happened to a file of its own. A run already written is not repeated."""
    path = Path(folder) / f"{key(run)}.json"
    if path.exists():
        return json.loads(path.read_text())
    torch.set_num_threads(threads)
    torch.manual_seed(run["seed"])
    data = load_enwik8(corpus)
    train_end, valid_end = run.get("split", (TRAIN_END, VALID_END))
    width = width_for(run["kind"], run["size"], run["context"])
    model = build(run["kind"], width, run["context"], dropout=run.get("dropout", 0.0))

    def report(step, score, seconds):
        left = seconds / step * (run["steps"] - step)
        memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        print(
            f"{time.strftime('%H:%M:%S')} {key(run)} step {step}/{run['steps']} valid {score:.3f} bits, "
            f"{seconds / 60:.1f} min done, {left / 60:.1f} left, {threads} threads, {memory:.1f} GB peak",
            flush=True,
        )

    history = train(
        model,
        data[: min(run["megabytes"] * 1_000_000, train_end)],
        data[train_end:valid_end],
        context=run["context"],
        batch=run["batch"],
        steps=run["steps"],
        rate=run["rate"],
        every=run["every"],
        seed=run["seed"],
        windows=run.get("windows", 256),
        report=report,
    )
    test = bits(model, data[valid_end:], run.get("test_windows", 1000), run["context"])
    result = run | {
        "width": width,
        "weights": weights(model),
        "history": history,
        "test": test.mean().item(),
        "test_windows_bits": [round(v, 4) for v in test.tolist()],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path.with_suffix(".pt"))
    partial = path.with_suffix(".part")
    partial.write_text(json.dumps(result))
    partial.replace(path)
    return result


def run_all(runs, corpus, folder, threads=4):
    """Every run in turn, in the order given. Side by side they slow each other down more than they gain."""
    results = []
    for number, run in enumerate(runs, 1):
        if not (Path(folder) / f"{key(run)}.json").exists():
            print(f"{time.strftime('%H:%M:%S')} run {number} of {len(runs)}: {key(run)}", flush=True)
        results.append(one_run(run, corpus, folder, threads))
    return results


def load_model(result, folder):
    """The trained network behind a result."""
    model = build(result["kind"], result["width"], result["context"])
    model.load_state_dict(torch.load(Path(folder) / f"{key(result)}.pt", weights_only=True))
    return model.eval()


def count_bits(train, test, windows, context, order=5, smoothing=0.05):
    """Counting baseline: bits for each character, from how often it followed the `order - 1` before it.

    It backs off through shorter contexts, and is scored on the same characters as `bits`.
    """
    train, test = np.asarray(train, dtype=np.int64), np.asarray(test, dtype=np.int64)
    starts = np.linspace(0, len(test) - context - 1, windows).astype(int)
    positions = (starts[:, None] + np.arange(context // 2, context) + 1).ravel()
    p = np.full(len(positions), 1 / VOCABULARY)
    before, wanted = np.zeros(len(train), dtype=np.int64), np.zeros(len(positions), dtype=np.int64)
    for size in range(order):
        if size:  # read one character further back, as the next byte of each context's number
            before = before[1:] + (train[: len(train) - size] << 8 * (size - 1))
            wanted += test[positions - size] << 8 * (size - 1)
        pairs, pair_counts = np.unique(before * VOCABULARY + train[size:], return_counts=True)
        contexts, context_counts = np.unique(before, return_counts=True)
        seen = _look_up(pairs, pair_counts, wanted * VOCABULARY + test[positions])
        total = _look_up(contexts, context_counts, wanted)
        p = (seen + smoothing * VOCABULARY * p) / (total + smoothing * VOCABULARY)
    return -np.log2(p).reshape(windows, -1).mean(1)


def _look_up(keys, counts, wanted):
    """The count of each wanted key, or zero. `keys` are sorted."""
    index = np.minimum(np.searchsorted(keys, wanted), len(keys) - 1)
    return np.where(keys[index] == wanted, counts[index], 0)


def gap_interval(a, b, draws=2000, seed=0):
    """Mean of `a - b` over test windows, with a 95% bootstrap interval. `a` and `b` are scores window by window."""
    difference = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    means = difference[rng.integers(len(difference), size=(draws, len(difference)))].mean(1)
    return float(difference.mean()), *(float(v) for v in np.quantile(means, [0.025, 0.975]))


@torch.inference_mode()
def generate(model, prompt, length, temperature=0.8, seed=0, cache=True):
    """Continue `prompt` byte by byte.

    With `cache`, each step reads only the newest character and reuses what was computed for the earlier ones.
    Without it, the Transformer reads the whole window again every time.
    """
    model.eval()
    draw = torch.Generator().manual_seed(seed)
    context = getattr(model, "context", None)
    out = list(prompt)
    ids = torch.tensor([out[-context:] if context else out])
    state = None
    if cache and context:
        for i in range(ids.shape[1]):
            logits, state = model(ids[:, i : i + 1], state)
    else:
        logits, state = model(ids)
    for step in range(length):
        p = torch.softmax(logits[0, -1] / temperature, dim=0)
        out.append(int(torch.multinomial(p, 1, generator=draw)))
        if step == length - 1:
            break
        if cache:
            logits, state = model(torch.tensor([out[-1:]]), state)
        else:
            logits, _ = model(torch.tensor([out[-context:] if context else out]))
    return bytes(out)
