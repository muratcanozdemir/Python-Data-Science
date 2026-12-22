"""Recalling a fact from far back: an LSTM, a Transformer and a Mamba-style state-space model, as the text grows.

The task is built, not downloaded, so its length can be set freely. A few key-value pairs lie hidden among
filler tokens; at the end the model is asked for the value that goes with a key. Only the filler grows with the
length, so a longer sequence needs the same fact held for longer, not more facts.
"""

import json
import math
import resource
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from pyds.language import charlm

torch.set_flush_denormal(True)  # see charlm: denormal numbers make a CPU many times slower

KEYS, VALUES, FILLER = 16, 16, 8
KEY0, VALUE0, FILLER0 = 0, KEYS, KEYS + VALUES
ASK = FILLER0 + FILLER  # the token that opens a question
VOCABULARY = ASK + 1
KINDS = ("LSTM", "Transformer", "Mamba")


# --- The task --------------------------------------------------------------------------


def make_batch(size, length, *, pairs=4, questions=4, generator=None):
    """Sequences of `length` tokens, and the positions and answers a model is scored on.

    Each sequence is filler with `pairs` (key, value) pairs dropped in at random places, then `questions`
    triples `ASK key value`. The value in a triple is the one hidden earlier next to that key. A model is
    scored on the value, read off the position of the key.
    """
    tail = 3 * questions
    head = length - tail
    if head < 2 * pairs:
        raise ValueError(f"length {length} leaves no room for {pairs} pairs and {questions} questions")
    g = generator
    ids = torch.randint(FILLER0, ASK, (size, length), generator=g)
    slots = torch.rand(size, head // 2, generator=g).argsort(1)[:, :pairs] * 2
    keys = torch.rand(size, KEYS, generator=g).argsort(1)[:, :pairs] + KEY0
    values = torch.randint(VALUE0, VALUE0 + VALUES, (size, pairs), generator=g)
    rows = torch.arange(size)[:, None]
    ids[rows, slots], ids[rows, slots + 1] = keys, values
    asked = torch.randint(pairs, (size, questions), generator=g)
    where = (head + 3 * torch.arange(questions))[None]
    ids[:, where[0]] = ASK
    ids[rows, where + 1] = keys.gather(1, asked)
    answers = values.gather(1, asked)
    ids[rows, where + 2] = answers
    return ids, where[0] + 1, answers


# --- A Mamba-style model ---------------------------------------------------------------


def scan(log_decay, drive, chunk=32):
    """The recurrence h[t] = exp(log_decay[t]) * h[t-1] + drive[t], for every t, with few Python-level steps.

    The sequence is cut into chunks. All chunks run their own recurrence side by side, from zero; then the
    chunks' end states are passed on one chunk at a time; then each chunk is corrected for the state it began
    with. That is `chunk + length / chunk` loop steps instead of `length`, and the answer is the same.
    """
    batch, length, depth, size = log_decay.shape
    pad = -length % chunk
    if pad:
        log_decay = torch.cat([log_decay, log_decay.new_zeros(batch, pad, depth, size)], 1)
        drive = torch.cat([drive, drive.new_zeros(batch, pad, depth, size)], 1)
    chunks = (length + pad) // chunk
    logs, u = (x.view(batch, chunks, chunk, depth, size) for x in (log_decay, drive))
    a = logs.exp()
    # `unbind` once, not an index per step: indexing in a loop makes autograd build a full-size gradient each time.
    h, local = torch.zeros_like(u[:, :, 0]), []
    for a_t, u_t in zip(a.unbind(2), u.unbind(2), strict=True):
        h = a_t * h + u_t
        local.append(h)
    local = torch.stack(local, 2)
    through = logs.cumsum(2).exp()  # how much of a chunk's starting state is left at each step
    start, starts = torch.zeros_like(h[:, 0]), []
    for kept, added in zip(through[:, :, -1].unbind(1), local[:, :, -1].unbind(1), strict=True):
        starts.append(start)
        start = kept * start + added
    out = local + through * torch.stack(starts, 1)[:, :, None]
    return out.reshape(batch, chunks * chunk, depth, size)[:, :length]


def scan_slowly(log_decay, drive):
    """The same recurrence, one step at a time. Used to check `scan`."""
    decay = log_decay.exp()
    h, out = torch.zeros_like(drive[:, 0]), []
    for t in range(drive.shape[1]):
        h = decay[:, t] * h + drive[:, t]
        out.append(h)
    return torch.stack(out, 1)


class MambaBlock(nn.Module):
    """One selective state-space layer: how much each step writes to the memory, and how fast the memory
    fades, are decided by the token being read."""

    def __init__(self, width, state=16, expand=2, conv=4):
        super().__init__()
        self.inner, self.state, self.rank = expand * width, state, max(1, math.ceil(width / 16))
        self.norm = nn.LayerNorm(width)
        self.enter = nn.Linear(width, 2 * self.inner, bias=False)
        self.conv = nn.Conv1d(self.inner, self.inner, conv, groups=self.inner, padding=conv - 1)
        self.project = nn.Linear(self.inner, self.rank + 2 * state, bias=False)
        self.rate = nn.Linear(self.rank, self.inner)
        # The fade rates start spread between 0.001 and 0.1 per step, and the decay constants from 1 to `state`.
        with torch.no_grad():
            wanted = torch.exp(torch.rand(self.inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
            self.rate.bias.copy_(wanted + torch.log(-torch.expm1(-wanted)))
        self.log_decay = nn.Parameter(torch.log(torch.arange(1, state + 1).float()).repeat(self.inner, 1))
        self.skip = nn.Parameter(torch.ones(self.inner))
        self.leave = nn.Linear(self.inner, width, bias=False)

    def forward(self, x):
        length = x.shape[1]
        main, gate = self.enter(self.norm(x)).chunk(2, dim=-1)
        main = F.silu(self.conv(main.transpose(1, 2))[..., :length].transpose(1, 2))
        rate, write, read = self.project(main).split([self.rank, self.state, self.state], dim=-1)
        rate = F.softplus(self.rate(rate))  # (batch, length, inner): the step size
        log_decay = rate[..., None] * -torch.exp(self.log_decay)
        drive = rate[..., None] * write[:, :, None, :] * main[..., None]
        h = scan(log_decay, drive)
        y = (h * read[:, :, None, :]).sum(-1) + self.skip * main
        return x + self.leave(y * F.silu(gate))


class Mamba(nn.Module):
    def __init__(self, vocabulary, width, layers=2, state=16):
        super().__init__()
        self.embed = nn.Embedding(vocabulary, width)
        self.blocks = nn.ModuleList(MambaBlock(width, state) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, vocabulary)

    def forward(self, ids, state=None):
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x)
        return self.out(self.norm(x)), None


def build(kind, width, length=256):
    if kind == "LSTM":
        return charlm.LSTM(VOCABULARY, width, layers=2)
    if kind == "Transformer":
        return charlm.Transformer(VOCABULARY, width, length, layers=2, heads=4)
    return Mamba(VOCABULARY, width, layers=2)


def width_for(kind, target):
    """The width, in steps of 4, that brings a model closest to `target` weights."""
    with torch.device("meta"):
        return min(range(8, 513, 4), key=lambda w: abs(charlm.weights(build(kind, w)) - target))


def memory_floats(kind, width, length):
    """Numbers a model must keep to carry on reading after `length` tokens, not counting the weights."""
    if kind == "LSTM":
        return 2 * 2 * width  # hidden and cell state, two layers
    if kind == "Transformer":
        return 2 * 2 * length * width  # keys and values, two layers, every token so far
    block = MambaBlock(width)
    return 2 * (block.inner * block.state + block.inner * 3)  # the state, plus the convolution's last inputs


# --- Training and scoring --------------------------------------------------------------


def score(model, ids, where, answers):
    """Share of questions answered right."""
    logits = model(ids)[0][:, where]
    return (logits[..., VALUE0 : VALUE0 + VALUES].argmax(-1) + VALUE0 == answers).float().mean().item()


def train(kind, width, length, *, steps, rate, batch_tokens=32768, seed=0, pairs=4, questions=4, every=50, report=None):
    """Train from scratch on fresh sequences each step. Returns the model and a list of (step, loss, accuracy)."""
    torch.manual_seed(seed)
    model = build(kind, width, length)
    optimiser = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.01)
    size = max(4, batch_tokens // length)
    g = torch.Generator().manual_seed(seed)
    history, started = [], time.perf_counter()
    for step in range(1, steps + 1):
        for group in optimiser.param_groups:  # a short warm-up, then a cosine fall to a tenth
            warm = min(1.0, step / max(1, steps // 20))
            group["lr"] = rate * warm * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        model.train()
        ids, where, answers = make_batch(size, length, pairs=pairs, questions=questions, generator=g)
        logits = model(ids)[0][:, where, VALUE0 : VALUE0 + VALUES]
        loss = F.cross_entropy(logits.reshape(-1, VALUES), (answers - VALUE0).reshape(-1))
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        if step % every == 0 or step == steps:
            model.eval()
            with torch.inference_mode():
                accuracy = score(model, *make_batch(256, length, pairs=pairs, questions=questions, generator=g))
            history.append((step, loss.item(), accuracy))
            if report:
                elapsed = time.perf_counter() - started
                report(
                    kind=kind,
                    length=length,
                    step=step,
                    steps=steps,
                    loss=loss.item(),
                    accuracy=accuracy,
                    elapsed=elapsed,
                    eta=elapsed / step * (steps - step),
                )
    return model, history


def evaluate(model, length, *, draws=2000, seed=12345, pairs=4, questions=4):
    """Accuracy on a fixed set of fresh sequences, so every model faces the same questions."""
    g = torch.Generator().manual_seed(seed)
    model.eval()
    right = 0.0
    with torch.inference_mode():
        for _ in range(draws // 250):
            right += score(model, *make_batch(250, length, pairs=pairs, questions=questions, generator=g))
    return right / (draws // 250)


def step_time(kind, width, length, *, batch_tokens=32768, repeats=3):
    """Seconds for one training step, and the peak memory of this process afterwards in megabytes."""
    torch.manual_seed(0)
    model = build(kind, width, length)
    size = max(4, batch_tokens // length)
    ids, where, answers = make_batch(size, length)
    times = []
    for _ in range(repeats + 1):
        started = time.perf_counter()
        loss = F.cross_entropy(
            model(ids)[0][:, where, VALUE0 : VALUE0 + VALUES].reshape(-1, VALUES), (answers - VALUE0).reshape(-1)
        )
        loss.backward()
        times.append(time.perf_counter() - started)
    return min(times[1:]), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def save(result, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{result['kind']}-len{result['length']}-seed{result['seed']}-rate{result['rate']}"
    (folder / f"{name}.json").write_text(json.dumps(result))
