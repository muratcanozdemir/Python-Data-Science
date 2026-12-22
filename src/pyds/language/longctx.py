"""Does a longer context help? An LSTM, a Transformer and a Mamba-style model reading enwik8 at 256 to 4096 bytes.

Every model is scored on the same bytes: the last `TAIL` bytes of windows that end at the same places, whatever the
context. Only the amount of text before those bytes differs. Bytes that continue a string seen earlier in the window
are also scored on their own, by how far back that string was, which is where a long memory has to pay off.
"""

import itertools
import json
import math
import resource
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pyds.language import charlm, longmem

TAIL, GRAM = 128, 9  # scored bytes per window; a byte "repeats" when it and the 8 before it appeared earlier
EDGES = (0, 64, 256, 1024, 4096)  # distances back to the earlier copy, in bytes
KINDS = longmem.KINDS


def build(kind, width, context, state=4):
    if kind == "Mamba":
        return longmem.Mamba(charlm.VOCABULARY, width, layers=2, state=state)
    model = charlm.build(kind, width, context, layers=2, **({} if kind == "LSTM" else {"heads": 4}))
    if kind == "LSTM":  # forget gates start open, as is usual, so the memory is not wiped from the first step
        for name, p in model.lstm.named_parameters():
            if name.startswith("bias_hh"):
                p.data[p.numel() // 4 : p.numel() // 2] = 1.0
    return model


def width_for(kind, target, context=256, state=4):
    with torch.device("meta"):
        return min(range(8, 1025, 8), key=lambda w: abs(charlm.weights(build(kind, w, context, state)) - target))


def distances(window, gram=GRAM):
    """For each position, how far back the same `gram` bytes (ending there) last appeared, or 0 if they did not."""
    seen, out = {}, np.zeros(len(window), dtype=np.int64)
    raw = bytes(window.tolist()) if hasattr(window, "tolist") else bytes(window)
    for t in range(gram - 1, len(raw)):
        piece = raw[t - gram + 1 : t + 1]
        if piece in seen:
            out[t] = t - seen[piece]
        seen[piece] = t
    return out


@torch.inference_mode()
def tail_bits(model, data, ends, context, batch=None):
    """Bits for each of the last TAIL bytes before every `end`, and how far back each one repeats (0 = new)."""
    model.eval()
    bits, back = [], []
    for part in ends.split(batch or eval_batch(context)):
        starts = part - context
        x, y = charlm.take(data, starts, context)
        logits = model(x)[0][:, -TAIL:]
        loss = F.cross_entropy(logits.flatten(0, 1), y[:, -TAIL:].flatten(), reduction="none") / math.log(2)
        bits.append(loss.view(len(part), TAIL))
        for row in y:  # y[t] is the byte at t + 1; a repeat of the 9 bytes ending there is a repeat of the target
            back.append(torch.from_numpy(distances(row)[-TAIL:]))
    return torch.cat(bits), torch.stack(back)


def by_distance(bits, back):
    """Mean bits for new bytes and for repeated ones, by how far back the earlier copy was. NaN where none exist."""
    out = {"new": bits[back == 0].mean().item() if (back == 0).any() else float("nan")}
    for low, high in itertools.pairwise(EDGES):
        mask = (back > low) & (back <= high)
        out[f"{low + 1}-{high}"] = bits[mask].mean().item() if mask.any() else float("nan")
        out[f"count {low + 1}-{high}"] = int(mask.sum())
    return out


def eval_batch(context, tokens=16384):
    """Windows to score at once. Scoring a big batch of long windows is what made Mamba need 11.6 GB."""
    return max(1, tokens // context)


def key(run):
    name = "{kind}-ctx{context}-{steps}x{batch}-rate{rate:g}-seed{seed}".format(**run)
    return name + (f"-size{run['size']}" if run["size"] != 400_000 else "")  # 0.4M runs keep their original names


def one_run(run, corpus, folder, threads, *, windows=500):
    """Train one network and write what happened to a file of its own. A run already written is not repeated."""
    path = Path(folder) / f"{key(run)}.json"
    if path.exists():
        return json.loads(path.read_text())
    path.parent.mkdir(
        parents=True, exist_ok=True
    )  # before training, so a finished run is never lost to a missing folder
    torch.set_num_threads(threads)
    torch.manual_seed(run["seed"])
    data = charlm.load_enwik8(corpus)
    train_end, valid_end = run.get("split", (charlm.TRAIN_END, charlm.VALID_END))
    width = width_for(run["kind"], run["size"], run["context"], run.get("state", 4))
    model = build(run["kind"], width, run["context"], run.get("state", 4))

    def report(step, score, seconds):
        left = seconds / step * (run["steps"] - step)
        memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        print(
            f"{time.strftime('%H:%M:%S')} {key(run)} width {width} step {step}/{run['steps']} valid {score:.3f} bits, "
            f"{seconds / 60:.1f} min done, {left / 60:.1f} left, {threads} threads, {memory:.1f} GB peak",
            flush=True,
        )

    history = charlm.train(
        model,
        data[:train_end],
        data[train_end:valid_end],
        context=run["context"],
        batch=run["batch"],
        steps=run["steps"],
        rate=run["rate"],
        every=run["every"],
        seed=run["seed"],
        windows=run.get("windows", 128),
        report=report,
        eval_batch=eval_batch(run["context"]),
    )
    result = run | {"width": width, "weights": charlm.weights(model), "history": history}
    if not run.get("sweep"):
        test = data[valid_end:]
        reach = run.get("reach", 4096)  # the longest context, so that the same ends serve every one of them
        ends = torch.linspace(reach + 1, len(test) - 1, windows).long()
        bits, back = tail_bits(model, test, ends, run["context"])
        result |= {"test": bits.mean().item(), "by_distance": by_distance(bits, back)}
        torch.save(model.state_dict(), path.with_suffix(".pt"))
    partial = path.with_suffix(".part")
    partial.write_text(json.dumps(result))
    partial.replace(path)
    return result
