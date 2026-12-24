"""Distilling a small language model: how much is a teacher's opinion of each word worth, next to more text?

The text is WikiText-103 (Merity, Xiong, Bradbury and Socher, "Pointer sentinel mixture models", 2016; CC BY-SA 3.0),
read with the tokeniser of Pythia (Biderman et al., "Pythia: a suite for analyzing large language models across
training and scaling", 2023; Apache-2.0), whose 70-million-weight model plays the teacher. Distillation is the idea of
Hinton, Vinyals and Dean ("Distilling the knowledge in a neural network", 2015): train the small network on the
teacher's whole probability for the next word instead of only on the word that happened to follow.

Two changes keep it affordable on a laptop. The student reads the 4,096 most common tokens and one token for "any
other", and the teacher's probabilities are pooled the same way, so every model is scored on the same small question.
And the teacher is run once on each training text; what it said is kept, as its 32 likeliest answers per position and
the mass left over, so the student never has to wait for it again.
"""

import copy
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from pyds.language.charlm import Transformer, weights

DATASET, DATASET_REVISION = "Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3"
TEACHERS = {  # name: (repository, commit)
    "pythia-70m": ("EleutherAI/pythia-70m", "a39f36b100fe8a5377810d56c3f4789b9c53ac42"),
    "pythia-160m": ("EleutherAI/pythia-160m", "50f5173d932e8e61f858120bcb800b97af589f46"),
}
FILES = {
    "train": "wikitext-103-raw-v1/train-00000-of-00002.parquet",
    "valid": "wikitext-103-raw-v1/validation-00000-of-00001.parquet",
    "test": "wikitext-103-raw-v1/test-00000-of-00001.parquet",
}
VOCABULARY = 4096  # tokens the student can name; one more class stands for every other token
CONTEXT = 128  # tokens a model reads before it must guess the next
TOP = 32  # answers of the teacher that are kept, per position
DISCOUNT = 0.75  # how much of each count the trigram model sets aside for tokens it has not seen


# --- Text ------------------------------------------------------------------------------


def tokeniser(teacher="pythia-70m"):
    from transformers import AutoTokenizer

    repository, revision = TEACHERS[teacher]
    return AutoTokenizer.from_pretrained(repository, revision=revision)


def read_tokens(folder, split, limit, teacher="pythia-70m"):
    """The first `limit` tokens of a split, as the teacher's tokeniser reads them. Kept in `folder` once made."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"tokens-{split}-{limit}.npy"
    if path.exists():
        return np.load(path)
    from huggingface_hub import hf_hub_download

    table = pd.read_parquet(hf_hub_download(DATASET, FILES[split], repo_type="dataset", revision=DATASET_REVISION))
    tok, ids, total = tokeniser(teacher), [], 0
    for start in range(0, len(table), 2000):
        part = tok("".join(table.text.iloc[start : start + 2000]))["input_ids"]
        ids.append(np.asarray(part, np.uint32))
        total += len(part)
        if total >= limit:
            break
    tokens = np.concatenate(ids)[:limit].astype(np.uint16)
    np.save(path, tokens)
    return tokens


def vocabulary_map(tokens, size=VOCABULARY, universe=50_304):
    """An array giving each token its short id: 0 to size-1 for the commonest, `size` for all the rest."""
    counts = np.bincount(tokens.astype(np.int64), minlength=universe)
    mapping = np.full(universe, size, np.uint16)
    commonest = np.argsort(-counts, kind="stable")[:size]
    mapping[commonest] = np.arange(size)
    return mapping


def windows_of(tokens, context=CONTEXT):
    """Whole windows of context+1 tokens, each starting where the last one's input ended (they share one token)."""
    count = (len(tokens) - 1) // context
    return tokens[np.arange(context + 1)[None] + context * np.arange(count)[:, None]]


# --- The teacher ----------------------------------------------------------------------


def load_teacher(teacher="pythia-70m"):
    from transformers import AutoModelForCausalLM

    repository, revision = TEACHERS[teacher]
    return AutoModelForCausalLM.from_pretrained(repository, revision=revision).eval()


@torch.inference_mode()
def ask_teacher(teacher, windows, mapping, folder, *, model=None, top=TOP, batch=8, report=None):
    """The teacher's pooled answer at every position of every window, kept in `folder` and resumed if stopped.

    For each position: the `top` likeliest short ids, their probabilities, and the probability the teacher gives to
    the token that really came next (to score the teacher itself). Returns a dictionary of arrays. `model` is for
    tests: anything that maps token ids to an object with `.logits`.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    count = len(windows)
    shape = (count, windows.shape[1] - 1)
    arrays = {}
    for key, dtype, extra in (("index", np.uint16, (top,)), ("prob", np.float16, (top,)), ("true", np.float32, ())):
        path = folder / f"{key}.npy"
        mode = "r+" if path.exists() else "w+"
        arrays[key] = np.lib.format.open_memmap(path, mode=mode, dtype=dtype, shape=shape + extra)
    done_path = folder / "done.txt"
    done = int(done_path.read_text()) if done_path.exists() else 0
    if done < count:
        if model is None:
            model = load_teacher(teacher)
        lookup = torch.from_numpy(mapping.astype(np.int64))
        started = time.perf_counter()
        for start in range(done, count, batch):
            block = torch.from_numpy(windows[start : start + batch].astype(np.int64))
            logits = model(block[:, :-1]).logits[..., : len(mapping)]
            probs = logits.float().softmax(-1)
            pooled = torch.zeros(*probs.shape[:2], VOCABULARY + 1).index_add_(2, lookup, probs)
            weight, index = pooled.topk(top, dim=-1)
            true = pooled.gather(2, lookup[block[:, 1:]][..., None])[..., 0]
            end = start + len(block)
            arrays["index"][start:end] = index.numpy().astype(np.uint16)
            arrays["prob"][start:end] = weight.numpy().astype(np.float16)
            arrays["true"][start:end] = true.numpy()
            done_path.write_text(str(end))
            if report:
                report(end, count, time.perf_counter() - started)
        for array in arrays.values():
            array.flush()
    return {key: np.load(folder / f"{key}.npy", mmap_mode="r") for key in arrays}


def teacher_bits(answers):
    """Average bits the teacher needs per token of the text it was asked about (pooled vocabulary)."""
    return float(-np.log2(np.maximum(np.asarray(answers["true"], np.float64), 1e-9)).mean())


# --- The student ----------------------------------------------------------------------


def student(width, layers, heads=4):
    return Transformer(VOCABULARY + 1, width, CONTEXT, layers=layers, heads=heads)


def soft_loss(logits, index, prob):
    """Cross-entropy of the student against the teacher's kept answers, with the rest pooled into one more answer.

    The teacher says `prob` for each of its likeliest `index` and the remainder for everything else together; the
    student is asked to match that, so a student that spreads the remainder sensibly is not punished for it.
    """
    log_all = logits.log_softmax(-1)
    chosen = log_all.gather(-1, index.long())
    rest_teacher = (1.0 - prob.sum(-1)).clamp(min=0.0)
    rest_student = (1.0 - chosen.exp().sum(-1)).clamp(min=1e-6).log()
    return -((prob * chosen).sum(-1) + rest_teacher * rest_student).mean()


@torch.inference_mode()
def score(model, windows, mapping, batch=64):
    """Average bits per token over every position of `windows`, in the pooled vocabulary."""
    model.eval()
    lookup = torch.from_numpy(mapping.astype(np.int64))
    total, count = 0.0, 0
    for start in range(0, len(windows), batch):
        block = lookup[torch.from_numpy(windows[start : start + batch].astype(np.int64))]
        loss = F.cross_entropy(model(block[:, :-1])[0].flatten(0, 1), block[:, 1:].flatten(), reduction="sum")
        total += loss.item()
        count += block[:, 1:].numel()
    return total / count / math.log(2)


def train(
    model,
    windows,
    mapping,
    valid,
    *,
    steps,
    batch,
    rate,
    seed,
    answers=None,
    mix=0.5,
    every=100,
    report=None,
):
    """Train for a fixed number of updates and keep the weights that scored best on the validation text.

    With `answers` (the teacher's kept answers for these windows) the loss is `mix` of the soft loss plus the rest of
    the ordinary loss against the word that came next; without, only the ordinary one.
    """
    torch.manual_seed(seed)
    draw = np.random.default_rng(seed)
    lookup = torch.from_numpy(mapping.astype(np.int64))
    optimiser = torch.optim.AdamW(model.parameters(), rate, weight_decay=0.1)
    warm = max(1, steps // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser,
        lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))),
    )
    history, best, kept, started = [], math.inf, None, time.perf_counter()
    for step in range(1, steps + 1):
        model.train()
        pick = np.sort(draw.choice(len(windows), batch, replace=len(windows) < batch))
        block = lookup[torch.from_numpy(windows[pick].astype(np.int64))]
        logits = model(block[:, :-1])[0]
        loss = F.cross_entropy(logits.flatten(0, 1), block[:, 1:].flatten())
        if answers is not None:
            index = torch.from_numpy(np.asarray(answers["index"][pick]).astype(np.int64))
            prob = torch.from_numpy(np.asarray(answers["prob"][pick]).astype(np.float32))
            loss = (1 - mix) * loss + mix * soft_loss(logits, index, prob)
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        schedule.step()
        if step % every == 0 or step == steps:
            value = score(model, valid, mapping)
            history.append({"step": step, "valid": value, "seconds": time.perf_counter() - started})
            if value < best or kept is None:
                best, kept = value, copy.deepcopy(model.state_dict())
            if report:
                report(step, steps, value, time.perf_counter() - started)
    model.load_state_dict(kept)
    return history


def run_key(spec):
    soft = f"-soft{spec['mix']:g}" if spec.get("soft") else "-hard"
    size = f"{spec.get('width', 256)}x{spec.get('layers', 4)}"
    return f"{spec['tokens']}{soft}-seed{spec['seed']}-rate{spec['rate']:g}-{spec['steps']}x{spec['batch']}-{size}"


def one_run(spec, folder, windows, mapping, valid, test, answers=None, report=None):
    """Train one student on the first `spec['tokens']` tokens and write what happened to a file of its own.

    A run already written is not repeated. `windows` and `answers` are for the whole text; only a prefix is used.
    """
    import json

    path = Path(folder) / f"{run_key(spec)}.json"
    if path.exists():
        return json.loads(path.read_text())
    Path(folder).mkdir(parents=True, exist_ok=True)
    count = spec["tokens"] // CONTEXT
    model = student(spec.get("width", 256), spec.get("layers", 4))
    started = time.perf_counter()
    history = train(
        model,
        windows[:count],
        mapping,
        valid,
        steps=spec["steps"],
        batch=spec["batch"],
        rate=spec["rate"],
        seed=spec["seed"],
        answers=answers if spec.get("soft") else None,
        mix=spec.get("mix", 0.5),
        every=spec.get("every", 100),
        report=report,
    )
    result = {
        **spec,
        "weights": weights(model),
        "history": history,
        "valid_bits": min(h["valid"] for h in history),
        "test_bits": score(model, test, mapping),
        "seconds": time.perf_counter() - started,
    }
    path.write_text(json.dumps(result))
    return result


# --- A simple baseline: a trigram model -----------------------------------------------


class Trigram:
    """Interpolated Kneser-Ney with one discount: the classic n-gram language model, over the pooled vocabulary.

    The top level counts trigrams; the levels below count in how many different contexts a word has been seen
    (Kneser and Ney, "Improved backing-off for m-gram language modeling", 1995), so a word that only ever follows one
    other word earns little as a guess after a new one.
    """

    def __init__(self, ids, size=VOCABULARY + 1, discount=DISCOUNT):
        ids = np.asarray(ids, np.int64)
        self.size, self.d = size, discount
        u, v, w = ids[:-2], ids[1:-1], ids[2:]
        keys = u * size * size + v * size + w
        self.tri = self._count(keys)
        self.tri_total = self._count(u * size + v)  # how often each (u, v) occurred
        types = np.array(list(self.tri), np.int64)  # distinct trigrams
        self.tri_types = self._count(types // size)  # distinct w after each (u, v)
        self.cont = self._count(types % (size * size))  # distinct u before each (v, w)
        pairs = np.array(list(self.cont), np.int64)
        self.cont_total = {}
        for key, count in self.cont.items():
            self.cont_total[key // size] = self.cont_total.get(key // size, 0) + count
        self.cont_types = self._count(pairs // size)  # distinct w after each v
        self.uni = self._count(pairs % size)  # distinct v before each w
        self.uni_total = len(pairs)

    @staticmethod
    def _count(keys):
        unique, counts = np.unique(keys, return_counts=True)
        return dict(zip(unique.tolist(), counts.tolist(), strict=True))

    def _bigram(self, v, w):
        lower = (self.uni.get(w, 0) + 0.5) / (self.uni_total + 0.5 * self.size)
        total = self.cont_total.get(v, 0)
        if not total:
            return lower
        c = self.cont.get(v * self.size + w, 0)
        return max(c - self.d, 0.0) / total + self.d * self.cont_types[v] / total * lower

    def probability(self, u, v, w):
        lower = self._bigram(v, w)
        n = self.tri_total.get(u * self.size + v, 0)
        if not n:
            return lower
        c = self.tri.get((u * self.size + v) * self.size + w, 0)
        return max(c - self.d, 0.0) / n + self.d * self.tri_types[u * self.size + v] / n * lower

    def bits(self, windows, mapping):
        """Average bits per token over every position of `windows` that has two tokens behind it."""
        block = mapping[np.asarray(windows, np.int64)].astype(np.int64)
        total, count = 0.0, 0
        for row in block:
            for t in range(1, len(row) - 1):
                total -= math.log2(self.probability(int(row[t - 1]), int(row[t]), int(row[t + 1])))
                count += 1
        return total / count


__all__ = [
    "CONTEXT",
    "TOP",
    "VOCABULARY",
    "Trigram",
    "ask_teacher",
    "load_teacher",
    "one_run",
    "read_tokens",
    "score",
    "soft_loss",
    "student",
    "teacher_bits",
    "train",
    "vocabulary_map",
    "weights",
    "windows_of",
]
