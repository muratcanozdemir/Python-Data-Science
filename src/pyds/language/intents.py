"""Which of 77 things a bank customer is asking about: three classifiers, and what each costs to run.

Banking77 (Casanueva et al., 2020): 13,083 customer-service queries with 77 intents, CC-BY-4.0,
https://github.com/PolyAI-LDN/task-specific-datasets. all-MiniLM-L6-v2: a small sentence encoder, Apache-2.0,
https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2. LoRA (Hu et al., 2021) is written out here.
"""

import csv
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from pyds.core.data import fetch

URL = (
    "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
    "57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data/"
)
MD5 = {"train": "cec64185f4197906aabce0781ef9a19b", "test": "8dcd9dc31b686c75ec1f24bf23c140cb"}
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
LENGTH = 96  # tokens; longer queries are cut off
LOG = logging.getLogger(__name__)


def load_banking77(folder):
    """Download once and check, then return {"train": (texts, intents), "test": (texts, intents)}."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    splits = {}
    for split, md5 in MD5.items():
        path = fetch(f"{URL}{split}.csv", folder / f"{split}.csv", md5)
        with path.open(newline="", encoding="utf-8") as lines:
            rows = list(csv.DictReader(lines))
        splits[split] = ([r["text"] for r in rows], np.array([r["category"] for r in rows]))
    return splits


def plain(text):
    """A query with case, punctuation and spacing removed, to find the same one written twice."""
    return " ".join("".join(c if c.isalnum() else " " for c in text.lower()).split())


def tfidf(alpha):
    """Words and word pairs, and runs of 2 to 5 characters within words, into a logistic regression."""
    words = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    letters = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)
    return make_pipeline(make_union(words, letters), LogisticRegression(alpha=alpha, max_iter=3000))


def load_encoder():
    """The tokenizer and the encoder at a pinned version."""
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(ENCODER, revision=REVISION)
    return tokenizer, AutoModel.from_pretrained(ENCODER, revision=REVISION).eval()


def embed(tokenizer, encoder, texts):
    """The average of each query's token vectors, scaled to length 1, as the model's authors use it."""
    batch = tokenizer(list(texts), padding=True, truncation=True, max_length=LENGTH, return_tensors="pt")
    tokens = encoder(**batch).last_hidden_state
    mask = batch["attention_mask"][:, :, None]
    return F.normalize((tokens * mask).sum(dim=1) / mask.sum(dim=1), dim=1)


def embed_all(tokenizer, encoder, texts, batch=64):
    with torch.inference_mode():
        parts = [embed(tokenizer, encoder, texts[i : i + batch]) for i in range(0, len(texts), batch)]
    return torch.cat(parts).numpy()


class LoRA(nn.Module):
    """A frozen linear layer plus a trainable correction of low rank: W x + (scale / rank) B A x."""

    def __init__(self, linear, rank, scale):
        super().__init__()
        self.linear = linear.requires_grad_(False)
        self.down = nn.Parameter(torch.empty(rank, linear.in_features))
        self.up = nn.Parameter(torch.zeros(linear.out_features, rank))  # zero: training starts at the original
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))
        self.factor = scale / rank

    def forward(self, x):
        return self.linear(x) + F.linear(F.linear(x, self.down), self.up) * self.factor

    def merged(self):
        """The correction added into the weights: one plain linear layer again, as fast as before."""
        with torch.no_grad():
            self.linear.weight += self.up @ self.down * self.factor
        return self.linear


def add_lora(encoder, rank, scale):
    """Freeze the encoder and put a LoRA correction on every attention layer's query, key and value."""
    encoder.requires_grad_(False)
    for layer in encoder.encoder.layer:
        attention = layer.attention.self
        for name in ("query", "key", "value"):
            setattr(attention, name, LoRA(getattr(attention, name), rank, scale))
    return encoder


def merge_lora(encoder):
    for layer in encoder.encoder.layer:
        attention = layer.attention.self
        for name in ("query", "key", "value"):
            setattr(attention, name, getattr(attention, name).merged())
    return encoder


class IntentClassifier(nn.Module):
    """The encoder with one new linear layer over its embedding."""

    def __init__(self, tokenizer, encoder, classes):
        super().__init__()
        self.tokenizer, self.encoder = tokenizer, encoder
        self.head = nn.Linear(encoder.config.hidden_size, classes)

    def forward(self, texts):
        # the embedding has length 1: without the factor the new layer's outputs could barely differ
        return self.head(20 * embed(self.tokenizer, self.encoder, texts))


def train_lora(texts, labels, rank, epochs, rate, seed, batch=32, log=None):
    """A fresh encoder with LoRA, trained under AdamW, the learning rate rising and then falling to nothing.

    Returns the classifier with the corrections merged in. `log(epoch, model)` is called after each pass.
    """
    torch.manual_seed(seed)
    tokenizer, encoder = load_encoder()
    model = IntentClassifier(tokenizer, add_lora(encoder, rank, scale=2 * rank), int(labels.max()) + 1)
    corrections = [p for p in model.encoder.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW([{"params": corrections}, {"params": model.head.parameters()}], weight_decay=0.01)
    steps = epochs * math.ceil(len(texts) / batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, [rate, 10 * rate], total_steps=steps)
    y = torch.from_numpy(labels)
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(texts), generator=generator)
        for index in order.split(batch):
            optimiser.zero_grad()
            F.cross_entropy(model([texts[i] for i in index]), y[index]).backward()
            optimiser.step()
            schedule.step()
        LOG.info("seed %d: epoch %d of %d done", seed, epoch + 1, epochs)
        if log:
            log(epoch + 1, model.eval())
    merge_lora(model.encoder)
    return model.eval()


def predict(model, texts, batch=64):
    with torch.inference_mode():
        parts = [model(texts[i : i + batch]).argmax(dim=1) for i in range(0, len(texts), batch)]
    return torch.cat(parts).numpy()


def latencies(classify, texts, warmup=20):
    """Seconds to classify each query on its own, one processor thread, text in and label out."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        # PyTorch's threads are set above; this holds scikit-learn's maths library to one as well
        with threadpool_limits(1), torch.inference_mode():
            for text in texts[:warmup]:
                classify(text)
            seconds = []
            for text in texts:
                start = time.perf_counter()
                classify(text)
                seconds.append(time.perf_counter() - start)
    finally:
        torch.set_num_threads(threads)
    return np.array(seconds)


def difference_interval(right_a, right_b, repeats=10_000, seed=0):
    """A 95% interval for accuracy(a) - accuracy(b), by resampling the test queries both were scored on."""
    rng = np.random.default_rng(seed)
    difference = np.asarray(right_a, float) - np.asarray(right_b, float)
    means = difference[rng.integers(0, len(difference), (repeats, len(difference)))].mean(axis=1)
    return np.quantile(means, [0.025, 0.975])
