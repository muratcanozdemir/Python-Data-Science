"""What goes with what: association rules of 1994 against item embeddings and a set Transformer.

The data is Online Retail II, the invoices of a UK gift-ware wholesaler from December 2009 to December 2011. Each
invoice is a basket of distinct products. The task is the one a shop faces at the till: one item of a basket is hidden,
and each method ranks every product it knows, given the rest.

Every method is trained on the earlier invoices and scored on the later ones, so a method cannot learn from the
future. The hidden item is drawn once per test basket and is the same for every method.
"""

import math
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from pyds.core.data import fetch

URL = (
    "https://huggingface.co/datasets/apurba-pal/online_retail/resolve/"
    "69d033176f8c8884f6abd61ad7ded6dfd6ae034d/retail.csv"
)
MD5 = "4da28b8b2f53965eea29b0bf9ef8008e"
MIN_ITEM_BASKETS = 20  # a product bought in fewer training baskets is not in the vocabulary
MIN_BASKET = 4  # a basket needs one hidden item and at least three shown ones


def fetch_retail(path):
    """Download the invoices once, and refuse a file that is not the published one."""
    return fetch(URL, path, MD5)


def load_baskets(path):
    """Return one (invoice date, tuple of product codes) pair per invoice, oldest first.

    Cancellations (invoice numbers starting with C), returns, free items and the non-product lines (postage, fees,
    samples, whose codes are not five digits plus an optional letter) are dropped.
    """
    frame = pd.read_csv(
        path,
        dtype={"Invoice": str, "StockCode": str},
        usecols=["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price"],
    )
    keep = (
        ~frame["Invoice"].str.startswith("C")
        & (frame["Quantity"] > 0)
        & (frame["Price"] > 0)
        & frame["StockCode"].str.fullmatch(r"\d{5}[A-Za-z]{0,2}")
    )
    frame = frame[keep].copy()
    frame["StockCode"] = frame["StockCode"].str.upper()
    frame["InvoiceDate"] = pd.to_datetime(frame["InvoiceDate"])
    grouped = frame.groupby("Invoice").agg(
        date=("InvoiceDate", "min"), items=("StockCode", lambda s: tuple(sorted(set(s))))
    )
    grouped = grouped.sort_values("date", kind="stable")
    return list(zip(grouped["date"], grouped["items"], strict=True))


def split_baskets(baskets, test_share=0.2):
    """Oldest baskets to train on, newest to test on, with no basket in both."""
    cut = int(len(baskets) * (1 - test_share))
    return [items for _, items in baskets[:cut]], [items for _, items in baskets[cut:]]


class Vocabulary:
    """Products seen in at least `min_baskets` training baskets, numbered by popularity (0 is the most bought)."""

    def __init__(self, train, min_baskets=MIN_ITEM_BASKETS):
        counts = pd.Series([i for basket in train for i in basket]).value_counts()
        counts = counts[counts >= min_baskets]
        self.items = list(counts.index)
        self.index = {item: k for k, item in enumerate(self.items)}
        self.counts = counts.to_numpy(dtype=float)

    def __len__(self):
        return len(self.items)

    def encode(self, baskets, min_size=MIN_BASKET):
        """Each basket as a sorted array of item numbers; baskets left with fewer than `min_size` are dropped."""
        out = []
        for basket in baskets:
            ids = sorted(self.index[i] for i in basket if i in self.index)
            if len(ids) >= min_size:
                out.append(np.array(ids))
        return out


def hide_one(baskets, seed):
    """Return (shown, hidden): in each basket one item chosen at random is hidden."""
    rng = np.random.default_rng(seed)
    shown, hidden = [], []
    for basket in baskets:
        k = rng.integers(len(basket))
        hidden.append(int(basket[k]))
        shown.append(np.delete(basket, k))
    return shown, np.array(hidden)


# ----- Apriori, counted with bit sets so that a year of invoices takes seconds -----


def frequent_itemsets(baskets, n_items, min_support, max_size=3):
    """Apriori by levels, like `pyds.tables.apriori.apriori`, but each item holds its set of baskets as an integer.

    The support of an itemset is then the number of one bits in the AND of its items' integers. The answer is the same;
    the test checks it against the plain version.
    """
    n = len(baskets)
    bits = [0] * n_items
    for b, basket in enumerate(baskets):
        for i in basket:
            bits[i] |= 1 << b
    need = min_support * n
    level = {}
    for i in range(n_items):
        count = bits[i].bit_count()
        if count >= need:
            level[(i,)] = (bits[i], count / n)
    frequent = {k: v[1] for k, v in level.items()}
    for size in range(2, max_size + 1):
        joined = {}
        keys = sorted(level)
        for a in keys:
            for b in keys:
                if a[:-1] == b[:-1] and a[-1] < b[-1]:
                    cand = (*a, b[-1])
                    if all(cand[:j] + cand[j + 1 :] in level for j in range(size)):
                        both = level[a][0] & bits[b[-1]]
                        count = both.bit_count()
                        if count >= need:
                            joined[cand] = (both, count / n)
        if not joined:
            break
        level = joined
        frequent.update({k: v[1] for k, v in level.items()})
    return frequent


def rule_table(frequent, min_confidence=0.0):
    """Rules `left -> item` with one item on the right: a list of (left tuple, item, confidence, lift)."""
    singles = {k[0]: s for k, s in frequent.items() if len(k) == 1}
    rules = []
    for itemset, support in frequent.items():
        if len(itemset) < 2:
            continue
        for k, item in enumerate(itemset):
            left = itemset[:k] + itemset[k + 1 :]
            confidence = support / frequent[left]
            if confidence >= min_confidence:
                rules.append((left, item, confidence, confidence / singles[item]))
    return rules


class RuleRecommender:
    """Score an item by the best confidence among the rules whose left side is inside the basket shown."""

    def __init__(self, rules, n_items, popularity):
        self.n_items = n_items
        self.by_first = {}  # rules filed under the smallest item of their left side
        for left, item, confidence, _ in rules:
            self.by_first.setdefault(left[0], []).append((left, item, confidence))
        self.tie_break = popularity / (popularity.max() * 1000)  # an item with no rule still gets a rank
        self.covered = np.zeros(n_items, dtype=bool)
        for _, item, _, _ in rules:
            self.covered[item] = True

    def scores(self, shown):
        out = self.tie_break.copy()
        have = set(int(i) for i in shown)
        for first in have:
            for left, item, confidence in self.by_first.get(first, ()):
                if all(i in have for i in left):
                    out[item] = max(out[item], confidence + self.tie_break[item])
        return out


# ----- item2vec: skip-gram with negative sampling, the whole basket as the window -----


class Item2Vec(nn.Module):
    def __init__(self, n_items, dim=64):
        super().__init__()
        self.inside = nn.Embedding(n_items, dim)
        self.outside = nn.Embedding(n_items, dim)
        nn.init.normal_(self.inside.weight, std=1 / math.sqrt(dim))
        nn.init.zeros_(self.outside.weight)

    def loss(self, centre, context, negatives):
        c = self.inside(centre)
        positive = F.logsigmoid((c * self.outside(context)).sum(-1))
        negative = F.logsigmoid(-(c.unsqueeze(1) * self.outside(negatives)).sum(-1)).sum(-1)
        return -(positive + negative).mean()

    @torch.no_grad()
    def scores(self, shown):
        vector = self.inside(torch.as_tensor(shown)).mean(0)
        return (self.outside.weight @ vector).numpy()


def basket_pairs(baskets, rng, max_pairs_per_basket=10):
    """Every ordered (item, other item of the same basket) pair, sampled down for the very large baskets."""
    centres, contexts = [], []
    for basket in baskets:
        n = len(basket)
        grid = np.array([(a, b) for a in range(n) for b in range(n) if a != b])
        if len(grid) > max_pairs_per_basket * n:
            grid = grid[rng.choice(len(grid), max_pairs_per_basket * n, replace=False)]
        centres.append(basket[grid[:, 0]])
        contexts.append(basket[grid[:, 1]])
    return np.concatenate(centres), np.concatenate(contexts)


def train_item2vec(baskets, counts, seed, dim=64, epochs=10, batch=2048, negatives=5, lr=0.003, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Item2Vec(len(counts), dim)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    noise = torch.as_tensor(counts**0.75 / (counts**0.75).sum(), dtype=torch.float)
    started = time.time()
    for epoch in range(epochs):
        centres, contexts = basket_pairs(baskets, rng)
        order = rng.permutation(len(centres))
        total = 0.0
        for start in range(0, len(order), batch):
            idx = order[start : start + batch]
            centre = torch.as_tensor(centres[idx])
            context = torch.as_tensor(contexts[idx])
            drawn = torch.multinomial(noise, len(idx) * negatives, replacement=True).view(len(idx), negatives)
            loss = model.loss(centre, context, drawn)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item() * len(idx)
        log(
            f"item2vec seed {seed} epoch {epoch + 1}/{epochs}: loss {total / len(order):.4f}  "
            f"({time.time() - started:.0f} s)"
        )
    return model


# ----- a set Transformer: read the shown items with no order, predict the hidden one -----


class SetTransformer(nn.Module):
    def __init__(self, n_items, dim=64, heads=4, layers=2, dropout=0.1):
        super().__init__()
        self.embed = nn.Embedding(n_items + 1, dim, padding_idx=n_items)  # the extra row is padding
        self.pad = n_items
        nn.init.normal_(self.embed.weight, std=1 / math.sqrt(dim))  # logits start near 1, not near dim
        with torch.no_grad():
            self.embed.weight[n_items].zero_()
        block = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.query = nn.Parameter(torch.randn(1, 1, dim) / math.sqrt(dim))  # a slot standing for the hidden item
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_items)  # its bias learns how popular each item is, so the layers learn the rest

    def forward(self, items):
        """items: (batch, length) item numbers, `pad` where there is none. Returns scores over all items."""
        x = torch.cat([self.query.expand(len(items), -1, -1), self.embed(items)], dim=1)
        mask = torch.cat([torch.zeros(len(items), 1, dtype=torch.bool), items == self.pad], dim=1)
        out = self.norm(self.encoder(x, src_key_padding_mask=mask)[:, 0])
        return self.head(out)

    @torch.no_grad()
    def scores(self, shown):
        self.eval()
        return self(torch.as_tensor(shown)[None, :]).squeeze(0).numpy()


def pad_batch(arrays, pad, length):
    out = np.full((len(arrays), length), pad)
    for k, a in enumerate(arrays):
        out[k, : len(a)] = a
    return torch.as_tensor(out)


def train_set_transformer(baskets, n_items, seed, epochs=12, batch=256, lr=3e-3, max_len=40, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SetTransformer(n_items)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * math.ceil(len(baskets) / batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, lr, total_steps=steps)
    started = time.time()
    for epoch in range(epochs):
        model.train()
        shown, hidden = hide_one(baskets, int(rng.integers(1 << 31)))
        shown = [s if len(s) <= max_len else rng.choice(s, max_len, replace=False) for s in shown]
        order = rng.permutation(len(shown))
        total = 0.0
        for start in range(0, len(order), batch):
            idx = order[start : start + batch]
            items = pad_batch([shown[i] for i in idx], model.pad, max(len(shown[i]) for i in idx))
            loss = F.cross_entropy(model(items), torch.as_tensor(hidden[idx]))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
            total += loss.item() * len(idx)
        log(
            f"set transformer seed {seed} epoch {epoch + 1}/{epochs}: loss {total / len(order):.4f}  "
            f"({time.time() - started:.0f} s)"
        )
    return model


# ----- scoring -----


def rank_of_hidden(score_fn, shown, hidden):
    """Rank (1 is best) of each hidden item among all items, the shown ones excluded; ties count against it."""
    ranks = np.empty(len(hidden), dtype=int)
    for k, (s, h) in enumerate(zip(shown, hidden, strict=True)):
        scores = np.asarray(score_fn(s), dtype=float).copy()
        scores[s] = -np.inf
        ranks[k] = int((scores > scores[h]).sum() + (scores == scores[h]).sum())  # a tie counts against the method
    return ranks


def hit_rate(ranks, k=10):
    return float((ranks <= k).mean())


def mean_reciprocal_rank(ranks):
    return float((1 / ranks).mean())


def popularity_bands(hidden, counts):
    """Label each hidden item head, middle or tail: the thirds of the vocabulary by training popularity."""
    third = len(counts) // 3
    return np.where(hidden < third, "head", np.where(hidden < 2 * third, "middle", "tail"))
