import numpy as np
import pandas as pd
import pytest
import torch

from pyds.tables import baskets as b
from pyds.tables.apriori import apriori


def random_baskets(seed, n=60, items=8):
    rng = np.random.default_rng(seed)
    out = [np.array([i for i in range(items) if rng.random() < 0.45]) for _ in range(n)]
    return [x for x in out if len(x)]


@pytest.mark.parametrize("seed", range(10))
def test_bit_set_apriori_matches_the_plain_one(seed):
    baskets = random_baskets(seed)
    plain = apriori([set(map(int, x)) for x in baskets], 0.2)
    fast = b.frequent_itemsets(baskets, 8, 0.2, max_size=8)
    assert {frozenset(k): v for k, v in fast.items()} == pytest.approx(plain)


def test_rules_have_confidence_and_lift():
    frequent = {(0,): 0.5, (1,): 0.4, (0, 1): 0.3}
    rules = b.rule_table(frequent)
    assert sorted(rules) == sorted(
        [((0,), 1, pytest.approx(0.6), pytest.approx(1.5)), ((1,), 0, pytest.approx(0.75), pytest.approx(1.5))]
    )
    assert b.rule_table(frequent, min_confidence=0.7) == [((1,), 0, pytest.approx(0.75), pytest.approx(1.5))]


def test_rule_recommender_scores_by_confidence_and_falls_back_to_popularity():
    popularity = np.array([10.0, 5.0, 1.0])
    rec = b.RuleRecommender([((0,), 2, 0.8, 2.0)], 3, popularity)
    scores = rec.scores(np.array([0]))
    assert scores.argmax() == 2  # the rule fires
    assert rec.scores(np.array([1])).argmax() == 0  # no rule: the most popular
    assert list(rec.covered) == [False, False, True]


def test_vocabulary_orders_by_popularity_and_encode_drops_small_baskets():
    train = [("a", "b", "c", "d")] * 3 + [("a", "b")] * 2 + [("z",)]
    vocab = b.Vocabulary(train, min_baskets=2)
    assert set(vocab.items[:2]) == {"a", "b"} and "z" not in vocab.index
    encoded = vocab.encode([("a", "b", "c", "d"), ("a", "b"), ("a", "q")], min_size=3)
    assert len(encoded) == 1 and list(encoded[0]) == [0, 1, 2, 3]


def test_hide_one_removes_exactly_the_hidden_item_and_is_repeatable():
    baskets = [np.array([1, 2, 3, 4]), np.array([0, 5, 6, 7, 8])]
    shown, hidden = b.hide_one(baskets, 3)
    for s, h, full in zip(shown, hidden, baskets, strict=True):
        assert h not in s and sorted([*s, h]) == list(full)
    _, hidden_again = b.hide_one(baskets, 3)
    assert (hidden == hidden_again).all()


def test_split_is_by_time_and_load_cleans_the_invoices(tmp_path):
    rows = [
        ("1", "10001", 1, "2010-01-01 10:00:00", 1.0),
        ("1", "10002", 1, "2010-01-01 10:00:00", 1.0),
        ("1", "10002", 2, "2010-01-01 10:00:00", 1.0),  # the same product twice
        ("C2", "10003", -1, "2010-01-02 10:00:00", 1.0),  # a cancellation
        ("3", "POST", 1, "2010-01-03 10:00:00", 1.0),  # not a product
        ("3", "10004", 1, "2010-01-03 10:00:00", 0.0),  # free
        ("3", "10005A", 1, "2010-01-03 10:00:00", 2.0),
    ]
    path = tmp_path / "r.csv"
    pd.DataFrame(rows, columns=["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price"]).to_csv(path, index=False)
    loaded = b.load_baskets(path)
    assert [items for _, items in loaded] == [("10001", "10002"), ("10005A",)]
    train, test = b.split_baskets(loaded, 0.5)
    assert train == [("10001", "10002")] and test == [("10005A",)]


def test_ranks_and_metrics_count_ties_against_the_method():
    shown = [np.array([0])]
    hidden = np.array([2])
    ranks = b.rank_of_hidden(lambda s: np.array([9.0, 1.0, 1.0, 5.0]), shown, hidden)
    assert ranks[0] == 3  # item 3 is better, item 1 ties, the shown item 0 is excluded
    assert b.hit_rate(np.array([1, 10, 11]), 10) == pytest.approx(2 / 3)
    assert b.mean_reciprocal_rank(np.array([1, 2, 4])) == pytest.approx((1 + 0.5 + 0.25) / 3)


def test_popularity_bands():
    counts = np.arange(9, 0, -1.0)
    assert list(b.popularity_bands(np.array([0, 4, 8]), counts)) == ["head", "middle", "tail"]


def test_item2vec_learns_that_items_of_one_group_go_together():
    rng = np.random.default_rng(0)
    groups = [np.arange(0, 5), np.arange(5, 10)]
    baskets = [np.sort(rng.choice(groups[rng.integers(2)], 4, replace=False)) for _ in range(300)]
    counts = np.bincount(np.concatenate(baskets), minlength=10).astype(float)
    model = b.train_item2vec(baskets, counts, seed=0, dim=8, epochs=8, log=lambda *_: None)
    scores = model.scores(np.array([0, 1]))
    assert scores[[2, 3, 4]].min() > scores[5:].max()


def test_set_transformer_learns_the_same_and_ignores_padding():
    rng = np.random.default_rng(0)
    groups = [np.arange(0, 5), np.arange(5, 10)]
    baskets = [np.sort(rng.choice(groups[rng.integers(2)], 4, replace=False)) for _ in range(300)]
    model = b.train_set_transformer(baskets, 10, seed=0, epochs=15, batch=32, log=lambda *_: None)
    scores = model.scores(np.array([0, 1, 2]))
    assert scores[[3, 4]].min() > scores[5:].max()
    model.eval()
    with torch.no_grad():
        alone = model(torch.tensor([[0, 1, 2]]))
        padded = model(torch.tensor([[0, 1, 2, model.pad, model.pad]]))
    assert torch.allclose(alone, padded, atol=1e-5)
