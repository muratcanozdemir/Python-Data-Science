from itertools import combinations

import numpy as np
import pytest

from pyds.tables.apriori import apriori, rules


@pytest.mark.parametrize("seed", range(20))
def test_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    items = "abcdefg"
    baskets = [{i for i in items if rng.random() < 0.45} for _ in range(30)]
    min_support = float(rng.uniform(0.1, 0.5))
    present = sorted(set().union(*baskets))
    expected = {}
    for size in range(1, len(present) + 1):
        for combo in combinations(present, size):
            support = sum(set(combo) <= b for b in baskets) / len(baskets)
            if support >= min_support:
                expected[frozenset(combo)] = support
    assert apriori(baskets, min_support) == expected


def test_rules():
    frequent = apriori([["a", "b"], ["a", "b"], ["a"], ["c"]], min_support=0.25)
    found = {(tuple(left), tuple(right)): confidence for left, right, _, confidence in rules(frequent, 0.9)}
    assert found == {(("b",), ("a",)): 1.0}


def test_no_transactions():
    assert apriori([], 0.5) == {}
