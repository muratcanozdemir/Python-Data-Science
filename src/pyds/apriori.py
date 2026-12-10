"""The Apriori algorithm for association rules, from scratch."""

from itertools import combinations


def apriori(transactions, min_support):
    """Return {itemset: support} for every frequent itemset."""
    baskets = [frozenset(t) for t in transactions]
    frequent = {}
    candidates = {frozenset([item]) for basket in baskets for item in basket}
    size = 1
    while candidates:
        support = {c: sum(c <= b for b in baskets) / len(baskets) for c in candidates}
        level = {c: s for c, s in support.items() if s >= min_support}
        frequent.update(level)
        size += 1
        joined = {a | b for a in level for b in level if len(a | b) == size}
        candidates = {c for c in joined if all(frozenset(sub) in level for sub in combinations(c, size - 1))}
    return frequent


def rules(frequent, min_confidence):
    """Yield (left, right, support, confidence) for each rule that is confident enough."""
    for itemset, support in frequent.items():
        for size in range(1, len(itemset)):
            for left in map(frozenset, combinations(itemset, size)):
                confidence = support / frequent[left]
                if confidence >= min_confidence:
                    yield left, itemset - left, support, confidence
