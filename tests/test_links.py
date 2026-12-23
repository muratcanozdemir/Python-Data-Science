import itertools

import numpy as np
import pytest

from pyds.tables import links as L


def square():
    # 0-1, 0-2, 1-3, 2-3 (a square) and 3-4: nodes 1 and 2 share neighbours 0 and 3; node 4 hangs off 3
    return np.array([[0, 1], [0, 2], [1, 3], [2, 3], [3, 4]])


def test_unique_edges_forgets_direction_repeats_and_self_citations():
    cites = np.array([[3, 1, 1, 2, 2], [1, 3, 3, 2, 5]])
    assert L.unique_edges(cites).tolist() == [[1, 3], [2, 5]]


def test_hide_edges_partitions_the_edges_and_is_repeatable():
    edges = np.stack([np.arange(100), np.arange(100) + 1], axis=1)
    keep, valid, test = L.hide_edges(edges, 0.1, 0.2, 0)
    assert (len(keep), len(valid), len(test)) == (70, 10, 20)
    assert sorted(map(tuple, np.vstack([keep, valid, test]))) == sorted(map(tuple, edges))
    assert np.array_equal(L.hide_edges(edges, 0.1, 0.2, 0)[2], test)


def test_adjacency_is_symmetric_and_binary():
    a = L.adjacency(square(), 5)
    assert (a != a.T).nnz == 0 and set(a.data) == {1.0} and a.shape == (5, 5)


def test_edge_set_membership_in_either_order():
    known = L.EdgeSet(square(), 5)
    assert known.has(np.array([0, 4, 3]), np.array([1, 3, 0])).tolist() == [True, True, False]
    assert (0, 2) in known and (2, 0) in known and (0, 4) not in known


def test_random_partners_are_never_neighbours_or_the_paper_itself():
    n = 40
    edges = np.array([(i, (i + 1) % n) for i in range(n)])
    known = L.EdgeSet(edges, n)
    sources = np.arange(n)
    partners = L.random_partners(sources, known, n, 25, 0)
    assert partners.shape == (n, 25)
    assert not known.has(np.repeat(sources, 25), partners.ravel()).any()
    assert not (partners == sources[:, None]).any()


def test_neighbour_count_scores_on_a_known_graph():
    a = L.adjacency(square(), 5)
    one, two = np.array([1]), np.array([2])
    assert L.common_neighbours(a, one, two)[0] == 2  # nodes 0 and 3
    assert L.jaccard(a, one, two)[0] == pytest.approx(2 / 2)  # both have exactly those two neighbours
    assert L.adamic_adar(a, one, two)[0] == pytest.approx(1 / np.log(2) + 1 / np.log(3))  # degrees 2 and 3
    assert L.resource_allocation(a, one, two)[0] == pytest.approx(1 / 2 + 1 / 3)
    assert L.preferential_attachment(a, np.array([3]), np.array([0]))[0] == 3 * 2
    assert L.common_neighbours(a, np.array([4]), np.array([1]))[0] == 1  # via node 3


def test_cosine_and_dot():
    v = np.array([[1.0, 0], [2.0, 0], [0, 3.0]])
    assert L.cosine(v, np.array([0, 0]), np.array([1, 2])).tolist() == pytest.approx([1.0, 0.0])
    assert L.dot(v, np.array([1]), np.array([1]))[0] == 4


def test_rank_scores_count_ties_against_the_true_pair():
    ranks = L.rank_scores(np.array([5.0, 1.0]), np.array([[1.0, 2.0, 3.0], [1.0, 1.0, 0.0]]))
    assert ranks.tolist() == [1, 3]
    m = L.metrics(np.array([1, 2, 100]))
    assert (
        m["mrr"] == pytest.approx((1 + 0.5 + 0.01) / 3)
        and m["hits@10"] == pytest.approx(2 / 3)
        and m["hits@50"] == m["hits@10"]
    )


def test_evaluate_gives_rank_one_to_a_perfect_scorer():
    positives = np.array([[0, 1], [2, 3]])
    partners = np.array([[4, 5, 6], [4, 5, 6]])
    truth = {(0, 1), (2, 3)}
    ranks = L.evaluate(
        lambda a, b: np.array([float((x, y) in truth) for x, y in zip(a, b, strict=True)]), positives, partners
    )
    assert ranks.tolist() == [1, 1]


def test_random_walks_follow_edges_and_stay_put_on_isolated_nodes():
    a = L.adjacency(square(), 6)  # node 5 has no neighbours
    walks = L.random_walks(a, 3, 8, 0)
    assert walks.shape == (18, 8)
    for w in walks:
        for x, y in itertools.pairwise(w):
            assert (x == y and x == 5) or a[x, y] == 1


def two_cliques(size=12):
    edges = [(i, j) for g in (0, size) for i in range(g, g + size) for j in range(i + 1, g + size)]
    return np.array(edges), 2 * size


def test_node2vec_puts_nodes_of_one_clique_closer_than_nodes_of_two():
    edges, n = two_cliques()
    z = L.train_node2vec(
        L.adjacency(edges, n), 0, dim=8, walks_per_node=10, length=10, window=3, batch=512, lr=0.05, log=lambda *_: None
    )
    same = np.mean([z[i] @ z[j] for i in range(12) for j in range(12) if i != j])
    across = np.mean([z[i] @ z[j] for i in range(12) for j in range(12, 24)])
    assert same > across


def test_graph_autoencoder_scores_within_a_group_above_across_groups():
    edges, _n = two_cliques()
    rng = np.random.default_rng(0)
    features = np.vstack([rng.normal(1, 0.3, (12, 6)), rng.normal(-1, 0.3, (12, 6))]).astype(np.float32)
    z = L.train_graph_autoencoder(
        features, edges, 0, width=16, out=8, epochs=30, steps=3, batch=100, hold=0.3, log=lambda *_: None
    )
    same = L.dot(z, np.array([0, 1, 12]), np.array([2, 3, 13])).mean()
    across = L.dot(z, np.array([0, 1, 12]), np.array([13, 14, 1])).mean()
    assert same > across


def test_stack_learns_to_combine_scores():
    rng = np.random.default_rng(0)
    pos = rng.integers(0, 50, (200, 2))
    neg = rng.integers(0, 50, (200, 2))

    def features(a, b):
        return np.stack([(a + b) % 2 == 0, a < 25], axis=1).astype(float)

    pos = np.array([(a, b) for a, b in pos if (a + b) % 2 == 0] * 2)
    neg = np.array([(a, b) for a, b in neg if (a + b) % 2 == 1] * 2)
    score = L.stack(features, pos, neg, 0)
    assert score(np.array([2]), np.array([4]))[0] > score(np.array([2]), np.array([5]))[0]
