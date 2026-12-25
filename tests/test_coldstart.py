import numpy as np
import pandas as pd
import pytest

from pyds.tables import coldstart as c


def brute_pairs(user, score, rating):
    right = total = 0.0
    for u in np.unique(user):
        m = user == u
        s, like = score[m], rating[m] >= c.LIKE
        up, down = s[like], s[~like]
        if len(up) and len(down):
            right += (up[:, None] > down[None, :]).sum() + 0.5 * (up[:, None] == down[None, :]).sum()
            total += len(up) * len(down)
    return right / total


def test_pair_accuracy_matches_counting_the_pairs_by_hand_including_ties():
    rng = np.random.default_rng(0)
    user = rng.integers(0, 40, 800)
    score = np.round(rng.random(800), 1)  # many ties
    rating = rng.integers(1, 6, 800).astype(float)
    assert c.pair_accuracy(user, score, rating) == pytest.approx(brute_pairs(user, score, rating))
    # one user, two liked films ranked above one not liked: 2 of 2 pairs right; one liked film below it: 1 of 2
    assert c.pair_accuracy(np.zeros(3), np.array([3.0, 2.0, 1.0]), np.array([5.0, 4.0, 1.0])) == 1.0
    assert c.pair_accuracy(np.zeros(3), np.array([3.0, 1.0, 2.0]), np.array([5.0, 4.0, 1.0])) == 0.5
    # a user who liked everything, or nothing, contributes no pairs
    both = c.pair_accuracy(np.array([0, 0, 1, 1]), np.array([2.0, 1.0, 1.0, 2.0]), np.array([5.0, 1.0, 5.0, 5.0]))
    assert both == 1.0


def test_solve_rows_recovers_vectors_and_biases_without_noise():
    rng = np.random.default_rng(1)
    rank, users, films = 3, 40, 60
    q = np.c_[rng.standard_normal((films, rank)), rng.standard_normal(films)]  # film vectors and biases
    p = np.c_[rng.standard_normal((users, rank)), rng.standard_normal(users)]
    rows, cols = np.nonzero(rng.random((users, films)) < 0.7)
    values = np.einsum("ij,ij->i", p[rows, :rank], q[cols, :rank]) + p[rows, rank] + q[cols, rank]
    pointers, indices, ordered = c.by_row(rows, cols, values, users)
    found = c.solve_rows(pointers, indices, ordered, q, 1e-9)
    assert np.allclose(found, p, atol=1e-4)


def test_als_fits_a_low_rank_ratings_table_and_reports_each_sweep():
    rng = np.random.default_rng(2)
    users, films, rank = 80, 50, 2
    p, q = rng.standard_normal((users, rank)), rng.standard_normal((films, rank))
    rows, cols = np.nonzero(rng.random((users, films)) < 0.5)
    ratings = 3 + np.einsum("ij,ij->i", p[rows], q[cols]) + 0.5 * rng.standard_normal(users)[rows]
    lines = []
    mean, user_vectors, film_vectors = c.fit_als(
        rows, cols, ratings.astype(np.float32), users, films, rank=2, reg=0.01, sweeps=6, report=lines.append
    )
    assert len(lines) == 6 and user_vectors.shape == (users, 3) and film_vectors.shape == (films, 3)
    errors = [float(line.split("learns from ")[1].split(",")[0]) for line in lines]
    assert errors[-1] < errors[0] and errors[-1] < 0.3 and abs(mean - ratings.mean()) < 1e-6


def test_fold_in_is_the_prior_with_no_ratings_and_the_ratings_answer_with_many():
    rng = np.random.default_rng(3)
    rank = 4
    truth = rng.standard_normal(rank + 1)
    prior = np.zeros(rank + 1)
    raters = np.c_[rng.standard_normal((500, rank)), np.zeros(500)]
    targets = raters[:, :rank] @ truth[:rank] + truth[rank]
    assert np.array_equal(c.fold_in(raters[:0], targets[:0], prior, 5.0), prior)
    assert np.allclose(c.fold_in(raters, targets, prior, 1e-6), truth, atol=1e-4)
    few = c.fold_in(raters[:3], targets[:3], prior, 5.0)
    assert np.linalg.norm(few - prior) < np.linalg.norm(truth - prior)  # pulled towards the prior, not all the way
    close = c.fold_in(raters[:3], targets[:3], truth, 5.0)
    assert np.linalg.norm(close - truth) < 1e-6  # a prior that is right stays right


def test_catalogue_flags_genres_and_clips_the_year():
    movies = pd.DataFrame(
        {
            "movieId": [1, 2, 3],
            "title": ["Old Film (1950)", "Newer Film (2015)", "Future Film (2019)"],
            "genres": ["Drama|Comedy", "(no genres listed)", "Comedy"],
        }
    )
    book = c.catalogue(movies)
    assert book["genres"] == ["Comedy", "Drama"]
    assert book["plain"][0, :2].tolist() == [1.0, 1.0] and book["plain"][1, :2].tolist() == [0.0, 0.0]
    assert book["plain"][2, 2] == book["plain"][2, 2] and (book["plain"][2, 2] - (2017 - 1990) / 30) == pytest.approx(0)
    assert book["text"][1] == "Newer Film (2015). Genres: none listed."
    assert book["text"][0] == "Old Film (1950). Genres: Drama, Comedy."


def test_split_keeps_cold_films_out_of_everything_before_the_cut():
    day = 86400
    rng = np.random.default_rng(4)
    films, users = [], []
    times, ratings = [], []
    for film in range(1, 31):  # films 1-20 are rated before the cut; 21-30 only after it
        n = 80
        before = film <= 20
        times += list(c.CUT + (-1 if before else 1) * day * rng.integers(1, 300, n))
        films += [film] * n
        users += list(rng.integers(1, 40, n))
        ratings += list(rng.integers(1, 6, n))
    data = {
        "user": np.array(users),
        "film": np.array(films),
        "rating": np.array(ratings, np.float32),
        "time": np.array(times),
    }
    groups, who = c.split(data, validation_share=0.2)
    assert set(groups["cold"]) == set(range(21, 31))
    assert not set(groups["warm"]) & set(groups["cold"]) and not set(groups["warm"]) & set(groups["tuning"])
    assert len(groups["tuning"]) == 4 and set(groups["tuning"]) <= set(range(1, 21))
    assert set(groups["warm"]) | set(groups["tuning"]) == set(range(1, 21))
    assert len(who) > 0


def test_evaluate_scores_known_films_the_oracle_and_random_scores():
    rng = np.random.default_rng(5)
    rank, n_users, n_films = 3, 400, 8
    users = np.c_[rng.standard_normal((n_users, rank)), 0.2 * rng.standard_normal(n_users)]
    vectors = rng.standard_normal((n_films, rank + 1))
    history = {}
    for film, vector in enumerate(vectors):
        who = rng.permutation(n_users)[:200]
        raw = 3.5 + users[who, :rank] @ vector[:rank] + users[who, rank] + vector[rank]
        history[film] = (who, np.clip(np.round(raw * 2) / 2, 1, 5))
    right = dict(enumerate(vectors))
    zero = {film: np.zeros(rank + 1) for film in history}
    args = (users, 3.5)
    # the true vectors as priors rank each user's films almost perfectly; zeros are a coin (all scores tie)
    good = c.evaluate(history, *args, right, (0,), 1.0)[0]
    assert good["pair_accuracy"] > 0.9 and good["ratings"] == n_films * (200 - c.REVEAL)
    assert good["rmse"] < c.evaluate(history, *args, zero, (0,), 1.0)[0]["rmse"]
    assert c.evaluate(history, *args, zero, (0,), 1.0)[0]["pair_accuracy"] == 0.5
    # revealing ratings moves the zero prior towards the truth, and the oracle (each film's mean) beats a coin
    curve = c.evaluate(history, *args, zero, (0, 30), 1.0)
    assert curve[30]["pair_accuracy"] > curve[0]["pair_accuracy"]
    assert c.evaluate(history, *args, zero, (0,), 1.0, oracle=True)[0]["pair_accuracy"] > 0.55
    shuffled = c.evaluate(history, *args, zero, (0,), 1.0, rng=np.random.default_rng(0))[0]["pair_accuracy"]
    assert shuffled == pytest.approx(0.5, abs=0.05)
    kept = {}
    c.evaluate(history, *args, right, (0, 3), 1.0, keep=kept)
    assert set(kept) == {0, 3} and len(kept[0]) == n_films and len(kept[0][0][1]) == 200 - c.REVEAL


def test_evaluate_skips_short_films_and_refuses_when_none_is_left():
    rng = np.random.default_rng(6)
    users = np.c_[rng.standard_normal((100, 2)), np.zeros(100)]
    short = {1: (np.arange(40), np.full(40, 3.0))}
    with pytest.raises(ValueError, match="no film has the"):
        c.evaluate(short, users, 3.0, {1: np.zeros(3)}, (0,), 1.0)
    long = {2: (np.arange(100), rng.integers(1, 6, 100).astype(float)), **short}
    out = c.evaluate(long, users, 3.0, {1: np.zeros(3), 2: np.zeros(3)}, (0,), 1.0)
    assert out[0]["films"] == 1 and out[0]["ratings"] == 100 - c.REVEAL


def test_bootstrap_interval_contains_the_estimate_and_a_difference_of_a_method_with_itself_is_zero():
    rng = np.random.default_rng(7)
    pieces = []
    for _ in range(30):
        who = rng.permutation(100)[:60]
        stars = rng.integers(1, 6, 60).astype(float)
        pieces.append((who, stars + rng.normal(0, 1, 60), stars))
    low, high = c.bootstrap(pieces, draws=60)
    estimate = c.pair_accuracy(*(np.concatenate([p[j] for p in pieces]) for j in range(3)))
    assert low < estimate < high
    assert c.bootstrap(pieces, pieces, draws=20) == [0.0, 0.0]
