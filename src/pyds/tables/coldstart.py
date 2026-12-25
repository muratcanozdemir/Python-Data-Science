"""A new film arrives with no ratings: what can a recommender do, and how many ratings does it need?

The data are the MovieLens 25M ratings (Harper and Konstan, 2015; GroupLens: research use, no redistribution, so the
file is downloaded and never copied): 25 million ratings of 59,000 films by 162,000 users, from 1995 to November 2019.
Time is split as it is in life. A recommender is built from what was rated before 2018; the cold films are those first
rated after it, and they are scored on what users then said about them.

The ratings give each user and each film a vector (matrix factorisation, written out here as alternating least
squares). A film that is new has no vector. Three ways to get one are compared: from its first few ratings alone, from
what the catalogue says about it (its title, year and genres, as text read by an encoder or as plain genre flags), and
from both, the catalogue's guess serving as the starting point that the ratings then correct.
"""

import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from pyds.core.data import fetch

URL = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"
MD5 = "6b51fb2759a8657d3bfcbfc42b592ada"
CUT = int(pd.Timestamp("2018-01-01").timestamp())
MIN_WARM_RATINGS = 20  # a user needs this many ratings before the cut to have a vector
MIN_COLD_RATINGS = 60  # a cold film needs this many ratings after the cut to be scored
REVEAL = 30  # the first ratings of each cold film that may be shown; scoring uses the ones after
RANK = 24
LIKE = 4.0
LAST_YEAR = 2017  # the latest release year the ratings before the cut can teach anything about


def load_movielens(folder):
    """Ratings (user, film, rating, time as arrays) and the film table, read once from the archive and kept."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cache = folder / "ratings.npz"
    movies = None
    if not cache.exists():
        archive = fetch(URL, folder / "ml-25m.zip", MD5)
        with zipfile.ZipFile(archive) as z:
            with z.open("ml-25m/ratings.csv") as f:
                r = pd.read_csv(
                    f, dtype={"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"}
                )
            with z.open("ml-25m/movies.csv") as f:
                movies = pd.read_csv(f)
        np.savez(
            cache,
            user=r.userId.to_numpy(),
            film=r.movieId.to_numpy(),
            rating=r.rating.to_numpy(),
            time=r.timestamp.to_numpy(),
        )
        movies.to_csv(folder / "movies.csv", index=False)
        (folder / "ml-25m.zip").unlink()
    ratings = dict(np.load(cache))
    return ratings, pd.read_csv(folder / "movies.csv")


def split(ratings, validation_share=0.05, seed=0):
    """Which films are warm (rated before the cut), held out for tuning, or cold (first rated after it).

    Returns a dict of film-id arrays: `warm` (used to learn), `tuning` (warm films kept out of learning, with enough
    ratings to stand in for cold ones) and `cold`; and the array of the users with enough ratings before the cut.
    """
    before = ratings["time"] <= CUT
    first = pd.Series(ratings["time"]).groupby(ratings["film"]).min()
    count_before = pd.Series(before).groupby(ratings["film"]).sum()
    count_after = pd.Series(~before).groupby(ratings["film"]).sum()
    cold = first.index[(first > CUT) & (count_after >= MIN_COLD_RATINGS)].to_numpy()
    candidates = count_before.index[count_before >= MIN_COLD_RATINGS].to_numpy()
    tuning = np.sort(np.random.default_rng(seed).permutation(candidates)[: int(validation_share * len(candidates))])
    warm = np.setdiff1d(count_before.index[count_before > 0].to_numpy(), tuning)
    per_user = pd.Series(before).groupby(ratings["user"]).sum()
    users = per_user.index[per_user >= MIN_WARM_RATINGS].to_numpy()
    return {"warm": warm, "tuning": tuning, "cold": cold}, users


# --- matrix factorisation -----------------------------------------------------------------------------------------


def compress(ids):
    """Ids to 0..n-1, and the table to go back."""
    table, positions = np.unique(ids, return_inverse=True)
    return table, positions


def by_row(rows, cols, values, n_rows):
    """A sparse matrix as (row pointers, columns, values), the entries of each row together."""
    order = np.argsort(rows, kind="stable")
    pointers = np.r_[0, np.cumsum(np.bincount(rows, minlength=n_rows))]
    return pointers, cols[order], values[order]


def solve_rows(pointers, cols, values, other, reg):
    """For each row, the ridge regression of its values on the vectors of the columns it touches (and a bias).

    `other` is (columns, rank + 1): the last number of each vector is that column's bias, which is taken off the
    values before the fit. Returns (rows, rank + 1) in the same layout. The penalty grows with the number of entries.
    """
    rank = other.shape[1] - 1
    out = np.zeros((len(pointers) - 1, rank + 1))
    shrink = np.eye(rank + 1)
    shrink[-1, -1] = 0.01  # the bias is hardly shrunk
    for row in range(len(out)):
        a, b = pointers[row], pointers[row + 1]
        if a == b:
            continue
        chosen = other[cols[a:b]]
        features = np.c_[chosen[:, :rank], np.ones(b - a)]
        out[row] = np.linalg.solve(
            features.T @ features + reg * (b - a) * shrink, features.T @ (values[a:b] - chosen[:, rank])
        )
    return out


def fit_als(users, films, ratings, n_users, n_films, rank=RANK, reg=0.08, sweeps=8, seed=0, report=print):
    """Alternating least squares for ratings = mean + user bias + film bias + user . film.

    Returns the mean, the users' vectors (rank numbers and the bias) and the films' vectors (the same layout).
    """
    mean = float(ratings.mean())
    centred = (ratings - mean).astype(np.float64)
    by_user = by_row(users, films, centred, n_users)
    by_film = by_row(films, users, centred, n_films)
    rng = np.random.default_rng(seed)
    film_vectors = np.c_[0.1 * rng.standard_normal((n_films, rank)), np.zeros(n_films)]
    user_vectors = np.zeros((n_users, rank + 1))
    began = time.time()
    for sweep in range(1, sweeps + 1):
        user_vectors = solve_rows(*by_user, film_vectors, reg)
        film_vectors = solve_rows(*by_film, user_vectors, reg)
        predicted = mean + np.einsum("ij,ij->i", user_vectors[users, :rank], film_vectors[films, :rank])
        predicted += user_vectors[users, rank] + film_vectors[films, rank]
        error = np.sqrt(np.mean((predicted - ratings) ** 2))
        report(f"sweep {sweep}/{sweeps}: RMSE on the ratings it learns from {error:.4f}, {time.time() - began:.0f} s")
    return mean, user_vectors, film_vectors


# --- what the catalogue says about a film ---------------------------------------------------------------------------


def catalogue(movies):
    """Title, year and genres of each film: the text an encoder reads, and plain flags for the genres and the year."""
    year = movies.title.str.extract(r"\((\d{4})\)\s*$")[0].astype(float).clip(upper=LAST_YEAR)
    genres = movies.genres.where(movies.genres != "(no genres listed)", "").str.split("|")
    names = sorted({g for gs in genres for g in gs if g})
    flags = np.array([[g in gs for g in names] for gs in genres], float)
    age = ((year.fillna(year.median()) - 1990) / 30).to_numpy()
    plain = np.c_[flags, age, age**2, year.isna().to_numpy()]
    text = [
        f"{title}. Genres: {', '.join(g for g in gs if g) or 'none listed'}."
        for title, gs in zip(movies.title, genres, strict=True)
    ]
    return {"films": movies.movieId.to_numpy(), "text": text, "plain": plain, "genres": names}


def encode_titles(folder, texts, report=print):
    """The sentence encoder's vector for each film's text, computed once and kept."""
    from pyds.language.intents import embed_all, load_encoder

    path = Path(folder) / "text-vectors.npy"
    if path.exists():
        return np.load(path)
    tokenizer, encoder = load_encoder()
    began = time.time()
    parts = []
    for start in range(0, len(texts), 4000):
        parts.append(embed_all(tokenizer, encoder, texts[start : start + 4000]))
        report(f"text vectors: {min(start + 4000, len(texts))}/{len(texts)} films, {time.time() - began:.0f} s")
    vectors = np.concatenate(parts)
    np.save(path, vectors)
    return vectors


def histories(ratings, films, position, before):
    """For each film in `films`, the (user positions, ratings) of the users that have vectors, oldest first.

    `position` maps a user id to the user's row (-1 for users without a vector). `before` picks the ratings up to the
    cut (True) or after it (False).
    """
    keep = np.isin(ratings["film"], films) & (position[ratings["user"]] >= 0) & ((ratings["time"] <= CUT) == before)
    frame = pd.DataFrame(
        {
            "film": ratings["film"][keep],
            "user": position[ratings["user"][keep]],
            "rating": ratings["rating"][keep],
            "time": ratings["time"][keep],
        }
    ).sort_values(["film", "time"], kind="stable")
    return {film: (part.user.to_numpy(), part.rating.to_numpy(np.float64)) for film, part in frame.groupby("film")}


# --- estimating a new film's vector -------------------------------------------------------------------------------


def fold_in(users, targets, prior, strength):
    """A film's vector (rank numbers and its bias) from the ratings it has so far, pulled towards `prior`.

    Ridge regression of the ratings (minus mean and the raters' biases) on the raters' vectors, with a penalty on the
    distance from `prior`; with no ratings the answer is `prior`, with many it is the ratings' answer.
    """
    rank = len(prior) - 1
    features = np.c_[users[:, :rank], np.ones(len(users))]
    return np.linalg.solve(features.T @ features + strength * np.eye(rank + 1), features.T @ targets + strength * prior)


def fit_content(features, vectors, weights, alpha):
    """A ridge regression from what the catalogue says to the film vectors the ratings gave (many films at once)."""
    from sklearn.linear_model import Ridge

    return Ridge(alpha=alpha).fit(features, vectors, sample_weight=weights)


# --- scoring --------------------------------------------------------------------------------------------------------


def pair_accuracy(user, score, rating):
    """Within each user: of the pairs (a film liked, a film not liked) that the user rated, the share the scores put in
    the right order (ties count half), pooled over users. 0.5 is a coin."""
    frame = pd.DataFrame({"user": user, "score": score, "like": rating >= LIKE})
    frame["rank"] = frame.groupby("user").score.rank(method="average")
    liked = frame[frame.like].groupby("user")["rank"].agg(["sum", "size"])
    unliked = frame[~frame.like].groupby("user").size().rename("unliked")
    both = liked.join(unliked, how="inner")
    right = (both["sum"] - both["size"] * (both["size"] + 1) / 2).sum()  # the Mann-Whitney U of each user, added up
    return float(right / (both["size"] * both["unliked"]).sum())


def evaluate(history, user_vectors, mean, priors, ks, strength, oracle=False, rng=None, keep=None):
    """Score every film in `history` (film -> users, ratings; at least REVEAL + 30 ratings) at each number of revealed
    ratings in `ks`, on the ratings after the first REVEAL, the same ones for every k.

    `priors` maps a film to its starting vector (the catalogue's guess, or zeros). With `oracle`, a film's score is
    its true average over the scored ratings (the best a film-average could do); with `rng`, scores are random.
    """
    rank = user_vectors.shape[1] - 1
    out = {}
    for k in ks:
        users, scores, ratings, predicted, pieces = [], [], [], [], []
        for film, (who, stars) in history.items():
            if len(stars) < REVEAL + 30:
                continue
            raters = user_vectors[who]
            targets = stars - mean - raters[:, rank]
            theta = fold_in(raters[:k], targets[:k], priors[film], strength) if k else priors[film]
            test = slice(REVEAL, None)
            guess = raters[test, :rank] @ theta[:rank] + theta[rank]
            if oracle:
                guess = np.full(len(stars) - REVEAL, targets[test].mean())
            users.append(who[test])
            ratings.append(stars[test])
            predicted.append(mean + raters[test, rank] + (0 if rng is not None else guess))
            scores.append(rng.random(len(guess)) if rng is not None else guess)
            pieces.append((who[test], scores[-1], stars[test]))
        if not users:
            raise ValueError(f"no film has the {REVEAL + 30} ratings that scoring needs")
        users, scores, ratings, predicted = map(np.concatenate, (users, scores, ratings, predicted))
        if keep is not None:
            keep[k] = pieces
        out[k] = {
            "pair_accuracy": float(pair_accuracy(users, scores, ratings)),
            "rmse": float(np.sqrt(np.mean((predicted - ratings) ** 2))),
            "films": sum(len(s) >= REVEAL + 30 for _, s in history.values()),
            "ratings": len(ratings),
        }
    return out


def bootstrap(pieces, other=None, draws=100, seed=0):
    """The 95% interval of the pair accuracy (or, given `other`, of the difference from it) when the films are drawn
    again with replacement. `pieces` and `other` are the lists kept by `evaluate` for one k."""
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(draws):
        picked = rng.integers(len(pieces), size=len(pieces))
        users, scores, ratings = (np.concatenate([pieces[i][j] for i in picked]) for j in range(3))
        value = pair_accuracy(users, scores, ratings)
        if other is not None:
            users, scores, ratings = (np.concatenate([other[i][j] for i in picked]) for j in range(3))
            value -= pair_accuracy(users, scores, ratings)
        values.append(value)
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


# --- the whole experiment -------------------------------------------------------------------------------------------

KS = (0, 1, 2, 3, 5, 7, 10, 15, 20, 30)
INTERVAL_KS = (0, 3, 10, 30)
FEATURES = ("genres and year", "text", "text, genres and year")


def prepare(folder, report=print):
    """Everything the experiment learns from the ratings before the cut, computed once and kept in `folder`."""
    folder = Path(folder)
    ratings, movies = load_movielens(folder)
    groups, users = split(ratings)
    position = np.full(ratings["user"].max() + 1, -1)
    position[users] = np.arange(len(users))
    path = folder / "factors.npz"
    if not path.exists():
        keep = (ratings["time"] <= CUT) & np.isin(ratings["film"], groups["warm"]) & (position[ratings["user"]] >= 0)
        films, film_position = compress(ratings["film"][keep])
        report(f"learning from {keep.sum():,} ratings by {len(users):,} users of {len(films):,} films")
        mean, user_vectors, film_vectors = fit_als(
            position[ratings["user"][keep]],
            film_position,
            ratings["rating"][keep],
            len(users),
            len(films),
            report=report,
        )
        counts = np.bincount(film_position, minlength=len(films))
        np.savez(path, mean=mean, user_vectors=user_vectors, films=films, film_vectors=film_vectors, counts=counts)
    kept = dict(np.load(path))
    book = catalogue(movies)
    vectors = encode_titles(folder, book["text"], report)
    row = pd.Series(np.arange(len(book["films"])), index=book["films"])
    features = {
        "genres and year": book["plain"],
        "text": vectors,
        "text, genres and year": np.c_[vectors, book["plain"]],
    }
    return {
        "ratings": ratings,
        "groups": groups,
        "position": position,
        "users": users,
        "row": row,
        "features": features,
        **kept,
    }


def run(folder, report=print):
    """Tune on the held-out warm films, then score the cold films: pair accuracy and RMSE for each method at each k."""
    folder = Path(folder)
    path = folder / "results.json"
    if path.exists():
        return json.loads(path.read_text())
    state = prepare(folder, report)
    rank = state["user_vectors"].shape[1] - 1
    popular = state["counts"] >= MIN_COLD_RATINGS  # the content model learns from films of the kind that get scored
    film_ids, film_vectors, counts = state["films"][popular], state["film_vectors"][popular], state["counts"][popular]
    weights = np.log1p(counts)
    rows = state["row"]
    tuning = histories(state["ratings"], state["groups"]["tuning"], state["position"], before=True)
    cold = histories(state["ratings"], state["groups"]["cold"], state["position"], before=False)
    report(f"{len(tuning)} tuning films, {len(cold)} cold films with ratings from users that have vectors")
    zeros = {film: np.zeros(rank + 1) for film in {*tuning, *cold}}
    args = (state["user_vectors"], float(state["mean"]))
    log = {"alpha": {}, "strength": {}}
    strengths = (0.3, 1, 3, 10, 30, 100)
    cf = {
        s: np.mean([m["pair_accuracy"] for m in evaluate(tuning, *args, zeros, KS[1:], s).values()]) for s in strengths
    }
    log["strength"]["ratings only"] = {"chosen": max(cf, key=cf.get), "scores": cf}
    models, priors = {}, {}
    for name, x in state["features"].items():
        trained = rows[film_ids].to_numpy()
        found = {}
        for alpha in (0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000):
            model = fit_content(x[trained], film_vectors, weights, alpha)
            guess = {f: model.predict(x[rows[f]][None])[0] for f in tuning}
            found[alpha] = evaluate(tuning, *args, guess, (0,), 1.0)[0]["pair_accuracy"]
        best = max(found, key=found.get)
        log["alpha"][name] = {"chosen": best, "scores": found}
        models[name] = fit_content(x[trained], film_vectors, weights, best)
        guess = {f: models[name].predict(x[rows[f]][None])[0] for f in tuning}
        mixed = {
            s: np.mean([m["pair_accuracy"] for m in evaluate(tuning, *args, guess, KS[1:], s).values()])
            for s in strengths
        }
        log["strength"][name] = {"chosen": max(mixed, key=mixed.get), "scores": mixed}
        priors[name] = {f: models[name].predict(state["features"][name][rows[f]][None])[0] for f in cold}
    test, kept = {}, {}
    rng = np.random.default_rng(0)
    kept["random scores"] = {}
    test["random scores"] = evaluate(cold, *args, zeros, KS, 1.0, rng=rng, keep=kept["random scores"])
    kept["each film's final average (an oracle)"] = {}
    test["each film's final average (an oracle)"] = evaluate(
        cold, *args, zeros, KS, 1.0, oracle=True, keep=kept["each film's final average (an oracle)"]
    )
    kept["its ratings so far, alone"] = {}
    test["its ratings so far, alone"] = evaluate(
        cold, *args, zeros, KS, log["strength"]["ratings only"]["chosen"], keep=kept["its ratings so far, alone"]
    )
    for name in state["features"]:
        kept[name] = {}
        test[name] = evaluate(cold, *args, priors[name], KS, log["strength"][name]["chosen"], keep=kept[name])
    report("bootstrap over films")
    intervals = {m: {k: bootstrap(kept[m][k]) for k in INTERVAL_KS} for m in kept}
    alone, best, genres = "its ratings so far, alone", "text, genres and year", "genres and year"
    differences = {
        "text, genres and year minus ratings alone": {k: bootstrap(kept[best][k], kept[alone][k]) for k in INTERVAL_KS},
        "text, genres and year minus genres and year": {
            k: bootstrap(kept[best][k], kept[genres][k]) for k in INTERVAL_KS
        },
        "text minus genres and year": {k: bootstrap(kept["text"][k], kept[genres][k]) for k in INTERVAL_KS},
    }
    after = state["ratings"]["time"] > CUT
    scored = [len(stars) - REVEAL for _, stars in cold.values() if len(stars) >= REVEAL + 30]
    facts = {
        "ratings": len(after),
        "ratings before the cut": int((~after).sum()),
        "ratings after the cut": int(after.sum()),
        "users with a vector": len(state["users"]),
        "films the ratings learn from": len(film_ids),
        "films held out for tuning": len(tuning),
        "films first rated after the cut": len(state["groups"]["cold"]),
        "cold films scored": len(scored),
        "ratings scored": int(sum(scored)),
        "median ratings of a scored film": int(np.median([len(stars) for _, stars in cold.values()])),
        "share of scored ratings that are liked": float(
            np.mean(np.concatenate([stars >= LIKE for _, stars in cold.values()]))
        ),
    }
    result = {
        "facts": facts,
        "tuning": log,
        "test": test,
        "intervals": intervals,
        "differences": differences,
        "cold films": len(cold),
        "tuning films": len(tuning),
    }
    path.write_text(json.dumps(result))
    return result
