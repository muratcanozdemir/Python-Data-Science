import numpy as np
import pytest

from pyds.core.scoring import LEVELS
from pyds.forecasting import budget as b


def shop(n=300, days=420, seed=0):
    """Sales with a weekly pattern, a level of their own and a little noise."""
    rng = np.random.default_rng(seed)
    level = rng.uniform(0.5, 8, n)[:, None]
    pattern = np.array([1.5, 0.5, 0.6, 0.8, 1.0, 1.2, 1.6])[np.arange(days) % 7][None, :]
    return rng.poisson(level * pattern).astype(np.float32)


def test_same_weekday_repeats_a_weekly_pattern_and_last_month_ignores_it():
    sales = np.tile(np.array([5, 1, 1, 2, 3, 4, 6], dtype=np.float32), 60)[None, :]
    history = sales[:, :-1]  # ends on the sixth day of the pattern: the next day is the seventh
    weekday = b.same_weekday(history)
    assert weekday.shape == (1, b.HORIZON, len(LEVELS))
    assert np.allclose(weekday[0, 7], weekday[0, 0])  # a week on
    month = b.last_month(history)
    assert np.allclose(month[0, 0], month[0, 20])


def test_next_day_matches_the_weekday_it_falls_on():
    pattern = np.array([5, 1, 1, 2, 3, 4, 6], dtype=np.float32)
    sales = np.tile(pattern, 60)[None, :]
    for cut in (350, 351, 355):
        history, truth = sales[:, :cut], sales[:, cut : cut + b.HORIZON]
        assert np.allclose(b.same_weekday(history)[0, :, 3], truth[0])


def test_a_perfect_forecast_scores_zero_and_a_flat_miss_does_not():
    sales = shop()
    history, actual = sales[:, :400], sales[:, 400:]
    perfect = np.repeat(actual[..., None], len(LEVELS), axis=-1)
    exact = b.score(history, actual, perfect)
    assert exact["pinball"] == 0 and exact["rmsse"] == 0 and exact["coverage"] == 1
    assert b.score(history, actual, perfect + 3)["pinball"] > 0.1


def test_rows_for_each_day_ahead_line_up():
    sales = shop(5)
    one = b.features(sales[:, :400])
    several = b.features(sales[:, :400], np.arange(b.HORIZON))
    assert one.shape == (5, b.HISTORY + 2)
    assert several.shape == (5 * b.HORIZON, b.HISTORY + 3)
    np.testing.assert_allclose(several[b.HORIZON, :-1], one[1])  # the second series' first row
    np.testing.assert_allclose(several[: b.HORIZON, -1], np.arange(b.HORIZON))


def test_choosing_gives_the_number_asked_for_and_no_repeats():
    history = shop(400)[:, :400]
    for how in ("random", "disagreement", "diverse"):
        picked = b.choose(history, how, 60)
        assert len(picked) == 60 and len(set(picked)) == 60, how


def test_disagreement_picks_series_whose_cheap_forecasts_differ():
    flat = np.full((50, 420), 3.0, dtype=np.float32)
    swinging = np.tile(np.array([20, 0, 0, 0, 0, 0, 1], dtype=np.float32), 60)[None, :].repeat(10, axis=0)
    history = np.vstack([flat, swinging])[:, :400]
    assert set(b.choose(history, "disagreement", 10)) == set(range(50, 60))


def test_a_student_learns_to_copy_what_it_is_shown_and_int8_keeps_its_answers():
    history = shop(600)[:, :400]
    teacher = b.same_weekday(history)
    student = b.train_student(history, teacher, "copy", steps=1500)
    copy = b.predict_student(student, history)
    unit = b.step_error_of(history)[:, None, None]
    assert np.mean(np.abs(copy - teacher) / unit) < 0.15
    small = b.int8(student)
    assert np.mean(np.abs(b.predict_student(small, history) - copy) / unit) < 0.05
    assert (np.diff(copy, axis=-1) >= 0).all()  # quantiles never cross


def test_a_student_trained_on_real_sales_beats_a_flat_guess():
    sales = shop(800)
    history, actual = sales[:, :392], sales[:, 392:420]
    student = b.train_student(history, actual, "pinball", steps=1500)
    own = b.score(history, actual, b.predict_student(student, history))
    flat = b.score(history, actual, b.last_month(history))
    assert own["pinball"] < flat["pinball"]


def test_global_trees_give_ordered_quantiles():
    sales = shop(150)
    history, actual = sales[:, :392], sales[:, 392:420]
    trees = b.fit_global_trees(history, actual, max_iter=20)
    out = b.predict_global_trees(trees, history)
    assert out.shape == (150, b.HORIZON, len(LEVELS))
    assert (np.diff(out, axis=-1) >= 0).all() and (out >= 0).all()


def test_the_teacher_is_asked_once(tmp_path, monkeypatch):
    calls = []

    def fake(histories, horizon):
        calls.append(len(histories))
        return np.ones((len(histories), horizon, len(LEVELS)))

    monkeypatch.setattr("pyds.forecasting.foundation.chronos_quantiles", fake)
    history = shop(25)[:, :400]
    first = b.ask_teacher(history, tmp_path / "t.npz", batch=10, log=lambda m: None)
    again = b.ask_teacher(history, tmp_path / "t.npz", batch=10, log=lambda m: None)
    assert calls == [10, 10, 5] and first.shape == (25, b.HORIZON, len(LEVELS))
    np.testing.assert_array_equal(first, again)


def test_load_m5_refuses_a_file_that_is_not_the_published_one(tmp_path):
    (tmp_path / "m5-forecasting-accuracy.zip").write_bytes(b"not the file")
    with pytest.raises(ValueError):
        b.load_m5(tmp_path)


def test_windows_line_up_and_never_read_past_their_origin():
    sales = np.arange(3 * 900, dtype=np.float32).reshape(3, 900)
    history, actual = b.windows(sales, np.array([2, 0]), [500, 600])
    assert history.shape == (4, b.CONTEXT) and actual.shape == (4, b.HORIZON)
    np.testing.assert_array_equal(history[1], sales[2, 600 - b.CONTEXT : 600])  # series 2, second origin
    np.testing.assert_array_equal(actual[2], sales[0, 500 : 500 + b.HORIZON])  # series 0, first origin
    assert history[0].max() < actual[0].min()


def test_the_interval_for_a_gap_covers_zero_for_equals_and_not_for_a_clear_difference():
    rng = np.random.default_rng(0)
    base = rng.random(500)
    low, high = b.gap_interval(base, base + rng.normal(0, 0.01, 500))
    assert low < 0 < high
    low, high = b.gap_interval(base + 0.5, base)
    assert 0.4 < low <= high < 0.6
