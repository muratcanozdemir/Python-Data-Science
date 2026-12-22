import numpy as np

from pyds.core.scoring import LEVELS, block_interval, coverage, pinball, pinball_gap


def test_pinball_by_hand():
    # one outcome of 1, forecast 0 at the median: half the miss
    assert pinball([1.0], [[0.0]], levels=(0.5,)) == 0.5


def test_pinball_is_smallest_for_the_true_quantiles():
    draws = np.random.default_rng(0).normal(size=20_000)
    true = np.tile(np.quantile(draws, LEVELS), (len(draws), 1))
    for wrong in (true * 0.5, true * 2, true + 0.3):
        assert pinball(draws, true) < pinball(draws, wrong)


def test_coverage():
    forecast = np.tile(np.arange(len(LEVELS), dtype=float), (4, 1))  # 5% -> 0, 95% -> 6
    assert coverage(np.array([-1.0, 0.0, 6.0, 7.0]), forecast) == 0.5


def test_pinball_gap_sees_a_real_difference_only():
    draws = np.random.default_rng(0).normal(size=2000)
    true = np.tile(np.quantile(draws, LEVELS), (len(draws), 1))
    low, high = pinball_gap(draws, true * 2, true)
    assert 0 < low < pinball(draws, true * 2) - pinball(draws, true) < high
    assert not pinball_gap(draws, true, true).any()


def test_block_interval_averages_within_each_row():
    gaps = np.random.default_rng(0).normal(1, 1, (60, 4))
    assert np.array_equal(block_interval(gaps, block=6), block_interval(gaps.mean(axis=1), block=6))
