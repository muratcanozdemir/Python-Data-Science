import numpy as np
import pytest

from pyds.signals.anomaly import (
    FIT,
    TRAIN,
    autoencoder,
    conv_autoencoder,
    evaluate,
    pca_error,
    score_run,
    t_squared,
)
from pyds.signals.skab import FILES


@pytest.fixture(scope="module")
def sensors():
    """Three sensors that move together, then one breaks away after row 500."""
    rng = np.random.default_rng(0)
    common = rng.standard_normal(700)
    x = np.stack([common + 0.1 * rng.standard_normal(700) for _ in range(3)], axis=1)
    x[500:, 0] += 5
    return x


@pytest.mark.parametrize("detector", [t_squared, pca_error])
def test_a_clear_fault_scores_above_the_threshold(sensors, detector):
    scores, threshold = score_run(sensors, detector)
    assert len(scores) == len(sensors) - TRAIN
    assert (scores[500 - TRAIN :] > threshold).mean() > 0.95
    assert (scores[: 500 - TRAIN] > threshold).mean() < 0.1


@pytest.mark.parametrize("detector", [autoencoder, conv_autoencoder])
def test_networks_score_every_row(sensors, detector):
    scores = detector(sensors[:FIT], sensors, epochs=1)
    assert scores.shape == (len(sensors),)
    assert np.isfinite(scores).all()


def test_nothing_after_training_changes_the_threshold(sensors):
    changed = sensors.copy()
    changed[TRAIN:] += 100
    assert score_run(changed, t_squared)[1] == score_run(sensors, t_squared)[1]


def test_flagging_everything_misses_nothing_and_raises_every_false_alarm():
    truth = [np.array([0, 1, 1, 1]), np.array([0, 0, 1, 1])]
    result = evaluate(truth, [np.ones(4), np.ones(4)])
    assert result["missed alarms"] == 0
    assert result["false alarms"] == 1
    assert result["F1"] == pytest.approx(2 * 5 / (2 * 5 + 3))


def test_benchmark_lists_34_recordings():
    assert len(FILES) == len(set(FILES.values())) == 34
