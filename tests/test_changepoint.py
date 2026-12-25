import itertools
import json

import numpy as np
import pytest
import torch

from pyds.signals import changepoint as c


def steps(rng, sizes=(100, 100, 100), levels=(0.0, 4.0, 0.0), noise=1.0):
    return np.concatenate(
        [level + noise * rng.standard_normal(size) for size, level in zip(sizes, levels, strict=True)]
    )


def test_true_positives_use_each_detection_once():
    assert c.true_positives([10], [8, 12]) == 1  # two detections near one point count once
    assert c.true_positives([10, 14], [12]) == 1  # one detection cannot explain two points
    assert c.true_positives([10, 14], [8, 16]) == 2
    assert c.true_positives([10], [20]) == 0
    assert c.true_positives([10], [15]) == 1 and c.true_positives([10], [16]) == 0  # the margin is five steps


def test_f1_precision_is_against_the_union_and_recall_is_averaged():
    marks = {"a": [50], "b": [50, 80], "c": []}
    # detections {0, 50}: both are in the union {0, 50, 80}, so precision is 1; recall is (1/2 + 2/3... by hand below)
    # annotator a has {0, 50}: both found = 1; b has {0, 50, 80}: 2 of 3; c has {0}: 1; mean = (1 + 2/3 + 1) / 3
    recall = (1 + 2 / 3 + 1) / 3
    assert c.f1_score(marks, [50]) == pytest.approx(2 * recall / (1 + recall))
    # an extra detection far from every annotation is a false positive: precision 2/3
    precision = 2 / 3
    assert c.f1_score(marks, [50, 150]) == pytest.approx(2 * precision * recall / (precision + recall))


def test_f1_with_no_detections_and_no_annotations_is_perfect():
    assert c.f1_score({"a": [], "b": []}, []) == 1.0
    assert c.f1_score({"a": [30]}, []) < 1.0


def test_covering_metric_by_hand():
    # ten steps, a change at 5; a detector that finds nothing covers each half with Jaccard 1/2
    assert c.cover_score({"a": [5]}, [], 10) == pytest.approx(0.5)
    assert c.cover_score({"a": [5]}, [5], 10) == pytest.approx(1.0)
    # a change found at 4 instead of 5: halves {0..4},{5..9} against {0..3},{4..9}
    expected = (5 * max(4 / 5, 1 / 10) + 5 * max(5 / 6, 0)) / 10
    assert c.cover_score({"a": [5]}, [4], 10) == pytest.approx(expected)


def test_scores_are_one_for_the_truth():
    marks = {"a": [20, 70], "b": [22, 70]}
    assert c.f1_score(marks, [21, 70]) == pytest.approx(1.0)


def test_noise_scale_ignores_a_shift_of_level():
    rng = np.random.default_rng(0)
    y = steps(rng, noise=2.0)
    assert c.noise_scale(y) == pytest.approx(2.0, rel=0.15)


def test_cusum_finds_a_shift_and_stays_quiet_on_noise():
    rng = np.random.default_rng(1)
    found = c.cusum(steps(rng, sizes=(150, 150), levels=(0.0, 3.0)), threshold=8)
    assert any(abs(t - 150) <= 5 for t in found)
    assert c.cusum(rng.standard_normal(300), threshold=30) == []


def test_pelt_recovers_clean_steps_and_a_higher_penalty_gives_fewer_cuts():
    rng = np.random.default_rng(2)
    y = steps(rng, noise=0.5)
    cuts = c.pelt(y, penalty=3.0)
    assert len(cuts) == 2 and abs(cuts[0] - 100) <= 2 and abs(cuts[1] - 200) <= 2
    noisy = steps(rng, noise=2.0)
    counts = [len(c.pelt(noisy, penalty=p)) for p in (0.5, 3, 30)]
    assert counts[0] >= counts[1] >= counts[2]
    assert c.pelt(rng.standard_normal(200), penalty=5.0) == []


def test_pelt_minimises_its_cost_against_brute_force():
    rng = np.random.default_rng(3)
    y = steps(rng, sizes=(8, 8, 8), levels=(0.0, 5.0, 0.0), noise=0.5)
    sigma, beta = c.noise_scale(y), 2.0 * np.log(len(y))

    def total(cuts):
        edges = [0, *cuts, len(y)]
        return sum(((y[a:b] - y[a:b].mean()) ** 2).sum() / sigma**2 for a, b in itertools.pairwise(edges)) + beta * len(
            cuts
        )

    best = min(
        (
            cuts
            for k in range(0, 4)
            for cuts in itertools.combinations(range(3, len(y) - 2), k)
            if all(b - a >= 3 for a, b in itertools.pairwise([0, *cuts, len(y)]))
        ),
        key=total,
    )
    assert c.pelt(y, penalty=2.0, min_size=3) == list(best)


def test_pelt_with_its_own_variance_finds_a_change_of_spread():
    rng = np.random.default_rng(4)
    y = np.concatenate([rng.standard_normal(150), 5 * rng.standard_normal(150)])
    assert any(abs(t - 150) <= 10 for t in c.pelt(y, penalty=5, cost="meanvar"))


def test_bocpd_scores_are_probabilities_and_find_the_shift():
    rng = np.random.default_rng(5)
    y = steps(rng, sizes=(120, 120), levels=(0.0, 4.0))
    scores = c.bocpd_scores(y)
    assert scores.min() >= 0 and scores.max() <= 1
    assert any(abs(t - 120) <= 5 for t in c.bocpd(y, threshold=0.5))
    assert c.bocpd(rng.standard_normal(200), threshold=0.9) == []


def test_peaks_keep_the_highest_within_a_gap():
    s = np.zeros(40)
    s[10], s[12], s[30] = 0.6, 0.9, 0.7
    assert c.peaks(s, 0.5) == [12, 30]
    assert c.peaks(s, 0.8) == [12]


def test_made_up_series_have_the_requested_changes():
    rng = np.random.default_rng(6)
    y, cuts, kinds = c.make_series(rng, length=300, changes=3, kinds=("mean",))
    assert len(y) == 300 and len(cuts) == 3 and cuts == sorted(cuts) and kinds == ["mean"] * 3
    assert all(b - a > 20 for a, b in itertools.pairwise(cuts))
    assert c.make_series(rng, changes=0)[1] == []
    a, b = c.make_series(np.random.default_rng(7)), c.make_series(np.random.default_rng(7))
    assert np.array_equal(a[0], b[0]) and a[1] == b[1]


def test_a_variance_change_changes_the_spread_not_the_level():
    rng = np.random.default_rng(8)
    spreads = []
    for _ in range(20):
        y, cuts, _ = c.make_series(rng, length=400, changes=1, kinds=("variance",))
        spreads.append(np.std(np.diff(y[cuts[0] :])) / np.std(np.diff(y[: cuts[0]])))
    assert np.mean(np.abs(np.log(spreads))) > 0.3


def test_network_shapes_targets_and_a_short_training_lowers_the_loss():
    assert c.Detector()(torch.zeros(3, 2, 77)).shape == (3, 77)
    target = c.network_target(20, [10])
    assert target[10] == 1 and target[0] == 0 and target[9] == pytest.approx(np.exp(-1 / (2 * 1.5**2)))
    lines = []
    c.train_detector(steps=250, batch=8, report=lines.append)
    assert len(lines) == 1 and float(lines[0].split("loss ")[1].split()[0]) < 0.45  # from about 0.7 at the start


def test_a_trained_network_is_kept_and_read_back(tmp_path):
    first = c.trained(tmp_path, 0, steps=2, report=lambda m: None)
    again = c.trained(tmp_path, 0, steps=2)
    for a, b in zip(first.state_dict().values(), again.state_dict().values(), strict=True):
        assert torch.equal(a, b)
    y = np.random.default_rng(0).standard_normal(120)
    assert c.network_scores(first, y).shape == (120,) and isinstance(c.learned(first, y, 0.9), list)


def test_grids_and_stress_are_kept(tmp_path, monkeypatch):
    series = [{"y": steps(np.random.default_rng(9)), "marks": {"a": [100, 200]}}]
    out = c.scores_by_settings("CUSUM", series)
    assert out.shape == (len(c.GRIDS["CUSUM"]), 1, 2) and ((out >= 0) & (out <= 1)).all()
    monkeypatch.setattr(c, "synthetic_set", lambda **kw: series)
    first = c.grid_scores(tmp_path, "CUSUM", "synthetic")
    assert np.array_equal(first, c.grid_scores(tmp_path, "CUSUM", "synthetic"))
    assert 0 <= c.best_setting(first) < len(c.GRIDS["CUSUM"])
    monkeypatch.setattr(
        c,
        "shift_set",
        lambda delta, **kw: [{"y": np.r_[np.zeros(100), delta * 9 + np.zeros(100)], "marks": {"a": [100]}}],
    )
    result = c.stress(tmp_path, "CUSUM", {"threshold": 5}, report=lambda m: None)
    assert set(result) == {"kind", "shift", "quiet"} and set(result["kind"]) == {"mean", "variance", "slope"}
    assert result == c.stress(tmp_path, "CUSUM", {"threshold": 5})


def test_load_reads_missing_values_as_gaps_to_fill(tmp_path, monkeypatch):
    names = list(c.MD5)
    for name in names:
        (tmp_path / f"{name}.json").write_text(json.dumps({"series": [{"raw": [1.0, None, 3.0, 4.0]}]}))
    (tmp_path / "annotations.json").write_text(json.dumps({name: {"1": [2], "2": []} for name in names}))
    monkeypatch.setattr(c, "fetch", lambda url, path, md5: path)
    data = c.load_tcpd(tmp_path)
    assert len(data) == 31 and "run_log" not in data
    assert data["nile"]["y"].tolist() == [1.0, 2.0, 3.0, 4.0] and data["nile"]["marks"] == {"1": [2], "2": []}


def test_leave_one_out_picks_the_setting_without_looking_at_the_series():
    # two settings, three series: setting 0 is best on series 0 and 1 and bad on 2, setting 1 is the reverse
    real = np.zeros((2, 3, 2))
    real[0, :, 0], real[1, :, 0] = [0.9, 0.9, 0.0], [0.1, 0.1, 1.0]
    real[0, :, 1], real[1, :, 1] = [0.5, 0.6, 0.7], [0.4, 0.3, 0.2]
    out = c.leave_one_out(real)
    # series 0 and 1: the others (one good for setting 0, one for setting 1) average 0.45 and 0.55, so setting 1 is used
    assert out[0].tolist() == [0.1, 0.4] and out[1].tolist() == [0.1, 0.3]
    # series 2 is judged by the others, which prefer setting 0, so it scores 0 although setting 1 would have scored 1
    assert out[2].tolist() == [0.0, 0.7]
