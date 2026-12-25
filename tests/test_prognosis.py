import numpy as np
import pandas as pd
import pytest
import torch

from pyds.tables import prognosis as p


def simulate(n=3000, seed=0, effects=(1.0, -0.5, 0.0), censor_rate=0.15):
    """Exponential survival with hazard exp(x @ effects) and independent exponential censoring."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, len(effects)))
    lifetime = rng.exponential(1 / np.exp(x @ np.asarray(effects)))
    censor = rng.exponential(1 / censor_rate, n)
    time_ = np.minimum(lifetime, censor)
    return x, np.ceil(time_ * 20) / 20, (lifetime <= censor).astype(int)  # times rounded up, so there are ties


def brute_c(time_, event, risk):
    total = agree = 0.0
    for i in range(len(time_)):
        for j in range(len(time_)):
            if event[i] == 1 and time_[i] < time_[j]:
                total += 1
                agree += (risk[i] > risk[j]) + 0.5 * (risk[i] == risk[j])
    return agree / total


def test_harrell_c_matches_the_definition_and_the_extremes():
    x, t, e = simulate(300)
    risk = x[:, 0]
    assert p.harrell_c(t, e, risk) == pytest.approx(brute_c(t, e, risk))
    assert p.harrell_c(t, e, -t) == 1.0
    assert p.harrell_c(t, e, np.zeros(len(t))) == 0.5


def test_kaplan_meier_on_a_small_example():
    times, curve = p.kaplan_meier(np.array([1, 2, 2, 3, 5]), np.array([1, 1, 0, 1, 0]))
    assert times.tolist() == [1, 2, 3] and curve == pytest.approx([0.8, 0.6, 0.3])
    assert p.step(times, curve, np.array([0.5, 1, 2.9, 10])).tolist() == pytest.approx([1.0, 0.8, 0.6, 0.3])


def test_censoring_curve_swaps_the_roles():
    censor = p.Censoring(np.array([1, 2, 2, 3, 5]), np.array([1, 1, 0, 1, 0]))
    assert censor(np.array([0.5, 2, 4.9, 5])) == pytest.approx([1.0, 0.75, 0.75, 1e-6], abs=1e-5)


def test_uno_and_brier_and_auc_reduce_to_plain_versions_without_censoring():
    x, t, e = simulate(400, censor_rate=1e-9)
    assert e.all()
    censor = p.Censoring(t, e)
    risk = x[:, 0]
    assert p.uno_c(censor, t, e, risk) == pytest.approx(brute_c(t, e, risk))
    survival = np.exp(-np.exp(risk) * 0.5)
    expected = np.mean(np.where(t > 1.0, (1 - survival) ** 2, survival**2))
    assert p.brier(censor, t, e, survival, 1.0) == pytest.approx(expected)
    cases, controls = t <= 1.0, t > 1.0
    plain = np.mean([(a > b) + 0.5 * (a == b) for a in risk[cases] for b in risk[controls]])
    assert p.dynamic_auc(censor, t, e, risk, 1.0) == pytest.approx(plain)


def test_perfect_ranking_gives_auc_one():
    t, e = np.array([1.0, 2, 3, 4, 5, 6]), np.ones(6, dtype=int)
    assert p.dynamic_auc(p.Censoring(t, e), t, e, -t, 3.5) == 1.0


def test_loss_matches_a_loop_and_the_gradient_matches_autograd():
    _, t, e = simulate(200)
    eta = np.random.default_rng(1).normal(size=200)
    data = p.Ordered(t, e)
    expected = 0.0
    for i in np.flatnonzero(e):
        expected -= eta[i] - np.log(np.exp(eta[t >= t[i]]).sum())
    tensor = torch.tensor(eta, requires_grad=True)
    loss = p.negative_log_likelihood(tensor, data)
    assert loss.item() == pytest.approx(expected / e.sum())
    (loss * e.sum()).backward()
    assert p.cox_gradient(eta, t, e) == pytest.approx(-tensor.grad.numpy(), abs=1e-9)


def test_cox_recovers_coefficients_and_the_survival_curve():
    x, t, e = simulate(4000)
    xv, tv, ev = simulate(1000, seed=5)
    model = p.fit_cox(x, t, e, xv, tv, ev, penalties=(1e-6,))
    assert model.eta(np.eye(3)) == pytest.approx([1.0, -0.5, 0.0], abs=0.12)
    at = np.array([0.5, 1.0])
    assert model.survival(np.zeros((1, 3)), at)[0] == pytest.approx(np.exp(-at), abs=0.05)


def test_boosted_trees_learn_a_threshold_that_a_line_cannot():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3000, 3))
    t = np.ceil(rng.exponential(1 / np.exp(2.0 * (x[:, 0] > 0))) * 20) / 20
    e = np.ones(3000, dtype=int)
    cut = 2000
    boosted = p.train_boosted(x[:cut], t[:cut], e[:cut], x[cut:2500], t[cut:2500], e[cut:2500], rounds=60)
    linear = p.fit_cox(x[:cut], t[:cut], e[:cut], x[cut:2500], t[cut:2500], e[cut:2500])
    assert p.harrell_c(t[2500:], e[2500:], boosted.eta(x[2500:])) > p.harrell_c(
        t[2500:], e[2500:], linear.eta(x[2500:])
    )


def test_network_runs_and_ranks_better_than_chance():
    x, t, e = simulate(1500)
    xv, tv, ev = simulate(500, seed=2)
    model = p.train_network(x, t, e, xv, tv, ev, steps=100, width=16)
    assert p.harrell_c(tv, ev, model.eta(xv)) > 0.6
    assert model.survival(xv[:3], p.HORIZONS).shape == (3, 3) and model.history


def test_calibration_gap_is_small_for_the_true_model_and_large_for_a_wrong_one():
    x, t, e = simulate(6000)
    truth = np.exp(-np.exp(x @ np.array([1.0, -0.5, 0.0])) * 0.5)
    assert p.calibration_gap(t, e, truth, 0.5) < 0.03
    assert p.calibration_gap(t, e, np.clip(truth - 0.2, 0, 1), 0.5) > 0.1


def test_prepare_flags_missing_values_and_unknown_categories():
    frame = pd.DataFrame({c: np.arange(40.0) for c in p.NUMERIC})
    frame.loc[:9, "alb"] = np.nan  # a quarter missing: flagged
    frame["sex"], frame["dzgroup"], frame["dzclass"] = ["m", "f"] * 20, "x", "y"
    frame["income"], frame["race"], frame["ca"] = None, "w", "no"
    prepare = p.Prepare().fit(frame)
    out = prepare(frame)
    assert prepare.flagged == ["alb"] and np.isfinite(out).all()
    assert out.shape[1] == len(p.NUMERIC) + 1 + 2 + 1 + 1 + 1 + 1 + 1
    assert prepare(frame.assign(sex="other")).shape == out.shape


def test_one_run_writes_and_reuses_a_file(tmp_path):
    rng = np.random.default_rng(0)
    n = 300
    frame = pd.DataFrame({c: rng.normal(size=n) for c in p.NUMERIC})
    for c, v in (("sex", "m"), ("dzgroup", "a"), ("dzclass", "b"), ("income", "c"), ("race", "d"), ("ca", "no")):
        frame[c] = v
    risk = np.exp(frame.age)
    frame["time"] = np.ceil(rng.exponential(1 / risk) * 100)
    frame["death"] = (rng.random(n) < 0.7).astype(int)
    frame["prg6m"] = np.where(rng.random(n) < 0.8, 0.5, np.nan)
    spec = {"method": "cox", "n": 150, "seed": 0}
    first = p.one_run(spec, frame, tmp_path, report=lambda m: None)
    assert first["harrell"] > 0.55 and "auc180" in first and "penalty" in first
    assert p.one_run(spec, frame, tmp_path, report=lambda m: None) == first


def test_the_searches_pick_the_settings_with_the_lowest_validation_loss():
    x, t, e = simulate(1200)
    xv, tv, ev = simulate(400, seed=2)
    net = p.fit_network(x, t, e, xv, tv, ev, grid=((8, 1, 0.0, 1e-3), (8, 1, 0.0, 1e-9)))
    assert net.chosen == (8, 1, 0.0, 1e-3)
    boosted = p.fit_boosted(x, t, e, xv, tv, ev, depths=(1, 2))
    assert boosted.chosen in (1, 2) and boosted.rounds >= 1
