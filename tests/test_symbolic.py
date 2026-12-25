import json

import numpy as np

from pyds.tables import symbolic as s


def test_every_law_samples_inside_and_beyond_its_box():
    for law, (variables, _, _) in s.LAWS.items():
        x, y = s.sample(law, 50, seed=0)
        z, w = s.sample(law, 50, seed=0, region="shifted")
        assert x.shape == z.shape == (50, len(variables)) and np.isfinite(y).all() and np.isfinite(w).all()
        for column, (_, inside, beyond) in enumerate(variables):
            assert inside[0] <= x[:, column].min() and x[:, column].max() <= inside[1]
            assert beyond[0] <= z[:, column].min() and z[:, column].max() <= beyond[1]


def test_measure_counts_a_missing_prediction_as_the_mean():
    truth = np.array([1.0, 2.0, 3.0])
    error, finite = s.measure(truth, np.array([1.0, np.nan, 3.0]), training_mean=2.0)
    assert finite is False and error == 0.0
    assert s.measure(truth, truth + 1, 2.0)[0] > 1.0 - 1e-9 and s.measure(truth, truth, 2.0) == (0.0, True)


def test_a_polynomial_learns_a_polynomial_law_and_trees_cannot_leave_the_box(tmp_path):
    base = dict(law="kinetic energy", n=200, noise=0.0, seed=0, iterations=1)
    poly = s.one_run({**base, "method": "polynomial"}, tmp_path, report=lambda m: None)
    trees = s.one_run({**base, "method": "trees"}, tmp_path, report=lambda m: None)
    assert poly["beyond"] < 1e-3
    assert trees["beyond"] > 0.5 and trees["inside"] < trees["beyond"]


def test_network_and_cache(tmp_path):
    spec = dict(law="pendulum", method="network", n=100, noise=0.01, seed=1, iterations=1)
    first = s.one_run(spec, tmp_path, report=lambda m: None)
    assert first["inside"] < 0.2 and (tmp_path / f"{s.run_key(spec)}.json").exists()
    assert s.one_run(spec, tmp_path, report=lambda m: None) == json.loads(
        (tmp_path / f"{s.run_key(spec)}.json").read_text()
    )


def test_symbolic_run_uses_the_fitter_and_keeps_its_equation(tmp_path, monkeypatch):
    def fake(x, y, seed, iterations):
        return (lambda z: 0.5 * z[:, 0] * z[:, 1] ** 2), f"x0*x1*x1/2 (size 7, {iterations} iterations)"

    monkeypatch.setitem(s.FITTERS, "symbolic", fake)
    spec = dict(law="kinetic energy", method="symbolic", n=50, noise=0.0, seed=0, iterations=7)
    out = s.one_run(spec, tmp_path, report=lambda m: None)
    assert out["beyond"] < 1e-9 and "7 iterations" in out["model"] and s.run_key(spec).endswith("-iters7")


def test_equation_function_reads_a_stored_equation():
    function = s.equation_function("x0*cos(x1*x2) (size 6)", 3)
    x, y = s.sample("oscillator", 20, seed=0)
    assert np.allclose(function(x), y)
    assert s.equation_function("3.5 (size 1)", 2)(np.ones((4, 2))).shape == (4,)
