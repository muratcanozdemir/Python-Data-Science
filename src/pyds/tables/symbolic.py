"""Finding a physical law: boosted trees, a polynomial, a small network and symbolic regression, outside the data.

The laws are eight textbook formulas of the kind collected in the Feynman Symbolic Regression Database (Udrescu and
Tegmark, "AI Feynman: a physics-inspired method for symbolic regression", Science Advances, 2020), with their constants
set to one so that every variable has a size near 1. The data are generated here, so there is nothing to download or
license. Every model learns from points in a *training box* (each variable between 1 and 3, or the range given in
``LAWS``) and is then asked about a *shifted box* beyond it, where no training point lies. The symbolic regressor is
PySR (Cranmer, "Interpretable machine learning for science with PySR and SymbolicRegression.jl", 2023; Apache-2.0),
which needs Julia and is therefore imported only when a model is fitted.
"""

import json
import math
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

TWO_PI = 2 * math.pi
# name: (variables as (name, training range, shifted range), formula, how it is written)
LAWS = {
    "kinetic energy": (
        (("m", (1, 3), (3, 5)), ("v", (1, 3), (3, 5))),
        lambda m, v: 0.5 * m * v**2,
        "m v^2 / 2",
    ),
    "gravity": (
        (("m1", (1, 3), (3, 5)), ("m2", (1, 3), (3, 5)), ("r", (1, 3), (3, 5))),
        lambda m1, m2, r: m1 * m2 / r**2,
        "m1 m2 / r^2",
    ),
    "pendulum": (
        (("L", (1, 3), (3, 5)), ("g", (1, 3), (3, 5))),
        lambda length, g: TWO_PI * np.sqrt(length / g),
        "2 pi sqrt(L / g)",
    ),
    "relativistic mass": (
        (("m0", (1, 3), (3, 5)), ("v", (0.1, 0.6), (0.6, 0.9))),
        lambda m0, v: m0 / np.sqrt(1 - v**2),
        "m0 / sqrt(1 - v^2)",
    ),
    "Boltzmann factor": (
        (("E", (1, 3), (3, 5)), ("T", (1, 3), (3, 5))),
        lambda energy, t: np.exp(-energy / t),
        "exp(-E / T)",
    ),
    "reduced mass": (
        (("m1", (1, 3), (3, 5)), ("m2", (1, 3), (3, 5))),
        lambda m1, m2: m1 * m2 / (m1 + m2),
        "m1 m2 / (m1 + m2)",
    ),
    "Kepler's third law": (
        (("a", (1, 3), (3, 5)), ("M", (1, 3), (3, 5))),
        lambda a, big_m: TWO_PI * np.sqrt(a**3 / big_m),
        "2 pi sqrt(a^3 / M)",
    ),
    "oscillator": (
        (("A", (1, 3), (3, 5)), ("w", (1, 3), (3, 5)), ("t", (1, 3), (3, 5))),
        lambda amplitude, w, t: amplitude * np.cos(w * t),
        "A cos(w t)",
    ),
}
METHODS = ("trees", "polynomial", "network", "symbolic")
BINARY, UNARY = ["+", "-", "*", "/"], ["sqrt", "exp", "sin", "cos"]
MAX_SIZE = 20


def sample(law, n, seed, region="train"):
    """``n`` points of a law: inputs (n by number of variables) and the exact value of the law there."""
    variables, function, _ = LAWS[law]
    column = 1 if region == "train" else 2
    rng = np.random.default_rng(seed)
    x = np.stack([rng.uniform(*variable[column], n) for variable in variables], axis=1)
    return x, function(*x.T)


def measure(truth, prediction, training_mean):
    """Root mean squared error as a share of the spread of the truth (0 is perfect, 1 is no better than the mean).

    A prediction that is not a number (a square root of a negative, say) counts as the training mean.
    """
    finite = np.isfinite(prediction)
    prediction = np.where(finite, prediction, training_mean)
    spread = truth.std()
    return float(np.sqrt(np.mean((truth - prediction) ** 2)) / spread), bool(finite.all())


def fit_trees(x, y, seed):
    model = HistGradientBoostingRegressor(max_iter=500, early_stopping=True, validation_fraction=0.2, random_state=seed)
    return model.fit(x, y).predict, f"{model.n_iter_} trees"


def fit_polynomial(x, y, seed):
    model = make_pipeline(StandardScaler(), PolynomialFeatures(3), Ridge(alpha=1e-6)).fit(x, y)
    return model.predict, "cubic polynomial"


def fit_network(x, y, seed):
    scale = StandardScaler().fit(x)
    centre, spread = y.mean(), y.std()
    model = MLPRegressor(
        hidden_layer_sizes=(64, 64), activation="tanh", solver="lbfgs", max_iter=2000, random_state=seed
    )
    model.fit(scale.transform(x), (y - centre) / spread)
    return lambda z: model.predict(scale.transform(z)) * spread + centre, "two layers of 64"


def pysr_model(seed, iterations):
    from pysr import PySRRegressor

    return PySRRegressor(
        niterations=iterations,
        binary_operators=BINARY,
        unary_operators=UNARY,
        maxsize=MAX_SIZE,
        populations=15,
        parallelism="serial",
        deterministic=True,
        random_state=seed,
        verbosity=0,
        progress=False,
        temp_equation_file=True,
        model_selection="best",
    )


def fit_symbolic(x, y, seed, iterations=40):
    model = pysr_model(seed, iterations).fit(x, y)
    best = model.get_best()
    return model.predict, str(model.sympy()) + f" (size {int(best['complexity'])})"


FITTERS = {"trees": fit_trees, "polynomial": fit_polynomial, "network": fit_network, "symbolic": fit_symbolic}


def equation_function(text, variables):
    """A function of the inputs (n by variables) from a stored equation such as ``x0*cos(x1*x2) (size 6)``."""
    import sympy

    expression = sympy.sympify(
        text.split(" (size")[0], locals={f"x{k}": sympy.Symbol(f"x{k}") for k in range(variables)}
    )
    function = sympy.lambdify([sympy.Symbol(f"x{k}") for k in range(variables)], expression, "numpy")
    return lambda x: np.broadcast_to(function(*x.T), len(x)).astype(float)


def run_key(spec):
    law = spec["law"].replace(" ", "_").replace("'", "")
    key = f"{law}-{spec['method']}-n{spec['n']}-noise{spec['noise']:g}-seed{spec['seed']}"
    return key + (f"-iters{spec['iterations']}" if spec["method"] == "symbolic" else "")


def one_run(spec, folder, report=print):
    """Fit one method to one law, score inside and beyond the training box, and cache the result as JSON."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{run_key(spec)}.json"
    if path.exists():
        return json.loads(path.read_text())
    x, y = sample(spec["law"], spec["n"], spec["seed"])
    noise = np.random.default_rng(spec["seed"] + 1000).normal(0, spec["noise"] * y.std(), len(y))
    x_inside, y_inside = sample(spec["law"], 1000, 10_000 + spec["seed"])
    x_beyond, y_beyond = sample(spec["law"], 1000, 20_000 + spec["seed"], region="shifted")
    started = time.time()
    kwargs = {"iterations": spec["iterations"]} if spec["method"] == "symbolic" else {}
    predict, description = FITTERS[spec["method"]](x, y + noise, spec["seed"], **kwargs)
    seconds = time.time() - started
    inside, _ = measure(y_inside, predict(x_inside), y.mean())
    beyond, finite = measure(y_beyond, predict(x_beyond), y.mean())
    result = {
        **spec,
        "inside": inside,
        "beyond": beyond,
        "finite_beyond": finite,
        "model": description,
        "seconds": seconds,
    }
    path.write_text(json.dumps(result))
    report(f"DONE {run_key(spec)} inside {inside:.4f} beyond {beyond:.4f} in {seconds:.0f}s  {description}")
    return result
