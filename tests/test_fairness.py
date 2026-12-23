import numpy as np

from pyds.tables import fairness as f


def people(n=6000, seed=0):
    """Women work fewer hours at every age; income depends on hours and age, not on sex itself."""
    rng = np.random.default_rng(seed)
    woman = rng.integers(0, 2, n)
    age = rng.integers(20, 65, n).astype(float)
    school = np.clip(rng.normal(16, 2, n) + 0.3 * woman, 9, 24).round()
    hours = np.clip(rng.normal(41 - 6 * woman, 8, n), 1, 80).round()
    y = (0.05 * hours + 0.03 * age + 0.1 * school + rng.normal(0, 0.8, n) > 4.8).astype(int)
    return age, woman, np.column_stack([school, hours]), y, rng.random((n, 2))


def test_audit_gaps_are_women_minus_men():
    y = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    woman = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    decided = np.array([1, 0, 0, 0, 1, 1, 1, 0])
    out = f.audit(y, decided, woman)
    assert out["parity gap"] == 0.25 - 0.75
    assert out["opportunity gap"] == 0.5 - 1.0
    assert out["false alarm gap"] == 0.0 - 0.5
    assert out["accuracy"] == 6 / 8


def test_reweighing_makes_sex_and_income_independent():
    _, woman, _, y, _ = people()
    w = f.reweighing(y, woman)
    total = w.sum()
    for g in (0, 1):
        for label in (0, 1):
            cell = w[(woman == g) & (y == label)].sum() / total
            assert abs(cell - (woman == g).mean() * (y == label).mean()) < 1e-9


def test_thresholds_equalise_the_goal():
    rng = np.random.default_rng(1)
    woman = rng.integers(0, 2, 20_000)
    y = rng.integers(0, 2, 20_000)
    score = np.clip(0.4 + 0.2 * y - 0.1 * woman + rng.normal(0, 0.15, 20_000), 0, 1)
    for goal, key in (("parity", "parity gap"), ("opportunity", "opportunity gap")):
        cuts = f.fit_thresholds(score, y, woman, goal)
        assert abs(f.audit(y, f.apply_thresholds(score, woman, cuts), woman)[key]) < 0.01


def test_counterfactual_moves_the_mediators_to_the_other_sex_and_keeps_standing():
    age, woman, m, _, jitter = people()
    structure = f.Structure().fit(age, woman, m)
    moved, tie = structure.counterfactual(age, woman, m, jitter)
    assert moved[woman == 1, 1].mean() > m[woman == 1, 1].mean() + 4  # women's hours move towards men's
    assert abs(moved[woman == 1, 1].mean() - m[woman == 0, 1].mean()) < 1.5
    again = structure.standing(age, 1 - woman, moved, tie)
    assert np.allclose(again, structure.standing(age, woman, m, jitter))
    assert np.array_equal(moved[:, 0] >= 0, np.ones(len(age), dtype=bool))


def test_fair_inputs_do_not_change_with_sex_and_the_fair_model_never_flips():
    age, woman, m, y, jitter = people()
    structure = f.Structure().fit(age, woman, m)
    model = f.booster().fit(f.fair_inputs(structure, age, woman, m, jitter), y)

    def predict(wo, a, mm, jj):
        return model.predict(f.fair_inputs(structure, a, wo, mm, jj))

    assert f.flip_rate(predict, age, woman, m, jitter, structure) < 1e-9


def test_a_model_that_reads_sex_flips_and_effects_split_by_route():
    age, woman, m, y, jitter = people()
    structure = f.Structure().fit(age, woman, m)
    model = f.booster().fit(np.column_stack([woman, age, m]), y)

    def probability(wo, a, mm, jj):
        return model.predict_proba(np.column_stack([wo, a, mm]))[:, 1]

    def decide(wo, a, mm, jj):
        return (probability(wo, a, mm, jj) >= 0.5).astype(int)

    assert f.flip_rate(decide, age, woman, m, jitter, structure) > 0.05
    effects = f.sex_effects(probability, age, woman, m, jitter, structure)
    assert abs(effects["total"] - (effects["direct"] + effects["indirect"])) < 1e-9
    assert effects["indirect"] > 1  # the hours gap carries most of it here
