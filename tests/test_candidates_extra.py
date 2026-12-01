import json

import numpy as np
import pytest

from engine.benchmarks import make_dataset
from engine.candidates import CANDIDATES
from engine.candidates_extra import EnsembleSindyCandidate, WeakSindyCandidate
from engine.harness import evaluate

POLY = CANDIDATES["SINDy-poly"]
WEAK = CANDIDATES["SINDy-weak"]
ENSEMBLE = CANDIDATES["SINDy-ensemble"]
CLEAN_SYSTEMS = ["Lorenz", "Lotka-Volterra", "Van der Pol"]


def test_registered_with_sindy_poly_settings():
    for c in (WEAK, ENSEMBLE):
        assert c.family == "SINDy"
        assert (c.config["degree"], c.config["threshold"], c.config["alpha"]) == (3, 0.15, 0.0)


@pytest.mark.parametrize("candidate", [WEAK, ENSEMBLE], ids=["weak", "ensemble"])
@pytest.mark.parametrize("system", CLEAN_SYSTEMS)
def test_recovers_exact_structure_on_clean_data(candidate, system):
    d = make_dataset(system)
    m = candidate.fit(d.t_train, d.X_train, d.var_names)
    assert m.symbolic and m.n_terms > 0
    for v in d.var_names:
        assert set(m.coefficients[v]) == set(d.true_coefficients[v]), f"d{v}/dt"
        for term, c in d.true_coefficients[v].items():
            # ensemble: median over bootstrap fits, a few % off on Lorenz
            assert m.coefficients[v][term] == pytest.approx(c, rel=0.05, abs=1e-3)


def test_weak_rhs_is_compiled_from_the_right_terms():
    # The weak model's coefficients are compiled with the plain polynomial
    # library's names; the result must be dx/dt in data units.
    d = make_dataset("Lorenz")
    m = WEAK.fit(d.t_train, d.X_train, d.var_names)
    assert m.coefficients["y"]["x z"] == pytest.approx(-1.0, rel=0.01)
    assert m.coefficients["z"]["x y"] == pytest.approx(1.0, rel=0.01)
    dX = np.gradient(d.X_clean, d.t, axis=0)
    idx = np.linspace(10, d.split - 10, 25, dtype=int)
    pred = np.array([m.rhs(d.X_clean[k]) for k in idx])
    assert np.linalg.norm(pred - dX[idx]) / np.linalg.norm(dX[idx]) < 0.01


@pytest.mark.parametrize("system", ["Lorenz", "Rossler"])
def test_weak_beats_poly_on_noisy_data(system):
    # Why SINDy-weak exists: no derivative of noisy data. At 5% noise it
    # recovers the structure better and the coefficients several times more
    # accurately (seed 0; the 3-seed comparison is in the registry comment).
    d = make_dataset(system, noise=0.05, seed=0)
    weak, poly = evaluate(WEAK, d), evaluate(POLY, d)
    assert weak["term_f1"] > poly["term_f1"]
    assert weak["coef_error"] < poly["coef_error"] / 2


def test_ensemble_inclusion_probabilities():
    d = make_dataset("Lotka-Volterra", noise=0.01)
    m = ENSEMBLE.fit(d.t_train, d.X_train, d.var_names)
    probs = m.extra["inclusion_probability"]
    json.dumps(m.extra)  # stored as JSON by the run store
    assert set(probs) == set(d.var_names)
    values = [p for terms in probs.values() for p in terms.values()]
    assert values and all(0.0 <= p <= 1.0 for p in values)
    # kept terms are exactly those at or above the cutoff
    cutoff = m.extra["inclusion_cutoff"]
    for v in d.var_names:
        assert set(m.coefficients[v]) == {k for k, p in probs[v].items() if p >= cutoff}
        # the uncertainty separates true terms from spurious ones
        true_p = [probs[v][k] for k in d.true_coefficients[v]]
        false_p = [p for k, p in probs[v].items() if k not in d.true_coefficients[v]]
        assert min(true_p) >= 0.8 and max(false_p, default=0) < 0.5


def test_fits_are_reproducible_and_leave_global_rng_alone():
    d = make_dataset("Van der Pol", noise=0.05, n_samples=1500)
    for c in (WeakSindyCandidate("w", K=100), EnsembleSindyCandidate("e", n_models=10)):
        np.random.seed(123)
        a = c.fit(d.t_train, d.X_train, d.var_names)
        after = np.random.random()
        np.random.seed(123)
        b = c.fit(d.t_train, d.X_train, d.var_names)
        assert a.coefficients == b.coefficients
        assert np.random.random() == after
