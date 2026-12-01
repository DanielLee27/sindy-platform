"""Rules-based model recommender: every method gets reasons, and the rules
point the right way on cases where we know which method should win."""
import json

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from engine.benchmarks import make_dataset
from engine.candidates import pysr_available
from engine.recommend import recommend


def _rec(system, noise, n=5000, seed=0):
    d = make_dataset(system, noise=noise, n_samples=n, seed=seed)
    return recommend(d.t_train, d.X_train, d.var_names)


def _pick(r, name):
    return next(p for p in r.picks if p.model == name)


@pytest.fixture(scope="module")
def lorenz_clean():
    return _rec("Lorenz", 0.0)


def test_every_method_has_a_reason_and_output_is_json(lorenz_clean):
    r = lorenz_clean
    assert len(r.picks) >= 6
    for p in r.picks:
        assert p.reasons_for or p.reasons_against, p.model
    json.dumps(r.to_dict())
    assert r.picks == sorted(r.picks, key=lambda p: -p.points)


def test_clean_polynomial_system_prefers_the_suggested_library(lorenz_clean):
    top = lorenz_clean.picks[0]
    assert top.model == "SINDy-suggested" and top.verdict == "recommended"
    assert top.config["library"] == "poly"
    assert _pick(lorenz_clean, "SINDy-trig").verdict == "not recommended"
    if pysr_available():
        assert _pick(lorenz_clean, "PySR").verdict == "not recommended"


def test_noisy_data_brings_weak_form_to_the_top():
    r = _rec("Lorenz", 0.05)
    weak = _pick(r, "SINDy-weak")
    assert weak.verdict == "recommended"
    assert weak.points >= _pick(r, "SINDy-poly").points


def test_angle_variable_favours_trig_libraries():
    r = _rec("Pendulum", 0.0)
    assert _pick(r, "SINDy-poly+trig").points > _pick(r, "SINDy-poly").points


def test_missing_library_terms_point_to_pysr():
    """Clean data whose rates of change no SINDy library of the states can
    express: x has a rational term (-x / (1 + x)) and y is driven by an explicit
    cos(3t) that is not a function of the state at all."""
    t = np.linspace(0, 10, 2000)
    sol = solve_ivp(lambda _, s: [-s[0] / (1 + s[0]) + 0.5 * np.sin(s[1]), 1.0],
                    (0, 10), [4.0, 0.0], t_eval=t, rtol=1e-10, atol=1e-10)
    X = np.column_stack([sol.y[0], np.cos(3 * t) * sol.y[0] ** 2 / (1 + sol.y[0] ** 2)])
    r = recommend(t, X, ["x", "y"])
    pysr = _pick(r, "PySR")
    if pysr_available():
        assert pysr.verdict in ("recommended", "worth trying"), r.explain()
    else:
        assert pysr.verdict == "unavailable"


def test_too_little_data_recommends_nothing():
    """Rossler over ~1 orbit: every method fails, so say so instead of ranking."""
    r = _rec("Rossler", 0.01, n=1000)
    assert r.summary.startswith("Not enough data")
    assert all(p.verdict in ("not enough data", "not recommended", "unavailable") for p in r.picks)
