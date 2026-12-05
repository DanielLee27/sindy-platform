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


def test_noisy_data_keeps_weak_form_in_the_running():
    # Lorenz needs only degree 2, so weak form is no longer ranked first at 5%
    # noise (docs/learned_recommender.md, "SINDy-weak rule"), but it stays in
    # the rules' top 3, where the hybrid can still choose it
    r = _rec("Lorenz", 0.05)
    weak = _pick(r, "SINDy-weak")
    assert weak.verdict in ("recommended", "worth trying")
    assert weak.points >= _pick(r, "SINDy-poly").points
    assert "SINDy-weak" in [p.model for p in r.picks][:3]


def test_weak_form_is_recommended_when_the_data_need_cubic_terms():
    r = _rec("Van der Pol", 0.05)  # x^2 y: the suggester picks degree 3
    weak = _pick(r, "SINDy-weak")
    assert weak.verdict == "recommended"
    assert any("degree-3" in reason for reason in weak.reasons_for)


# --- the SINDy-weak rule, point by point, on hand-made measurements -------------

def _facts(**kw):
    f = dict(noise=0.0, n_samples=5000, n_periods=20.0, uneven=False, margin=10.0,
             trig=False, degree=3, sigma_min=0.1, misfit=0.0)
    return {**f, **kw}


def _weak(**kw):
    from engine.recommend import _rules
    return _rules("SINDy-weak", _facts(**kw), None)


def test_weak_gets_the_cubic_bonus_at_any_noise():
    assert _weak(degree=3, noise=0.0)[0] == 2
    assert _weak(degree=4, noise=0.06)[0] == 3 + 2


def test_weak_is_marked_down_only_at_high_noise_when_degree_two_suffices():
    pts, pro, con = _weak(degree=2, noise=0.06)
    assert pts == 3 - 1 and any("degree 2" in c for c in con)
    pts, pro, con = _weak(degree=2, noise=0.0)
    assert pts == 0 and any("degree 2" in c for c in con)  # said, but no points


def test_weak_gets_no_cubic_bonus_when_sin_cos_terms_are_needed():
    # its library is polynomial only; the suggester's degree then says nothing about fit
    assert _weak(degree=3, trig=True, noise=0.0)[0] == 0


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
