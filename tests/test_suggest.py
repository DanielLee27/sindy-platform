import json
import time

import numpy as np
import pytest

from engine.benchmarks import make_dataset
from engine.candidates import SindyCandidate
from engine.suggest import Choice, Suggestion, suggest_library, suggested_candidate

REQUIRED = {"deriv_method", "degree", "library", "include_interaction", "normalize",
            "threshold", "pruned_terms"}


def _suggest(system, noise=0.0, seed=0):
    d = make_dataset(system, noise=noise, seed=seed)
    return d, suggest_library(d.t_train, d.X_train, d.var_names)


@pytest.mark.parametrize("system,degree", [("Lorenz", 2), ("Lotka-Volterra", 2),
                                           ("Van der Pol", 3), ("Rossler", 2)])
def test_clean_polynomial_systems_get_their_degree_and_poly(system, degree):
    _, s = _suggest(system)
    assert s.config["library"] == "poly"
    assert s.config["degree"] == degree
    assert s.config["deriv_method"] == "finite_difference"
    assert s.config["include_interaction"] is True   # all of these are coupled
    assert s.config["normalize"] is False            # small libraries: not needed


@pytest.mark.parametrize("system", ["Lorenz", "Pendulum"])
def test_every_choice_has_a_reason(system):
    _, s = _suggest(system)
    assert isinstance(s, Suggestion)
    assert REQUIRED <= {c.setting for c in s.choices}
    for c in s.choices:
        assert isinstance(c, Choice)
        assert isinstance(c.reason, str) and len(c.reason) > 20, c.setting


@pytest.mark.parametrize("noise", [0.0, 0.05])
def test_pendulum_gets_one_trig_harmonic(noise):
    _, s = _suggest("Pendulum", noise)
    assert s.config["library"] == "poly+trig"
    assert s.config["n_frequencies"] == 1


def test_noisy_data_smooths_derivatives_and_warns_near_floor():
    _, mid = _suggest("Van der Pol", 0.05)
    assert mid.config["deriv_method"] == "smoothed_fd"
    _, high = _suggest("Van der Pol", 0.2)
    assert high.config["deriv_method"] == "smoothed_fd"
    assert any("weak-form" in w for w in high.warnings)


def test_output_is_json_serializable_and_has_diagnostics():
    _, s = _suggest("Rossler", 0.01)
    blob = json.dumps(s.to_dict())
    back = json.loads(blob)
    for k in ("noise_rel", "sigma_min", "cond_raw", "margin_proxy", "threshold",
              "sigma_min_poly1", "sigma_min_poly4", "trig_gain", "poly_r2"):
        assert k in back["diagnostics"], k
    json.dumps(s.diagnostics)  # flat dict is already JSON-safe


def test_suggested_candidate_recovers_structure():
    d = make_dataset("Lotka-Volterra", noise=0.01)
    cand, s = suggested_candidate(d.t_train, d.X_train, d.var_names)
    assert isinstance(cand, SindyCandidate) and cand.name == "SINDy-suggested"
    m = cand.fit(d.t_train, d.X_train, d.var_names)
    for v in d.var_names:
        assert set(m.coefficients[v]) == set(d.true_coefficients[v])


def test_threshold_sits_between_kept_and_dropped_terms():
    _, s = _suggest("Lorenz")
    lo, hi = s.diagnostics["plateau_lo"], s.diagnostics["plateau_hi"]
    assert lo < s.config["threshold"] < hi
    assert s.diagnostics["margin_proxy"] > 1


def test_degenerate_degree_is_refused():
    # Clean Lotka-Volterra: a closed orbit makes degree-4 columns dependent
    _, s = _suggest("Lotka-Volterra")
    assert s.diagnostics["sigma_min_poly4"] < 1e-6
    deg = next(c for c in s.choices if c.setting == "degree")
    assert "refused" in deg.reason


def test_uncoupled_terms_drop_cross_terms():
    # Damped Duffing: x' = v, v' = -x - x^3 - 0.1 v. Cubic, but no products
    # of different variables, so a library without cross terms fits as well.
    from scipy.integrate import solve_ivp
    t = np.linspace(0, 40, 4000)
    sol = solve_ivp(lambda _t, s: [s[1], -s[0] - s[0] ** 3 - 0.1 * s[1]], (0, 40),
                    [2.0, 0.0], t_eval=t, rtol=1e-10, atol=1e-10)
    s = suggest_library(t, sol.y.T, ["x", "v"])
    inter = next(c for c in s.choices if c.setting == "include_interaction")
    assert s.config["degree"] == 3
    assert s.config["include_interaction"] is False, inter.reason


def test_uneven_sampling_and_short_record_warn():
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 3, 600))
    X = np.c_[np.sin(t), np.cos(t)]
    s = suggest_library(t, X, ["a", "b"])
    text = " ".join(s.warnings)
    assert "Uneven time steps" in text
    assert "oscillations" in text


def test_fast_enough():
    d = make_dataset("Lorenz", noise=0.01)
    t0 = time.perf_counter()
    suggest_library(d.t, d.X, d.var_names)      # full 5000 x 3
    assert time.perf_counter() - t0 < 2.0


# --- regression: short data (Explorer defaults, ~1000-2000 samples) ---------
# On short clean Lorenz the cross-term rule used to accept a library WITHOUT
# x*z / x*y (its residual was within 5% of a huge degree-1 "explainable" part),
# giving term F1 0.43. Each Explorer default must now recover exactly.

def _explorer(name):
    import contextlib
    import io
    from pipeline.systems import DEMO_SYSTEMS
    s = DEMO_SYSTEMS[name]
    with contextlib.redirect_stdout(io.StringIO()):
        t, X = s.generate(s.t_end, s.dt, 0.0, 0, **s.params)
    return t, X, s.var_names, s.true_coefficients(**s.params)


@pytest.mark.parametrize("name", ["Lorenz", "Lotka-Volterra", "Van der Pol", "Rossler",
                                  "Pendulum"])
def test_explorer_defaults_recover_exactly(name):
    t, X, names, true = _explorer(name)
    cand, s = suggested_candidate(t, X, names)
    m = cand.fit(t, X, names)
    for v in names:
        assert set(m.coefficients[v]) == set(true[v]), (v, s.explain())


def test_short_lorenz_keeps_cross_terms():
    for d in (make_dataset("Lorenz", noise=0.0, n_samples=1000),):
        s = suggest_library(d.t_train, d.X_train, d.var_names)
        assert s.config["include_interaction"] is True
        assert s.diagnostics["margin_proxy"] > 2
    t, X, names, _ = _explorer("Lorenz")
    assert suggest_library(t, X, names).config["include_interaction"] is True


def _suggest_zoo(system, noise):
    from engine.zoo import make_zoo_dataset
    d = make_zoo_dataset(system, noise=noise, n_samples=5000)
    return suggest_library(d.t_train, d.X_train, d.var_names)


@pytest.mark.parametrize("system,noise", [("FitzHugh-Nagumo", 0.01), ("Arneodo", 0.03),
                                          ("Rayleigh", 0.05)])
def test_sin_is_not_taken_as_a_stand_in_for_a_cubic_term(system, noise):
    # cubic systems on a small range: sin(v) and v together imitate v^3
    s = _suggest_zoo(system, noise)
    assert s.config["library"] == "poly"
    assert "stand-in" in next(c.reason for c in s.choices if c.setting == "library")


@pytest.mark.parametrize("system", ["Adler", "Josephson junction"])
def test_angles_that_wind_past_a_full_turn_get_trig(system):
    assert _suggest_zoo(system, 0.0).config["library"] == "poly+trig"
