"""
Model candidates: the plug-in point of the comparison engine.

The harness never knows which model it is scoring. Every model family is
wrapped in a Candidate whose fit() returns a FittedModel answering one
question: "given a state x, what is dx/dt?" (FittedModel.rhs). The harness
then simulates, forecasts and scores every model the same way.

To add a model family (e.g. PySR later):
  1. subclass Candidate and implement fit(t, X, var_names) -> FittedModel
  2. add an instance to CANDIDATES
Nothing in the harness, metrics or store needs to change.
"""
import contextlib
import io
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pysindy as ps

from engine.stls import NormalizedSTLSQ
from engine.terms import compile_rhs
from pipeline.models import run_sindy
from pipeline.preprocess import estimate_derivatives, scale_data


@dataclass
class FittedModel:
    rhs: Callable[[np.ndarray], np.ndarray]  # x (n_vars,) -> dx/dt (n_vars,)
    n_terms: int                     # complexity: nonzero terms / expression size
    symbolic: bool                   # closed-form equations (True) or black box
    equations: Optional[list[str]] = None
    # {var: {term: coef}} if the model is a linear combination of named terms;
    # used for structure recovery against ground truth. None for other families.
    coefficients: Optional[dict] = None
    extra: dict = field(default_factory=dict)  # anything family-specific


class Candidate(ABC):
    family: str = "base"

    def __init__(self, name, **config):
        self.name = name
        self.config = config

    @abstractmethod
    def fit(self, t, X, var_names) -> FittedModel:
        """Fit on (t, X) and return a FittedModel. Must not see test data."""

    def __repr__(self):
        return f"{type(self).__name__}({self.name!r}, {self.config})"


def _build_library(kind, degree, n_frequencies, include_interaction=True):
    poly = lambda: ps.PolynomialLibrary(degree=degree,  # noqa: E731
                                        include_interaction=include_interaction)
    if kind == "poly":
        return poly()
    if kind == "trig":
        return ps.FourierLibrary(n_frequencies=n_frequencies)
    if kind == "poly+trig":
        return poly() + ps.FourierLibrary(n_frequencies=n_frequencies)
    raise ValueError(f"Unknown library {kind!r}; use 'poly', 'trig' or 'poly+trig'.")


def _fast_rhs(model, coef, names, var_names, X_fit):
    """
    model.predict() validates its input on every call (~3 ms), which makes
    simulating chaotic systems take minutes. Compile the active terms into a
    plain numpy function instead, verify it reproduces predict() on fitted
    states, and fall back to predict() if the term format is unsupported or
    the check fails.
    """
    slow = lambda z: model.predict(z.reshape(1, -1))[0]  # noqa: E731
    try:
        fast = compile_rhs(coef, names, var_names)
        probe = X_fit[np.linspace(0, len(X_fit) - 1, 20, dtype=int)]
        ok = np.allclose([fast(z) for z in probe], model.predict(probe),
                         rtol=1e-8, atol=1e-10)
        return fast if ok else slow
    except ValueError:
        return slow


class SindyCandidate(Candidate):
    """
    SINDy through the existing pipeline (preprocess.estimate_derivatives +
    models.run_sindy). Config:
      library        'poly' | 'trig' | 'poly+trig'
      degree         polynomial degree (poly libraries)
      n_frequencies  number of sin/cos harmonics (trig libraries)
      threshold      STLSQ threshold
      alpha          ridge strength
      deriv_method   'finite_difference' | 'smoothed_fd'
      scale          z-score first. OFF by default: independent per-variable
                     scaling rescales the library terms inconsistently and
                     distorts STLSQ's magnitude-based pruning. Opt-in only.
      normalize      L2-normalize the LIBRARY COLUMNS for the solve but keep
                     the threshold in original units (engine/stls.py). Unlike
                     `scale`, this never changes the data or the coefficients'
                     units. OFF by default so existing candidates are unchanged.
      include_interaction  cross terms (x*y) in the polynomial part. ON by
                     default (the original behaviour); engine/suggest.py may
                     turn it off when a fit without them is as good.
    """
    family = "SINDy"

    DEFAULTS = dict(library="poly", degree=3, n_frequencies=1, threshold=0.1,
                    alpha=0.05, deriv_method="finite_difference", scale=False,
                    normalize=False, include_interaction=True)

    def __init__(self, name, **config):
        super().__init__(name, **{**self.DEFAULTS, **config})

    def fit(self, t, X, var_names):
        c = self.config
        mu, sd = np.zeros(X.shape[1]), np.ones(X.shape[1])
        if c["scale"]:
            X, scaler = scale_data(X)
            mu, sd = scaler.mean_, scaler.scale_

        library = _build_library(c["library"], c["degree"], c["n_frequencies"],
                                 c["include_interaction"])

        # run_sindy prints progress; silence it inside benchmark loops
        with contextlib.redirect_stdout(io.StringIO()):
            X_dot = estimate_derivatives(X, t, method=c["deriv_method"])
            result = run_sindy(X, t, X_dot=X_dot, feature_names=list(var_names),
                               threshold=c["threshold"], alpha=c["alpha"],
                               library=library,
                               optimizer=NormalizedSTLSQ(threshold=c["threshold"], alpha=c["alpha"])
                               if c["normalize"] else None)

        model = result["model"]
        coef = np.asarray(result["coefficients"])
        names = result["feature_library_names"]

        f = _fast_rhs(model, coef, names, var_names, X)

        def rhs(x):
            # The model lives in (possibly scaled) z-space: dz/dt = f(z) with
            # z = (x - mu) / sd, so dx/dt = sd * f((x - mu) / sd). With scaling
            # off this is just f(x). The harness always works in data units.
            return sd * f((np.asarray(x, float) - mu) / sd)

        coefficients = None
        if not c["scale"]:  # scaled coefficients aren't comparable to ground truth
            coefficients = {
                v: {names[j]: float(coef[i, j]) for j in np.flatnonzero(coef[i])}
                for i, v in enumerate(var_names)
            }

        return FittedModel(
            rhs=rhs,
            n_terms=int(np.count_nonzero(coef)),
            symbolic=True,
            equations=list(result["equations"]),
            coefficients=coefficients,
            extra={"library_size": len(names)},
        )


# Registry: the candidates the comparison runs by default. A fixed config is
# used across all systems so no candidate is tuned to a particular dataset.
#
# alpha=0: with a degree-3 library the columns differ in norm by >100x
# (cond(Theta) ~ 1e6 on Lotka-Volterra). A ridge penalty on unnormalized
# columns then shrinks the small-norm true terms (x, y) under the threshold,
# and recovery fails even on clean data. threshold=0.15 removes the small
# finite-difference artefacts seen on Lorenz. With these, all four systems
# recover exactly on clean and 1%-noise data (see tests/test_candidates.py).
#
# SINDy-trig uses the same optimizer settings, so the library is the only
# difference between the two: a controlled comparison.
#
# SINDy-poly+trig is the union library: it can express every demo system,
# including the Pendulum's sin(theta) next to its linear terms (which a pure
# Fourier library cannot). It uses ONE harmonic, the smallest Fourier set
# containing the true term. This was chosen after seeing data: with two
# harmonics, sin(2 theta)/cos(2 theta) overlap strongly with theta^3 and
# recovery breaks at 5% noise. Disclose this when reporting its results.
CANDIDATES = {
    "SINDy-poly": SindyCandidate("SINDy-poly", library="poly", degree=3,
                                 threshold=0.15, alpha=0.0),
    "SINDy-trig": SindyCandidate("SINDy-trig", library="trig", n_frequencies=2,
                                 threshold=0.15, alpha=0.0),
    "SINDy-poly+trig": SindyCandidate("SINDy-poly+trig", library="poly+trig", degree=3,
                                      n_frequencies=1, threshold=0.15, alpha=0.0),
}

# Noise-oriented SINDy variants (engine/candidates_extra.py). Same degree-3
# polynomial library and STLSQ(threshold=0.15, alpha=0) as SINDy-poly, so the
# way the regression problem is built is the only difference.
#
# SINDy-weak: integral (weak) form, so the data are never differentiated.
# Expect it to win on NOISY data (>= ~5%), where finite differences amplify
# the noise: at 5% noise (3 seeds) term F1 Lorenz 0.96 vs 0.89, Rossler 0.97
# vs 0.87, and coefficient / vector-field errors 3-6x lower on Lorenz,
# Rossler and Van der Pol. It ties on clean data and LOSES on noisy
# Lotka-Volterra (F1 0.78 vs 0.83 at 1%, 0.56 vs 0.69 at 5%): averaging over
# windows removes the noise that otherwise acts like a ridge on that
# ill-conditioned library. Window settings (K=400 windows, p=4, half-width
# 1% of the training duration, floor 10 samples) were chosen after a small
# sweep on the demo systems at 1/5/10% noise (PySINDy's default half-width,
# 5% of the duration, recovered worse at 5% noise than SINDy-poly).
# Disclose this when reporting its results.
# Cost: ~0.4 s per fit (K=400 window integrals); a full run stays ~1 s.
#
# SINDy-ensemble (E-SINDy): 40 bootstrap STLSQ fits, median coefficients,
# terms kept if chosen by >= 60% of fits. Pick it for noisy or short data
# when you need to know HOW SURE the model is about each term: the per-term
# inclusion probabilities are in FittedModel.extra. Its recovered structure
# is close to SINDy-poly's on average, not better (it fixes Lotka-Volterra at
# 1% noise, F1 1.0 vs 0.83, but under-selects there and on the Pendulum's
# Taylor terms at 5%); the uncertainty is the point. Defaults not tuned.
# Cost: 40 least-squares fits, ~0.45 s per fit; a full run stays ~1 s.
from engine.candidates_extra import EnsembleSindyCandidate, WeakSindyCandidate  # noqa: E402

CANDIDATES["SINDy-weak"] = WeakSindyCandidate("SINDy-weak")
CANDIDATES["SINDy-ensemble"] = EnsembleSindyCandidate("SINDy-ensemble")


class SuggestedSindyCandidate(Candidate):
    """
    SINDy with the library, threshold and derivative method chosen FOR EACH
    DATASET by the rules in engine/suggest.py (from the training data only).
    Unlike the fixed configs above, its settings change per dataset; the
    chosen settings and their reasons are in FittedModel.extra["suggestion"].
    The suggester's cut-offs were tuned on the five demo systems, so its
    scores there are in-sample (docs/suggester_validation.md); for systems
    it was not built on see docs/holdout_validation.md.
    Cost: the suggestion takes ~0.2-1 s, then one SINDy fit.
    """
    family = "SINDy"

    def fit(self, t, X, var_names):
        from engine.suggest import suggested_candidate
        cand, s = suggested_candidate(t, X, var_names, name=self.name)
        fitted = cand.fit(t, X, var_names)
        fitted.extra = {**(fitted.extra or {}), "suggestion": s.to_dict()}
        return fitted


CANDIDATES["SINDy-suggested"] = SuggestedSindyCandidate("SINDy-suggested")


def estimate_seconds(model_name, n_vars):
    """
    Rough wall-clock time of ONE fit+score run, for progress estimates in
    the front ends. A time-budgeted search (PySR) takes its budget per state
    variable plus ~10 s start-up; a SINDy run takes about a second.
    """
    cfg = CANDIDATES[model_name].config
    if "timeout_per_equation" in cfg:
        return cfg["timeout_per_equation"] * n_vars + 10
    return 1


def pysr_available():
    """True if the optional pysr package is installed (does not start Julia)."""
    import importlib.util
    return importlib.util.find_spec("pysr") is not None


# PySR is optional: register it only when installed (see requirements-pysr.txt).
if pysr_available():
    from engine.candidates_pysr import PySRCandidate

    CANDIDATES["PySR"] = PySRCandidate("PySR", timeout_per_equation=60)
