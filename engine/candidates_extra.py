"""
Two noise-oriented SINDy variants: weak-form SINDy and ensemble SINDy.

Both stay inside the SINDy family (sparse linear combinations of named
polynomial terms), so they are symbolic, return {var: {term: coef}} in the
same PySINDy term names as SINDy-poly, and are scored for structure recovery
like any other candidate. Their defaults match SINDy-poly (degree-3
polynomial library, STLSQ threshold 0.15, alpha 0); see the registry comment
in candidates.py for when each is expected to win.

WeakSindyCandidate ("SINDy-weak")
  Never differentiates the data. For K test functions phi_k (compactly
  supported polynomial bumps on short time windows) it integrates by parts:
      -int phi_k' x dt  =  int phi_k Theta(x) dt  xi
  and solves that K-row system with STLSQ. Built on PySINDy 2.1's
  WeakPDELibrary (function_library = PolynomialLibrary, spatiotemporal_grid =
  t, so it is the ODE case). The weak fit's coefficients act on the same
  library functions as the plain polynomial library, so the rhs used for
  simulation is compiled from them with engine.terms.compile_rhs (the weak
  model's own predict() returns integrals, not dx/dt).

EnsembleSindyCandidate ("SINDy-ensemble", E-SINDy, Fasel et al. 2022)
  Bagging: n_models STLSQ fits on bootstrap resamples of the (x, dx/dt) rows
  (PySINDy's EnsembleOptimizer). Final coefficient = median over the
  ensemble, kept only where the term's inclusion probability (fraction of
  models in which it is nonzero) is >= inclusion_cutoff. The per-term
  probabilities go in FittedModel.extra["inclusion_probability"].

Randomness: PySINDy draws both the weak-form window centres and the bootstrap
samples from numpy's GLOBAL random state. Each fit seeds it from
config["random_state"] and restores the caller's state afterwards, so runs
are reproducible and the caller's random stream is untouched (not thread-safe:
two fits in parallel threads would share the global state).
"""
import contextlib
import io
import warnings

import numpy as np
import pysindy as ps

from engine.candidates import Candidate, FittedModel
from engine.terms import compile_rhs
from pipeline.preprocess import estimate_derivatives


@contextlib.contextmanager
def _seeded_global_rng(seed):
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


def _poly_names(degree, X, var_names):
    """Term names of the plain (non-weak) polynomial library, e.g. 'x y'."""
    return ps.PolynomialLibrary(degree=degree).fit(X).get_feature_names(list(var_names))


def _coefficients(coef, names, var_names):
    return {v: {names[j]: float(coef[i, j]) for j in np.flatnonzero(coef[i])}
            for i, v in enumerate(var_names)}


def _equations(coef, names, var_names, digits=3):
    """Right-hand sides only, like PySINDy's model.equations() (the app adds
    the "dx/dt =")."""
    eqs = []
    for i in range(len(var_names)):
        parts = [f"{coef[i, j]:.{digits}f}" + ("" if names[j] == "1" else f" {names[j]}")
                 for j in np.flatnonzero(coef[i])]
        eqs.append(" + ".join(parts) if parts else "0")
    return eqs


class WeakSindyCandidate(Candidate):
    """
    Config:
      degree        polynomial library degree
      threshold     STLSQ threshold (data units, as in SINDy-poly)
      alpha         ridge strength
      K             number of test-function windows
      p             polynomial degree of the test functions (smoothness)
      window_frac   window HALF-width as a fraction of the training duration
      min_window_pts  floor on the half-width in samples (short/coarse data)
      random_state  seed for the window centres
    """
    family = "SINDy"

    DEFAULTS = dict(variant="weak", degree=3, threshold=0.15, alpha=0.0, K=400, p=4,
                    window_frac=0.01, min_window_pts=10, random_state=0)

    def __init__(self, name, **config):
        super().__init__(name, **{**self.DEFAULTS, **config})

    def fit(self, t, X, var_names):
        c = self.config
        t = np.asarray(t, float)
        X = np.asarray(X, float)
        dt = float(np.median(np.diff(t)))
        H = max(c["window_frac"] * (t[-1] - t[0]), c["min_window_pts"] * dt)

        with _seeded_global_rng(c["random_state"]), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            library = ps.WeakPDELibrary(
                function_library=ps.PolynomialLibrary(degree=c["degree"]),
                spatiotemporal_grid=t, K=c["K"], p=c["p"], H_xt=[H])
            model = ps.SINDy(feature_library=library,
                             optimizer=ps.STLSQ(threshold=c["threshold"], alpha=c["alpha"]))
            model.fit(X, t=t, feature_names=list(var_names))

        coef = np.asarray(model.coefficients())
        names = list(model.get_feature_names())
        # The weak library integrates each function-library term; its column
        # j must be the plain polynomial library's term j, or the compiled rhs
        # and the structure-recovery names would be wrong.
        plain = _poly_names(c["degree"], X, var_names)
        if names != plain:
            raise RuntimeError(f"weak library terms {names} != polynomial terms {plain}")

        return FittedModel(
            rhs=compile_rhs(coef, names, var_names),
            n_terms=int(np.count_nonzero(coef)),
            symbolic=True,
            equations=_equations(coef, names, var_names),
            coefficients=_coefficients(coef, names, var_names),
            extra={"library_size": len(names), "n_windows": int(c["K"]),
                   "window_half_width": float(H)},
        )


class EnsembleSindyCandidate(Candidate):
    """
    Config:
      degree, threshold, alpha, deriv_method   as SINDy-poly
      n_models          bootstrap fits
      inclusion_cutoff  keep a term if it is nonzero in >= this fraction of fits
      random_state      seed for the bootstrap
    """
    family = "SINDy"

    DEFAULTS = dict(variant="ensemble", degree=3, threshold=0.15, alpha=0.0,
                    deriv_method="finite_difference", n_models=40,
                    inclusion_cutoff=0.6, random_state=0)

    def __init__(self, name, **config):
        super().__init__(name, **{**self.DEFAULTS, **config})

    def fit(self, t, X, var_names):
        c = self.config
        with contextlib.redirect_stdout(io.StringIO()):
            X_dot = estimate_derivatives(X, t, method=c["deriv_method"])

        opt = ps.EnsembleOptimizer(ps.STLSQ(threshold=c["threshold"], alpha=c["alpha"]),
                                   bagging=True, n_models=c["n_models"])
        with _seeded_global_rng(c["random_state"]), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=c["degree"]),
                             optimizer=opt)
            model.fit(X, t=t, x_dot=X_dot, feature_names=list(var_names))

        names = list(model.get_feature_names())
        ensemble = np.asarray(opt.coef_list)            # [n_models, n_vars, n_terms]
        prob = (ensemble != 0).mean(axis=0)
        coef = np.median(ensemble, axis=0) * (prob >= c["inclusion_cutoff"])

        inclusion = {v: {names[j]: float(prob[i, j]) for j in np.flatnonzero(prob[i])}
                     for i, v in enumerate(var_names)}
        return FittedModel(
            rhs=compile_rhs(coef, names, var_names),
            n_terms=int(np.count_nonzero(coef)),
            symbolic=True,
            equations=_equations(coef, names, var_names),
            coefficients=_coefficients(coef, names, var_names),
            extra={"library_size": len(names), "n_models": int(c["n_models"]),
                   "inclusion_cutoff": float(c["inclusion_cutoff"]),
                   # {var: {term: P(nonzero)}} for every term picked by >= 1 fit
                   "inclusion_probability": inclusion},
        )
