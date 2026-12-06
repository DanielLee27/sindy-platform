"""
Registry of the models available in the Explorer.

- To add a model: write a fit function with the signature
      fn(X, t, X_dot, feature_names, **params) -> dict
  that returns at least "equations" and "score", then add a ModelSpec below.
  Its `params` dict is turned into form fields automatically.
"""
from dataclasses import dataclass, field
from typing import Callable, Optional

import pysindy as ps

from pipeline.models import run_sindy, simulate_model


# ----------------------------------------------------------------- models ---

@dataclass(frozen=True)
class Param:
    """Describes one tunable setting so the UI can render a widget for it."""
    kind: str            # "float" or "int"
    default: float
    min: float
    max: float
    step: float = 0.01
    help: str = ""


@dataclass(frozen=True)
class ModelSpec:
    fn: Callable
    params: dict[str, Param]
    # simulate(fit_result, x0, t) -> X_sim; None if the model can't simulate
    simulate: Optional[Callable] = None
    description: str = ""


def run_sindy_poly_trig(X, t, X_dot=None, feature_names=None, degree=1, n_frequencies=1,
                        threshold=0.1, alpha=0.05):
    """run_sindy with a polynomial + Fourier library (same return dict)."""
    library = ps.PolynomialLibrary(degree=degree) + ps.FourierLibrary(n_frequencies=n_frequencies)
    return run_sindy(X, t, X_dot=X_dot, feature_names=feature_names,
                     threshold=threshold, alpha=alpha, library=library)


def run_sindy_suggested(X, t, X_dot=None, feature_names=None):
    """
    run_sindy with every setting chosen from the data by engine/suggest.py
    (library, degree, cross terms, column normalization, threshold, ridge and
    derivative method). It differentiates with the method it chose, so the
    X_dot passed in is replaced; the returned "X_dot" tells the runner to
    score against the derivatives actually used.
    """
    from engine.candidates import _build_library
    from engine.stls import NormalizedSTLSQ
    from engine.suggest import suggest_library
    from pipeline.preprocess import estimate_derivatives

    s = suggest_library(t, X, feature_names)
    c = s.config
    X_dot = estimate_derivatives(X, t, method=c["deriv_method"])
    library = _build_library(c["library"], c["degree"], c["n_frequencies"],
                             c["include_interaction"])
    optimizer = NormalizedSTLSQ(threshold=c["threshold"], alpha=c["alpha"]) if c["normalize"] else None
    result = run_sindy(X, t, X_dot=X_dot, feature_names=feature_names, threshold=c["threshold"],
                       alpha=c["alpha"], library=library, optimizer=optimizer)
    chosen = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in c.items()
                       if not (c["library"] == "poly" and k == "n_frequencies"))
    notes = [f"Settings chosen from the data: {chosen}. "
             "The derivative-method setting above is not used by this model."]
    notes += [f"Suggester warning: {w}" for w in s.warnings]
    return {**result, "X_dot": X_dot, "notes": notes, "suggestion": s.to_dict()}


MODELS = {
    "SINDy (STLSQ)": ModelSpec(
        fn=run_sindy,
        simulate=simulate_model,
        params={
            "degree": Param("int", 2, 1, 5, step=1,
                            help="Max polynomial degree of the candidate library."),
            "threshold": Param("float", 0.1, 0.0, 2.0, step=0.01,
                               help="STLSQ drops coefficients smaller than this."),
            "alpha": Param("float", 0.05, 0.0, 1.0, step=0.01,
                           help="Ridge regularization strength."),
        },
        description="Polynomial library + sequentially thresholded least squares.",
    ),
    "SINDy (poly + trig)": ModelSpec(
        fn=run_sindy_poly_trig,
        simulate=simulate_model,
        params={
            "degree": Param("int", 1, 1, 5, step=1,
                            help="Max polynomial degree of the polynomial part."),
            "n_frequencies": Param("int", 1, 1, 4, step=1,
                                   help="Harmonics k in sin(k x), cos(k x) for each variable."),
            "threshold": Param("float", 0.1, 0.0, 2.0, step=0.01,
                               help="STLSQ drops coefficients smaller than this."),
            "alpha": Param("float", 0.05, 0.0, 1.0, step=0.01,
                           help="Ridge regularization strength."),
        },
        description="Polynomial + Fourier (sin/cos) library. Needed for systems "
                    "like the pendulum whose equations contain sin(theta).",
    ),
    "SINDy (suggested)": ModelSpec(
        fn=run_sindy_suggested,
        simulate=simulate_model,
        params={},
        description="Every setting chosen from your data by the rules suggester "
                    "(library, degree, threshold, derivatives), each with a reason. "
                    "Ask for advice below to see the reasons.",
    ),
}
