"""
Explorer endpoints: fit ONE model to one dataset and return everything
needed to inspect it (equations, coefficients, score, trajectories).

Same science as the Streamlit Explorer page: data comes from
pipeline.systems (demo) or pipeline.loader.load_csv (upload), the fit is
pipeline.runner.run_pipeline, and the model list and its settings come from
pipeline.registry.MODELS. Nothing here computes a result; it only validates
input, calls the pipeline and turns numpy into JSON.

A fit takes about a second, so it runs inside the request (FastAPI runs a
plain `def` endpoint in a worker thread). Explorer fits are not logged to
the run store, matching the Streamlit page: they are for exploring, while
the comparison engine produces the logged, comparable runs.
"""
import io
import math
from typing import Annotated, Literal, Optional, Union

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.serialize import clean
from engine.hybrid import advise
from engine.learned import load_bundle
from engine.recommend import recommend
from pipeline.loader import load_csv
from pipeline.registry import MODELS
from pipeline.runner import run_pipeline
from pipeline.systems import DEMO_SYSTEMS

router = APIRouter(prefix="/api/explorer", tags=["explorer"])

MAX_CSV_CHARS = 20_000_000   # ~20 MB of text
MAX_PLOT_POINTS = 2000       # trajectories are thinned to this many points for the browser
MIN_SAMPLES = 20             # smoothed_fd uses an 11-point window

DERIV_METHODS = [
    {"key": "finite_difference", "label": "Finite difference",
     "help": "Central differences. Best for clean data."},
    {"key": "smoothed_fd", "label": "Smoothed (Savitzky-Golay)",
     "help": "Smooths before differentiating. Use it for noisy data."},
]
LIMITS = {"noise": [0.0, 1.0], "t_end": [1.0, 100.0], "seed": [0, 10_000]}


class DemoData(BaseModel):
    kind: Literal["demo"] = "demo"
    system: str
    params: dict[str, float] = {}          # missing -> the system's defaults
    noise: float = Field(0.0, ge=LIMITS["noise"][0], le=LIMITS["noise"][1],
                         description="Std of the Gaussian noise added to the simulation")
    t_end: Optional[float] = Field(None, ge=LIMITS["t_end"][0], le=LIMITS["t_end"][1])
    seed: int = Field(0, ge=LIMITS["seed"][0], le=LIMITS["seed"][1])


class CsvData(BaseModel):
    kind: Literal["csv"] = "csv"
    csv: str = Field(max_length=MAX_CSV_CHARS)
    time_column: Optional[str] = None
    dt: float = Field(0.01, gt=0, le=1e6, description="Sampling interval when there is no time column")


class FitRequest(BaseModel):
    data: Annotated[Union[DemoData, CsvData], Field(discriminator="kind")]
    model: str
    model_params: dict[str, float] = {}    # missing -> the model's defaults
    scale: bool = False
    deriv_method: Literal["finite_difference", "smoothed_fd"] = "finite_difference"
    # Simulating the recovered model is most of the cost (seconds for chaotic
    # systems; the fit itself is milliseconds). The UI asks without it first
    # to show equations at once, then again with it for the trajectory plot.
    simulate: bool = True


class RecommendRequest(BaseModel):
    data: Annotated[Union[DemoData, CsvData], Field(discriminator="kind")]


class CsvPeek(BaseModel):
    csv: str = Field(max_length=MAX_CSV_CHARS)


@router.get("/options")
def explorer_options():
    """Demo systems, models (with their tunable settings) and preprocessing choices."""
    systems = [{
        "name": name,
        "description": s.description,
        "var_names": list(s.var_names),
        "params": s.params,
        "t_end": s.t_end,
        "dt": s.dt,
        "suggested": s.suggested,
        "suggested_model": s.suggested_model,
    } for name, s in DEMO_SYSTEMS.items()]
    models = [{
        "name": name,
        "description": spec.description,
        "params": {p: {"kind": v.kind, "default": v.default, "min": v.min, "max": v.max,
                       "step": v.step, "help": v.help} for p, v in spec.params.items()},
    } for name, spec in MODELS.items()]
    return {"systems": systems, "models": models, "deriv_methods": DERIV_METHODS,
            "limits": LIMITS, "max_csv_chars": MAX_CSV_CHARS}


@router.post("/csv")
def peek_csv(body: CsvPeek):
    """Column names and row count of an uploaded CSV, for the time-column picker."""
    try:
        df = pd.read_csv(io.StringIO(body.csv))
    except Exception as exc:  # noqa: BLE001  (pandas raises many types)
        raise HTTPException(422, f"Could not read the CSV: {exc}")
    if df.empty or not len(df.columns):
        raise HTTPException(422, "The CSV has no data rows.")
    return {
        "columns": [str(c) for c in df.columns],
        "numeric": [bool(pd.api.types.is_numeric_dtype(df[c])) for c in df.columns],
        "n_rows": int(len(df)),
    }


def _load(data):
    """Request data -> (t, X, var_names, true_equations or None)."""
    if isinstance(data, DemoData):
        system = DEMO_SYSTEMS.get(data.system)
        if system is None:
            raise HTTPException(422, f"Unknown system {data.system!r}")
        unknown = set(data.params) - set(system.params)
        if unknown:
            raise HTTPException(422, f"Unknown parameter(s) for {data.system}: {', '.join(sorted(unknown))}")
        params = {**system.params, **data.params}
        if not all(math.isfinite(v) for v in params.values()):
            raise HTTPException(422, "System parameters must be finite numbers.")
        t_end = data.t_end if data.t_end is not None else system.t_end
        t, X = system.generate(t_end, system.dt, data.noise, data.seed, **params)
        return t, X, list(system.var_names), system.true_equations(**params)

    try:
        t, X = load_csv(io.StringIO(data.csv), time_column=data.time_column)
        X = np.asarray(X, dtype=float)
    except ValueError as exc:  # also raised for non-numeric columns
        raise HTTPException(422, f"Could not load the CSV: {exc}")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(422, f"Could not read the CSV: {exc}")
    columns = [str(c) for c in pd.read_csv(io.StringIO(data.csv), nrows=0).columns]
    var_names = [c for c in columns if c != data.time_column]
    if t is None:  # no time column: rebuild a uniform time axis
        t = np.arange(len(X)) * data.dt
    return np.asarray(t, dtype=float), X, var_names, None


def _model_params(name, given):
    """Validate the model's settings against the registry's ranges."""
    spec = MODELS.get(name)
    if spec is None:
        raise HTTPException(422, f"Unknown model {name!r}")
    unknown = set(given) - set(spec.params)
    if unknown:
        raise HTTPException(422, f"Unknown setting(s) for {name}: {', '.join(sorted(unknown))}")
    out = {}
    for key, p in spec.params.items():
        v = given.get(key, p.default)
        if not (p.min <= v <= p.max):
            raise HTTPException(422, f"{key} must be between {p.min:g} and {p.max:g}")
        if p.kind == "int":
            if v != int(v):
                raise HTTPException(422, f"{key} must be a whole number")
            v = int(v)
        out[key] = v
    return out


def _thin(t, X, X_sim):
    """Every k-th sample so the browser draws at most MAX_PLOT_POINTS per line."""
    stride = max(1, math.ceil(len(t) / MAX_PLOT_POINTS))
    sim = None
    if X_sim is not None:
        sim = np.asarray(X_sim)[::stride].T
    return {
        "stride": stride,
        "t": np.asarray(t)[::stride],
        "x": np.asarray(X)[::stride].T,              # one list per variable
        "x_sim": sim,                                # may be shorter (stopped early)
    }


@router.post("/fit")
def fit(req: FitRequest):
    """Fit one model and return equations, scores and (thinned) trajectories."""
    params = _model_params(req.model, req.model_params)
    t, X, var_names, true_rhs = _load(req.data)
    n, n_vars = X.shape if X.ndim == 2 else (len(X), 1)
    if X.ndim != 2:
        X = X.reshape(-1, 1)
    if n < MIN_SAMPLES:
        raise HTTPException(422, f"Need at least {MIN_SAMPLES} samples, got {n}.")
    if not np.all(np.isfinite(X)):
        raise HTTPException(422, "The data contains non-finite values.")

    try:
        result = run_pipeline(t, X, var_names, req.model, params,
                              scale=req.scale, deriv_method=req.deriv_method,
                              simulate=req.simulate)
    except Exception as exc:  # noqa: BLE001  (show the pipeline's own message)
        raise HTTPException(422, f"Pipeline failed: {type(exc).__name__}: {exc}")

    coef = np.asarray(result["coefficients"])
    return clean({
        "model": req.model,
        "params": result["params"],
        "scaled": result["scaled"],
        "deriv_method": req.deriv_method,
        "var_names": result["var_names"],
        "equations": [" ".join(e.split()) for e in result["equations"]],
        "true_equations": true_rhs,
        "score": float(result["score"]),
        "coefficients": coef,
        "library": list(result["feature_library_names"]),
        "n_active": int(np.count_nonzero(coef)),
        "n_samples": int(n),
        "n_vars": int(n_vars),
        "dt": float(np.mean(np.diff(t))),
        "notes": result["notes"],
        "simulated": req.simulate,
        "series": _thin(result["t"], result["X"], result["X_sim"]),
    })


@router.post("/recommend")
def recommend_methods(req: RecommendRequest):
    """
    Advice for this data: the rules (a suggested SINDy library, each setting
    with its reason, and every comparison method ranked with reasons for and
    against) plus, under "learned", the trained classifier's chance per method
    and the hybrid pick (engine.hybrid). Uses the data only, never the true
    equations.
    """
    t, X, var_names, _ = _load(req.data)
    if X.ndim != 2:
        X = X.reshape(-1, 1)
    if len(X) < MIN_SAMPLES:
        raise HTTPException(422, f"Need at least {MIN_SAMPLES} samples, got {len(X)}.")
    if not np.all(np.isfinite(X)):
        raise HTTPException(422, "The data contains non-finite values.")
    try:
        rec = recommend(t, X, var_names)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(422, f"Recommendation failed: {type(exc).__name__}: {exc}")
    # The learned model's view and the hybrid pick (engine.hybrid.advise).
    # Its failure must never cost the user the rules' advice.
    try:
        learned_advice = advise(t, X, var_names, rec, load_bundle())
    except Exception as exc:  # noqa: BLE001
        learned_advice = {"available": False,
                          "note": f"The learned model could not read this data: {type(exc).__name__}: {exc}"}
    return clean({**rec.to_dict(), "learned": learned_advice})
