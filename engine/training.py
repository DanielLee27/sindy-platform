"""
Training data for the learned recommender: for many datasets with known
equations, fit every method and record how well and how fast it did.

One dataset -> one record per method:
    dataset_id, system, noise, n_samples, seed, model_name, status,
    fit_seconds, coef_error, term_f1, n_terms, ...
plus, per dataset, the features a real user's data would also give us
(engine/features.py + the suggester's diagnostics; NEVER the true equations
or the generation settings) and the rules recommender's ranking, so the
classifier can later be compared with the rules on the same rows.

Raw results are kept, never just the winner: the label rule
(engine/labels.py) can change without re-running any fits.

Fits here skip the forecast/stability simulations of engine/harness.py: the
win criterion (coefficient error and runtime) does not need them, and they
would dominate the cost.
"""
import json
import time
import traceback
from pathlib import Path

import numpy as np

from engine.metrics import structure_recovery

# Methods fitted by default. PySR is left out: ~60 s per variable would make
# a few thousand fits take days. Add it on a subset with --models.
DEFAULT_MODELS = ["SINDy-poly", "SINDy-trig", "SINDy-poly+trig", "SINDy-weak",
                  "SINDy-ensemble", "SINDy-suggested"]

# Generation grid (per system). Seeds only change the noise draw.
DEFAULT_NOISES = (0.0, 0.01, 0.03, 0.05, 0.10)
DEFAULT_LENGTHS = (1000, 5000)
DEFAULT_SEEDS = (0, 1)


def grid(systems, noises=DEFAULT_NOISES, lengths=DEFAULT_LENGTHS, seeds=DEFAULT_SEEDS):
    """(system, noise, n_samples, seed) tuples; clean data only once per length."""
    return [(s, nz, n, sd) for s in systems for nz in noises for n in lengths for sd in seeds
            if nz > 0 or sd == seeds[0]]


def dataset_features(d):
    """Data-only features of a benchmark Dataset (see data_features)."""
    return data_features(d.t, d.X, d.var_names, fit_rows=d.split)


def data_features(t, X, var_names=None, fit_rows=None):
    """
    Data-only features of one time series: measure_features on all rows
    (prefix f_) + the suggester's diagnostics on the first `fit_rows` rows,
    the part the models are fitted on (prefix sg_). Training and prediction
    (engine.learned.predict) both come through here, so they cannot drift.
    """
    from engine.features import measure_features
    from engine.suggest import suggest_library
    t, X = np.asarray(t, float), np.asarray(X, float)
    n = len(X) if fit_rows is None else fit_rows
    feats = {f"f_{k}": v for k, v in measure_features(t, X).items()}
    s = suggest_library(t[:n], X[:n], var_names)
    for k, v in s.diagnostics.items():
        if isinstance(v, (int, float, bool, np.integer, np.floating)):
            feats[f"sg_{k}"] = float(v)
    feats["sg_degree"] = float(s.config["degree"])
    feats["sg_trig"] = float(s.config["library"] == "poly+trig")
    return feats


def rules_ranking(d, models):
    """The rules recommender's points per method and its top pick among `models`."""
    from engine.recommend import recommend
    rec = recommend(d.t_train, d.X_train, d.var_names)
    points = {p.model: p.points for p in rec.picks}
    top = next((p.model for p in rec.picks if p.model in models and p.verdict != "unavailable"),
               None)
    return {"rules_top": top, "rules_points": {m: points.get(m) for m in models},
            "rules_enough_data": not rec.summary.startswith("Not enough data")}


def fit_one(candidate, d):
    t0 = time.perf_counter()
    try:
        fitted = candidate.fit(d.t_train, d.X_train, d.var_names)
    except Exception as exc:  # noqa: BLE001
        return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"[:300],
                "fit_seconds": time.perf_counter() - t0}
    secs = time.perf_counter() - t0
    rec = {"status": "ok", "error": None, "fit_seconds": secs, "n_terms": fitted.n_terms}
    rec.update(structure_recovery(fitted.coefficients, d.true_coefficients))
    if not np.isfinite(rec.get("coef_error", np.nan)):
        rec["status"] = "no coefficients"
    return rec


def run_dataset(system, noise, n_samples, seed, models=DEFAULT_MODELS):
    """Generate one dataset, fit every model, return one record per model."""
    from engine.candidates import CANDIDATES
    from engine.zoo import get_system, make_zoo_dataset

    d = make_zoo_dataset(system, noise=noise, n_samples=n_samples, seed=seed)
    z = get_system(system)
    base = {"dataset_id": d.dataset_id, "system": system, "noise": noise,
            "n_samples": n_samples, "seed": seed, "n_vars": len(d.var_names),
            "kind": z.kind, "true_max_degree": z.max_degree, "true_has_trig": z.has_trig}
    try:
        base["features"] = dataset_features(d)
        base.update(rules_ranking(d, models))
    except Exception as exc:  # noqa: BLE001
        base["features"] = {}
        base["prep_error"] = f"{type(exc).__name__}: {exc}"[:300]
    out = []
    for m in models:
        out.append({**base, "model_name": m, **fit_one(CANDIDATES[m], d)})
    return out


def done_ids(path):
    """dataset_ids already fully written to the JSONL file (for resuming)."""
    p = Path(path)
    if not p.exists():
        return set()
    seen = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            seen.setdefault(r["dataset_id"], set()).add(r["model_name"])
    return set(seen)


def _safe(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, dict):
        return {k: _safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_safe(v) for v in o]
    return o


def write_records(path, records):
    with open(path, "a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(_safe(r)) + "\n")


def safe_run(args):
    """Worker entry point: never raises, so one bad dataset can't stop the run."""
    try:
        return run_dataset(*args)
    except Exception:  # noqa: BLE001
        return [{"dataset_id": None, "system": args[0], "noise": args[1],
                 "n_samples": args[2], "seed": args[3], "model_name": None,
                 "status": "dataset failed", "error": traceback.format_exc()[-500:]}]


def load(path):
    """JSONL -> one row per (dataset, model), features flattened into columns."""
    import pandas as pd
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("dataset_id") is None:
            continue
        feats = r.pop("features", {}) or {}
        points = r.pop("rules_points", {}) or {}
        r.update(feats)
        r.update({f"rules_points_{k}": v for k, v in points.items()})
        rows.append(r)
    return pd.DataFrame(rows)
