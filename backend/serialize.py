"""
Turn engine output (pandas / numpy) into plain JSON-safe Python.

The per-model summary is built with engine.harness.comparison_table, the
same function the CLI and the Streamlit app use, so all three front ends
aggregate repeated seeds identically (median; stability as "k/n stable";
interpretability as the most common category).
"""
import math

import numpy as np
import pandas as pd

from engine.candidates import CANDIDATES
from engine.harness import TABLE_METRICS, comparison_table, with_settings

# Per-run fields sent to the browser (everything else stays in the store).
RUN_FIELDS = [
    "run_id", "model_name", "family", "status", "error", "seed",
    "fit_seconds", "n_terms", "interpretability", "reconstruction_error",
    "forecast_nrmse", "valid_time", "valid_time_frac", "stability", "stability_frac",
    "term_precision", "term_recall", "term_f1", "coef_error", "equations",
]


def clean(v):
    """numpy scalars -> Python, NaN/NA -> None, recursively."""
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [clean(x) for x in v]
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and math.isnan(v):
        return None
    if v is pd.NA or v is pd.NaT:
        return None
    return v


def model_order(names):
    """Registry order (stable colours in the UI), then anything else."""
    known = [m for m in CANDIDATES if m in set(names)]
    return known + sorted(set(names) - set(known))


def runs_json(runs):
    """Stored runs (RunStore.load_runs) -> list of per-run dicts."""
    if runs.empty:
        return []
    df = with_settings(runs)
    return [clean({k: r.get(k) for k in RUN_FIELDS}) for r in df.to_dict("records")]


def summary_json(runs):
    """
    One entry per model: every TABLE_METRICS axis aggregated over seeds,
    plus `best`: for each metric with a direction, the model(s) with the
    best value (only when at least two models have a value).
    """
    if runs.empty:
        return {"models": [], "best": {}, "n_settings": 0}
    table = comparison_table(runs)
    # A per-model summary only makes sense for ONE dataset setting. Batches
    # from the CLI or Streamlit can span several; those are browsed in the
    # run history instead of being collapsed into one misleading row.
    if len(table) != 1:
        return {"models": [], "best": {}, "n_settings": len(table)}
    row = table.iloc[0]
    n_runs = runs.groupby("model_name").size()

    models = []
    for m in model_order(runs["model_name"].unique()):
        models.append({
            "model_name": m,
            "family": runs.loc[runs["model_name"] == m, "family"].iloc[0],
            "n_runs": int(n_runs.get(m, 0)),
            "metrics": {k: clean(row.get((k, m))) for k in TABLE_METRICS},
        })

    best = {}
    for k, direction in TABLE_METRICS.items():
        vals = {e["model_name"]: e["metrics"][k] for e in models
                if isinstance(e["metrics"][k], (int, float))}
        if direction is None or len(vals) < 2:
            continue
        target = min(vals.values()) if direction == "lower" else max(vals.values())
        best[k] = [m for m, v in vals.items() if v == target]
    return {"models": models, "best": best, "n_settings": 1}


def request_from_runs(runs):
    """Rebuild the comparison settings of a stored batch (for batches the
    API did not start itself). None if the batch spans several settings."""
    df = with_settings(runs)
    if df.empty or df[["system", "noise", "dt", "n_samples"]].drop_duplicates().shape[0] != 1:
        return None
    r = df.iloc[0]
    return clean({
        "system": r["system"],
        "models": model_order(df["model_name"].unique()),
        "noise": float(r["noise"]),
        "seeds": int(df["seed"].nunique()),
        "dt": float(r["dt"]),
        "n_samples": int(r["n_samples"]),
    })
