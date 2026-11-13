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
from engine.harness import SETTING_COLUMNS, TABLE_METRICS, comparison_table, with_settings
from pipeline.systems import DEMO_SYSTEMS

# Per-run fields sent to the browser (everything else stays in the store).
RUN_FIELDS = [
    "run_id", "model_name", "family", "status", "error",
    "system", "noise", "dt", "n_samples", "seed",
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


def system_order(names):
    """Systems in registry order (as in the forms), then anything else."""
    known = [s for s in DEMO_SYSTEMS if s in set(names)]
    return known + sorted(set(names) - set(known))


def _setting_summary(sub, row):
    """One dataset setting: every TABLE_METRICS axis per model (aggregated
    over seeds by comparison_table), plus `best`: for each metric with a
    direction, the model(s) with the best value (only when at least two
    models have a value)."""
    n_runs = sub.groupby("model_name").size()
    models = []
    for m in model_order(sub["model_name"].unique()):
        models.append({
            "model_name": m,
            "family": sub.loc[sub["model_name"] == m, "family"].iloc[0],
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
    return models, best


def summary_json(runs):
    """
    `settings`: one entry per dataset setting (system, noise, dt, n_samples)
    in registry / ascending order, each with its per-model summary.
    `models` / `best` repeat that summary when the batch has exactly one
    setting (the common case) and are empty otherwise.
    """
    if runs.empty:
        return {"models": [], "best": {}, "n_settings": 0, "settings": []}
    df = with_settings(runs)
    table = comparison_table(df)
    systems = system_order(df["system"].unique())
    # pivot_table(dropna=False) fills in every combination of the index
    # levels; keep only the settings that were actually run.
    ran = set(df.groupby(SETTING_COLUMNS).groups)
    keys = sorted((k for k in table.index if k in ran),
                  key=lambda k: (systems.index(k[0]), k[1], k[2], k[3]))

    settings = []
    for key in keys:
        system, noise, dt, n_samples = key
        part = df[(df["system"] == system) & (df["noise"] == noise)
                  & (df["dt"] == dt) & (df["n_samples"] == n_samples)]
        models, best = _setting_summary(part, table.loc[key])
        settings.append(clean({
            "system": system, "noise": noise, "dt": dt, "n_samples": n_samples,
            "n_seeds": part["seed"].nunique(), "models": models, "best": best,
        }))

    single = settings[0] if len(settings) == 1 else {"models": [], "best": {}}
    return {"models": single["models"], "best": single["best"],
            "n_settings": len(settings), "settings": settings}


def request_from_runs(runs):
    """Rebuild the grid of a stored batch (for batches the API did not start
    itself). None if it is not a full grid the form can express (e.g. two
    sample lengths, or systems run at different noise levels)."""
    df = with_settings(runs)
    if df.empty or df["n_samples"].nunique() != 1:
        return None
    systems = system_order(df["system"].unique())
    noises = sorted(float(v) for v in df["noise"].unique())
    dts = sorted(float(v) for v in df["dt"].unique())
    present = set(map(tuple, df[["system", "noise", "dt"]].drop_duplicates()
                      .itertuples(index=False)))
    if len(present) != len(systems) * len(noises) * len(dts):
        return None
    return clean({
        "systems": systems,
        "models": model_order(df["model_name"].unique()),
        "noises": noises,
        "seeds": int(df["seed"].nunique()),
        "dts": dts,
        "n_samples": int(df["n_samples"].iloc[0]),
    })
