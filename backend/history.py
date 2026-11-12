"""
Run history endpoints: read-only views of everything in the RunStore.

Runs come from the CLI, the Streamlit app and this API alike. Filtering and
aggregation happen here with pandas (RunStore.load_runs), so the frontend
only displays what it receives. The store is small (thousands of rows), so
loading it per request is simple and fast enough; if it grows to hundreds of
thousands of runs, push the filters into SQL (RunStore.load_runs(where=...)).
"""
import io
from typing import Literal

import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

from backend import serialize
from backend.jobs import store_path
from backend.schemas import trend_metric_meta
from engine.harness import TABLE_METRICS, with_settings
from engine.store import RunStore

router = APIRouter(prefix="/api")

# Columns of the runs table, in display order (scores as in TABLE_METRICS)
TABLE_COLUMNS = [
    "created_at", "batch_id", "git_commit", "system", "noise", "seed", "dt", "n_samples",
    "model_name", "family", "status", "stability", "reconstruction_error", "forecast_nrmse",
    "valid_time", "n_terms", "fit_seconds", "interpretability", "term_f1", "coef_error", "error",
]
SORTABLE = set(TABLE_COLUMNS) - {"error"}
# Metrics that can be plotted against noise; "stable" = fraction of stable runs
TREND_METRICS = [m for m, d in TABLE_METRICS.items() if d is not None] + ["coef_error", "stable"]


def _load():
    runs = RunStore(store_path()).load_runs()
    if runs.empty:
        return runs
    df = with_settings(runs)
    df["stable"] = (df["stability"] == "stable").astype(float)
    return df


def _filter(df, batch_id=None, systems=(), models=(), status=None):
    if df.empty:
        return df
    if batch_id:
        df = df[df["batch_id"] == batch_id]
    if systems:
        df = df[df["system"].isin(systems)]
    if models:
        df = df[df["model_name"].isin(models)]
    if status:
        df = df[df["status"] == status]
    return df


def _batches(df):
    """One summary per batch, newest first."""
    out, last_pos = [], {}
    # created_at has 1 s resolution; ties are broken by storage order
    # (load_runs returns rows in insertion order within the same second).
    pos = pd.Series(range(len(df)), index=df.index)
    for batch_id, g in df.groupby("batch_id"):
        last_pos[batch_id] = int(pos[g.index].max())
        n_settings = len(g[["system", "noise", "dt", "n_samples"]].drop_duplicates())
        out.append({
            "batch_id": batch_id,
            "started": g["created_at"].min(),
            "git_commit": g["git_commit"].iloc[0],
            "n_runs": len(g),
            "n_failed": int((g["status"] != "ok").sum()),
            "n_stable": int((g["stability"] == "stable").sum()),
            "systems": sorted(g["system"].unique()),
            "models": serialize.model_order(g["model_name"].unique()),
            "noises": sorted(float(v) for v in g["noise"].unique()),
            "n_settings": n_settings,
        })
    out.sort(key=lambda b: (b["started"], last_pos[b["batch_id"]]), reverse=True)
    return serialize.clean(out)


# Shared query parameters (FastAPI reads repeated ?system=a&system=b as a list)
def _filters(batch_id: str | None, system: list[str], model: list[str], status: str | None):
    return dict(batch_id=batch_id, systems=system, models=model, status=status)


@router.get("/history/overview")
def overview():
    """Totals, per-batch summaries and the values available for filtering."""
    df = _load()
    if df.empty:
        return {"totals": {"runs": 0, "batches": 0, "systems": 0, "models": 0, "failed": 0},
                "batches": [], "facets": {"systems": [], "models": [], "noises": []},
                "trend_metrics": trend_metric_meta(TREND_METRICS)}
    return {
        "totals": {
            "runs": len(df),
            "batches": int(df["batch_id"].nunique()),
            "systems": int(df["system"].nunique()),
            "models": int(df["model_name"].nunique()),
            "failed": int((df["status"] != "ok").sum()),
        },
        "batches": _batches(df),
        "facets": {
            "systems": sorted(df["system"].unique()),
            "models": serialize.model_order(df["model_name"].unique()),
            "noises": sorted(float(v) for v in df["noise"].unique()),
        },
        "trend_metrics": trend_metric_meta(TREND_METRICS),
    }


@router.get("/runs")
def list_runs(
    batch_id: str | None = None,
    system: list[str] = Query(default=[]),
    model: list[str] = Query(default=[]),
    status: Literal["ok", "failed"] | None = None,
    sort: str = "created_at",
    order: Literal["asc", "desc"] = "desc",
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    """A page of runs matching the filters, sorted server-side."""
    if sort not in SORTABLE:
        raise HTTPException(422, f"Cannot sort by {sort!r}")
    df = _filter(_load(), **_filters(batch_id, system, model, status))
    if df.empty:
        return {"total": 0, "runs": []}
    # Missing values always last, whichever the direction
    df = df.sort_values([sort, "created_at"], ascending=[order == "asc", False],
                        na_position="last", kind="stable")
    page = df.iloc[offset: offset + limit]
    rows = [serialize.clean({"run_id": r["run_id"], **{c: r.get(c) for c in TABLE_COLUMNS}})
            for r in page.to_dict("records")]
    return {"total": len(df), "runs": rows}


@router.get("/runs/{run_id}")
def run_detail(run_id: str):
    """Everything stored about one run: equations, settings, features, config."""
    df = _load()
    hit = df[df["run_id"] == run_id] if not df.empty else df
    if hit.empty:
        raise HTTPException(404, f"No run {run_id!r}")
    r = hit.iloc[0].to_dict()

    def prefixed(p):
        # load_runs flattens JSON across ALL runs, so keys of other model
        # families show up as missing values here; leave those out.
        out = {}
        for k, v in r.items():
            if k.startswith(p + "."):
                v = serialize.clean(v)
                if v is not None:
                    out[k[len(p) + 1:]] = v
        return out

    return serialize.clean({
        "run": {"run_id": r["run_id"], **{c: r.get(c) for c in TABLE_COLUMNS},
                "valid_time_frac": r.get("valid_time_frac"),
                "stability_frac": r.get("stability_frac"),
                "term_precision": r.get("term_precision"), "term_recall": r.get("term_recall")},
        "equations": r.get("equations"),
        "spec": prefixed("spec"),
        "features": prefixed("feat"),
        "config": prefixed("config"),
        "extra": (r.get("extra") or {}).get("model_extra", {}),
    })


@router.get("/history/trend")
def trend(
    metric: str = "reconstruction_error",
    batch_id: str | None = None,
    system: list[str] = Query(default=[]),
    model: list[str] = Query(default=[]),
    status: Literal["ok", "failed"] | None = None,
):
    """
    Score vs noise level, one series per model, one panel per system.
    Each point aggregates the seeds of that (system, model, noise): median
    for scores, mean for "stable" (= fraction of runs that stayed bounded).
    Rows come in a wide format a chart can plot directly:
      {"noise": 0.01, "SINDy-poly": 0.002, "SINDy-poly__n": 3, ...}
    """
    if metric not in TREND_METRICS:
        raise HTTPException(422, f"Unknown metric {metric!r}")
    df = _filter(_load(), **_filters(batch_id, system, model, status))
    if df.empty:
        return {"metric": metric, "panels": [], "mixed_sampling": False}

    agg = "mean" if metric == "stable" else "median"
    panels = []
    for sys_name, g in df.groupby("system"):
        stats = g.groupby(["noise", "model_name"])[metric].agg([agg, "count"])
        models = serialize.model_order(g["model_name"].unique())
        rows = []
        for noise in sorted(g["noise"].unique()):
            row = {"noise": float(noise)}
            for m in models:
                if (noise, m) in stats.index:
                    row[m] = stats.loc[(noise, m), agg]
                    row[f"{m}__n"] = int(stats.loc[(noise, m), "count"])
            rows.append(row)
        panels.append({"system": sys_name, "models": models, "rows": rows})
    return serialize.clean({
        "metric": metric,
        "aggregate": agg,
        "panels": panels,
        # different dt / sample counts pooled into one point would mislead
        "mixed_sampling": bool(df[["dt", "n_samples"]].drop_duplicates().shape[0] > 1),
    })


@router.get("/runs.csv")
def runs_csv(
    batch_id: str | None = None,
    system: list[str] = Query(default=[]),
    model: list[str] = Query(default=[]),
    status: Literal["ok", "failed"] | None = None,
):
    """The filtered runs as CSV (every stored column, like RunStore.export_csv)."""
    df = _filter(_load(), **_filters(batch_id, system, model, status))
    buf = io.StringIO()
    (df if not df.empty else pd.DataFrame(columns=TABLE_COLUMNS)).to_csv(buf, index=False)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": 'attachment; filename="runs.csv"'})
