"""
Web API for the React front end.

Run from the project root (so `engine` and `pipeline` are importable):
    .venv\\Scripts\\python.exe -m uvicorn backend.main:app --reload --port 8000

This layer only adapts the engine to HTTP + JSON. It contains no science:
systems come from pipeline.systems, models from engine.candidates, runs are
executed by the existing CLI (engine.run_benchmark, see jobs.py) and read
back from the RunStore. Interactive API docs: http://localhost:8000/docs

The React dev server proxies /api to this app (see frontend/vite.config.ts),
so the browser sees one origin and no CORS setup is needed. Once the frontend
is built (`npm run build` in frontend/), this app serves it too, so the one
command above runs the whole app at http://localhost:8000.
"""
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from backend import explorer, history, serialize
from backend.jobs import (JOBS_DIR, JobManager, estimate_grid_seconds, estimate_seconds,
                          store_path)
from backend.schemas import (DT_CHOICES, NOISE_CHOICES, ComparisonRequest,
                             CsvComparisonRequest, metric_meta)
from engine.benchmarks import grid_settings
from engine.candidates import CANDIDATES, estimate_seconds as model_seconds, pysr_available
from engine.store import RunStore, _git_commit
from pipeline.systems import DEMO_SYSTEMS

jobs = JobManager()


@asynccontextmanager
async def lifespan(_app):
    yield
    jobs.shutdown()  # don't leave orphaned engine processes behind


app = FastAPI(title="SINDy Platform API", version="0.1.0", lifespan=lifespan)
app.include_router(history.router)  # /api/history/*, /api/runs*
app.include_router(explorer.router)  # /api/explorer/*


@app.get("/api/health")
def health():
    """Liveness check; also reports which code version is serving."""
    return {"ok": True, "git_commit": _git_commit()}


@app.get("/api/options")
def options():
    """Everything the comparison form needs, straight from the registries."""
    systems = [{
        "name": name,
        "description": s.description,
        "var_names": list(s.var_names),
        "params": s.params,
        "true_equations": s.true_equations(),
    } for name, s in DEMO_SYSTEMS.items()]
    models = [{
        "name": name,
        "family": c.family,
        "config": serialize.clean(c.config),
        "default_selected": c.family != "PySR",
        # seconds for one dataset of each system (PySR: minutes; SINDy: ~1 s)
        "est_seconds": {s: estimate_seconds(s, [name], 1) for s in DEMO_SYSTEMS},
    } for name, c in CANDIDATES.items()]
    return {
        "systems": systems,
        "models": models,
        "noise_choices": NOISE_CHOICES,
        "dt_choices": DT_CHOICES,
        "n_samples_default": ComparisonRequest.model_fields["n_samples"].default,
        "metrics": metric_meta(),
        "pysr_installed": pysr_available(),
    }


def _plan(req: ComparisonRequest):
    """Validate a request and work out what the engine will run."""
    unknown_sys = [s for s in req.systems if s not in DEMO_SYSTEMS]
    if unknown_sys:
        raise HTTPException(422, f"Unknown system(s): {', '.join(unknown_sys)}")
    unknown = [m for m in req.models if m not in CANDIDATES]
    if unknown:
        raise HTTPException(422, f"Unknown model(s): {', '.join(unknown)}")
    seeds = list(range(req.seeds))
    # grid_settings is what make_grid uses, so the counts match the real run
    # (e.g. noise-free data is identical across seeds and runs once).
    settings = grid_settings(req.systems, req.noises, req.dts, [req.n_samples], seeds)
    return {
        "n_datasets": len(settings),
        "total_runs": len(settings) * len(req.models),
        "eta_seconds": estimate_grid_seconds(settings, req.models),
        "seeds": seeds,
    }


@app.post("/api/comparisons/plan")
def plan_comparison(req: ComparisonRequest):
    """What a request would run (datasets, runs, rough duration), without running it."""
    p = _plan(req)
    return {k: p[k] for k in ("n_datasets", "total_runs", "eta_seconds")}


@app.post("/api/comparisons", status_code=202)
def start_comparison(req: ComparisonRequest):
    """Start a comparison job; poll GET /api/comparisons/{batch_id} for results."""
    p = _plan(req)
    args = ["--systems", *req.systems, "--models", *req.models,
            "--noise", *map(str, req.noises), "--dt", *map(str, req.dts),
            "--length", str(req.n_samples), "--seeds", *map(str, p["seeds"])]
    try:
        job = jobs.start(args, p["total_runs"], p["eta_seconds"], req.model_dump())
    except RuntimeError:
        raise HTTPException(409, "A comparison is already running. Wait for it or cancel it.")
    return {"batch_id": job.batch_id, "total_runs": p["total_runs"],
            "eta_seconds": p["eta_seconds"], "n_datasets": p["n_datasets"]}


MIN_CSV_ROWS = 100   # 80% is fitted, the last 20% is the forecast window


@app.post("/api/comparisons/csv", status_code=202)
def start_csv_comparison(req: CsvComparisonRequest):
    """Compare models on an uploaded CSV. Same job and results as a benchmark
    comparison, but with no true equations the scores that need them
    (reconstruction error, term F1, coefficient error) stay blank."""
    unknown = [m for m in req.models if m not in CANDIDATES]
    if unknown:
        raise HTTPException(422, f"Unknown model(s): {', '.join(unknown)}")
    models = list(dict.fromkeys(req.models))
    # the Explorer's loader validates the CSV (numeric columns, rising time)
    _t, X, var_names, _ = explorer._load(explorer.CsvData(
        csv=req.csv, time_column=req.time_column, dt=req.dt))
    if len(X) < MIN_CSV_ROWS:
        raise HTTPException(422, f"Need at least {MIN_CSV_ROWS} rows to compare models "
                                 f"(this file has {len(X)}).")
    if not np.isfinite(X).all():
        raise HTTPException(422, "The CSV has non-finite values.")
    uploads = JOBS_DIR.parent / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    path = uploads / f"{uuid.uuid4().hex[:12]}.csv"
    path.write_text(req.csv, encoding="utf-8")
    args = ["--data", str(path), "--data-name", req.name, "--data-dt", str(req.dt),
            "--models", *models]
    if req.time_column:
        args += ["--time-column", req.time_column]
    eta = float(sum(model_seconds(m, len(var_names)) for m in models))
    request = {"source": "csv", "systems": [req.name], "models": models,
               "noises": [], "seeds": 1}
    try:
        job = jobs.start(args, len(models), eta, request)
    except RuntimeError:
        raise HTTPException(409, "A comparison is already running. Wait for it or cancel it.")
    return {"batch_id": job.batch_id, "total_runs": len(models), "eta_seconds": eta,
            "n_datasets": 1}


@app.get("/api/comparisons/{batch_id}")
def get_comparison(batch_id: str):
    """Progress plus every finished run so far, and the per-model summary."""
    runs = RunStore(store_path()).load_runs(where="batch_id = ?", params=(batch_id,))
    job = jobs.get(batch_id)
    if job is None and runs.empty:
        raise HTTPException(404, f"No comparison with batch id {batch_id!r}")

    if job is None:  # started elsewhere (CLI) or before an API restart
        state, total, elapsed, log = "done", len(runs), None, None
        request = serialize.request_from_runs(runs)
    else:
        code = job.returncode
        state = ("running" if code is None else "cancelled" if job.cancelled
                 else "done" if code == 0 else "failed")
        total, elapsed, request = job.total, time.time() - job.started, job.request
        log = job.log_tail() if state == "failed" else None

    is_csv = ((request or {}).get("source") == "csv"
              or (not runs.empty and "spec.source" in runs and (runs["spec.source"] == "csv").any()))
    names = runs["spec.var_names"].dropna() if is_csv and "spec.var_names" in runs else []
    var_names = list(names.iloc[0]) if len(names) else None

    return {
        "batch_id": batch_id,
        "state": state,
        "done": len(runs),
        "total": total,
        "elapsed_seconds": elapsed,
        "eta_seconds": job.eta_seconds if job else None,
        "request": request,
        # "csv": the user's own data, so no true equations and no truth-based scores
        "source": "csv" if is_csv else "benchmark",
        "var_names": var_names,
        "git_commit": None if runs.empty else runs["git_commit"].iloc[0],
        "log_tail": log,
        "runs": serialize.runs_json(runs),
        "summary": serialize.summary_json(runs),
    }


@app.delete("/api/comparisons/{batch_id}")
def cancel_comparison(batch_id: str):
    job = jobs.cancel(batch_id)
    if job is None:
        raise HTTPException(404, f"No running comparison with batch id {batch_id!r}")
    return {"batch_id": batch_id, "cancelled": job.cancelled}


# Last, so every /api route above wins: the built React app, if there is one.
DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if (DIST / "index.html").exists():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="app")
else:
    @app.get("/", include_in_schema=False)
    def root():
        """No built frontend: send a browser to the endpoint docs (the app
        is then the React dev server on :5173)."""
        return RedirectResponse("/docs")
