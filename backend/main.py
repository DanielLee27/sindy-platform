"""
Web API for the React front end.

Run from the project root (so `engine` and `pipeline` are importable):
    .venv\\Scripts\\python.exe -m uvicorn backend.main:app --reload --port 8000

This layer only adapts the engine to HTTP + JSON. It contains no science:
systems come from pipeline.systems, models from engine.candidates, runs are
executed by the existing CLI (engine.run_benchmark) and read back from the
RunStore. Interactive API docs: http://localhost:8000/docs

The React dev server proxies /api to this app (see frontend/vite.config.ts),
so the browser sees one origin and no CORS setup is needed.
"""
from fastapi import FastAPI

from engine.store import _git_commit

app = FastAPI(title="SINDy Platform API", version="0.1.0")


@app.get("/api/health")
def health():
    """Liveness check; also reports which code version is serving."""
    return {"ok": True, "git_commit": _git_commit()}
