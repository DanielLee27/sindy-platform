# sindy-platform

Recover governing equations from time-series data with SINDy, and compare
model families (SINDy with different libraries, PySR) on benchmark systems
with known ground truth.

## Setup (Windows)

Use the python.org Python 3.11 (not the Microsoft Store build: PySR's Julia
backend cannot load the Store Python's DLL).

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pip install -r requirements-pysr.txt   # optional: PySR + Julia
```

## Run the app

```
.venv\Scripts\python -m streamlit run app.py
```

Then open http://localhost:8501. Three pages:

- **Explorer**: fit one SINDy model to a demo system or an uploaded CSV and
  inspect the equations, phase portrait and trajectories.
- **Model comparison**: pick systems, noise levels, seeds and models; the run
  happens as a background job (the CLI below) and every run is logged.
- **Run history**: browse, filter and export every logged run.

## Run the web front end (React + FastAPI)

Two terminals, both from the project root. Needs Node.js 20+.

```
# Terminal 1: the API (wraps the engine; endpoint docs at http://localhost:8000/docs)
.venv\Scripts\python -m uvicorn backend.main:app --port 8000
```

```
# Terminal 2: the frontend (first time only: npm install)
cd frontend
npm run dev
```

Then open **http://localhost:5173** (not :8000, which is only the API). The
dev server forwards `/api` to port 8000. The app is called **videre**. Its
front page (`#/`) shows what it does with a live in-browser SINDy fit, real
benchmark results and the roadmap; it needs no backend. Behind it are three
views, covering everything the Streamlit pages do:

- **Explorer** (`#/explorer`): fit one SINDy model to a demo system (with
  its own parameters, noise, duration and seed) or an uploaded CSV, then
  inspect the equations next to the truth, R² and sparsity, phase portraits,
  trajectories, a forward simulation of the recovered model, and the
  coefficient matrix. **Which method should I use?** gives advice for the
  current data: every method ranked by rules, with reasons for and against,
  and a SINDy library suggested for this data with a reason per setting.
  Beside it, a model trained on past runs gives each method's chance to win,
  and a **hybrid pick** (the learned model's favourite among the rules' top
  3) says which to try first; where the two disagree, both are shown. The
  learned model is built locally with `scripts/build_training_data.py` then
  `scripts/train_recommender.py` (results in `docs/learned_recommender.md`).
- **Compare** (`#/compare`): pick one or more systems, noise levels and
  sampling intervals, the number of seeds and samples, and the models; the
  grid runs through the engine as a background job. Results show every score
  axis per dataset, plus score-vs-noise charts and a dataset x model table
  for grids. Each batch has its own URL (`#/compare/<batch_id>`) and a CSV
  download.
- **History** (`#/history`): every run in `results/runs.sqlite` (from this
  app, Streamlit and the CLI alike): totals, filters, score-vs-noise charts,
  batches (each can be opened in Compare), a sortable runs table with
  per-run details, and CSV export.

Comparison runs go through the same CLI and the same `results/runs.sqlite`,
so the Streamlit pages see them too. Explorer fits are not logged (as in
Streamlit).

## Run benchmarks from the command line

```
.venv\Scripts\python -m engine.run_benchmark --noise 0 0.01 0.05 --seeds 0 1 2
.venv\Scripts\python -m engine.run_benchmark --systems Pendulum --models SINDy-poly SINDy-poly+trig
```

Runs are appended to `results/runs.sqlite` (git-ignored).

## Tests

```
.venv\Scripts\python -m pytest            # fast suite
.venv\Scripts\python -m pytest -m slow    # PySR end-to-end (needs Julia, ~1-2 min)
```

## Layout

| Folder | What it holds |
|---|---|
| `pipeline/` | single-fit SINDy pipeline: data, preprocessing, models, plots, demo systems |
| `engine/` | comparison engine: candidates (SINDy-poly/trig/poly+trig, SINDy-weak, SINDy-ensemble, PySR), metrics, harness, benchmark generator, run store, CLI; `suggest.py` (rules-based library suggester), `recommend.py` (rules-based model recommender), `learned.py` + `hybrid.py` (learned recommender and the hybrid pick), `stls.py` (normalized-column STLSQ) |
| `docs/` | `suggester_validation.md`: how the suggester did on the benchmark systems, failures included |
| `views/` | Streamlit pages (`app.py` is only the page router) |
| `backend/` | FastAPI app: HTTP + JSON over the engine, no science of its own |
| `frontend/` | React (Vite + TypeScript) app; `src/api.ts` is its only link to the backend |
| `scripts/` | `gen_landing_benchmarks.py` (front page benchmark grid), `validate_suggester.py` (regenerates `docs/suggester_validation.md`) |
| `tests/` | pytest suite, including headless tests of every page |
