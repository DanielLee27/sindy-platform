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

## Run the app (React + FastAPI)

Needs Node.js 20+. Build the frontend once, then one command serves the
whole app:

```
cd frontend
npm install
npm run build
cd ..
.venv\Scripts\python -m uvicorn backend.main:app --port 8000
```

Then open **http://localhost:8000** (endpoint docs at `/docs`). If port 8000
is taken, use another `--port`.

For development, run the API as above and the frontend's dev server in a
second terminal (`cd frontend`, `npm run dev`, open http://localhost:5173).
It reloads on every edit and forwards `/api` to port 8000 (`API_PORT=8001
npm run dev` for another port).

The app is called **videre**. Its
front page (`#/`) shows what it does with a live in-browser SINDy fit, real
benchmark results and the roadmap; it needs no backend. Behind it are three
views:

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
  grid runs through the engine as a background job. Or upload a CSV of your
  own: every model is fitted to the first 80% and forecasts the rest. With
  no known true equations, reconstruction error and term F1 stay blank. Results show every score
  axis per dataset, plus score-vs-noise charts and a dataset x model table
  for grids. Each batch has its own URL (`#/compare/<batch_id>`) and a CSV
  download.
- **History** (`#/history`): every run in `results/runs.sqlite` (from this
  app and the CLI alike): totals, filters, score-vs-noise charts,
  batches (each can be opened in Compare), a sortable runs table with
  per-run details, and CSV export.

Comparison runs go through the same CLI and the same `results/runs.sqlite`,
so CLI runs and app runs show up together. Explorer fits are not logged.

## Run benchmarks from the command line

```
.venv\Scripts\python -m engine.run_benchmark --noise 0 0.01 0.05 --seeds 0 1 2
.venv\Scripts\python -m engine.run_benchmark --systems Pendulum --models SINDy-poly SINDy-poly+trig
.venv\Scripts\python -m engine.run_benchmark --data my.csv --time-column t    # your own data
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
| `pipeline/` | single-fit SINDy pipeline: data, preprocessing, models, demo systems |
| `engine/` | comparison engine: candidates (SINDy-poly/trig/poly+trig, SINDy-weak, SINDy-ensemble, PySR), metrics, harness, benchmark generator, run store, CLI; `suggest.py` (rules-based library suggester), `recommend.py` (rules-based model recommender), `learned.py` + `hybrid.py` (learned recommender and the hybrid pick), `zoo.py` (61 known systems the recommender is trained on), `holdout.py` (16 more it is only ever tested on), `stls.py` (normalized-column STLSQ) |
| `docs/` | `suggester_validation.md`: how the suggester did on the benchmark systems, failures included; `learned_recommender.md`: the classifier, the rules and the hybrid on the zoo; `holdout_validation.md`: all of them on 16 systems none was built on; `GUIDE.md`: how the code works |
| `backend/` | FastAPI app: HTTP + JSON over the engine, no science of its own |
| `frontend/` | React (Vite + TypeScript) app; `src/api.ts` is its only link to the backend |
| `scripts/` | `gen_landing_benchmarks.py` (front page benchmark grid), `validate_suggester.py` (regenerates `docs/suggester_validation.md`), `build_training_data.py` + `train_recommender.py` (the learned recommender), `build_training_data.py --holdout` + `validate_holdout.py` (regenerates `docs/holdout_validation.md`) |
| `tests/` | pytest suite, including tests of every API endpoint |
