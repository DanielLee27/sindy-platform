"""
Build the learned recommender's training data: every zoo system x noise x
length x seed, every method fitted, one JSONL line per (dataset, method).

    .venv/Scripts/python scripts/build_training_data.py            # full grid
    .venv/Scripts/python scripts/build_training_data.py --systems Lorenz Chen --workers 4
    .venv/Scripts/python scripts/build_training_data.py --holdout  # engine/holdout.py

Resumable: datasets already in the output file are skipped. Runtime is part
of the win criterion, so each worker is pinned to ONE BLAS thread and the
default worker count leaves cores free; timings are still somewhat noisy,
which is why engine/labels.py only lets speed decide a 2x-and-0.5 s gap.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import training  # noqa: E402

OUT = Path("results/training/runs.jsonl")


def main(argv=None):
    from engine.zoo import ZOO
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--systems", nargs="*", default=None)
    p.add_argument("--holdout", action="store_true",
                   help="the held-out systems instead of the zoo, to results/training/holdout.jsonl")
    p.add_argument("--noises", nargs="*", type=float, default=list(training.DEFAULT_NOISES))
    p.add_argument("--lengths", nargs="*", type=int, default=list(training.DEFAULT_LENGTHS))
    p.add_argument("--seeds", nargs="*", type=int, default=list(training.DEFAULT_SEEDS))
    p.add_argument("--models", nargs="*", default=training.DEFAULT_MODELS)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    from engine.holdout import HOLDOUT
    a.systems = a.systems or list(HOLDOUT if a.holdout else ZOO)
    a.out = a.out or (OUT.with_name("holdout.jsonl") if a.holdout else OUT)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    jobs = training.grid(a.systems, a.noises, a.lengths, a.seeds)
    done = training.done_ids(a.out)
    todo = [j for j in jobs if _id(j) not in done]
    print(f"{len(jobs)} datasets, {len(jobs) - len(todo)} already done, {len(todo)} to run "
          f"on {a.workers} workers", flush=True)
    t0, n = time.time(), 0
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(training.safe_run, (*j, a.models)) for j in todo]
        for f in as_completed(futs):
            recs = f.result()
            training.write_records(a.out, recs)
            n += 1
            bad = [r for r in recs if r.get("status") != "ok"]
            if n % 10 == 0 or bad and recs[0].get("dataset_id") is None:
                print(f"  {n}/{len(todo)}  {time.time() - t0:.0f}s  last: {recs[0]['system']}"
                      + (f"  ({recs[0]['status']})" if recs[0].get('dataset_id') is None else ""),
                      flush=True)
    print(f"done: {n} datasets in {time.time() - t0:.0f}s -> {a.out}")


def _id(job):
    """dataset_id without simulating: same hash as Dataset.dataset_id."""
    import hashlib
    import json
    from engine.zoo import get_system
    s, nz, n, sd = job
    z = get_system(s)
    spec = dict(system=s, noise=float(nz), dt=float(z.dt), n_samples=int(n), seed=int(sd),
                train_frac=0.8, params={}, x0=[float(v) for v in z.x0],
                burn_in=float(z.burn_in), source="zoo")
    return f"{s}-{hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:10]}"


if __name__ == "__main__":
    main()
