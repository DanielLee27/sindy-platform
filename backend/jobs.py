"""
Comparison jobs: run the engine's CLI in a background process.

Why a subprocess and not a function call inside the API: a PySR run takes
minutes, and PySR's Julia runtime does not tolerate being called from the
web server's worker threads. So, exactly like the Streamlit comparison page,
a job is `python -m engine.run_benchmark ... --batch-id <id>`. The CLI logs
each finished run to the RunStore under that batch id, and the API reads the
store to report progress and results. The API never re-implements the engine.

Jobs are tracked in memory. If the API restarts, a batch's results are still
readable from the store; only its live process handle is lost.
"""
import os
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from engine.candidates import estimate_seconds as model_seconds
from engine.store import DEFAULT_PATH
from pipeline.systems import DEMO_SYSTEMS

ROOT = Path(__file__).resolve().parent.parent
JOBS_DIR = ROOT / "results" / "jobs"


def store_path():
    """The run store the API reads and writes. SINDY_RUNS_DB overrides it
    (same variable as the Streamlit app, so tests never touch real results)."""
    return Path(os.environ.get("SINDY_RUNS_DB") or ROOT / DEFAULT_PATH)


def estimate_seconds(system, models, n_datasets):
    """Rough duration of fitting `models` to n datasets of one system
    (rule in engine.candidates.estimate_seconds)."""
    n_vars = len(DEMO_SYSTEMS[system].var_names)
    return n_datasets * sum(model_seconds(m, n_vars) for m in models)


def estimate_grid_seconds(settings, models):
    """Rough duration of a whole grid (grid_settings tuples, system first)."""
    return float(sum(estimate_seconds(setting[0], models, 1) for setting in settings))


@dataclass
class Job:
    batch_id: str
    total: int
    eta_seconds: float
    request: dict
    proc: subprocess.Popen
    log_path: Path
    started: float = field(default_factory=time.time)
    cancelled: bool = False

    @property
    def returncode(self):
        return self.proc.poll()

    def log_tail(self, n_chars=3000):
        try:
            return self.log_path.read_text(encoding="utf-8", errors="replace")[-n_chars:]
        except OSError:
            return ""


class JobManager:
    """Starts, tracks and cancels comparison jobs. One job at a time: runs
    are CPU-heavy (PySR uses every core), so parallel jobs only slow each
    other down and make fit times incomparable."""

    def __init__(self):
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def running(self):
        return next((j for j in self._jobs.values() if j.returncode is None), None)

    def get(self, batch_id):
        return self._jobs.get(batch_id)

    def start(self, cli_args, total, eta_seconds, request):
        with self._lock:
            if self.running() is not None:
                raise RuntimeError("busy")
            batch_id = uuid.uuid4().hex[:12]
            JOBS_DIR.mkdir(parents=True, exist_ok=True)
            log_path = JOBS_DIR / f"{batch_id}.log"
            cmd = [sys.executable, "-m", "engine.run_benchmark", *cli_args,
                   "--db", str(store_path()), "--batch-id", batch_id, "--quiet"]
            with open(log_path, "w", encoding="utf-8") as log:
                # The child inherits its own copy of the handle, so closing ours is safe.
                proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            job = Job(batch_id, total, eta_seconds, request, proc, log_path)
            self._jobs[batch_id] = job
            return job

    def cancel(self, batch_id):
        job = self._jobs.get(batch_id)
        if job is None:
            return None
        if job.returncode is None:
            job.cancelled = True
            job.proc.terminate()
            job.proc.wait(timeout=10)
        return job

    def shutdown(self):
        for job in self._jobs.values():
            if job.returncode is None:
                job.proc.terminate()
