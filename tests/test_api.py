"""
Tests of the web API (backend/) through FastAPI's TestClient.

The comparison tests start the real engine CLI in a subprocess, exactly as
the React app does, against a temporary store (SINDY_RUNS_DB), so they never
touch results/runs.sqlite. Only SINDy models are used, so they take seconds.
"""
import time

import pytest
from fastapi.testclient import TestClient

from backend.main import app, jobs
from engine.benchmarks import make_dataset
from engine.candidates import CANDIDATES
from engine.harness import TABLE_METRICS, compare
from engine.store import RunStore
from pipeline.systems import DEMO_SYSTEMS

client = TestClient(app)
TIMEOUT = 120


@pytest.fixture(autouse=True)
def tmp_store(tmp_path, monkeypatch):
    monkeypatch.setenv("SINDY_RUNS_DB", str(tmp_path / "runs.sqlite"))
    yield
    jobs.shutdown()


def _wait(batch_id):
    deadline = time.time() + TIMEOUT
    while time.time() < deadline:
        body = client.get(f"/api/comparisons/{batch_id}").json()
        if body["state"] != "running":
            return body
        time.sleep(0.5)
    raise AssertionError(f"job {batch_id} did not finish in {TIMEOUT}s")


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["ok"] is True


def test_options_come_from_the_registries():
    body = client.get("/api/options").json()
    assert [s["name"] for s in body["systems"]] == list(DEMO_SYSTEMS)
    assert [m["name"] for m in body["models"]] == list(CANDIDATES)
    assert {m["key"]: m["direction"] for m in body["metrics"]} == TABLE_METRICS
    vdp = next(s for s in body["systems"] if s["name"] == "Van der Pol")
    assert vdp["true_equations"] == DEMO_SYSTEMS["Van der Pol"].true_equations()


@pytest.mark.parametrize("payload", [
    {"system": "Nope", "models": ["SINDy-poly"]},
    {"system": "Lorenz", "models": ["Nope"]},
    {"system": "Lorenz", "models": []},
    {"system": "Lorenz", "models": ["SINDy-poly"], "noise": -1},
    {"system": "Lorenz", "models": ["SINDy-poly"], "seeds": 0},
    {"systems": [], "models": ["SINDy-poly"]},
    {"systems": ["Lorenz"], "models": ["SINDy-poly"], "noises": []},
    {"systems": ["Lorenz"], "models": ["SINDy-poly"], "dts": [0.5]},
])
def test_invalid_requests_are_rejected(payload):
    assert client.post("/api/comparisons", json=payload).status_code == 422


def test_unknown_batch_is_404():
    assert client.get("/api/comparisons/doesnotexist").status_code == 404


def test_comparison_end_to_end():
    r = client.post("/api/comparisons", json={
        "system": "Van der Pol", "models": ["SINDy-poly", "SINDy-trig"],
        "noise": 0.01, "seeds": 2, "n_samples": 2000})
    assert r.status_code == 202
    start = r.json()
    assert start["total_runs"] == 4 and start["n_datasets"] == 2

    body = _wait(start["batch_id"])
    assert body["state"] == "done", body["log_tail"]
    assert body["done"] == body["total"] == 4
    assert len(body["runs"]) == 4

    summary = {m["model_name"]: m for m in body["summary"]["models"]}
    assert list(summary) == ["SINDy-poly", "SINDy-trig"]  # registry order
    poly = summary["SINDy-poly"]
    assert poly["n_runs"] == 2
    assert set(poly["metrics"]) == set(TABLE_METRICS)
    assert poly["metrics"]["stability"] == "2/2"
    assert poly["metrics"]["term_f1"] == 1.0  # Van der Pol is polynomial
    assert body["summary"]["best"]["reconstruction_error"] == ["SINDy-poly"]


def test_plan_matches_the_engine_grid():
    base = {"system": "Lorenz", "models": ["SINDy-poly", "SINDy-trig"], "seeds": 3}
    noisy = client.post("/api/comparisons/plan", json={**base, "noise": 0.01}).json()
    assert noisy["n_datasets"] == 3 and noisy["total_runs"] == 6
    # noise-free data is identical across seeds, so the engine runs it once
    clean = client.post("/api/comparisons/plan", json={**base, "noise": 0.0}).json()
    assert clean["n_datasets"] == 1 and clean["total_runs"] == 2
    assert client.post("/api/comparisons/plan", json={**base, "system": "Nope"}).status_code == 422
    # a grid: 2 systems x 2 noise levels x 2 dts, 3 seeds (clean data once)
    grid = client.post("/api/comparisons/plan", json={
        "systems": ["Lorenz", "Pendulum"], "models": ["SINDy-poly"], "seeds": 3,
        "noises": [0.0, 0.05], "dts": [0.01, 0.02]}).json()
    assert grid["n_datasets"] == 2 * 2 * (1 + 3) and grid["total_runs"] == 16


def _log_batch(path, settings, models=("SINDy-poly",)):
    """Log a batch the way the CLI does (not through the API)."""
    store = RunStore(path)
    datasets = [make_dataset(s, noise=nz, n_samples=1000, seed=sd) for s, nz, sd in settings]
    compare({m: CANDIDATES[m] for m in models}, datasets, store=store, verbose=False)
    return store.batch_id


def test_batch_from_elsewhere_rebuilds_its_request(tmp_path, monkeypatch):
    path = tmp_path / "runs.sqlite"
    monkeypatch.setenv("SINDY_RUNS_DB", str(path))
    batch = _log_batch(path, [("Van der Pol", 0.01, 0), ("Van der Pol", 0.01, 1)],
                       models=("SINDy-poly", "SINDy-trig"))
    body = client.get(f"/api/comparisons/{batch}").json()
    assert body["state"] == "done"
    assert body["request"] == {"systems": ["Van der Pol"], "models": ["SINDy-poly", "SINDy-trig"],
                               "noises": [0.01], "seeds": 2, "dts": [0.01], "n_samples": 1000}
    assert body["summary"]["n_settings"] == 1 and len(body["summary"]["models"]) == 2
    assert body["summary"]["settings"][0]["models"] == body["summary"]["models"]


def test_multi_setting_batch_is_summarised_per_setting(tmp_path, monkeypatch):
    path = tmp_path / "runs.sqlite"
    monkeypatch.setenv("SINDY_RUNS_DB", str(path))
    batch = _log_batch(path, [("Van der Pol", 0.05, 0), ("Van der Pol", 0.0, 0)])
    body = client.get(f"/api/comparisons/{batch}").json()
    assert body["request"]["noises"] == [0.0, 0.05]
    summary = body["summary"]
    assert summary["n_settings"] == 2 and summary["models"] == []  # no single summary
    assert [(s["system"], s["noise"]) for s in summary["settings"]] == [
        ("Van der Pol", 0.0), ("Van der Pol", 0.05)]
    assert all(s["n_seeds"] == 1 and len(s["models"]) == 1 for s in summary["settings"])
    assert {r["noise"] for r in body["runs"]} == {0.0, 0.05}  # runs carry their setting


def test_partial_grid_has_no_request(tmp_path, monkeypatch):
    # Lorenz only at 0 %, Van der Pol only at 5 %: not a grid the form can express
    path = tmp_path / "runs.sqlite"
    monkeypatch.setenv("SINDY_RUNS_DB", str(path))
    batch = _log_batch(path, [("Lorenz", 0.0, 0), ("Van der Pol", 0.05, 0)])
    body = client.get(f"/api/comparisons/{batch}").json()
    assert body["request"] is None and body["summary"]["n_settings"] == 2


def test_grid_end_to_end():
    r = client.post("/api/comparisons", json={
        "systems": ["Van der Pol", "Lotka-Volterra"], "models": ["SINDy-poly"],
        "noises": [0.01, 0.0], "seeds": 2, "n_samples": 1000})
    assert r.status_code == 202
    start = r.json()
    # noise-free data runs once: 2 systems x (1 clean + 2 noisy seeds)
    assert start["n_datasets"] == 6 and start["total_runs"] == 6

    body = _wait(start["batch_id"])
    assert body["state"] == "done", body["log_tail"]
    settings = body["summary"]["settings"]
    assert [(s["system"], s["noise"], s["n_seeds"]) for s in settings] == [
        ("Lotka-Volterra", 0.0, 1), ("Lotka-Volterra", 0.01, 2),
        ("Van der Pol", 0.0, 1), ("Van der Pol", 0.01, 2)]
    assert body["request"]["systems"] == ["Van der Pol", "Lotka-Volterra"]
    assert body["request"]["noises"] == [0.0, 0.01]


def test_one_job_at_a_time_and_cancel():
    payload = {"system": "Lorenz", "models": ["SINDy-poly"], "seeds": 5, "noise": 0.01}
    first = client.post("/api/comparisons", json=payload)
    assert first.status_code == 202
    assert client.post("/api/comparisons", json=payload).status_code == 409

    batch_id = first.json()["batch_id"]
    assert client.delete(f"/api/comparisons/{batch_id}").status_code == 200
    assert client.get(f"/api/comparisons/{batch_id}").json()["state"] == "cancelled"
    # the slot is free again
    second = client.post("/api/comparisons", json=payload)
    assert second.status_code == 202
    client.delete(f"/api/comparisons/{second.json()['batch_id']}")


def _vdp_csv(n=1500, time=True):
    d = make_dataset("Van der Pol", noise=0.01, n_samples=n)
    head = ("t," if time else "") + "x (m),v"
    rows = [(f"{t:.4f}," if time else "") + f"{a:.6f},{b:.6f}" for t, (a, b) in zip(d.t, d.X)]
    return "\n".join([head, *rows])


def test_csv_comparison_end_to_end():
    r = client.post("/api/comparisons/csv", json={
        "csv": _vdp_csv(), "name": "my pendulum", "time_column": "t",
        "models": ["SINDy-poly", "SINDy-suggested"]})
    assert r.status_code == 202, r.text
    assert r.json()["total_runs"] == 2
    body = _wait(r.json()["batch_id"])
    assert body["state"] == "done", body["log_tail"]
    assert body["source"] == "csv"
    assert body["var_names"] == ["x_m", "v"]          # column names made term-safe
    assert {run["system"] for run in body["runs"]} == {"my pendulum"}
    (setting,) = body["summary"]["settings"]
    for m in setting["models"]:
        # no true equations: truth-based scores are blank, the rest are there
        assert m["metrics"]["reconstruction_error"] is None
        assert m["metrics"]["term_f1"] is None
        assert m["metrics"]["forecast_nrmse"] is not None
        assert m["metrics"]["n_terms"] > 0
    assert all(run["equations"] for run in body["runs"])


@pytest.mark.parametrize("payload", [
    {"csv": "x,y\n1,2\n3,4\n", "models": ["SINDy-poly"]},                 # too few rows
    {"csv": "x,y\n" + "a,b\n" * 200, "models": ["SINDy-poly"]},           # not numeric
    {"csv": "x,y\n" + "1,2\n" * 200, "models": ["Nope"]},                 # unknown model
    {"csv": "x,y\n" + "1,2\n" * 200, "models": []},
])
def test_invalid_csv_comparisons_are_rejected(payload):
    assert client.post("/api/comparisons/csv", json=payload).status_code == 422
