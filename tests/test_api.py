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
from engine.candidates import CANDIDATES
from engine.harness import TABLE_METRICS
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
