"""
Tests of the run history endpoints (backend/history.py) on a temporary
store filled the way the CLI fills it (harness.compare + RunStore).
"""
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from engine.benchmarks import make_dataset
from engine.candidates import CANDIDATES
from engine.harness import compare
from engine.store import RunStore

client = TestClient(app)
SINDY = {k: CANDIDATES[k] for k in ("SINDy-poly", "SINDy-trig")}


@pytest.fixture(scope="module")
def store_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("hist") / "runs.sqlite"
    # batch A: Van der Pol, 0% and 1% noise (two seeds at 1%)
    a = RunStore(path)
    compare(SINDY, [make_dataset("Van der Pol", noise=0.0, n_samples=1000),
                    make_dataset("Van der Pol", noise=0.01, n_samples=1000, seed=0),
                    make_dataset("Van der Pol", noise=0.01, n_samples=1000, seed=1)],
            store=a, verbose=False)
    # batch B: Lotka-Volterra, one setting
    b = RunStore(path)
    compare(SINDY, [make_dataset("Lotka-Volterra", noise=0.01, n_samples=1000)],
            store=b, verbose=False)
    return path, a.batch_id, b.batch_id


@pytest.fixture(autouse=True)
def use_store(store_path, monkeypatch):
    monkeypatch.setenv("SINDY_RUNS_DB", str(store_path[0]))


def test_empty_store(tmp_path, monkeypatch):
    monkeypatch.setenv("SINDY_RUNS_DB", str(tmp_path / "empty.sqlite"))
    body = client.get("/api/history/overview").json()
    assert body["totals"]["runs"] == 0 and body["batches"] == []
    assert client.get("/api/runs").json() == {"total": 0, "runs": []}
    assert client.get("/api/history/trend").json()["panels"] == []


def test_overview(store_path):
    _, a, b = store_path
    body = client.get("/api/history/overview").json()
    assert body["totals"] == {"runs": 8, "batches": 2, "systems": 2, "models": 2, "failed": 0}
    batches = {x["batch_id"]: x for x in body["batches"]}
    assert body["batches"][0]["batch_id"] == b  # newest first
    assert batches[a]["n_settings"] == 2 and batches[a]["noises"] == [0.0, 0.01]
    assert batches[b]["n_settings"] == 1 and batches[b]["systems"] == ["Lotka-Volterra"]
    assert body["facets"]["models"] == ["SINDy-poly", "SINDy-trig"]


def test_filters_sort_and_paging(store_path):
    _, a, _ = store_path
    assert client.get("/api/runs", params={"batch_id": a}).json()["total"] == 6
    body = client.get("/api/runs", params={"system": ["Van der Pol"], "model": ["SINDy-poly"],
                                           "sort": "reconstruction_error", "order": "asc"}).json()
    errs = [r["reconstruction_error"] for r in body["runs"]]
    assert body["total"] == 3 and errs == sorted(errs)
    page = client.get("/api/runs", params={"limit": 3, "offset": 6}).json()
    assert page["total"] == 8 and len(page["runs"]) == 2
    assert client.get("/api/runs", params={"status": "failed"}).json()["total"] == 0
    assert client.get("/api/runs", params={"sort": "nope"}).status_code == 422


def test_run_detail():
    run = client.get("/api/runs", params={"model": ["SINDy-poly"], "limit": 1}).json()["runs"][0]
    d = client.get(f"/api/runs/{run['run_id']}").json()
    assert d["run"]["model_name"] == "SINDy-poly"
    assert len(d["equations"]) == 2
    assert d["config"]["library"] == "poly"
    assert None not in d["config"].values()
    assert "noise" in d["spec"] and "n_samples" in d["features"]
    assert client.get("/api/runs/nope").status_code == 404


def test_trend_aggregates_seeds():
    body = client.get("/api/history/trend", params={"system": ["Van der Pol"]}).json()
    assert body["aggregate"] == "median" and body["mixed_sampling"] is False
    (panel,) = body["panels"]
    assert [r["noise"] for r in panel["rows"]] == [0.0, 0.01]
    assert panel["rows"][1]["SINDy-poly__n"] == 2  # two seeds pooled at 1% noise
    stable = client.get("/api/history/trend", params={"metric": "stable"}).json()
    assert all(0 <= r["SINDy-poly"] <= 1 for p in stable["panels"] for r in p["rows"])
    assert client.get("/api/history/trend", params={"metric": "nope"}).status_code == 422


def test_csv_export(store_path):
    _, _, b = store_path
    r = client.get("/api/runs.csv", params={"batch_id": b})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    lines = r.text.strip().splitlines()
    assert len(lines) == 3 and "reconstruction_error" in lines[0]
