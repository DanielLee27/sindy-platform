"""
Tests of the Explorer endpoints (backend/explorer.py): one fit, in-request.

The results must be exactly what pipeline.run_pipeline gives for the same
inputs, i.e. the API adds no science of its own.
"""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from pipeline.registry import MODELS
from pipeline.runner import run_pipeline
from pipeline.systems import DEMO_SYSTEMS

client = TestClient(app)


def _fit(**body):
    body.setdefault("model", "SINDy (STLSQ)")
    return client.post("/api/explorer/fit", json=body)


def test_options_come_from_the_pipeline_registries():
    body = client.get("/api/explorer/options").json()
    assert [s["name"] for s in body["systems"]] == list(DEMO_SYSTEMS)
    assert [m["name"] for m in body["models"]] == list(MODELS)
    stlsq = body["models"][0]["params"]
    assert stlsq["degree"] == {"kind": "int", "default": 2, "min": 1, "max": 5, "step": 1,
                               "help": MODELS["SINDy (STLSQ)"].params["degree"].help}
    pend = next(s for s in body["systems"] if s["name"] == "Pendulum")
    assert pend["suggested_model"] == "SINDy (poly + trig)"


def test_demo_fit_matches_the_pipeline():
    s = DEMO_SYSTEMS["Van der Pol"]
    r = _fit(data={"kind": "demo", "system": "Van der Pol", "noise": 0.01, "seed": 3},
             model_params=s.suggested, simulate=False)
    assert r.status_code == 200, r.text
    body = r.json()

    t, X = s.generate(s.t_end, s.dt, 0.01, 3, **s.params)
    ref = run_pipeline(t, X, s.var_names, "SINDy (STLSQ)", s.suggested, simulate=False)
    assert body["equations"] == [" ".join(e.split()) for e in ref["equations"]]
    assert body["score"] == pytest.approx(ref["score"])
    assert np.allclose(body["coefficients"], ref["coefficients"])
    assert body["library"] == list(ref["feature_library_names"])
    assert body["true_equations"] == s.true_equations()
    assert body["n_samples"] == len(t) and body["var_names"] == ["x", "y"]
    assert body["series"]["x_sim"] is None and body["simulated"] is False


def test_simulation_and_thinning():
    # Rossler's default run has 5000 samples: thinned to <= 2000 for the browser
    body = _fit(data={"kind": "demo", "system": "Rossler", "t_end": 50},
                model_params={"degree": 2, "threshold": 0.05}).json()
    series = body["series"]
    assert series["stride"] == 3 and len(series["t"]) == len(series["x"][0]) == 1667
    assert len(series["x_sim"]) == 3 and len(series["x_sim"][0]) == 1667
    assert body["simulated"] is True


def test_custom_parameters_change_the_truth():
    body = _fit(data={"kind": "demo", "system": "Van der Pol", "params": {"mu": 2.0}},
                model_params={"degree": 3}, simulate=False).json()
    assert body["true_equations"] == DEMO_SYSTEMS["Van der Pol"].true_equations(mu=2.0)


def test_scaling_adds_a_note():
    body = _fit(data={"kind": "demo", "system": "Lotka-Volterra"}, scale=True,
                simulate=False).json()
    assert body["scaled"] is True
    assert any("z-scored" in n for n in body["notes"])


def _csv(with_time=True):
    s = DEMO_SYSTEMS["Lotka-Volterra"]
    t, X = s.generate(s.t_end, s.dt, 0.0, 0, **s.params)
    rows = [f"{a},{b},{c}" for a, b, c in zip(t, X[:, 0], X[:, 1])]
    if with_time:
        return "time,prey,predator\n" + "\n".join(rows)
    return "prey,predator\n" + "\n".join(r.split(",", 1)[1] for r in rows)


def test_csv_peek_and_fit():
    peek = client.post("/api/explorer/csv", json={"csv": _csv()}).json()
    assert peek["columns"] == ["time", "prey", "predator"] and peek["n_rows"] == 2000

    body = _fit(data={"kind": "csv", "csv": _csv(), "time_column": "time"},
                model_params={"threshold": 0.05}, simulate=False).json()
    assert body["var_names"] == ["prey", "predator"] and body["true_equations"] is None
    assert body["equations"][0] == "1.000 prey + -0.500 prey predator"
    # no time column: the time axis is rebuilt from dt
    body = _fit(data={"kind": "csv", "csv": _csv(False), "dt": 0.01},
                model_params={"threshold": 0.05}, simulate=False).json()
    assert body["dt"] == pytest.approx(0.01)
    assert body["equations"][0] == "1.000 prey + -0.500 prey predator"


@pytest.mark.parametrize("body, message", [
    ({"data": {"kind": "demo", "system": "Nope"}}, "Unknown system"),
    ({"data": {"kind": "demo", "system": "Lorenz", "params": {"zeta": 1}}}, "Unknown parameter"),
    ({"data": {"kind": "demo", "system": "Lorenz"}, "model": "Nope"}, "Unknown model"),
    ({"data": {"kind": "demo", "system": "Lorenz"}, "model_params": {"degree": 9}}, "between"),
    ({"data": {"kind": "demo", "system": "Lorenz"}, "model_params": {"degree": 2.5}}, "whole"),
    ({"data": {"kind": "demo", "system": "Lorenz"}, "model_params": {"nope": 1}}, "Unknown setting"),
    ({"data": {"kind": "csv", "csv": "a,b\n1,2\n"}}, "at least"),
    ({"data": {"kind": "csv", "csv": "a,b\n" + "x,2\n" * 30}}, "Could not"),
    ({"data": {"kind": "csv", "csv": "t,a\n" + "1,1\n0,2\n" * 15, "time_column": "t"}},
     "monotonically"),
])
def test_bad_requests_are_explained(body, message):
    r = _fit(**body)
    assert r.status_code == 422
    assert message in r.json()["detail"]


def test_bad_csv_peek():
    assert client.post("/api/explorer/csv", json={"csv": "a,b\n"}).status_code == 422


def test_recommend_returns_reasons_for_every_method():
    r = client.post("/api/explorer/recommend",
                    json={"data": {"kind": "demo", "system": "Van der Pol"}})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["summary"]
    assert body["picks"][0]["model"] == "SINDy-suggested"
    assert all(p["reasons_for"] or p["reasons_against"] for p in body["picks"])
    assert all(c["reason"] for c in body["suggestion"]["choices"])


def test_recommend_adds_the_learned_advice_next_to_the_rules(tmp_path, monkeypatch, small_bundle):
    import joblib
    from engine import hybrid, learned
    path = tmp_path / "clf.joblib"
    joblib.dump(small_bundle[1], path)
    monkeypatch.setattr(learned, "MODEL_PATH", path)
    body = client.post("/api/explorer/recommend",
                       json={"data": {"kind": "demo", "system": "Van der Pol"}}).json()
    lrn = body["learned"]
    assert lrn["available"] and lrn["hybrid_pick"] in lrn["shortlist"]
    ranked = [p["model"] for p in body["picks"] if p["verdict"] != "unavailable"]
    assert lrn["shortlist"] == hybrid.shortlist(ranked)  # the same rules ranking the panel shows


def test_recommend_still_gives_the_rules_without_a_learned_model(tmp_path, monkeypatch):
    from engine import learned
    monkeypatch.setattr(learned, "MODEL_PATH", tmp_path / "not-trained.joblib")
    body = client.post("/api/explorer/recommend",
                       json={"data": {"kind": "demo", "system": "Van der Pol"}}).json()
    assert body["picks"] and body["learned"]["available"] is False


def test_recommend_rejects_unknown_system():
    r = client.post("/api/explorer/recommend", json={"data": {"kind": "demo", "system": "Nope"}})
    assert r.status_code == 422


def test_suggested_model_chooses_its_own_settings_and_says_so():
    r = _fit(model="SINDy (suggested)", data={"kind": "demo", "system": "Lorenz"},
             deriv_method="finite_difference")
    assert r.status_code == 200, r.text
    body = r.json()
    assert any(n.startswith("Settings chosen from the data") for n in body["notes"])
    assert body["score"] > 0.9
    terms = {lib for lib, row in zip(body["library"], np.asarray(body["coefficients"]).T) if np.any(row)}
    assert {"x", "y", "x z", "x y", "z"} <= terms
