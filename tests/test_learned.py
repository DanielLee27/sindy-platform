"""Win labels and the learned-recommender evaluation, on hand-made records."""
import numpy as np
import pandas as pd
import pytest

from engine import labels as L, learned


def _rows(*models):
    return pd.DataFrame([{"dataset_id": "d", "model_name": m, "status": "ok",
                          "coef_error": e, "fit_seconds": s} for m, e, s in models])


def test_most_accurate_wins_when_speed_gap_is_small():
    lab = L.label_dataset(_rows(("A", 0.010, 1.0), ("B", 0.015, 0.8)))
    assert lab["winner"] == "A" and set(lab["contenders"]) == {"A", "B"}


def test_much_faster_method_within_tolerance_takes_the_win():
    # the user's example: a small error loss for 300 s saved
    lab = L.label_dataset(_rows(("PySR", 0.010, 301.0), ("SINDy", 0.020, 1.0)))
    assert lab["winner"] == "SINDy" and "faster" in lab["win_reason"]


def test_faster_but_clearly_worse_does_not_win():
    lab = L.label_dataset(_rows(("A", 0.010, 300.0), ("B", 0.30, 1.0)))
    assert lab["winner"] == "A"


def test_failed_runs_never_win_and_nothing_works_is_flagged():
    rows = _rows(("A", 0.9, 1.0), ("B", np.nan, 0.1))
    rows.loc[1, "status"] = "failed"
    lab = L.label_dataset(rows)
    assert lab["winner"] == "A" and lab["nothing_works"]


def test_features_never_include_truth_or_settings():
    df = pd.DataFrame({"f_noise_rel_mean": [0.1], "sg_sigma_min": [1e-3], "noise": [0.1],
                       "system": ["Lorenz"], "true_max_degree": [2], "rules_top": ["x"]})
    assert learned.feature_columns(df) == ["f_noise_rel_mean", "sg_sigma_min"]


def test_leave_one_system_out_never_trains_on_the_test_system():
    rng = np.random.default_rng(0)
    # each system has a unique feature value AND a unique winner: a model that
    # memorised systems would be perfect; out-of-system it cannot be
    systems = np.repeat(["s1", "s2", "s3"], 10)
    lab = pd.DataFrame({"system": systems, "f_id": np.repeat([1.0, 2.0, 3.0], 10),
                        "f_noise": rng.normal(size=30),
                        "winner": np.repeat(["A", "B", "C"], 10)})
    pred = learned.leave_one_system_out(lab)
    assert not np.any(pred == lab["winner"].to_numpy())


def _fake_raw():
    """3 systems x 4 datasets x 3 methods, errors chosen so scores can be hand-computed:
    SINDy-poly blows up (error 2) on k=0, is mediocre (0.5) on k=1, exact on k=2, 3."""
    rng = np.random.default_rng(0)
    recs = []
    for s in range(3):
        for k in range(4):
            errs = {"SINDy-poly": [2.0, 0.5, 0.0, 0.0][k], "SINDy-weak": [0.0, 0.0, 0.3, 0.3][k],
                    "SINDy-suggested": 0.05}
            for m, e in errs.items():
                recs.append({"dataset_id": f"s{s}-{k}", "system": f"s{s}", "model_name": m,
                             "status": "ok", "coef_error": e, "fit_seconds": 1.0,
                             "f_a": rng.normal(), "f_b": float(k), "rules_top": "SINDy-suggested",
                             "rules_points_SINDy-poly": 0, "rules_points_SINDy-weak": 1,
                             "rules_points_SINDy-suggested": 3})
    return pd.DataFrame(recs)


def test_evaluate_scores_capped_error_and_wrong_equations():
    raw = _fake_raw()
    # hand-made rows carry no suggester measurements, so keep their stored rules points
    table, rows = learned.evaluate(raw, L.label_all(raw), rescore=False)
    poly = table.set_index("strategy").loc["always SINDy-poly"]
    assert poly["wrong equations"] == pytest.approx(3 / 12)  # the three k=0 datasets
    # k=0: min(2,1) - 0 = 1; k=1: 0.5 - 0; k=2,3: 0
    assert poly["capped extra coef error"] == pytest.approx((3 * 1.0 + 3 * 0.5) / 12)
    assert "hybrid: classifier within rules' top 3" in set(table["strategy"])
    assert set(rows["hybrid_pick"]) <= {"SINDy-poly", "SINDy-weak", "SINDy-suggested"}


def test_rules_rescored_from_stored_features_match_the_live_rules():
    # the evaluation rescores the rules from each dataset's stored features, so
    # a rule change is evaluated without re-running fits; that must give
    # exactly what recommend() gives on the data itself
    from engine.benchmarks import make_dataset
    from engine.recommend import recommend
    from engine.training import DEFAULT_MODELS, dataset_features
    for system, noise in [("Van der Pol", 0.05), ("Pendulum", 0.0)]:
        d = make_dataset(system, noise=noise, n_samples=1000)
        rec = recommend(d.t_train, d.X_train, d.var_names)
        live = {p.model: p.points for p in rec.picks if p.model in DEFAULT_MODELS}
        assert learned.rules_points_from_features(dataset_features(d)) == live


def test_leave_one_system_out_probabilities_agree_with_its_picks():
    raw = _fake_raw()
    rows = learned.training_rows(L.label_all(raw))
    pred, proba = learned.leave_one_system_out(rows, proba=True)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert (proba.idxmax(axis=1).to_numpy() == pred).all()


# --- asking the trained classifier about new data (small_bundle: conftest.py) ---

def test_bundle_records_what_it_was_trained_on(small_bundle):
    _, bundle = small_bundle
    assert bundle["n_datasets"] == 4 and bundle["n_systems"] == 2


def test_load_bundle_reloads_when_the_file_changes(tmp_path, small_bundle):
    import joblib
    _, bundle = small_bundle
    path = tmp_path / "clf.joblib"
    assert learned.load_bundle(path) is None
    joblib.dump({**bundle, "evaluation": {"tag": 1}}, path)
    assert learned.load_bundle(path)["evaluation"] == {"tag": 1}
    joblib.dump({**bundle, "evaluation": {"tag": 2}}, path)
    import os
    os.utime(path, (path.stat().st_atime, path.stat().st_mtime + 5))
    assert learned.load_bundle(path)["evaluation"] == {"tag": 2}


def test_predict_measures_the_same_features_as_training(small_bundle):
    # training measured the suggester's features on the first 80% (the part the
    # models were fitted on); predicting on all rows would shift every sg_* input
    from engine.training import dataset_features
    ds, bundle = small_bundle
    d = ds[0]
    out = learned.predict(d.t, d.X, d.var_names, bundle=bundle)
    assert out["features"] == pytest.approx(dataset_features(d), nan_ok=True)


def test_predict_gives_a_probability_per_trained_method(small_bundle):
    ds, bundle = small_bundle
    out = learned.predict(ds[1].t, ds[1].X, ds[1].var_names, bundle=bundle)
    assert set(out["probabilities"]) == {"SINDy-poly", "SINDy-weak"}
    assert sum(out["probabilities"].values()) == pytest.approx(1.0)
    assert out["pick"] == max(out["probabilities"], key=out["probabilities"].get)
    assert out["confidence"] == out["probabilities"][out["pick"]]


def test_predict_fills_in_a_feature_the_data_cannot_give(small_bundle):
    ds, bundle = small_bundle
    bundle = {**bundle, "features": bundle["features"] + ["sg_from_a_newer_suggester"]}
    # the forest was trained without it, so refit with that column all-NaN-free
    lab_cols = bundle["features"]
    X = pd.DataFrame([[1.0] * len(lab_cols), [2.0] * len(lab_cols)], columns=lab_cols)
    bundle["model"] = learned.make_classifier().fit(learned.feature_matrix(X, lab_cols),
                                                     ["SINDy-poly", "SINDy-weak"])
    out = learned.predict(ds[0].t, ds[0].X, ds[0].var_names, bundle=bundle)
    assert "sg_from_a_newer_suggester" in out["missing_features"]
    assert sum(out["probabilities"].values()) == pytest.approx(1.0)
