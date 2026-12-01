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
