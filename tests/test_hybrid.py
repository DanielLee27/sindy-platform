"""The hybrid recommender (classifier within the rules' shortlist) and its scoring."""
import numpy as np
import pytest

from engine import hybrid

ORDER = ["SINDy-suggested", "SINDy-poly", "SINDy-trig", "SINDy-poly+trig", "SINDy-weak",
         "SINDy-ensemble"]


def test_classifier_chooses_its_favourite_within_the_shortlist():
    probs = {"SINDy-weak": 0.5, "SINDy-poly": 0.3, "SINDy-suggested": 0.2}
    assert hybrid.hybrid_pick(probs, ["SINDy-suggested", "SINDy-poly"]) == "SINDy-poly"


def test_a_method_the_classifier_never_saw_win_counts_as_zero_and_ties_keep_rules_order():
    # SINDy-trig never won in training, so the classifier has no probability for it
    assert hybrid.hybrid_pick({"SINDy-weak": 1.0}, ["SINDy-trig", "SINDy-poly"]) == "SINDy-trig"


def test_empty_shortlist_gives_no_pick():
    assert hybrid.hybrid_pick({"SINDy-weak": 1.0}, []) is None


def test_ranking_from_points_breaks_ties_in_the_rules_own_order():
    points = {"SINDy-poly": 1, "SINDy-weak": 1, "SINDy-suggested": 1, "SINDy-ensemble": 2,
              "SINDy-trig": -2, "SINDy-poly+trig": -1}
    assert hybrid.ranking_from_points(points, ORDER) == [
        "SINDy-ensemble", "SINDy-suggested", "SINDy-poly", "SINDy-weak", "SINDy-poly+trig",
        "SINDy-trig"]


def test_shortlist_keeps_only_methods_the_classifier_was_trained_on():
    ranked = ["PySR", "SINDy-weak", "SINDy-poly", "SINDy-suggested", "SINDy-ensemble"]
    assert hybrid.shortlist(ranked, k=3) == ["SINDy-weak", "SINDy-poly", "SINDy-suggested"]


def test_ranking_matches_the_live_rules_recommender():
    # training rows rebuild the rules' order from stored points; it must equal
    # the order recommend() itself returns, or the shortlist would differ
    from engine.benchmarks import make_dataset
    from engine.recommend import method_order, recommend
    d = make_dataset("Van der Pol", noise=0.03, n_samples=1000)
    rec = recommend(d.t_train, d.X_train, d.var_names)
    points = {p.model: p.points for p in rec.picks}
    assert hybrid.ranking_from_points(points, method_order()) == [p.model for p in rec.picks]


def test_capped_error_treats_every_error_above_one_as_wrong_equations():
    # an empty model has coefficient error exactly 1: beyond that, no better than none
    extra = hybrid.capped_extra(np.array([171.0, 0.5, 0.0]), np.array([0.0, 0.1, 0.0]))
    assert extra == pytest.approx([1.0, 0.4, 0.0])


def test_bootstrap_resamples_whole_systems():
    # 100 rows of +1 in one system, 1 row of -1 in another: resampling rows
    # would almost never go negative; resampling systems picks s2 twice 1 in 4 times
    diff = np.r_[np.ones(100), -1.0]
    groups = np.r_[["s1"] * 100, ["s2"]]
    mean, lo, hi = hybrid.system_bootstrap(diff, groups, n=400)
    assert lo < 0 < hi


def test_bootstrap_of_a_constant_is_that_constant():
    mean, lo, hi = hybrid.system_bootstrap(np.full(6, 0.25), np.repeat(["a", "b", "c"], 2), n=50)
    assert mean == lo == hi == pytest.approx(0.25)
