"""
Hybrid recommender: the learned classifier chooses, but only among the
rules recommender's top TOP_K methods.

Why this shape (numbers in docs/learned_recommender.md, "Hybrid"): on systems
it never saw, the classifier names the exact winner far more often than the
rules (61% vs 36%), but it also makes confident catastrophic picks, e.g.
SINDy-poly+trig on the logistic equation, which the rules rank near the
bottom. Letting the rules veto their bottom half keeps most of the
classifier's hit rate and cuts the picks that give wrong equations. Of the
variants tried (confidence gates, top-2, top-3, "rules' approved set", two
cost-aware classifiers), top-3 scored best; chosen on the same 59 systems, so
its edge over the rules alone is suggestive, not established.

Also here: the scores used to judge it. Coefficient error is capped at CAP
because an empty model (all coefficients 0) has error exactly 1, so beyond 1
equations are no better than none. Without the cap, the mean is dominated by
a handful of blow-ups (errors of 100+) that are no worse in practice.
"""
import numpy as np

from engine.training import DEFAULT_MODELS

TOP_K = 3
CAP = 1.0


def ranking_from_points(points, order):
    """Methods best first, as the rules recommender ranks them: by points, ties
    in `order` (engine.recommend.method_order(), the order it scores them in)."""
    def key(m):
        p = points.get(m)
        return -(p if p is not None and np.isfinite(p) else -np.inf)
    return sorted([m for m in order if m in points], key=key)


def shortlist(ranked, k=TOP_K, methods=DEFAULT_MODELS):
    """The rules' top k among the methods the classifier was trained on
    (PySR never was: too slow to fit thousands of datasets)."""
    return [m for m in ranked if m in methods][:k]


def hybrid_pick(probabilities, shortlist_):
    """The shortlisted method the classifier rates most likely to win. A
    method it never saw win has probability 0; ties keep the rules' order."""
    if not shortlist_:
        return None
    return max(enumerate(shortlist_),
               key=lambda im: (probabilities.get(im[1], 0.0), -im[0]))[1]


def capped_extra(err, winner_err, cap=CAP):
    """How much worse than the winner, counting any error above `cap` as `cap`."""
    return np.minimum(np.asarray(err, float), cap) - np.minimum(np.asarray(winner_err, float), cap)


def system_bootstrap(diff, groups, n=2000, seed=0):
    """
    Mean of a per-dataset difference and its 95% interval, resampling whole
    SYSTEMS: datasets of one system are not independent (same equations), so
    resampling datasets would make the interval far too narrow.
    """
    diff, groups = np.asarray(diff, float), np.asarray(groups)
    systems = np.unique(groups)
    rows = [np.flatnonzero(groups == s) for s in systems]
    rng = np.random.default_rng(seed)
    means = [diff[np.concatenate([rows[i] for i in rng.integers(len(systems), size=len(systems))])].mean()
             for _ in range(n)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)
