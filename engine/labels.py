"""
Which method WON on a dataset: the label the learned recommender is trained on.

The user's criterion: smallest coefficient error, but runtime counts. A
method that is slightly less accurate and much faster takes the win
(e.g. a small error loss for 300 s saved).

Rule, per dataset:
  1. best = the smallest coefficient error among methods that ran.
  2. Contenders = methods within TOLERANCE of best:
         coef_error <= best + max(ABS_TOL, REL_TOL * best)
  3. The most accurate method wins, UNLESS a contender is at least SPEEDUP
     times faster AND saves at least MIN_SECONDS; then the fastest such
     contender wins. The speed-up test keeps timing jitter (SINDy fits take
     ~0.1-1 s) from flipping labels between near-identical methods.
  4. nothing_works = best > NOTHING_WORKS: no method found the equations, so
     the label says little about which is better.

Every threshold is a constant here, so labels can be recomputed from the
raw records with different settings (no re-fitting).
"""
import numpy as np
import pandas as pd

ABS_TOL = 0.02        # 2 percentage points of relative coefficient error
REL_TOL = 0.10        # or 10% of the best error, whichever is larger
SPEEDUP = 2.0         # a contender must be at least this many times faster...
MIN_SECONDS = 0.5     # ...and save at least this many seconds to win on speed
NOTHING_WORKS = 0.5   # best relative coefficient error above this: all failed


def label_dataset(rows, abs_tol=ABS_TOL, rel_tol=REL_TOL, speedup=SPEEDUP,
                  min_seconds=MIN_SECONDS, nothing_works=NOTHING_WORKS):
    """rows: DataFrame of one dataset's records. Returns a dict for that dataset."""
    ok = rows[(rows["status"] == "ok") & np.isfinite(rows["coef_error"].astype(float))]
    if ok.empty:
        return {"winner": None, "best_error": np.nan, "win_reason": "no method ran",
                "nothing_works": True, "n_contenders": 0}
    ok = ok.sort_values(["coef_error", "fit_seconds"])
    most_accurate = ok.iloc[0]
    best = float(most_accurate["coef_error"])
    tol = max(abs_tol, rel_tol * best)
    contenders = ok[ok["coef_error"] <= best + tol]
    faster = contenders[(contenders["fit_seconds"] * speedup <= most_accurate["fit_seconds"])
                        & (most_accurate["fit_seconds"] - contenders["fit_seconds"] >= min_seconds)]
    if len(faster):
        w = faster.sort_values("fit_seconds").iloc[0]
        reason = (f"within {tol:.3f} of the best error and "
                  f"{most_accurate['fit_seconds'] / max(w['fit_seconds'], 1e-9):.1f}x faster")
    else:
        w, reason = most_accurate, "smallest coefficient error"
    return {"winner": w["model_name"], "best_error": best, "winner_error": float(w["coef_error"]),
            "winner_seconds": float(w["fit_seconds"]), "win_reason": reason,
            "nothing_works": best > nothing_works, "n_contenders": int(len(contenders)),
            "contenders": sorted(contenders["model_name"])}


def label_all(df, **kw):
    """One row per dataset: winner + the data-only features + rules' pick."""
    out = []
    first_cols = [c for c in df.columns if c.startswith(("f_", "sg_", "rules_"))]
    meta = ["system", "noise", "n_samples", "seed", "n_vars", "kind",
            "true_max_degree", "true_has_trig"]
    for did, rows in df.groupby("dataset_id", sort=False):
        lab = label_dataset(rows, **kw)
        head = rows.iloc[0]
        out.append({"dataset_id": did, **{c: head.get(c) for c in meta + first_cols}, **lab})
    return pd.DataFrame(out)
