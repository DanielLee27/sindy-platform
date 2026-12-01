"""
Learned recommender: a classifier from data-only features to the method
that wins (engine/labels.py), evaluated so it can be compared with the rules.

Honesty rules this module enforces:
  * Features are data-only (f_* from engine/features.py, sg_* from the
    suggester's diagnostics). The true equations, the system name and the
    generation settings never reach the classifier.
  * Evaluation is LEAVE-ONE-SYSTEM-OUT: each system's datasets are predicted
    by a model trained without that system. Otherwise the classifier can
    learn "this looks like Lorenz" instead of anything that transfers to a
    user's new data. (Random K-fold would mix datasets of the same system
    across train and test and overstate accuracy.)
  * Accuracy alone is misleading when methods tie, so we also report REGRET:
    how much worse (coefficient error, seconds) the chosen method did than
    the winner on that dataset. The rules recommender's top pick and two
    fixed baselines are scored the same way.
"""
import numpy as np
import pandas as pd

RANDOM_STATE = 0


def feature_columns(labels):
    return [c for c in labels.columns if c.startswith(("f_", "sg_"))]


def feature_matrix(df, cols):
    """Signed log of each feature: condition numbers reach 1e40, beyond the
    forest's float32; the transform is monotone so tree splits are unchanged."""
    X = df[cols].astype(float).replace([np.inf, -np.inf], np.nan)
    return np.sign(X) * np.log10(1 + X.abs())


def make_classifier():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    # A forest: no scaling needed, robust to the heavy-tailed features
    # (noise estimates, condition numbers), and gives feature importances.
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                               class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
    )


def training_rows(labels, drop_nothing_works=True):
    """Rows usable for training: a winner exists (and, by default, one that worked)."""
    keep = labels["winner"].notna()
    if drop_nothing_works:
        keep &= ~labels["nothing_works"].astype(bool)
    return labels[keep].reset_index(drop=True)


def leave_one_system_out(labels, make=make_classifier):
    """Out-of-system predictions for every row of `labels` (training_rows)."""
    X = feature_matrix(labels, feature_columns(labels))
    X = X.loc[:, X.notna().any()]           # all-NaN columns can't be imputed
    y = labels["winner"].to_numpy()
    groups = labels["system"].to_numpy()
    pred = np.empty(len(labels), dtype=object)
    for g in np.unique(groups):
        test = groups == g
        if len(np.unique(y[~test])) < 2:     # one class left: predict it
            pred[test] = y[~test][0]
            continue
        clf = make().fit(X[~test], y[~test])
        pred[test] = clf.predict(X[test])
    return pred


def regret(raw, labels, picks):
    """
    Per dataset: (coef error of the pick) - (winner's), and seconds likewise.
    raw: the per-(dataset, model) records; picks: one model name per labels row.
    """
    idx = raw.set_index(["dataset_id", "model_name"])
    err, secs = [], []
    for did, pick, w_err, w_sec in zip(labels["dataset_id"], picks, labels["winner_error"],
                                       labels["winner_seconds"]):
        if pick is None or (did, pick) not in idx.index:
            err.append(np.nan); secs.append(np.nan); continue
        r = idx.loc[(did, pick)]
        e = r["coef_error"] if r["status"] == "ok" else np.nan
        err.append(e - w_err if e is not None and np.isfinite(e) else np.nan)
        secs.append(r["fit_seconds"] - w_sec)
    return np.array(err, float), np.array(secs, float)


def evaluate(raw, labels):
    """Score classifier (out-of-system), rules, and fixed baselines on the same rows."""
    rows = training_rows(labels)
    strategies = {
        "classifier (unseen systems)": leave_one_system_out(rows),
        "rules recommender": rows["rules_top"].to_numpy(),
        "always SINDy-poly": np.array(["SINDy-poly"] * len(rows), dtype=object),
        "always SINDy-suggested": np.array(["SINDy-suggested"] * len(rows), dtype=object),
    }
    table = []
    for name, picks in strategies.items():
        e, s = regret(raw, rows, picks)
        table.append({"strategy": name,
                      "picks the winner": float(np.mean(picks == rows["winner"].to_numpy())),
                      # near-ties are common (several methods exact on clean
                      # data), so "picked any method within tolerance" too
                      "picks a contender": float(np.mean([p in c for p, c in
                                                          zip(picks, rows["contenders"])])),
                      "median extra coef error": float(np.nanmedian(e)),
                      "mean extra coef error": float(np.nanmean(e)),
                      "worst extra coef error": float(np.nanmax(e)),
                      "mean extra seconds": float(np.nanmean(s))})
    rows = rows.assign(classifier_pick=strategies["classifier (unseen systems)"])
    return pd.DataFrame(table), rows


def disagreements(raw, rows):
    """Datasets where the classifier and the rules pick differently, and who was right."""
    d = rows[rows["classifier_pick"] != rows["rules_top"]].copy()
    ce, _ = regret(raw, d, d["classifier_pick"].to_numpy())
    re_, _ = regret(raw, d, d["rules_top"].to_numpy())
    d["classifier_extra_error"], d["rules_extra_error"] = ce, re_
    # differences inside the label tolerance are ties, not wins
    from engine.labels import ABS_TOL
    d["better"] = np.where(ce < re_ - ABS_TOL, "classifier",
                           np.where(re_ < ce - ABS_TOL, "rules", "tie"))
    cols = ["system", "noise", "n_samples", "seed", "winner", "classifier_pick", "rules_top",
            "classifier_extra_error", "rules_extra_error", "better"]
    return d[cols].sort_values(["better", "system"])


def fit_final(labels, path=None):
    """Train on ALL usable rows (after evaluation) and optionally save it."""
    rows = training_rows(labels)
    cols = feature_columns(rows)
    X = feature_matrix(rows, cols)
    cols = [c for c in cols if X[c].notna().any()]
    clf = make_classifier().fit(X[cols], rows["winner"])
    bundle = {"model": clf, "features": cols, "classes": list(clf.classes_)}
    if path:
        import joblib
        joblib.dump(bundle, path)
    return bundle


def importances(bundle):
    forest = bundle["model"][-1]
    return (pd.Series(forest.feature_importances_, index=bundle["features"])
            .sort_values(ascending=False))
