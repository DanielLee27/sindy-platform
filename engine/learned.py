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
import contextlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

RANDOM_STATE = 0
HYBRID = "hybrid: classifier within rules' top 3"
# Where scripts/train_recommender.py saves the final model (gitignored: it is
# rebuilt from results/training/runs.jsonl, which is gitignored too).
MODEL_PATH = Path(__file__).resolve().parent.parent / "results" / "training" / "classifier.joblib"
# Training measured the suggester's features on this leading fraction of each
# dataset (make_dataset / make_zoo_dataset's train_frac); predict() does the same.
TRAIN_FRAC = 0.8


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


@contextlib.contextmanager
def _quiet():
    """The forest's threads warn on every call with this joblib/scikit-learn pair
    ("sklearn.utils.parallel.delayed should be used with ..."); harmless, and it
    floods the output (18 MB for one leave-one-system-out run)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")
        yield


def leave_one_system_out(labels, make=make_classifier, proba=False):
    """Out-of-system predictions for every row of `labels` (training_rows);
    with proba=True also each row's class probabilities (DataFrame)."""
    X = feature_matrix(labels, feature_columns(labels))
    X = X.loc[:, X.notna().any()]           # all-NaN columns can't be imputed
    y = labels["winner"].to_numpy()
    groups = labels["system"].to_numpy()
    P = pd.DataFrame(0.0, index=labels.index, columns=sorted(np.unique(y)))
    with _quiet():
        for g in np.unique(groups):
            test = groups == g
            if len(np.unique(y[~test])) < 2:     # one class left: predict it
                P.loc[test, y[~test][0]] = 1.0
                continue
            clf = make().fit(X[~test], y[~test])
            P.loc[test, list(clf.classes_)] = clf.predict_proba(X[test])
    pred = P.idxmax(axis=1).to_numpy(dtype=object)  # = the forest's predict()
    return (pred, P) if proba else pred


def bundle_predictions(rows, bundle):
    """A trained bundle's pick and class probabilities for every row. Used for
    systems the bundle was not trained on (scripts/validate_holdout.py)."""
    cols = bundle["features"]
    with _quiet():
        p = bundle["model"].predict_proba(feature_matrix(rows.reindex(columns=cols), cols))
    P = pd.DataFrame(p, index=rows.index, columns=[str(c) for c in bundle["model"].classes_])
    return P.idxmax(axis=1).to_numpy(dtype=object), P


def rules_points_from_features(features):
    """
    The rules recommender's points per trained method, recomputed from one
    dataset's stored features. The rules read only the suggester's
    measurements (engine.recommend._facts), all stored with the sg_ prefix,
    so a rule change can be evaluated on the training data without re-running
    any fits. tests/test_learned.py checks this equals recommend() itself.
    """
    from types import SimpleNamespace

    from engine.recommend import _facts, _rules
    from engine.training import DEFAULT_MODELS

    def ok(v):
        return v is not None and not (isinstance(v, float) and np.isnan(v))
    diag = {k[3:]: v for k, v in features.items() if k.startswith("sg_") and ok(v)}
    s = SimpleNamespace(diagnostics=diag,
                        config={"library": "poly+trig" if diag.get("trig") else "poly",
                                "degree": int(diag.get("degree", 3))})
    f = _facts(s)
    return {m: _rules(m, f, None)[0] for m in DEFAULT_MODELS}


def rescore_rules(rows):
    """rules_points_* and rules_top recomputed with the CURRENT rules (the
    stored ones are from the rules at training time)."""
    from engine.hybrid import ranking_from_points, shortlist
    from engine.recommend import method_order
    order = method_order()
    rows = rows.copy()
    fcols = [c for c in rows.columns if c.startswith("sg_")]
    for i, r in rows.iterrows():
        points = rules_points_from_features(r[fcols].to_dict())
        for m, p in points.items():
            rows.at[i, f"rules_points_{m}"] = p
        rows.at[i, "rules_top"] = shortlist(ranking_from_points(points, order))[0]
    return rows


def hybrid_picks(rows, proba):
    """engine.hybrid's pick for every row: the classifier's out-of-system
    probabilities, within the rules' top methods rebuilt from their stored points."""
    from engine.hybrid import hybrid_pick, ranking_from_points, shortlist
    from engine.recommend import method_order
    order = method_order()
    pcols = [c for c in rows.columns if c.startswith("rules_points_")]
    picks = []
    for i, r in rows.iterrows():
        points = {c[len("rules_points_"):]: r[c] for c in pcols}
        picks.append(hybrid_pick(proba.loc[i].to_dict(), shortlist(ranking_from_points(points, order))))
    return np.array(picks, dtype=object)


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


def pick_errors(raw, rows, picks):
    """Coefficient error of each pick; a failed or missing fit gives no
    equations, so it counts as CAP (the error of an empty model)."""
    from engine.hybrid import CAP
    e, _ = regret(raw, rows, picks)
    err = e + rows["winner_error"].to_numpy(float)
    return np.where(np.isnan(err), CAP, err)


def evaluate(raw, labels, rescore=True, bundle=None):
    """Score classifier (out-of-system), rules, the hybrid and fixed baselines
    on the same rows. Returns (table, rows with each strategy's pick).
    rescore: score the rules as they are NOW (rescore_rules), not as they
    were when the training data were built.
    bundle: a classifier trained on OTHER systems; its picks are scored
    instead of leave-one-system-out ones (held-out validation)."""
    from engine.hybrid import CAP, TOP_K, capped_extra
    rows = training_rows(labels)
    if rescore:
        rows = rescore_rules(rows)
    clf_pick, proba = (leave_one_system_out(rows, proba=True) if bundle is None
                       else bundle_predictions(rows, bundle))
    hyb = hybrid_picks(rows, proba)
    strategies = {
        "classifier (unseen systems)": clf_pick,
        "rules recommender": rows["rules_top"].to_numpy(),
        HYBRID: hyb,
        "always SINDy-poly": np.array(["SINDy-poly"] * len(rows), dtype=object),
        "always SINDy-weak": np.array(["SINDy-weak"] * len(rows), dtype=object),
        "always SINDy-suggested": np.array(["SINDy-suggested"] * len(rows), dtype=object),
    }
    assert HYBRID.endswith(f"top {TOP_K}")
    table = []
    for name, picks in strategies.items():
        e, s = regret(raw, rows, picks)
        err = pick_errors(raw, rows, picks)
        table.append({"strategy": name,
                      "picks the winner": float(np.mean(picks == rows["winner"].to_numpy())),
                      # near-ties are common (several methods exact on clean
                      # data), so "picked any method within tolerance" too
                      "picks a contender": float(np.mean([p in c for p, c in
                                                          zip(picks, rows["contenders"])])),
                      "median extra coef error": float(np.nanmedian(e)),
                      "mean extra coef error": float(np.nanmean(e)),
                      "worst extra coef error": float(np.nanmax(e)),
                      # errors above CAP are all "wrong equations"; uncapped,
                      # a few blow-ups (100+) decide the mean
                      "capped extra coef error": float(np.mean(
                          capped_extra(err, rows["winner_error"]))),
                      "wrong equations": float(np.mean(err >= CAP)),
                      "mean extra seconds": float(np.nanmean(s))})
    rows = rows.assign(classifier_pick=clf_pick, classifier_confidence=proba.max(axis=1).to_numpy(),
                       hybrid_pick=hyb)
    return pd.DataFrame(table), rows


def evaluation_summary(table, vs, rows):
    """The scores that travel with the saved model (bundle["evaluation"] from
    the zoo, bundle["holdout"] from the held-out systems), so whatever shows
    the model's advice quotes the numbers of the model in use."""
    keep = ["picks the winner", "picks a contender", "capped extra coef error", "wrong equations"]
    return {"strategies": {r["strategy"]: {k: r[k] for k in keep} for _, r in table.iterrows()},
            "hybrid": HYBRID, "hybrid_vs": vs.to_dict("records"),
            "n_systems": int(rows["system"].nunique()), "n_datasets": int(len(rows))}


def compare_to_hybrid(raw, rows, n=2000):
    """
    Hybrid minus each other strategy, per dataset, averaged, with a 95%
    interval from resampling whole systems (engine.hybrid.system_bootstrap).
    Negative = the hybrid is better. An interval that spans 0 is not a
    demonstrated difference.
    """
    from engine.hybrid import CAP, capped_extra, system_bootstrap
    w = rows["winner_error"]
    others = {"rules recommender": rows["rules_top"].to_numpy(),
              "classifier (unseen systems)": rows["classifier_pick"].to_numpy(),
              "always SINDy-suggested": np.array(["SINDy-suggested"] * len(rows), dtype=object)}
    h_err = pick_errors(raw, rows, rows["hybrid_pick"].to_numpy())
    out = []
    for name, picks in others.items():
        o_err = pick_errors(raw, rows, picks)
        for score, diff in [("capped extra coef error", capped_extra(h_err, w) - capped_extra(o_err, w)),
                            ("wrong equations", (h_err >= CAP).astype(float) - (o_err >= CAP))]:
            mean, lo, hi = system_bootstrap(diff, rows["system"], n=n)
            out.append({"hybrid vs": name, "score": score, "difference": mean,
                        "95% interval": f"[{lo:+.3f}, {hi:+.3f}]",
                        "shown?": "yes" if hi < 0 or lo > 0 else "no (spans 0)"})
    return pd.DataFrame(out)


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


def fit_final(labels, path=None, evaluation=None):
    """Train on ALL usable rows (after evaluation) and optionally save it.
    `evaluation`: the out-of-system scores, kept with the model so whatever
    shows the model's advice can quote how well it tested."""
    rows = training_rows(labels)
    cols = feature_columns(rows)
    X = feature_matrix(rows, cols)
    cols = [c for c in cols if X[c].notna().any()]
    with _quiet():
        clf = make_classifier().fit(X[cols], rows["winner"])
    bundle = {"model": clf, "features": cols, "classes": list(clf.classes_),
              "n_datasets": int(len(rows)), "n_systems": int(rows["system"].nunique()),
              "evaluation": evaluation}
    if path:
        import joblib
        joblib.dump(bundle, path)
    return bundle


_loaded = {}  # path -> (mtime, bundle)


def load_bundle(path=None):
    """The saved classifier bundle, or None if it has not been trained on this
    machine. Cached, and reloaded when the file changes (retraining updates a
    running server)."""
    path = Path(path or MODEL_PATH)
    if not path.exists():
        return None
    mtime = path.stat().st_mtime
    hit = _loaded.get(path)
    if hit is None or hit[0] != mtime:
        import joblib
        hit = _loaded[path] = (mtime, joblib.load(path))
    return hit[1]


def predict(t, X, var_names=None, bundle=None, fit_frac=TRAIN_FRAC):
    """
    Ask the classifier which method will win on this data.

    Returns {"probabilities": {method: p}, "pick", "confidence", "features",
    "missing_features"}. A feature the model was trained on but this data
    does not give is filled in by the model's imputer with its training
    median, and listed. That is normal for some: the suggester's sin/cos
    diagnostics (…+trig) exist only for data with angle-like or periodic
    variables, and training filled them in the same way.
    """
    from engine.training import data_features
    if bundle is None:
        bundle = load_bundle()
        if bundle is None:
            raise FileNotFoundError(f"No trained classifier at {MODEL_PATH}; "
                                    "run scripts/train_recommender.py")
    cols = bundle["features"]
    feats = data_features(t, X, var_names, fit_rows=int(round(fit_frac * len(X))))
    row = pd.DataFrame([feats]).reindex(columns=cols)
    with _quiet():
        p = bundle["model"].predict_proba(feature_matrix(row, cols))[0]
    probs = {str(m): float(v) for m, v in zip(bundle["model"].classes_, p)}
    pick = max(probs, key=probs.get)
    return {"probabilities": probs, "pick": pick, "confidence": probs[pick],
            "features": feats, "missing_features": [c for c in cols if c not in feats]}


def importances(bundle):
    forest = bundle["model"][-1]
    return (pd.Series(forest.feature_importances_, index=bundle["features"])
            .sort_values(ascending=False))
