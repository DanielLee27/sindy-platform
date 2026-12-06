"""
Score the suggester, the rules, the learned recommender and the hybrid on the
held-out systems (engine/holdout.py), which none of them was built on.

    .venv/Scripts/python scripts/build_training_data.py --holdout
    .venv/Scripts/python scripts/validate_holdout.py
-> docs/holdout_validation.md

The classifier is the saved one (results/training/classifier.joblib), trained
on the zoo only. Nothing is fitted or tuned here. The held-out scores are
stored with the model (bundle["holdout"]) so the Explorer can quote them.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import labels as L, learned, training  # noqa: E402
from engine.holdout import HOLDOUT  # noqa: E402
from engine.hybrid import CAP  # noqa: E402
from train_recommender import md  # noqa: E402

RAW = Path("results/training/holdout.jsonl")
REPORT = Path("docs/holdout_validation.md")


# Hand-written reading of the run of 2026-12-06 (re-check if anything changes).
NOTES = """## Reading the results (2026-12-06; hand-written, not regenerated)

**The sin/cos rule** (the reason this check was built; see
docs/suggester_validation.md, "sin/cos stand-ins").
- The stand-in failure did not come back. Of 234 datasets from the 13
  polynomial systems, sin/cos was chosen on 1 (T system, 10% noise, 1000
  samples), and that one is not wrong.
- Frictionless pendulum: sin/cos on 16 of 18, median error 0.002.
- Theta neuron (a phase that keeps winding, only tried since the fix):
  sin/cos on 10 of 18. Right on every 1000-sample dataset up to 5% noise;
  on most noisy 5000-sample datasets it stays polynomial (error 0.32).
- The predicted cost shows up. Coupled pendulums has sin(theta) and theta in
  one equation; the suggester read that as a stand-in and never chose
  sin/cos (0 of 18). No method does well there (16 of 18 datasets have no
  usable winner, and the fixed poly + sin/cos config has median error 3.7),
  so the rule is not what stands between this system and recovery. But the
  reason it gives ("a stand-in for a cubic term") is false for this system.

**New failures of the suggester.** Not fixed: fixing them against this list
would turn it into an in-sample check.
- Schnakenberg: wrong equations on all 18 datasets (median error 3.5), where
  SINDy-weak has median 0.05. It picked degree 4 on 9 datasets and degree 2
  on 8; the truth is degree 3.
- Euler rigid body: wrong on 10 of 18. The fixed methods are wrong on 16.
- May-Leonard: every method fails on every dataset. With alpha + beta = 2
  the total x + y + z settles at exactly 1, so the constant column equals
  x + y + z and the equations cannot be identified from one trajectory. It
  stays in the list (a system is dropped only if it does not simulate) as a
  case where the right answer is "this cannot be told from these data".

**Recommenders.**
- The hybrid has the fewest wrong equations (2.8%), then the classifier
  alone (3.2%) and the rules alone (4.1%). None of those gaps is
  demonstrated: every interval spans 0 except capped error against the
  rules, whose interval ends at -0.000. Read it as: the hybrid is no worse
  than either of its parts. It is not shown to be better.
- On wrong equations all three are close to always using SINDy-weak (4.6%).
  They name the exact winner more often (hybrid 63%, classifier 67%,
  always SINDy-weak 53%, rules 28%).
- The tables leave out 70 of 288 datasets where no method found the
  equations (24%, against 15% on the zoo). The recommenders are not scored
  on telling the user that nothing will work.
- 16 systems is a small sample: one system changes a rate by several points.
"""


def main():
    raw = training.load(RAW)
    assert set(raw["system"]) <= set(HOLDOUT), "holdout.jsonl holds systems that are not held out"
    lab = L.label_all(raw)
    bundle = learned.load_bundle()
    table, scored = learned.evaluate(raw, lab, bundle=bundle)
    vs = learned.compare_to_hybrid(raw, scored)
    import joblib
    joblib.dump({**bundle, "holdout": learned.evaluation_summary(table, vs, scored)},
                learned.MODEL_PATH)

    # ---- the suggester's library choice, on every dataset (none left out)
    head = raw.drop_duplicates("dataset_id").set_index("dataset_id")
    err = raw.pivot_table(index="dataset_id", columns="model_name", values="coef_error",
                          aggfunc="first").reindex(head.index)
    err = err.fillna(np.inf)                       # a failed fit gives no equations
    sugg = pd.DataFrame({
        "system": head["system"],
        "true": [f"degree {int(d)}" + (" + sin/cos" if t else "")
                 for d, t in zip(head["true_max_degree"], head["true_has_trig"])],
        "library right": (head["sg_trig"] == 1) == head["true_has_trig"].astype(bool),
        "degree right": (head["sg_degree"] == head["true_max_degree"].clip(lower=1))
                        | head["true_has_trig"].astype(bool),
        "wrong equations": err["SINDy-suggested"] >= CAP,
    })
    per_system = sugg.groupby(["system", "true"], sort=False).agg(
        datasets=("library right", "size"), library_right=("library right", "mean"),
        degree_right=("degree right", "mean"), wrong_equations=("wrong equations", "mean"))
    chose_trig = head["sg_trig"] == 1
    trig_lines = [
        f"- Chose sin/cos on {int(chose_trig.sum())} of {len(head)} datasets, "
        f"{int((chose_trig & ~head['true_has_trig'].astype(bool)).sum())} of them from "
        f"polynomial systems ({int((~head['true_has_trig'].astype(bool)).sum())} polynomial "
        "datasets in all): the stand-in failure the 2026-12-06 rule was built to stop.",
        f"- Systems that truly have sin/cos: sin/cos chosen on "
        f"{int((chose_trig & head['true_has_trig'].astype(bool)).sum())} of "
        f"{int(head['true_has_trig'].sum())} datasets.",
    ]
    methods = (err >= CAP).groupby(head["system"], sort=False).mean()
    methods.loc["ALL"] = (err >= CAP).mean()

    out = ["# Held-out validation", "",
           f"{lab['system'].nunique()} systems that are not in the zoo, {len(lab)} datasets "
           f"(same noise / length / seed grid as the training data), {len(scored)} with a "
           f"usable winner ({int(lab['nothing_works'].sum())} where no method found the "
           "equations are left out of the recommender tables, as in training).", "",
           "Nothing was tuned on these systems: the list was fixed before any method was "
           "run on it (engine/holdout.py), the classifier was trained on the zoo only "
           f"({bundle['n_systems']} systems, {bundle['n_datasets']} datasets), and the "
           "suggester's and the rules' cut-offs come from the zoo and the five demo systems.",
           "", NOTES, "## Recommenders", "", md(table, index=False), "",
           "*Wrong equations* is the share of picks with coefficient error of 1 or more "
           "(an empty model scores exactly 1); *capped* counts any error above 1 as 1.", "",
           "## The hybrid against the others", "",
           "Negative = hybrid better. Intervals resample whole systems; one that spans 0 is "
           "not a demonstrated difference.", "", md(vs, index=False), "",
           "## The suggester's library", "",
           "Every dataset, including those where nothing worked.", "", *trig_lines, "",
           md(per_system.reset_index(), floatfmt=".2f", index=False), "",
           "## Wrong equations per method and system", "",
           md(methods, floatfmt=".2f"), ""]
    REPORT.write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
