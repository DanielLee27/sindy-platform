"""
Label the training data, evaluate the classifier against the rules on
systems it never saw, save the final model and write a report.

    .venv/Scripts/python scripts/train_recommender.py
-> docs/learned_recommender.md, results/training/classifier.joblib

Retraining drops the held-out scores stored with the model; run
scripts/validate_holdout.py afterwards to put them back.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import labels as L, learned, training  # noqa: E402

RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/training/runs.jsonl")
# A custom input (e.g. a smoke test) keeps its outputs next to it.
REPORT = RAW.parent / "learned_recommender.md" if len(sys.argv) > 1 else Path("docs/learned_recommender.md")
MODEL = RAW.parent / "classifier.joblib"


def md(df, floatfmt=".3f", index=True):
    """DataFrame/Series -> Markdown table (no tabulate dependency)."""
    import pandas as pd
    if isinstance(df, pd.Series):
        df = df.to_frame()
    if index:
        df = df.reset_index()
    fmt = lambda v: format(v, floatfmt) if isinstance(v, float) else str(v)  # noqa: E731
    lines = ["| " + " | ".join(map(str, df.columns)) + " |",
             "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


DESIGN_NOTES = """\
## Changes since the design notes (2026-12-06)

The tables above come from training data rebuilt on 2026-12-06, after the
suggester stopped taking sin/cos as a stand-in for cubic terms
(docs/suggester_validation.md, "sin/cos stand-ins"). That changed
SINDy-suggested's results, every dataset's suggester measurements (the
classifier's sg_ features) and through them the rules' points. The two
sections below were written before it, on the old data: their numbers (for
example rules 8.7% and hybrid 8.8% wrong equations) no longer match the
tables. The hybrid was still chosen on these same systems, so its edge here
is optimistic; docs/holdout_validation.md scores everything on 16 systems
that none of it was built on.

## How the hybrid was chosen (design notes, 2026-12-05; not regenerated)

Explored on the out-of-system results of the first 61-system run (59 systems
with a usable winner). Numbers below are from that exploration.

- **Disagreements.** The classifier's confidence barely separates the
  datasets where it beat the rules (median 0.46) from those where the rules
  beat it (0.42), so a confidence gate has little to work with. Its large
  losses come from picking SINDy-suggested over SINDy-weak and SINDy-poly+trig
  on a few systems (Logistic: poly+trig every time at 81% confidence, errors
  15 to 62); its wins are mostly SINDy-weak over SINDy-suggested at higher noise.
- **Variants tried** (capped extra error / wrong equations): classifier alone
  0.146 / 11.2%; rules alone 0.136 / 11.0%; confidence gate (classifier if
  p >= 0.5, else rules) 0.125 / 9.5%; classifier within the rules' top 2
  0.133 / 10.8%; within the rules' "worth trying or better" set 0.122 / 9.4%;
  **within the rules' top 3 0.117 / 8.8%** (adopted; the prototype broke ties
  in the rules' ranking slightly differently, so the table above, from the
  adopted code, shows 0.119 / 8.9%).
- **Cost-aware classifiers (not adopted).** Weighting each dataset by how much
  a wrong pick costs there: 0.141 / 10.9%. Predicting each method's capped
  error with a forest and picking the smallest: 0.144 / 11.4%. Neither beat
  the plain classifier inside the rules' top 3.
- **Selection optimism.** Choosing the variant on all other systems and
  scoring it on the held-out one picks top-3 for 58 of 59 systems but scores
  0.129 / 10.0%: much of top-3's edge comes from one system (Logistic, where
  the classifier's and the rules' first choices both blow up and the hybrid
  picks SINDy-suggested). Without Logistic the hybrid still beats the rules,
  by 1.6 points of wrong equations. A real check needs systems not in the zoo.
- These notes used the rules as they were then; the tables above rescore the
  rules as they are now (see the SINDy-weak rule below).

## SINDy-weak rule (2026-12-05; not regenerated)

The rules gave SINDy-weak 0 points on clean data ("ties with derivative-based
SINDy") although it won most datasets. Rule points are recomputed from each
dataset's stored suggester measurements (exact: it reproduces all stored
points), so variants were scored without re-running fits. Systems were split
by a hash of their name: 36 design systems (548 datasets) to choose the rule,
23 check systems (381) to test it.

- **What the design half showed.** The degree the suggester picks matters
  more than noise. SINDy-weak's library is fixed at degree 3: where the data
  need degree 3 or more it went wrong on 0-5% of datasets (SINDy-suggested
  11-20%); where degree 2 suffices, 12-19% (SINDy-suggested 0-6%), even at
  high noise, where the rules gave it +3. Its high win rate on clean data is
  mostly wins by tiny margins: SINDy-suggested lands close to the best more often.
- **Variants** (rules' first choice, wrong equations; design / check):
  current 12.2% / 9.2%; +2 at degree >= 3 and -2 at degree <= 2: 12.0% on
  design, and the hybrid got worse (8.6% -> 9.5%: SINDy-weak dropped out of
  its top 3, letting worse methods in); +2 at degree >= 3 only: 11.3% / 9.2%;
  **+2 at degree >= 3, -1 at >= 5% noise when degree <= 2: 10.0% / 6.8%**
  (adopted). A +1 on all clean data changed no pick and was dropped. The
  hybrid's picks are unchanged by the adopted rule in both halves.
- **Check half, adopted vs current** (system bootstrap): wrong equations
  -2.4 points [-5.4, 0.0]; capped extra error -0.027 [-0.057, -0.003]; first
  choices changed on 53 datasets in 17 of 23 systems.
- **Costs.** The rules name the exact winner less often (check half 36% ->
  32%): SINDy-weak often wins by tiny margins where SINDy-suggested is also
  right. On noisy Lorenz and Rossler (degree 2) SINDy-weak is better and no
  longer the rules' first choice, but it stays in their top 3, where the
  hybrid still picks it. Caveat: the final form was settled after a first
  look at the check half (the -1 part's check numbers had not been seen).
"""


def main():
    raw = training.load(RAW)
    lab = L.label_all(raw)
    rows = learned.training_rows(lab)
    table, scored = learned.evaluate(raw, lab)
    vs = learned.compare_to_hybrid(raw, scored)
    dis = learned.disagreements(raw, scored)
    # the scores travel with the model, so the Explorer quotes the right numbers
    bundle = learned.fit_final(lab, MODEL,
                               evaluation=learned.evaluation_summary(table, vs, rows))
    imp = learned.importances(bundle).head(12)

    out = ["# Learned recommender: first results", "",
           f"{lab['system'].nunique()} systems, {len(lab)} datasets, "
           f"{len(rows)} with a usable winner "
           f"({int(lab['nothing_works'].sum())} where no method found the equations were left out).",
           "", "Win rule (engine/labels.py): smallest coefficient error; a method within "
           f"max({L.ABS_TOL}, {L.REL_TOL:.0%} of best) that is {L.SPEEDUP:g}x and "
           f"{L.MIN_SECONDS:g} s faster takes the win.", "",
           "## Who wins", "", md(rows["winner"].value_counts()), "",
           "## Classifier vs rules vs hybrid (classifier scored on systems it never saw)", "",
           md(table, index=False), "",
           "*Capped extra coef error* counts any coefficient error above 1 as 1 (an "
           "empty model scores exactly 1, so beyond that the equations are no better "
           "than none); *wrong equations* is the share of picks with error of 1 or more. "
           "The uncapped mean is decided by a few blow-ups (errors of 100+).", "",
           "## The hybrid against the others", "",
           "Negative = hybrid better. Intervals resample whole systems; one that spans 0 "
           "is not a demonstrated difference.", "",
           md(vs, index=False), "",
           DESIGN_NOTES,
           "## Where they disagree", "",
           md(dis["better"].value_counts()), "",
           md(dis.head(40), index=False), "",
           "## Most used features (final model)", "", md(imp), ""]
    REPORT.write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out[:20]))
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
