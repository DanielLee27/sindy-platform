"""
Label the training data, evaluate the classifier against the rules on
systems it never saw, save the final model and write a report.

    .venv/Scripts/python scripts/train_recommender.py
-> docs/learned_recommender.md, results/training/classifier.joblib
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


def main():
    raw = training.load(RAW)
    lab = L.label_all(raw)
    rows = learned.training_rows(lab)
    table, scored = learned.evaluate(raw, lab)
    dis = learned.disagreements(raw, scored)
    bundle = learned.fit_final(lab, MODEL)
    imp = learned.importances(bundle).head(12)

    out = ["# Learned recommender: first results", "",
           f"{lab['system'].nunique()} systems, {len(lab)} datasets, "
           f"{len(rows)} with a usable winner "
           f"({int(lab['nothing_works'].sum())} where no method found the equations were left out).",
           "", "Win rule (engine/labels.py): smallest coefficient error; a method within "
           f"max({L.ABS_TOL}, {L.REL_TOL:.0%} of best) that is {L.SPEEDUP:g}x and "
           f"{L.MIN_SECONDS:g} s faster takes the win.", "",
           "## Who wins", "", md(rows["winner"].value_counts()), "",
           "## Classifier vs rules (classifier scored on systems it never saw)", "",
           md(table, index=False), "",
           "## Where they disagree", "",
           md(dis["better"].value_counts()), "",
           md(dis.head(40), index=False), "",
           "## Most used features (final model)", "", md(imp), ""]
    REPORT.write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out[:20]))
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
