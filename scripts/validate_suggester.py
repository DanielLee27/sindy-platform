"""
Validate the rules-based library suggester (engine/suggest.py) on the
existing benchmark systems.

For every dataset the suggester sees ONLY the training split (t_train,
X_train); the suggested SINDy candidate is then scored by the normal harness
next to the two fixed registry configs SINDy-poly and SINDy-poly+trig.
Nothing is written to the results store.

    .venv\\Scripts\\python scripts/validate_suggester.py

Writes docs/suggester_validation.md and prints the same markdown.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.benchmarks import make_grid  # noqa: E402
from engine.candidates import CANDIDATES  # noqa: E402
from engine.harness import evaluate  # noqa: E402
from engine.suggest import suggested_candidate  # noqa: E402

SYSTEMS = ["Lorenz", "Lotka-Volterra", "Van der Pol", "Rossler", "Pendulum"]
NOISES = (0.0, 0.01, 0.05)
SEEDS = (0, 1, 2)
# 5000 samples is the benchmark default; 1000 is close to what the Explorer
# generates (10-20 s at dt=0.01) and exposed a cross-term bug on short Lorenz.
LENGTHS = (5000, 1000)
FIXED = ["SINDy-poly", "SINDy-poly+trig"]
METRICS = ["term_f1", "coef_error", "reconstruction_error"]


def run():
    rows = []
    datasets = make_grid(SYSTEMS, noises=NOISES, seeds=SEEDS, lengths=LENGTHS)
    for i, d in enumerate(datasets, 1):
        t0 = time.perf_counter()
        cand, sug = suggested_candidate(d.t_train, d.X_train, d.var_names)
        t_sug = time.perf_counter() - t0
        c = sug.config
        label = (f"{c['library']} d{c['degree']}"
                 f"{'' if c['include_interaction'] else ' nocross'}"
                 f" λ={c['threshold']:g} {'sfd' if c['deriv_method'] == 'smoothed_fd' else 'fd'}"
                 f"{' norm' if c['normalize'] else ''}")
        for model in [cand] + [CANDIDATES[m] for m in FIXED]:
            rec = evaluate(model, d)
            rows.append(dict(n_samples=d.spec["n_samples"], system=d.system,
                             noise=d.spec["noise"], seed=d.spec["seed"],
                             model=model.name, status=rec["status"],
                             n_terms=rec["n_terms"],
                             **{m: rec[m] for m in METRICS},
                             suggestion=label if model is cand else "",
                             suggest_seconds=t_sug if model is cand else np.nan,
                             margin_proxy=sug.diagnostics["margin_proxy"] if model is cand
                             else np.nan,
                             n_warnings=len(sug.warnings) if model is cand else np.nan))
        print(f"[{i}/{len(datasets)}] n={d.spec['n_samples']} {d.system} "
              f"noise={d.spec['noise']} "
              f"seed={d.spec['seed']}: {label} ({t_sug:.2f}s)", file=sys.stderr)
    return pd.DataFrame(rows)


def fmt(x, nd=3):
    return "—" if pd.isna(x) else f"{x:.{nd}f}"


def report(df):
    out = ["# Library suggester validation", "",
           "Rules-based suggester (`engine/suggest.py`) vs the fixed registry configs "
           "on the benchmark systems. The suggester saw only each dataset's training "
           "split; scores come from `engine.harness.evaluate` (nothing stored). "
           f"Lengths {list(LENGTHS)} samples (80% used for fitting), noise "
           f"{list(NOISES)}, seeds {list(SEEDS)} (noise-free data are one dataset). "
           "term_f1 / coef_error / reconstruction_error are means over seeds.",
           "",
           "**Read this first: this is an in-sample check, not a held-out test.** "
           "The suggester's cut-offs (noise levels, degree tolerance, trig gain, "
           "sigma_min floor) were set while looking at these same five systems, so "
           "the scores below are optimistic. They show the rules are consistent "
           "with the data they were built from; how well they generalise needs "
           "systems the rules never saw (part of the planned benchmark expansion).",
           ""]

    # what the suggester picked
    sug = df[df.model == "SINDy-suggested"]
    out += ["## What the suggester chose", "",
            "| n | system | noise | seed | suggestion | margin proxy | warnings | seconds |",
            "|---|---|---|---|---|---|---|---|"]
    for _, r in sug.iterrows():
        out.append(f"| {r.n_samples} | {r.system} | {r.noise:g} | {r.seed} | {r.suggestion} | "
                   f"{fmt(r.margin_proxy, 2)} | {int(r.n_warnings)} | "
                   f"{fmt(r.suggest_seconds, 2)} |")

    # comparison table
    g = (df.groupby(["n_samples", "system", "noise", "model"], sort=False)
         [METRICS + ["n_terms"]].mean().reset_index())
    out += ["", "## Scores (mean over seeds)", "",
            "| n | system | noise | metric | suggested | SINDy-poly | SINDy-poly+trig |",
            "|---|---|---|---|---|---|---|"]
    for (n_s, s, nz), grp in g.groupby(["n_samples", "system", "noise"], sort=False):
        by = grp.set_index("model")
        for m in METRICS:
            vals = [by.loc[n, m] if n in by.index else np.nan
                    for n in ["SINDy-suggested"] + FIXED]
            out.append(f"| {n_s} | {s} | {nz:g} | {m} | "
                       + " | ".join(fmt(v) for v in vals) + " |")

    # summary
    out += ["", "## Summary", "",
            "| n | model | mean term_f1 | exact recoveries (f1=1) | median coef_error | "
            "median recon. error |", "|---|---|---|---|---|---|"]
    for n_s in LENGTHS:
        for m in ["SINDy-suggested"] + FIXED:
            x = df[(df.model == m) & (df.n_samples == n_s)]
            out.append(f"| {n_s} | {m} | {x.term_f1.mean():.3f} | "
                       f"{(x.term_f1 == 1).sum()}/{len(x)} | "
                       f"{x.coef_error.median():.4f} | {x.reconstruction_error.median():.4f} |")

    # per-dataset losses
    piv = df.pivot_table(index=["n_samples", "system", "noise", "seed"], columns="model",
                         values="term_f1")
    best_fixed = piv[FIXED].max(axis=1)
    worse = piv[piv["SINDy-suggested"] < best_fixed - 1e-9]
    better = piv[piv["SINDy-suggested"] > best_fixed + 1e-9]
    out += [""]
    for n_s in LENGTHS:
        k = piv.index.get_level_values(0) == n_s
        b = (better.index.get_level_values(0) == n_s).sum()
        w = (worse.index.get_level_values(0) == n_s).sum()
        out.append(f"- n={n_s}: suggested beats the better fixed config on term_f1 in "
                   f"{b} dataset(s), loses in {w}, ties in {k.sum() - b - w} (of {k.sum()}).")
    out.append("")
    if len(worse):
        out += ["### Datasets where the suggester is worse (term_f1)", "",
                "| n | system | noise | seed | suggested | SINDy-poly | SINDy-poly+trig |",
                "|---|---|---|---|---|---|---|"]
        for (n_s, s, nz, sd), r in worse.iterrows():
            out.append(f"| {n_s} | {s} | {nz:g} | {sd} | {r['SINDy-suggested']:.3f} | "
                       f"{r['SINDy-poly']:.3f} | {r['SINDy-poly+trig']:.3f} |")
    out += ["", NOTES]
    return "\n".join(out) + "\n"


# Hand-written reading of the run of 2026-12-01 (re-check if the rules change).
NOTES = """## Reading the results

Where the suggester wins, and why:
- **Lotka-Volterra with noise** (f1 1.00 vs 0.69-0.83 for SINDy-poly): it picks
  degree 2, not the fixed degree 3. Degree-3 columns on a closed LV orbit are
  close to linearly dependent (normalized sigma_min 2e-5 clean, ~1e-3 noisy),
  so noise spreads weight onto spurious cubic terms.
- **Pendulum** (f1 1.00 at every noise level): poly + one harmonic at degree 1
  instead of degree 3. SINDy-poly cannot express sin(theta); SINDy-poly+trig
  (degree 3) loses a term at 5% noise because sin(theta) overlaps theta, theta^3.
- **Rossler / Lorenz at 1% noise**: a data-driven threshold and degree 2 give
  exact recovery on every seed.

Where it loses (honest failures):
- **Lorenz, 5% noise, seeds 0 and 1** (0.80/0.75 vs 0.875/0.857). Noise in the
  regressors attenuates the true -y term in dy/dt and creates spurious constant
  terms of size 0.2-0.45. The weakest true and strongest spurious coefficients
  are within ~2x of each other, so no single threshold separates them (the
  margin is gone); the suggester flags this with its "small margin" warning on
  seeds 1 and 2. The fixed config (degree 3, plain finite differences,
  lambda=0.15) lands on a slightly better side of the same knife edge; switching
  the suggestion to finite differences changes f1 by at most one term.
- **Rossler, 5% noise, seed 2** (0.83 vs 0.92). The widest gap sat ABOVE the two
  true 0.2 coefficients (a*y in dy/dt and the constant b in dz/dt): under 5%
  noise their estimates sit close to the spurious ones, and dropping them costs
  less than the 5% fit tolerance, so the adequacy check did not veto it.
  Small true coefficients near the noise level are exactly the thesis's margin
  problem; a weak-form model is the better tool there.

Short data (n=1000, 8 s of training data). This length exposed a bug, now
fixed: on short clean Lorenz the suggester dropped ALL cross terms (term F1
0.43). Its "is the library without x*y, x*z as good?" test accepted anything
within 5% of the explainable residual, and with a badly fitting degree-1
library that 5% was 0.066, while the library without cross terms left 0.05
against 1e-5 with them. The fix: library comparisons now use held-out
residuals (4-fold, 20-row blocks), adequacy also requires the residual to be
within 1.5x of the best library's, and dropping cross terms requires a
held-out fit within 2% and no more active terms. The threshold's adequacy
check also uses held-out residuals now; in-sample, the dense fit always wins
by ~p/n, which on 800 rows pushed lambda down and kept 16-20 terms on noisy
short Lorenz. With 5000 samples every result is unchanged.
- **Lorenz, n=1000, 1% noise** (0.80/0.875 vs 1.00/0.93 for SINDy-poly): the
  suggester keeps degree 2 but lands on a small lambda (0.045-0.058) with 9-10
  terms; seed 0 carries a "small margin" warning (1.5). At 5% noise it does
  better than SINDy-poly (0.92 vs 0.875).
- **Rossler, n=1000**: every config fails (f1 0.15-0.32 with noise). In 8 s
  Rossler makes about one orbit and z stays near 0 (range ~0.1), so the z
  equation is not identifiable from these data. The suggester warns ("only ~1
  oscillation", and on noisy data "no sparse model fits as well as the full
  library"), but its configuration is not meaningful. Until 2026-12-06 it
  picked poly+trig degree 1 with lambda 170-200 on the 5%-noise data (huge
  coefficients on the almost-constant z columns); the stand-in rule below now
  keeps it polynomial (degree 2, no cross terms), which is still wrong. Treat
  its output as "not enough data", not as a recommendation.
- **Pendulum, n=1000, 5% noise** (0.82 vs 0.49/0.46): better than either fixed
  config, but on two seeds lambda lands above the 0.2 damping term and drops it.

The noise estimate never exceeded 10% in this grid, so the weak-form warning
never fired here; it is covered by tests at 20% noise.

## sin/cos stand-ins (2026-12-06; not regenerated)

Found on the zoo (61 systems, 1098 datasets; `engine/zoo.py`), not on the
five systems above. Before the fix the suggester chose poly + sin/cos on 105
datasets. On the 36 from systems that really have a sine (Pendulum, Thomas)
SINDy-suggested was never wrong. On the other 69, all polynomial systems, it
gave wrong equations (coefficient error of 1 or more) on 63.

- **Cause.** On a limited range sin(v) is close to v - v^3/6, so
  c*v^3 = 6c*v - 6c*sin(v): a degree-1 library plus sin/cos can imitate a
  cubic term. Under noise the held-out fit cannot tell the two apart (noisy
  FitzHugh-Nagumo: residual 0.600 for degree 3, 0.600 for degree 1 + sin/cos),
  so the choice fell to the term count, and the smaller library (7 columns per
  equation against 10) keeps fewer spurious terms. The imitation needs large
  opposite coefficients on v and sin(v), which is what makes the coefficient
  error 2.5 and more.
- **Fix 1: refuse stand-ins.** If the sparse model on the poly + sin/cos
  library keeps sin(v) together with v itself in one equation, stay
  polynomial. A model that keeps no sin/cos term at all is refused too. No
  cut-off was tuned: the rule comes from the mechanism.
- **Fix 2: angles that wind.** sin/cos was only tried when some variable
  spanned under a full turn. That skipped the angles that keep turning (Adler,
  Josephson junction), where a polynomial fails outright. sin/cos is now
  tried on every dataset.
- **Fix 3: a polynomial that explains nothing.** sin/cos was refused when it
  needed more terms than the polynomial model, even when that model was
  empty (clean Josephson junction: 1 polynomial term explaining nothing
  against the exact 4-term sine model). When no polynomial degree is
  adequate and a sin/cos library is, sin/cos is taken.

Result, every method refitted on the whole zoo (`results/training/runs.jsonl`
before and after):

| | before | after |
|---|---|---|
| datasets where sin/cos is chosen | 105 | 53 |
| of those, polynomial systems | 69 | 2 |
| SINDy-suggested wrong on those 69 datasets | 63 | 20 |
| SINDy-suggested wrong, all 1098 datasets | 200 (18.2%) | 153 (13.9%) |
| ... 40 systems, 720 datasets (hash of the name, sha1 mod 5 < 3) | 105 (14.6%) | 74 (10.3%) |
| ... the other 21 systems, 378 datasets | 95 (25.1%) | 79 (20.9%) |
| Adler (winds): sin/cos chosen / wrong, of 18 | 0 / 5 | 14 / 0 |
| Pendulum: sin/cos chosen / wrong, of 18 | 18 / 0 | 17 / 1 |
| Thomas: sin/cos chosen / wrong, of 18 | 18 / 0 | 18 / 0 |

What this does not show:
- The two halves are reported for comparison with earlier notes, but the
  rule was written after looking at all 61 systems, so neither half is a
  blind test. The blind test is `docs/holdout_validation.md`.
- 20 of the 69 are still wrong with a polynomial library: the stand-in was
  one failure on top of others (Hindmarsh-Rose and the 4-species competition
  model fail for every method).
- **Cost.** One Pendulum dataset (10% noise, 5000 samples, seed 1) keeps a
  spurious theta next to sin(theta), is read as a stand-in and goes wrong
  (error 0.04 -> 1.34). A system that truly has sin(v) and v in one equation
  (a pendulum on a torsion spring) will be refused the same way.
- The Josephson junction is fixed only on clean data (error 0.85 -> 0.0001).
  With noise it is as bad as before (errors 0.85-1.0): its angle winds over
  hundreds of radians, the benchmark's noise is relative to that spread, and
  sin(p) is lost.
- The suggestion takes longer: 4 more libraries are fitted (median
  suggestion + fit 0.18 s -> 0.27 s in the training runs).
- A new, rare false positive. With sin/cos tried on every dataset, a noisy
  polynomial dataset now and then gets a library whose model keeps one
  sin/cos term and shows no stand-in pattern: Lu and Shimizu-Morioka in the
  zoo (1 dataset each), short Lorenz at 5% noise above (seed 1), the T system
  in the held-out set (1 dataset). Only the Shimizu-Morioka one gives wrong
  equations, and it did before.
"""


if __name__ == "__main__":
    df = run()
    md = report(df)
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "suggester_validation.md").write_text(md, encoding="utf-8")
    print(md)
