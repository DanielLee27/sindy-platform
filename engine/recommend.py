"""
Rules-based model recommender: which method should you try on this data, and why?

recommend(t, X, var_names) runs the library suggester (engine/suggest.py),
reads its measurements (noise, sampling, how well the best library can explain
the derivatives, how close the weakest term sits to the threshold, whether a
variable looks like an angle) and ranks every registered method with plain
reasons for and against it. Nothing is learned: each rule below encodes what
we measured about when a method works, and says where that came from.

The rules always give their reasons and never decide silently. The learned
recommender (engine/learned.py) and the hybrid pick (engine/hybrid.py) are
shown NEXT TO these rules, not instead of them; the hybrid chooses among
these rules' top 3, so a rule change moves it too.

Sources for the rules:
  * the CANDIDATES comments in engine/candidates.py (measured on the five
    benchmark systems at 0/1/5% noise, 3 seeds),
  * docs/suggester_validation.md (suggested library vs the fixed configs),
  * the follow-up study's noise-floor finding (recovery collapses between 10%
    and 50% relative noise once scaling is handled),
  * the recorded runs on the front page (PySR is erratic under noise: perfect
    on clean Lotka-Volterra, 0 term F1 once any noise is added),
  * the learned recommender's training zoo (61 systems; the SINDy-weak rule's
    degree terms, docs/learned_recommender.md).
"""
from dataclasses import asdict, dataclass, field

from engine.suggest import Suggestion, suggest_library

# ---------------------------------------------------------------- constants --

NOISE_LOW = 0.01        # at or below: finite differences are fine (SINDy-poly exact at 1%)
NOISE_MID = 0.05        # weak form starts to win clearly (CANDIDATES: Lorenz/Rossler at 5%)
NOISE_HIGH = 0.10       # near the floor where derivative-based recovery collapses (thesis)
MARGIN_TIGHT = 2.0      # weakest kept term within 2x of the threshold: support is fragile
SHORT_PERIODS = 3       # fewer oscillations than this: little data to separate terms
SHORT_SAMPLES = 1000
# Fewer oscillations than this and no method can be trusted: Rossler sampled
# for ~1 orbit fails for every config (term F1 0.15-0.32 with noise), and the
# suggester's own config is meaningless there (docs/suggester_validation.md).
TOO_FEW_PERIODS = 1.5
# Best library leaves more than this fraction of the derivative variance
# unexplained (mean over variables) although the data look clean: the true
# terms are probably not in any SINDy library we offer (e.g. rational terms).
MISFIT_UNEXPLAINED = 0.05
# ...but only on near-noise-free data: finite differences turn even 1% noise
# into a large unexplained share (Lotka-Volterra at 0.9% noise: 26%), so on
# noisy data a misfit cannot be told apart from noise.
MISFIT_MAX_NOISE = 0.002
SIGMA_MIN_FRAGILE = 1e-4  # weak form lost on Lotka-Volterra, whose library is near-degenerate

# SINDy-weak against SINDy-suggested on the learned recommender's training zoo
# (59 systems, 929 datasets; docs/learned_recommender.md, "SINDy-weak rule"),
# split by the degree the suggester picks. "Wrong" = coefficient error >= 1.
# The rule (+2 when degree >= 3, -1 at >= 5% noise when degree <= 2) was
# chosen on half of the systems and checked on the other half.
WEAK_CUBIC_WRONG, WEAK_CUBIC_SUGGESTED_WRONG = "2%", "10%"              # degree >= 3: 192 datasets, 21 systems
WEAK_LOW_DEGREE_WRONG, WEAK_LOW_DEGREE_SUGGESTED_WRONG = "15%", "3%"    # degree <= 2: 652 datasets, 45 systems
WEAK_CLEAN_CLOSE, WEAK_CLEAN_SUGGESTED_CLOSE = "73%", "90%"             # <= 1% noise: within the win tolerance

# verdict cut-offs on the summed points
RECOMMENDED = 3
WORTH_TRYING = 1


@dataclass
class Pick:
    model: str
    verdict: str              # 'recommended' | 'worth trying' | 'not recommended' | 'not enough data' | 'unavailable'
    points: int
    reasons_for: list = field(default_factory=list)
    reasons_against: list = field(default_factory=list)
    config: dict = None       # only for SINDy-suggested: the library to use


@dataclass
class Recommendation:
    picks: list               # best first
    summary: str
    suggestion: dict          # Suggestion.to_dict()

    def to_dict(self):
        return {"picks": [asdict(p) for p in self.picks], "summary": self.summary,
                "suggestion": self.suggestion}

    def explain(self):
        lines = [self.summary, ""]
        for p in self.picks:
            lines.append(f"{p.model}: {p.verdict} ({p.points:+d})")
            lines += [f"  + {r}" for r in p.reasons_for]
            lines += [f"  - {r}" for r in p.reasons_against]
        return "\n".join(lines)


def _facts(s: Suggestion):
    d = s.diagnostics
    n_vars = max(int(d.get("n_vars", 1)), 1)
    return {
        "noise": float(d.get("noise_rel", 0.0)),
        "n_samples": int(d.get("n_samples", 0)),
        "n_periods": float(d.get("n_periods", float("inf"))),
        "uneven": float(d.get("dt_cv", 0.0)) > 0.01,
        "margin": float(d.get("margin_proxy", float("inf"))),
        "trig": bool(s.config.get("library") == "poly+trig"),
        "degree": int(s.config.get("degree", 3)),
        "sigma_min": float(d.get("sigma_min", 1.0)),
        "misfit": float(d.get("noise_floor_unexpl", 0.0)) / n_vars,
    }


def _rules(name, f, suggestion):
    """Points and reasons for one method. Unknown methods get a neutral entry."""
    pro, con, pts = [], [], 0
    noise, clean = f["noise"], f["noise"] <= NOISE_LOW
    short = f["n_periods"] < SHORT_PERIODS or f["n_samples"] < SHORT_SAMPLES

    if name == "SINDy-suggested":
        pts += 3
        pro.append("Library, threshold and derivative method chosen for this data, each "
                   "with a reason (see the suggestion). On the benchmark systems it found the "
                   "exact terms on 29 of 35 datasets vs 18 for fixed SINDy-poly (an "
                   "in-sample check: its rules were tuned on those systems).")
        if noise >= NOISE_HIGH:
            pts -= 2
            con.append(f"Estimated noise {noise:.0%} is near the level where derivative-based "
                       "fits collapse (10-50%); it still differentiates the data.")
        elif noise >= NOISE_MID:
            pts -= 1
            con.append(f"At {noise:.0%} noise small terms can be lost even with smoothing.")
        if f["margin"] < MARGIN_TIGHT:
            pts -= 1
            con.append(f"Its weakest kept term is only {f['margin']:.1f}x the threshold, so "
                       "the chosen terms are fragile.")

    elif name == "SINDy-poly":
        pts += 1
        pro.append("The fixed reference (degree-3 polynomials): the same settings on every "
                   "dataset, so its scores compare across runs.")
        if f["trig"]:
            pts -= 2
            con.append("The data look like they need a sine/cosine term, which a polynomial "
                       "library can only approximate.")
        if f["degree"] < 3 and f["sigma_min"] < SIGMA_MIN_FRAGILE * 10:
            pts -= 1
            con.append("Degree 3 is more than the data need and its extra columns are nearly "
                       "collinear here (this is why it misses Lotka-Volterra terms at 1-5% noise).")
        if noise > NOISE_LOW:
            pts -= 1
            con.append("Uses plain finite differences, which amplify noise.")

    elif name == "SINDy-poly+trig":
        if f["trig"]:
            pts += 2
            pro.append("A variable behaves like an angle and the suggester found sin/cos terms "
                       "help; this fixed version is the comparable reference for that case.")
        else:
            pts -= 1
            con.append("No sign that sin/cos terms are needed; the extra columns only add "
                       "ways to fit noise (lowest mean term F1 of the fixed configs in validation).")

    elif name == "SINDy-trig":
        pts -= 2
        con.append("Sines and cosines only: it cannot express polynomial terms, so it scores "
                   "near zero on every benchmark except the pendulum. Keep it as a contrast.")

    elif name == "SINDy-weak":
        # Its library is fixed at degree 3 (engine/candidates_extra.py), so how
        # well it fits depends on the degree the data need (suggester's choice)
        # more than on noise; measured on the training zoo, see WEAK_* above.
        cubic = not f["trig"] and f["degree"] >= 3
        low_degree = not f["trig"] and f["degree"] <= 2
        if noise >= NOISE_MID:
            pts += 3
            pro.append(f"Estimated noise is {noise:.0%}. Weak form never differentiates the data, "
                       "and at 5% noise it found terms better than SINDy-poly on Lorenz and "
                       "Rossler with 3-6x lower coefficient error.")
        elif noise > NOISE_LOW:
            pts += 1
            pro.append(f"Some noise ({noise:.1%}); weak form is the noise-robust option.")
        elif not cubic:
            con.append("On clean data SINDy-suggested landed close to the best fit more often "
                       f"({WEAK_CLEAN_SUGGESTED_CLOSE} vs {WEAK_CLEAN_CLOSE} of clean training "
                       "datasets) and is faster.")
        if cubic:
            pts += 2
            pro.append(f"The suggester chose degree {f['degree']} for this data, which weak form's "
                       "fixed degree-3 library covers: where the suggester chose degree 3 or more "
                       f"in the training data, weak form gave wrong equations on {WEAK_CUBIC_WRONG} "
                       f"of datasets vs {WEAK_CUBIC_SUGGESTED_WRONG} for SINDy-suggested.")
        elif low_degree:
            if noise >= NOISE_MID:
                pts -= 1
            con.append(f"The suggester finds degree {f['degree']} enough, but weak form always "
                       "uses degree 3: where the suggester chose degree 2 or less in the training "
                       f"data, weak form's extra columns gave wrong equations on {WEAK_LOW_DEGREE_WRONG} "
                       f"of datasets vs {WEAK_LOW_DEGREE_SUGGESTED_WRONG} for SINDy-suggested.")
        if f["uneven"]:
            pts += 1
            pro.append("Sampling is uneven; integrals cope with that better than finite differences.")
        if f["sigma_min"] < SIGMA_MIN_FRAGILE:
            pts -= 2
            con.append("The library is nearly degenerate on this data; on such data "
                       "(Lotka-Volterra) weak form lost terms that SINDy-poly kept.")

    elif name == "SINDy-ensemble":
        if f["margin"] < MARGIN_TIGHT or short or noise > NOISE_LOW:
            pts += 2
            why = ("the weakest term sits close to the threshold" if f["margin"] < MARGIN_TIGHT
                   else "the data are short" if short else f"there is {noise:.0%} noise")
            pro.append(f"Here {why}, so it is worth knowing how sure the model is: it reports "
                       "how often each term was chosen across 40 resampled fits.")
        else:
            con.append("Clean, well-separated terms: its uncertainty estimates will all read "
                       "~100%, at 40x the fitting work.")
        con.append("Its chosen terms match SINDy-poly's on average; the confidence, not "
                   "accuracy, is what it adds.")

    elif name == "PySR":
        if f["misfit"] > MISFIT_UNEXPLAINED and noise <= MISFIT_MAX_NOISE:
            pts += 3
            pro.append(f"Even the best SINDy library leaves {f['misfit']:.0%} of the rate of "
                       "change unexplained on clean data, so the true terms are probably not in "
                       "any library offered. PySR searches over expressions instead of a fixed menu.")
        elif noise <= MISFIT_MAX_NOISE:
            con.append("A SINDy library already explains the data, and PySR's search is slower "
                       "and less repeatable.")
        else:
            con.append("With this much noise we cannot tell whether a SINDy library is missing "
                       "terms, so there is no positive reason to reach for PySR.")
        if not clean:
            pts -= 2
            con.append("Erratic under noise in the recorded runs (Lotka-Volterra: right terms "
                       "on clean data, none at 1% noise).")
        con.append("Slow: about a minute per variable.")

    else:
        con.append("No rule for this method yet.")

    if f["uneven"] and name.startswith("SINDy") and name != "SINDy-weak":
        con.append("Sampling is uneven, and finite differences assume equal steps.")
    return pts, pro, con


def _verdict(points):
    if points >= RECOMMENDED:
        return "recommended"
    if points >= WORTH_TRYING:
        return "worth trying"
    return "not recommended"


def method_order(available=None):
    """The order methods are scored in. Ranking is a stable sort by points, so
    methods with equal points stay in this order (engine.hybrid relies on it)."""
    from engine.candidates import CANDIDATES
    names = list(available or dict.fromkeys(["SINDy-suggested", *CANDIDATES]))
    if "PySR" not in names and available is None:
        names.append("PySR")
    return names


def recommend(t, X, var_names=None, available=None) -> Recommendation:
    """
    Rank methods for (t, X). `available` defaults to the registered
    candidates plus 'SINDy-suggested'; a name that is not installed (PySR)
    is listed as unavailable with the reason.
    """
    from engine.candidates import pysr_available

    s = suggest_library(t, X, var_names)
    f = _facts(s)
    names = method_order(available)

    picks = []
    for name in names:
        if name == "PySR" and not pysr_available():
            picks.append(Pick(name, "unavailable", -99, [],
                              ["Not installed (pip install -r requirements-pysr.txt)."]))
            continue
        pts, pro, con = _rules(name, f, s)
        picks.append(Pick(name, _verdict(pts), pts, pro, con,
                          config=dict(s.config) if name == "SINDy-suggested" else None))

    picks.sort(key=lambda p: -p.points)
    facts = (f"Estimated noise {f['noise']:.1%}, {f['n_samples']} samples"
             + (", uneven sampling" if f["uneven"] else "") + ".")
    if f["n_periods"] < TOO_FEW_PERIODS:
        # rank as usual, but no method gets a recommendation on this data
        for p in picks:
            if p.verdict in ("recommended", "worth trying"):
                p.verdict = "not enough data"
            if p.verdict != "unavailable":
                p.reasons_against.insert(0, f"The data cover only ~{f['n_periods']:.1f} "
                                         "oscillations; no method can separate the terms reliably.")
        summary = ("Not enough data to recommend a method: record a longer stretch "
                   f"(at least a few oscillations). {facts}")
        if s.warnings:
            summary += " Warnings: " + " ".join(s.warnings)
        return Recommendation(picks=picks, summary=summary, suggestion=s.to_dict())
    top = [p.model for p in picks if p.verdict == "recommended"] or [picks[0].model]
    summary = f"Try {', then '.join(top[:2])} first. {facts}"
    if s.warnings:
        summary += " Warnings: " + " ".join(s.warnings)
    return Recommendation(picks=picks, summary=summary, suggestion=s.to_dict())
