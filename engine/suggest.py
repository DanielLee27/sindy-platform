"""
Rules-based SINDy library suggester: look at (t, X) and recommend a library,
derivative method and threshold, with a plain-English reason for every choice.

No ground truth, no system name, no learned model: only the observed data.
Each rule is grounded in the follow-up study (Library Conditioning, Column
Scaling, and the Limits of Sparse Recovery in SINDy, 2026) or in measurements
on this codebase; the cut-offs are module constants with their source.

How it decides (all fits are quick least-squares / STLSQ on derivative
estimates, using the Gram matrix of the column-normalized library, so the
whole thing takes well under a second on 5000 x 3 data):

  1. derivatives  measured noise -> finite differences or smoothed FD.
  2. degree       dense least-squares fit of dX/dt on polynomial libraries of
                  degree 1..4, scored on HELD-OUT rows (block cross-
                  validation). "Explainable" residual = residual at degree 1
                  minus the best residual any library reaches (the noise
                  floor). Pick the lowest degree whose residual is within
                  DEGREE_TOL of the explainable part AND within FLOOR_FACTOR
                  of the floor. Degrees whose column-normalized
                  sigma_min is below SIGMA_MIN_FLOOR are refused.
  3. trig         only if a poly+trig library is adequate AND (it needs fewer
                  active terms than poly, or fits clearly better, or no
                  polynomial is adequate at all) AND its sparse model really
                  uses a sin/cos term AND never keeps sin(v) next to v in
                  one equation (that pair is a stand-in for v^3).
  4. interactions on, unless the same degree without cross terms is adequate.
  5. threshold    STLSQ along a lambda path; among supports whose
                  per-equation residual stays within ADEQ_REL of the dense
                  fit, take the one that survives the widest range of
                  lambdas (the largest gap between kept and dropped
                  coefficients) and put lambda in the middle (log scale).
  6. normalize    only when the raw library is near the double-precision
                  limit (engine/stls.py measurements).
"""
import contextlib
import io
import math
from dataclasses import asdict, dataclass, field

import numpy as np
import pysindy as ps

from engine.features import measure_features
from pipeline.preprocess import estimate_derivatives

# ---------------------------------------------------------------- constants --

# Derivatives. SINDy-poly with plain finite differences recovers every
# polynomial benchmark exactly at 1% noise (tests/test_candidates.py), and the
# noise estimate reads 0.9-1.1% there; above 1.5% we smooth first.
NOISE_SMOOTH = 0.015
# Thesis finding (d): once scaling is handled, recovery collapses somewhere
# between 10% and 50% relative noise because derivative estimates fail.
NOISE_FLOOR_WARN = 0.10
NOISE_MILD_WARN = 0.05      # STLSQ starts losing small terms (pendulum damping)

# Degrees tried. Above 4 the libraries grow fast and on clean periodic data
# become exactly degenerate (Lotka-Volterra degree 4: sigma_min 1.5e-9).
DEGREES = (1, 2, 3, 4)
# Refuse a library whose column-normalized sigma_min is below this: some
# combination of columns is zero to 1 part in a million along the data, i.e.
# the columns are linearly dependent and coefficients are not identifiable.
# Thesis (b): sigma_min of the normalized library is the sensitive diagnostic.
# Measured: LV degree 3 = 2e-5 (recovers), LV degree 4 = 1.5e-9 (degenerate).
SIGMA_MIN_FLOOR = 1e-6
# Library comparisons use HELD-OUT residuals (summed 1-R^2 over equations).
# A library is "adequate" when BOTH
#   (a) its excess over the best library is within DEGREE_TOL of the
#       explainable residual (degree-1 residual minus that best), and
#   (b) its residual is within FLOOR_FACTOR of the best (+ ABS_TOL).
# (a) alone was too loose when degree 1 fits very badly: on short clean
# Lorenz (1000 samples) "5% of the explainable part" was 0.066, which let a
# library WITHOUT cross terms (residual 0.05, vs 1e-5 with them) through.
# (b) is the guard; it is loose enough for noisy data, where errors in the
# regressors let higher degrees buy a little real fit (Lorenz 5% noise:
# degree 2 is ~1.1-1.2x the best residual).
DEGREE_TOL = 0.05
FLOOR_FACTOR = 1.5
# Absolute slack on the summed 1-R^2 so a near-perfect degree-1 fit is
# accepted (otherwise "explainable" is ~0 and every degree looks different).
ABS_TOL = 1e-4

# Trig. sin/cos libraries are tried on every dataset. (Until 2026-12-06 only
# when some variable spanned under a full turn, which skipped exactly the
# angles that wind, e.g. Adler and the Josephson junction, where sin/cos is
# easiest to tell from a polynomial.) Variables that stay within one turn are
# still counted as a diagnostic (periodic_or_angle_vars).
ANGLE_SPAN_MAX = 2 * math.pi
# "Clearly better fit" for trig: it must remove this fraction of the
# explainable residual left by poly at the chosen degree.
TRIG_MIN_GAIN = 0.02
# "Same fit" for the fewer-terms rule: trig residual at most 2% above poly's.
TRIG_SAME_FIT = 0.02
# Dropping ALL cross terms needs strong evidence: the no-interaction library's
# held-out residual must be within 2% (+ABS_TOL) of the full one, AND its
# sparse model must not need more terms.
INTERACTION_SAME_FIT = 0.02
# One harmonic only: sin(2 theta)/cos(2 theta) overlap strongly with theta^3
# and broke recovery at 5% noise (comment above CANDIDATES).
N_FREQUENCIES = 1
# Stand-ins (docs/suggester_validation.md, "sin/cos stand-ins"): on noisy
# polynomial data the fit cannot tell sin(v) from v - v^3/6, and a degree-1
# poly+trig library has fewer columns than degree 3, so it kept fewer
# spurious terms and won on term count. SINDy-suggested then gave wrong
# equations on 63 of 69 zoo datasets where it chose sin/cos for a polynomial
# system. A sparse model that keeps sin(v) AND v in one equation is refused.

# Threshold selection. A sparse support is adequate when, for every equation,
# its 1-R^2 is within ADEQ_REL (relative) or ABS_TOL (absolute) of the dense
# fit of the same library. The widest-gap rule does the selecting; this only
# vetoes supports that lose real fit. Measured at 5% noise: errors-in-variables
# let spurious terms buy ~4% on Lorenz (so a stricter cut keeps them), while
# dropping the pendulum's damping term costs 5.5% (so a looser cut drops it).
# Dropping a strong term costs far more (Lorenz -y at 1% noise: +16%).
ADEQ_REL = 0.05
LAMBDA_GRID = 60            # log-spaced lambdas from LAMBDA_LO_REL*cmax to cmax
# Sane range: lambda is never below 0.1% of the largest coefficient. Below
# that, near-zero coefficients of the dense fit (finite-difference/noise
# artefacts) form wide but meaningless gaps (Van der Pol 1% noise: a 19-term
# support survives lambda 2e-4..1e-2, wider than the true 4-term gap if the
# grid reaches that low). True terms in the benchmarks span at most ~30x
# (Rossler 0.2 vs 5.7), far inside this range.
LAMBDA_LO_REL = 1e-3
MARGIN_WARN = 2.0           # warn if the weakest kept |coef| < 2 lambda

# Normalization (engine/stls.py, PySINDy 2.1): raw STLSQ fails at Lorenz
# degree 9 / LV degree 7 (raw cond 1.3e19 / 5.3e18), still works at Lorenz 8
# / LV 6 (5.5e16 / 1.0e16), and normalization LOSES clean LV degree 5
# (cond 6.5e13). So recommend it only past this raw condition number.
NORMALIZE_COND = 1e17

# Sampling.
MIN_SAMPLES_PER_PERIOD = 20  # central differences lose accuracy below ~20
MIN_PERIODS = 2.0
MAX_DT_CV = 0.01             # pipeline.preprocess.check_sampling uses 1%

MAX_ROWS = 3000              # subsample for speed; plenty for <= 35 columns
# Held-out residuals for comparing libraries: blocks of 20 rows (longer than
# the 11-sample smoothing window, so neighbouring derivative errors do not
# leak between folds), dealt into 4 folds.
CV_BLOCK = 20
CV_FOLDS = 4
EDGE = 5                     # drop derivative-edge samples


# ------------------------------------------------------------------ types --

@dataclass
class Choice:
    setting: str
    value: object
    reason: str
    evidence: dict = field(default_factory=dict)


@dataclass
class Suggestion:
    config: dict
    choices: list
    warnings: list
    diagnostics: dict

    def to_dict(self):
        return _json_safe(asdict(self))

    def explain(self):
        lines = [f"- {c.setting} = {c.value!r}: {c.reason}" for c in self.choices]
        lines += [f"! {w}" for w in self.warnings]
        return "\n".join(lines)


def _json_safe(o):
    if isinstance(o, dict):
        return {str(k): _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ------------------------------------------------------------- fit helpers --

class _Lib:
    """One candidate library evaluated on the data: normalized Gram + dense fit."""

    def __init__(self, X, Y, names, degree, trig=False, interaction=True):
        lib = ps.PolynomialLibrary(degree=degree, include_interaction=interaction)
        if trig:
            lib = lib + ps.FourierLibrary(n_frequencies=N_FREQUENCIES)
        lib.fit(X)
        T = np.asarray(lib.transform(X), float)
        self.degree, self.trig, self.interaction = degree, trig, interaction
        self.names = lib.get_feature_names(names)
        self.p = T.shape[1]
        norms = np.linalg.norm(T, axis=0)
        norms[norms == 0] = 1.0
        self.norms = norms
        A = T / norms
        sv = np.linalg.svd(A, compute_uv=False)
        self.sigma_min = float(sv[-1])
        self.norm_ratio = float(norms.max() / norms.min())
        self.cond_raw = float(np.linalg.cond(T))
        self.A, self.Y = A, Y
        self.G = A.T @ A          # Gram: only for the small STLSQ sub-solves
        self.B = A.T @ Y
        self.tss = ((Y - Y.mean(axis=0)) ** 2).sum(axis=0)
        self.tss[self.tss == 0] = 1.0
        coef_n = np.linalg.lstsq(A, Y, rcond=None)[0]           # (p, d)
        self.dense_coef = coef_n / norms[:, None]               # original units
        self.dense_unexpl = self._unexpl(coef_n)                # in-sample, per eq
        self.cv_unexpl = self._cv_unexpl()                      # held-out, per eq

    def _unexpl(self, coef_n):
        """Per-equation in-sample 1 - R^2, from the residual itself. (The Gram
        shortcut y'y - 2c'b + c'Gc cancels catastrophically when the fit is
        nearly exact: it made short clean Rossler look worse with MORE
        columns.)"""
        r = self.Y - self.A @ coef_n
        return (r ** 2).sum(axis=0) / self.tss

    def _cv_unexpl(self):
        """
        Per-equation 1 - R^2 of the dense fit on HELD-OUT rows: contiguous
        blocks of CV_BLOCK rows dealt round-robin into CV_FOLDS folds. Used
        to compare libraries: in-sample residuals always drop as columns are
        added (by ~p/n under noise: 35 columns on 800 rows buys ~4%), which
        made short noisy data pick degree 3-4.
        """
        n = len(self.Y)
        fold = (np.arange(n) // CV_BLOCK) % CV_FOLDS
        sse = np.zeros(self.Y.shape[1])
        for f in range(CV_FOLDS):
            te, tr = fold == f, fold != f
            if not te.any() or tr.sum() <= self.p:
                return self.dense_unexpl.copy()
            c = np.linalg.lstsq(self.A[tr], self.Y[tr], rcond=None)[0]
            sse += ((self.Y[te] - self.A[te] @ c) ** 2).sum(axis=0)
        return sse / self.tss

    def cv_support(self, mask):
        """Held-out 1-R^2 per equation of least squares restricted to `mask`
        (p, d), same folds as _cv_unexpl, so sparse and dense compare fairly:
        in-sample, the dense fit always wins by ~p/n (short data: 800 rows)."""
        n, d = self.Y.shape
        fold = (np.arange(n) // CV_BLOCK) % CV_FOLDS
        sse = np.zeros(d)
        for f in range(CV_FOLDS):
            te, tr = fold == f, fold != f
            for k in range(d):
                idx = np.flatnonzero(mask[:, k])
                pred = np.zeros(te.sum())
                if idx.size:
                    c = np.linalg.lstsq(self.A[np.ix_(tr, idx)], self.Y[tr, k],
                                        rcond=None)[0]
                    pred = self.A[np.ix_(te, idx)] @ c
                sse[k] += ((self.Y[te, k] - pred) ** 2).sum()
        return sse / self.tss

    def stlsq(self, lam, max_iter=20):
        """STLSQ, normalized solve, threshold on |coef| in ORIGINAL units."""
        p, d = self.B.shape
        coef_n = np.zeros((p, d))
        for k in range(d):
            ind = np.ones(p, bool)
            c = np.zeros(p)
            for _ in range(max_iter):
                c = np.zeros(p)
                if not ind.any():
                    break
                idx = np.flatnonzero(ind)
                c[idx] = np.linalg.lstsq(self.G[np.ix_(idx, idx)], self.B[idx, k],
                                         rcond=None)[0]
                keep = ind & (np.abs(c / self.norms) >= lam)
                if np.array_equal(keep, ind):
                    break
                ind = keep
            coef_n[:, k] = np.where(ind, c, 0.0)
        return coef_n

    def label(self):
        s = f"poly{self.degree}"
        if not self.interaction and self.degree > 1:
            s += "-nocross"
        return s + ("+trig" if self.trig else "")


def _choose_threshold(L):
    """
    Lambda in the widest gap between kept and dropped coefficients.

    Run STLSQ along a log-spaced lambda path. Consecutive lambdas giving the
    same active set form a plateau; a wide plateau (in log lambda) means a big
    jump between the smallest kept and the largest dropped coefficient. Among
    plateaus whose fit stays adequate (every equation's HELD-OUT 1-R^2
    within ADEQ_REL of the dense fit's held-out 1-R^2), take the widest and put lambda at its
    geometric centre. The grid starts at LAMBDA_LO_REL * max|coef|, so the
    first plateau's width is truncated (it can only be under-rated). The
    full library (every coefficient kept) is not a candidate: its "gap" is
    just the smallest dense coefficient over the grid floor.
    """
    cmax = float(np.abs(L.dense_coef).max()) or 1.0
    lams = np.geomspace(LAMBDA_LO_REL * cmax, cmax, LAMBDA_GRID)
    allowed = L.cv_unexpl * (1 + ADEQ_REL) + ABS_TOL
    runs = []  # [first index, last index, support, adequate]
    for i, lam in enumerate(lams):
        cn = L.stlsq(lam)
        sup = (cn != 0).tobytes()
        if runs and runs[-1][2] == sup:
            runs[-1][1] = i
            continue
        # the full library is no selection at all: never a candidate
        ok = (bool(np.any(cn)) and not bool(np.all(cn))
              and bool(np.all(L.cv_support(cn != 0) <= allowed)))
        runs.append([i, i, sup, ok])

    def edges(r):
        lo = lams[r[0]]
        hi = lams[r[1] + 1] if r[1] + 1 < len(lams) else lams[-1]
        return lo, hi

    cands = [r for r in runs if r[3]] or runs[:1]
    best = max(cands, key=lambda r: (np.log(edges(r)[1] / edges(r)[0]), r[0]))
    lam_lo, lam_hi = edges(best)
    lam = float(np.sqrt(lam_lo * lam_hi))
    cn = L.stlsq(lam)
    coef = cn / L.norms[:, None]
    kept = np.abs(coef[coef != 0])
    min_kept = float(kept.min()) if kept.size else float("nan")
    return dict(
        threshold=_round_sig(lam),
        coef=coef,
        n_active=int(np.count_nonzero(coef)),
        unexpl=L._unexpl(cn),
        min_kept=min_kept,
        margin_proxy=float(min_kept / lam) if kept.size else float("nan"),
        plateau=(float(lam_lo), float(lam_hi)),
        adequate=bool(best[3]),
    )


def _trig_use(L, coef, var_names):
    """
    How a sparse model on a poly+trig library uses its sin/cos columns:
    (variables whose sin/cos is kept, stand-ins). A stand-in is sin(v) kept
    together with v itself in one equation, as (equation, variable). On a
    limited range sin(v) = v - v^3/6 + ..., so that pair can imitate a cubic
    term: c*v^3 = 6c*v - 6c*sin(v).
    """
    names = list(L.names)
    used = [v for v in var_names
            if any(n in names and coef[names.index(n)].any()
                   for n in (f"sin(1 {v})", f"cos(1 {v})"))]
    standins = []
    for v in var_names:
        sin = f"sin(1 {v})"
        if sin in names and v in names:
            both = (coef[names.index(sin)] != 0) & (coef[names.index(v)] != 0)
            standins += [(var_names[k], v) for k in np.flatnonzero(both)]
    return used, standins


def _round_sig(x, sig=2):
    if x <= 0 or not math.isfinite(x):
        return x
    return float(f"{x:.{sig}g}")


def _derivatives(t, X, method):
    with contextlib.redirect_stdout(io.StringIO()):
        return estimate_derivatives(X, t, method=method)


# ------------------------------------------------------------------- main --

def suggest_library(t, X, var_names=None) -> Suggestion:
    t = np.asarray(t, float)
    X = np.asarray(X, float)
    n, d = X.shape
    var_names = list(var_names) if var_names is not None else [f"x{i}" for i in range(d)]
    feats = measure_features(t, X)
    choices, warnings, diag = [], [], {}
    noise = feats["noise_rel_mean"]
    diag.update(noise_rel=noise, noise_rel_max=feats["noise_rel_max"],
                samples_per_period=feats["samples_per_period"],
                n_periods=feats["n_periods"], dt_cv=feats["dt_cv"],
                scale_ratio=feats["scale_ratio"], n_samples=n, n_vars=d)

    # ---- sampling warnings
    if feats["dt_cv"] > MAX_DT_CV:
        warnings.append(
            f"Uneven time steps (dt varies by {feats['dt_cv']:.1%}). The derivative "
            "estimates assume a constant step; resample to a regular grid first.")
    spp = feats["samples_per_period"]
    if math.isfinite(spp) and spp < MIN_SAMPLES_PER_PERIOD:
        warnings.append(
            f"Only ~{spp:.0f} samples per oscillation (want >= {MIN_SAMPLES_PER_PERIOD}). "
            "Finite-difference derivatives will be inaccurate and the noise estimate "
            "may read unresolved dynamics as noise.")
    if math.isfinite(feats["n_periods"]) and feats["n_periods"] < MIN_PERIODS:
        warnings.append(
            f"The data cover only ~{feats['n_periods']:.1f} oscillations (want >= "
            f"{MIN_PERIODS:g}); the library may be fitted to a small part of the "
            "state space and fail elsewhere.")

    # ---- 1. derivatives
    method = "smoothed_fd" if noise > NOISE_SMOOTH else "finite_difference"
    if method == "smoothed_fd":
        reason = (f"Estimated noise is {noise:.1%} of the signal (above "
                  f"{NOISE_SMOOTH:.1%}); plain finite differences amplify noise, so "
                  "smooth (Savitzky-Golay) before differentiating.")
    else:
        reason = (f"Estimated noise is {noise:.1%} of the signal (at most "
                  f"{NOISE_SMOOTH:.1%}); plain finite differences are accurate enough "
                  "and recover the benchmark systems exactly at this level.")
    choices.append(Choice("deriv_method", method, reason,
                          {"noise_rel": noise, "cutoff": NOISE_SMOOTH}))
    if noise > NOISE_FLOOR_WARN:
        warnings.append(
            f"Noise is {noise:.0%} of the signal: near the floor where SINDy's "
            "derivative-based recovery collapses (between 10% and 50% in the "
            "follow-up study). Expect missing or spurious terms; a weak-form SINDy "
            "model, which avoids differentiating the data, is the better tool here.")
    elif noise > NOISE_MILD_WARN:
        warnings.append(
            f"Noise is {noise:.0%} of the signal: small terms (e.g. weak damping) "
            "may be lost below the threshold.")

    Y = _derivatives(t, X, method)
    Xf, Yf = X[EDGE:-EDGE], Y[EDGE:-EDGE]
    if len(Xf) > MAX_ROWS:
        idx = np.linspace(0, len(Xf) - 1, MAX_ROWS).astype(int)
        Xf, Yf = Xf[idx], Yf[idx]

    # ---- 2. degree
    libs = {}

    def get(degree, trig=False, interaction=True):
        key = (degree, trig, interaction)
        if key not in libs:
            libs[key] = _Lib(Xf, Yf, var_names, degree, trig, interaction)
        return libs[key]

    spans = X.max(axis=0) - X.min(axis=0)
    angle_like = [v for v, s in zip(var_names, spans) if s <= ANGLE_SPAN_MAX]
    poly = {g: get(g) for g in DEGREES}
    trig = {g: get(g, trig=True) for g in DEGREES}

    def ok_cond(L):
        return L.sigma_min >= SIGMA_MIN_FLOOR

    for g, L in poly.items():
        diag[f"sigma_min_poly{g}"] = L.sigma_min
        diag[f"cond_raw_poly{g}"] = L.cond_raw
        diag[f"unexpl_poly{g}"] = float(L.cv_unexpl.sum())
    for g, L in trig.items():
        diag[f"sigma_min_poly{g}+trig"] = L.sigma_min
        diag[f"unexpl_poly{g}+trig"] = float(L.cv_unexpl.sum())
    usable = [L for L in list(poly.values()) + list(trig.values()) if ok_cond(L)]
    refused = [g for g, L in poly.items() if not ok_cond(L)]
    if not usable:
        usable = [poly[1]]
    floor = min(float(L.cv_unexpl.sum()) for L in usable)
    base = float(poly[1].cv_unexpl.sum())
    explainable = max(base - floor, 0.0)
    diag.update(noise_floor_unexpl=floor, explainable_unexpl=explainable)

    def excess(L):
        return float(L.cv_unexpl.sum()) - floor

    def adequate(L):
        return (ok_cond(L) and excess(L) <= DEGREE_TOL * explainable + ABS_TOL
                and float(L.cv_unexpl.sum()) <= FLOOR_FACTOR * floor + ABS_TOL)

    good_poly = [g for g in DEGREES if adequate(poly[g])]
    if good_poly:
        degree = good_poly[0]
    else:  # nothing adequate: best-fitting well-conditioned degree
        cands = [g for g in DEGREES if ok_cond(poly[g])] or [1]
        degree = min(cands, key=lambda g: excess(poly[g]))
    Lp = poly[degree]
    ev = {f"unexplained_deg{g}": float(poly[g].cv_unexpl.sum()) for g in DEGREES}
    ev.update({f"sigma_min_deg{g}": poly[g].sigma_min for g in DEGREES},
              noise_floor=floor, tolerance=DEGREE_TOL)
    lower = ("Lower degrees leave clearly more unexplained "
             f"(degree {degree - 1}: {excess(poly[degree - 1]) / max(explainable, 1e-300):.0%}"
             " of the explainable part)." if degree > 1 else "")
    if good_poly:
        reason = (f"Degree {degree} polynomials already explain the derivatives down to "
                  f"the noise floor (held-out residual within "
                  f"{excess(Lp) / max(explainable, 1e-300):.1%} of the best any library "
                  f"reaches; tolerance {DEGREE_TOL:.0%}). {lower}").strip()
    else:
        reason = (f"No polynomial degree up to {DEGREES[-1]} fits as well as the best "
                  f"library tried; degree {degree} comes closest (held-out residual "
                  f"{float(Lp.cv_unexpl.sum()):.3g} vs best {floor:.3g}). The dynamics may "
                  "not be polynomial.")
    if refused:
        reason += (f" Degree(s) {refused} refused: their normalized columns are nearly "
                   f"linearly dependent (sigma_min below {SIGMA_MIN_FLOOR:g}), so "
                   "coefficients there are not identifiable.")
    choices.append(Choice("degree", degree, reason, ev))

    # ---- 3. trig
    use_trig = False
    sp_poly = _choose_threshold(Lp)
    diag.update(poly_r2=float(1 - Lp.dense_unexpl.mean()),
                poly_active_terms=sp_poly["n_active"])
    good_trig = [g for g in DEGREES if adequate(trig[g]) and g <= degree]
    tev = {"angle_like": angle_like, "spans": spans.tolist(), "poly_adequate": bool(good_poly)}
    diag.update(trig_gain=0.0, trig_vars_used=0, trig_standins=0)
    if not good_trig:
        reason = ("Adding sin/cos columns does not let a lower-or-equal degree fit as well "
                  "as the best library, so the extra columns are not justified.")
    else:
        gt = good_trig[0]
        Lt = trig[gt]
        sp_trig = _choose_threshold(Lt)
        fit_p = float(sp_poly["unexpl"].sum())
        fit_t = float(sp_trig["unexpl"].sum())
        # dense fits: independent of where each sparse threshold landed
        gain = (excess(Lp) - excess(Lt)) / max(explainable, 1e-300)
        used, standins = _trig_use(Lt, sp_trig["coef"], var_names)
        diag.update(trig_gain=gain, trig_active_terms=sp_trig["n_active"],
                    trig_vars_used=len(used), trig_standins=len(standins))
        tev.update(trig_degree=gt, active_terms_poly=sp_poly["n_active"],
                   active_terms_trig=sp_trig["n_active"],
                   unexplained_poly=fit_p, unexplained_trig=fit_t, gain=gain,
                   trig_vars_used=used, standins=standins)
        simpler = (sp_trig["n_active"] < sp_poly["n_active"]
                   and fit_t <= fit_p * (1 + TRIG_SAME_FIT) + ABS_TOL)
        better = gain >= TRIG_MIN_GAIN and sp_trig["n_active"] <= sp_poly["n_active"]
        # The polynomial's term count means nothing when no polynomial fits
        # (Josephson junction: a 1-term poly model that explains nothing
        # "beat" the exact 4-term sin model on term count).
        poly_fails = not good_poly
        counts = f"{sp_trig['n_active']} vs {sp_poly['n_active']} terms"
        if not (simpler or better or poly_fails):
            reason = (f"sin/cos columns neither reduce the number of terms ({counts}) nor "
                      f"improve the fit meaningfully (gain {gain:.1%} of the explainable "
                      f"residual, need {TRIG_MIN_GAIN:.0%}), so stay polynomial.")
        elif not used:
            reason = ("The sparse model on the poly + sin/cos library keeps no sin/cos term "
                      "at all, so the extra columns do nothing: stay polynomial.")
        elif standins:
            eq, v = standins[0]
            reason = (f"A poly + sin/cos library looks as good ({counts}), but its model "
                      f"keeps sin({v}) together with {v} itself in the {eq} equation. On a "
                      f"limited range sin({v}) is close to {v} - {v}^3/6, so that pair is a "
                      "stand-in for a cubic term, not evidence of an angle: stay polynomial.")
        else:
            use_trig = True
            why = (f"needs fewer terms ({sp_trig['n_active']} vs {sp_poly['n_active']}) "
                   "for the same fit" if simpler else
                   f"removes {gain:.0%} of the explainable residual that poly leaves"
                   if better else
                   "fits down to the noise floor, which no polynomial up to degree "
                   f"{DEGREES[-1]} does")
            reason = (f"{', '.join(used)} enters through sin/cos, like an angle: degree "
                      f"{gt} poly + one sin/cos harmonic {why}. Only ONE harmonic: "
                      "sin(2x)/cos(2x) overlap strongly with x^3 and broke recovery at 5% "
                      "noise.")
    diag["periodic_or_angle_vars"] = len(angle_like)
    if use_trig:
        degree = tev["trig_degree"]
        choices[-1] = Choice("degree", degree,
                             f"With sin/cos added, degree {degree} polynomials suffice "
                             f"(poly alone would need degree {choices[-1].value}).",
                             choices[-1].evidence)
        L = trig[degree]
    else:
        L = Lp
    choices.append(Choice("library", "poly+trig" if use_trig else "poly", reason, tev))

    # ---- 4. interaction (cross) terms
    inter = True
    if degree == 1 or d == 1:
        reason = ("Degree 1 (or one variable) has no cross terms, so this setting "
                  "changes nothing; kept on.")
        iev = {}
    else:
        Ln = get(degree, use_trig, False)
        u_n, u_i = float(Ln.cv_unexpl.sum()), float(L.cv_unexpl.sum())
        iev = {"unexplained_with": u_i, "unexplained_without": u_n,
               "columns_with": L.p, "columns_without": Ln.p}
        same_fit = ok_cond(Ln) and u_n <= u_i * (1 + INTERACTION_SAME_FIT) + ABS_TOL
        if same_fit:
            k_n = _choose_threshold(Ln)["n_active"]
            k_i = _choose_threshold(L)["n_active"]
            iev.update(active_terms_with=k_i, active_terms_without=k_n)
            same_fit = k_n <= k_i
        if same_fit:
            inter = False
            L = Ln
            reason = (f"A library without cross terms (like x*y) fits as well (held-out "
                      f"residual {u_n:.3g} vs {u_i:.3g}, within "
                      f"{INTERACTION_SAME_FIT:.0%}) with no more active terms "
                      f"({iev['active_terms_without']} vs {iev['active_terms_with']}), "
                      f"using {Ln.p} instead of {iev['columns_with']} columns, so leave "
                      "them out: fewer, better-conditioned columns.")
        else:
            reason = (f"Cross terms are kept: without them the held-out residual is "
                      f"{u_n:.3g} vs {u_i:.3g} with them"
                      + (f" ({u_n / u_i:.1f}x)" if u_i > 0 else "")
                      + ". Dropping a whole family of columns needs a fit within "
                      f"{INTERACTION_SAME_FIT:.0%} and no extra terms; coupled systems "
                      "usually need products of variables.")
    choices.append(Choice("include_interaction", inter, reason, iev))

    diag.update(library_size=L.p, sigma_min=L.sigma_min, cond_raw=L.cond_raw,
                column_norm_ratio=L.norm_ratio, use_trig=use_trig)

    # ---- 5. normalize
    normalize = L.cond_raw > NORMALIZE_COND
    nev = {"cond_raw": L.cond_raw, "sigma_min_normalized": L.sigma_min,
           "column_norm_ratio": L.norm_ratio, "cutoff_cond": NORMALIZE_COND}
    if normalize:
        reason = (f"The raw library is near the limit of double precision (condition "
                  f"number {L.cond_raw:.1e}, column norms differ {L.norm_ratio:.0e}-fold). "
                  "Normalizing the columns for the solve (threshold kept in original "
                  "units) rescued Lorenz degree 9 and Lotka-Volterra degree 7 here.")
    else:
        reason = (f"Not needed: the raw condition number ({L.cond_raw:.1e}) is far below "
                  f"where raw STLSQ fails in this pipeline (~{NORMALIZE_COND:.0e}), and "
                  "normalizing can lose recovery on clean data (Lotka-Volterra degree 5). "
                  f"Most of the conditioning number is column magnitude; the real "
                  f"collinearity measure, normalized sigma_min, is {L.sigma_min:.1e}.")
    choices.append(Choice("normalize", normalize, reason, nev))

    # ---- 6. threshold
    sp = _choose_threshold(L)
    lam = sp["threshold"]
    diag.update(threshold=lam, margin_proxy=sp["margin_proxy"],
                active_terms=sp["n_active"], min_kept_coef=sp["min_kept"],
                plateau_lo=sp["plateau"][0], plateau_hi=sp["plateau"][1],
                sparse_r2=float(1 - sp["unexpl"].mean()))
    reason = (f"Sweeping the threshold, the same {sp['n_active']} terms survive for "
              f"any value between {sp['plateau'][0]:.3g} and {sp['plateau'][1]:.3g}: the "
              "widest gap between kept and dropped coefficients among models that fit "
              f"about as well as the full library. lambda = {lam:g} sits in the middle "
              "of that gap (log scale). The weakest kept coefficient "
              f"is {sp['min_kept']:.3g}, {sp['margin_proxy']:.1f}x the threshold.")
    if not sp["adequate"]:
        reason += " (No sparse support matched the dense fit; this is a fallback.)"
        warnings.append("No sparse model fits as well as the full library: the library "
                        "may be missing the right terms, or the data are too noisy.")
    choices.append(Choice("threshold", lam, reason,
                          {"margin_proxy": sp["margin_proxy"], "min_kept": sp["min_kept"],
                           "plateau": list(sp["plateau"]), "active_terms": sp["n_active"]}))
    if math.isfinite(sp["margin_proxy"]) and sp["margin_proxy"] < MARGIN_WARN:
        warnings.append(
            f"Small margin: the weakest kept term ({sp['min_kept']:.3g}) is only "
            f"{sp['margin_proxy']:.1f}x the threshold. Recovery is a threshold "
            "phenomenon, so a little more noise could drop or add terms.")

    # ---- 7. pruning (considered)
    reason = (f"Considered dropping nearly collinear columns, but the chosen library is "
              f"well enough conditioned (normalized sigma_min {L.sigma_min:.1e} >= "
              f"{SIGMA_MIN_FLOOR:g}); the degree cap already excludes degenerate "
              "libraries, so no columns are removed.")
    choices.append(Choice("pruned_terms", [], reason, {"sigma_min": L.sigma_min}))

    config = dict(library="poly+trig" if use_trig else "poly", degree=int(degree),
                  n_frequencies=N_FREQUENCIES, threshold=lam, alpha=0.0,
                  deriv_method=method, scale=False, normalize=bool(normalize),
                  include_interaction=bool(inter))
    choices.insert(0, Choice("alpha", 0.0,
                             "No ridge penalty: on unnormalized columns it shrinks small-"
                             "norm true terms under the threshold (see CANDIDATES).", {}))
    return Suggestion(config=config, choices=choices, warnings=warnings,
                      diagnostics=_json_safe(diag))


def suggested_candidate(t, X, var_names=None, name="SINDy-suggested"):
    from engine.candidates import SindyCandidate
    s = suggest_library(t, X, var_names)
    return SindyCandidate(name, **s.config), s
