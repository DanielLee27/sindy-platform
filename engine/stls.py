"""
STLSQ with L2-normalized library columns and the threshold in ORIGINAL units.

This is the "l2/original" arm of the follow-up study (Library Conditioning,
Column Scaling, and the Limits of Sparse Recovery in SINDy, 2026):

  * Library columns can differ in norm by many orders of magnitude (the
    constant vs z^6 on Lorenz). numpy's lstsq drops singular directions below
    rcond * sigma_max, so one huge column makes it throw away directions the
    true model needs. Normalizing the columns before the solve removes that.
    On Lorenz this took degree-7 recovery from 0% to ~90%.
  * The threshold must still be compared against coefficients in the units of
    the data. Thresholding the normalized coefficients ("l2/scaled") looks
    scale-invariant but collapses to 0% recovery at any nonzero noise.

How much it matters HERE (measured 2026-12-01, PySINDy 2.1): PySINDy's STLSQ
solves with a ridge solver, not lstsq with rcond, so most of the thesis's raw
failure does not occur in this pipeline. Clean data: raw fails from Lorenz
degree 9 and Lotka-Volterra degree 7, where this recovers; but this fails clean
Lotka-Volterra at degree 5 (an exact-degeneracy knife edge) where raw recovers.
With 0.1-1% noise both give identical supports at every degree tried (3-9).
So it is a tool for large libraries, chosen by the suggester, not a default.

PySINDy's own STLSQ(normalize_columns=True) thresholds the normalized
coefficients, i.e. the l2/scaled trap, so it is not used here. This class keeps
PySINDy's normalization, unbiasing and rescaling (all of which happen on the
normalized matrix) and only changes what the threshold is compared against.
"""
import numpy as np
import pysindy as ps


class NormalizedSTLSQ(ps.STLSQ):
    """Drop-in STLSQ: normalize columns, threshold |coef| in original units."""

    def __init__(self, threshold=0.1, alpha=0.0, max_iter=20, **kw):
        kw.pop("normalize_columns", None)
        super().__init__(threshold=threshold, alpha=alpha, max_iter=max_iter,
                         normalize_columns=True, **kw)

    def _reduce(self, x, y):
        # x arrives normalized; Theta_ is the raw library, so its column norms
        # convert a normalized coefficient back to data units: c_orig = c / norm.
        norms = np.linalg.norm(np.asarray(self.Theta_), axis=0)
        norms[norms == 0] = 1.0
        n_targets, n_feat = y.shape[1], x.shape[1]
        coef = np.zeros((n_targets, n_feat))

        for k in range(n_targets):
            ind = np.ones(n_feat, dtype=bool)
            c = np.zeros(n_feat)
            for _ in range(self.max_iter):
                c = np.zeros(n_feat)
                if not ind.any():
                    break
                c[ind] = self._solve(x[:, ind], y[:, k])
                keep = ind & (np.abs(c / norms) >= self.threshold)
                if np.array_equal(keep, ind):
                    break
                ind = keep
            else:
                c = np.zeros(n_feat)
                if ind.any():
                    c[ind] = self._solve(x[:, ind], y[:, k])
            coef[k] = np.where(ind, c, 0.0)

        self.coef_ = coef
        self.ind_ = coef != 0
        self.history_.append(coef)

    def _solve(self, A, b):
        """Least squares on the active normalized columns (ridge if alpha > 0)."""
        if self.alpha > 0:
            n = A.shape[1]
            return np.linalg.solve(A.T @ A + self.alpha * np.eye(n), A.T @ b)
        return np.linalg.lstsq(A, b, rcond=None)[0]
