"""NormalizedSTLSQ: the l2/original arm from the follow-up study."""
import numpy as np
import pysindy as ps
import pytest

from engine.stls import NormalizedSTLSQ


def _fit(X, t, opt, degree):
    m = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=degree), optimizer=opt)
    m.fit(X, t=t, feature_names=["x", "y", "z"])
    names = m.get_feature_names()
    return {(i, names[j]) for i, j in zip(*np.nonzero(m.coefficients()))}


TRUE = {(0, "x"), (0, "y"), (1, "x"), (1, "y"), (1, "x z"), (2, "z"), (2, "x y")}


@pytest.fixture(scope="module")
def lorenz():
    from scipy.integrate import solve_ivp
    f = lambda _, s: [10 * (s[1] - s[0]), s[0] * (28 - s[2]) - s[1], s[0] * s[1] - 8 / 3 * s[2]]  # noqa: E731
    t = np.arange(0, 10, 0.002)
    sol = solve_ivp(f, (0, 10), [-8, 8, 27], t_eval=t, rtol=1e-10, atol=1e-10)
    return t, sol.y.T


def test_recovers_lorenz_at_low_degree(lorenz):
    t, X = lorenz
    assert _fit(X, t, NormalizedSTLSQ(threshold=0.1), 2) == TRUE


def test_rescues_very_high_degree_where_plain_stlsq_fails(lorenz):
    """Thesis 4.5, as it shows up with PySINDy 2.1: its STLSQ uses a ridge
    solver, not lstsq with rcond, so the raw failure starts later than in the
    thesis (degree 9 here, not 6). Under noise both solvers agree."""
    t, X = lorenz
    assert _fit(X, t, NormalizedSTLSQ(threshold=0.1), 9) == TRUE
    assert _fit(X, t, ps.STLSQ(threshold=0.1, alpha=0.0), 9) != TRUE


def test_threshold_is_in_original_units():
    """A coefficient of 0.05 survives threshold 0.04 and is cut at 0.06, even
    though its column is 10^4 times larger than the other one. Thresholding
    the normalized coefficient (~500) would keep it at any threshold."""
    rng = np.random.default_rng(0)
    A = np.column_stack([rng.normal(size=500) * 1e4, rng.normal(size=500)])
    y = 0.05 * A[:, 0] + 2.0 * A[:, 1]
    for thr, kept in [(0.04, True), (0.06, False)]:
        opt = NormalizedSTLSQ(threshold=thr)
        opt.fit(A, y)
        assert (opt.coef_[0, 0] != 0) == kept
        if kept:
            assert abs(opt.coef_[0, 0] - 0.05) < 1e-9 and abs(opt.coef_[0, 1] - 2.0) < 1e-6
