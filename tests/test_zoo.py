"""
Checks for every system in the zoo (engine/zoo.py): it simulates cleanly and
keeps moving, its term names are canonical PySINDy names, plain SINDy recovers
its structure from clean data, and noisy datasets can be built.
"""
import re
import warnings

import numpy as np
import pysindy as ps
import pytest

from engine.metrics import structure_recovery
from engine.zoo import ZOO, make_zoo_dataset

_TRIG = re.compile(r"^(sin|cos)\((\d+) (\w+)\)$")
KINDS = {"chaotic", "limit cycle", "damped", "conservative", "linear", "growth"}

# Correct systems that plain STLSQ + finite differences cannot recover on
# clean data. Kept in the zoo on purpose: they are hard cases for the
# recommender.
XFAIL_RECOVERY = {
    "Hindmarsh-Rose": "slow variable z spans a narrow band, so 1, z, z^2, z^3 are "
                      "nearly collinear in the x/y equations (ill-conditioned library)",
    "Oregonator": "very stiff relaxation spikes and coefficients spanning 1e-4..77; "
                  "finite differences on the spikes swamp the small terms",
}


def _params():
    out = []
    for name in ZOO:
        marks = []
        if name in XFAIL_RECOVERY:
            marks.append(pytest.mark.xfail(reason=XFAIL_RECOVERY[name], strict=False))
        out.append(pytest.param(name, marks=marks, id=name))
    return out


def canonical_monomials(var_names, degree):
    """PySINDy's own names for every monomial up to `degree`."""
    X = np.random.default_rng(0).normal(size=(10, len(var_names)))
    lib = ps.PolynomialLibrary(degree=degree).fit(X)
    return set(lib.get_feature_names(list(var_names)))


def max_frequency(system):
    return max((int(m[2]) for terms in system.coefficients.values() for t in terms
                if (m := _TRIG.match(t))), default=0)


@pytest.mark.parametrize("name", list(ZOO))
def test_simulates_bounded_and_moving(name):
    s = ZOO[name]
    assert s.kind in KINDS
    assert s.source and s.description
    t, X = s.simulate()
    assert X.shape == (s.n_samples, len(s.var_names))
    assert np.isfinite(X).all()
    assert np.abs(X).max() < 1e6
    half = len(X) // 2
    whole = np.maximum(X.std(axis=0), 1e-6)
    assert (X[half:].std(axis=0) > 1e-3 * whole).all(), "trajectory stalls"


@pytest.mark.parametrize("name", list(ZOO))
def test_term_names_canonical(name):
    s = ZOO[name]
    assert set(s.coefficients) == set(s.var_names)
    canon = canonical_monomials(s.var_names, max(s.max_degree, 1))
    for var, terms in s.coefficients.items():
        assert terms, f"{var} has no terms"
        for term, c in terms.items():
            assert np.isfinite(c) and c != 0, (var, term)
            m = _TRIG.match(term)
            if m:
                assert m[3] in s.var_names, term
            else:
                assert term in canon, f"{term!r} is not a canonical PySINDy name"
                assert all(f.partition("^")[0] in s.var_names
                           for f in term.split() if term != "1")


@pytest.mark.parametrize("name", _params())
def test_clean_recovery(name):
    s = ZOO[name]
    ds = make_zoo_dataset(name)
    smallest = min(abs(c) for terms in s.coefficients.values() for c in terms.values())
    threshold = min(0.5 * smallest, 0.1)

    lib = ps.PolynomialLibrary(degree=max(s.max_degree, 1))
    if s.has_trig:
        lib = ps.ConcatLibrary([lib, ps.FourierLibrary(n_frequencies=max_frequency(s))])
    model = ps.SINDy(optimizer=ps.STLSQ(threshold=threshold, alpha=0),
                     feature_library=lib, differentiation_method=ps.FiniteDifference())
    n = ds.split
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(ds.X[:n], t=ds.t[:n], feature_names=list(s.var_names))

    C, names = model.coefficients(), model.get_feature_names()
    recovered = {v: {names[j]: float(C[i, j]) for j in np.flatnonzero(C[i])}
                 for i, v in enumerate(s.var_names)}
    score = structure_recovery(recovered, ds.true_coefficients)
    assert score["term_f1"] >= 0.9, score


@pytest.mark.parametrize("name", list(ZOO))
def test_noisy_dataset(name):
    ds = make_zoo_dataset(name, noise=0.05, seed=1)
    assert np.isfinite(ds.X).all()
    assert ds.features
    assert not np.allclose(ds.X, ds.X_clean)
