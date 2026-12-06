"""The held-out systems (engine/holdout.py) follow the zoo's rules and stay
outside the zoo."""
import numpy as np
import pytest

from engine.holdout import HOLDOUT
from engine.zoo import ZOO, make_zoo_dataset
from tests.test_zoo import KINDS, _TRIG, canonical_monomials


def test_no_overlap_with_the_zoo():
    assert not set(HOLDOUT) & set(ZOO)


@pytest.mark.parametrize("name", list(HOLDOUT))
def test_simulates_and_is_well_formed(name):
    s = HOLDOUT[name]
    assert s.kind in KINDS and s.source and s.description
    assert set(s.coefficients) == set(s.var_names)
    canon = canonical_monomials(s.var_names, max(s.max_degree, 1))
    for terms in s.coefficients.values():
        for term, c in terms.items():
            assert np.isfinite(c) and c != 0
            assert _TRIG.match(term) or term in canon, term
    d = make_zoo_dataset(name, noise=0.05, n_samples=1000, seed=1)
    assert np.isfinite(d.X).all() and np.abs(d.X_clean).max() < 1e6
    half = len(d.X_clean) // 2
    assert (d.X_clean[half:].std(axis=0) > 1e-3 * d.X_clean.std(axis=0)).all()
