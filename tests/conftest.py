"""Shared fixtures."""
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def small_bundle():
    """A classifier trained on two real datasets, so code that asks the learned
    recommender is tested without the (gitignored) model file that
    scripts/train_recommender.py writes. Returns (datasets, bundle)."""
    from engine import learned
    from engine.benchmarks import make_dataset
    from engine.training import dataset_features
    ds = [make_dataset("Lorenz", noise=0.0, n_samples=1000),
          make_dataset("Van der Pol", noise=0.05, n_samples=1000)]
    rows = [{"system": d.system, "winner": w, "nothing_works": False, **dataset_features(d)}
            for d, w in zip(ds, ["SINDy-poly", "SINDy-weak"])]
    lab = pd.DataFrame(rows + rows)  # two rows per class
    return ds, learned.fit_final(lab)
