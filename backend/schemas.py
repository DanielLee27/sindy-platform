"""Request bodies and display metadata for the API."""
from pydantic import BaseModel, Field

from engine.harness import TABLE_METRICS

NOISE_CHOICES = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1]


class ComparisonRequest(BaseModel):
    """One benchmark dataset setting x a set of models. Several seeds give
    independent noise draws; the summary reports the median over them."""
    system: str
    models: list[str] = Field(min_length=1)
    noise: float = Field(0.0, ge=0.0, le=0.5)
    seeds: int = Field(1, ge=1, le=10)
    dt: float = Field(0.01, gt=0.0, le=0.1)
    n_samples: int = Field(5000, ge=500, le=20000)


# Labels and explanations for the score axes (the direction comes from the
# engine's TABLE_METRICS, so "which way is better" is defined in one place).
_METRIC_TEXT = {
    "reconstruction_error": ("Reconstruction error", True,
                             "Relative error of the learned vector field dx/dt against the true "
                             "one, at clean training states. Immune to chaotic divergence."),
    "forecast_nrmse": ("Forecast NRMSE", True,
                       "Normalised RMS error of a simulation over the held-out window. "
                       "Blank if the simulation diverged."),
    "valid_time": ("Valid time (s)", False,
                   "How long the forecast stays within 0.5 normalised error of the truth."),
    "n_terms": ("Terms", False, "Total nonzero terms over all equations (sparsity)."),
    "stability": ("Stability", False,
                  "Runs whose model stayed bounded over a long simulation, out of all runs."),
    "fit_seconds": ("Fit time (s)", True, "Wall-clock fitting time (runtime)."),
    "interpretability": ("Interpretability", False,
                         "Fixed rule: parsimonious (≤4 terms per equation), complex, "
                         "or black-box."),
    "term_f1": ("Term F1", False,
                "Overlap of recovered and true terms: 1 = exactly the right terms. "
                "Blank for models without named terms."),
}


def metric_meta():
    return [{"key": k, "label": _METRIC_TEXT[k][0], "direction": d, "log": _METRIC_TEXT[k][1],
             "description": _METRIC_TEXT[k][2]}
            for k, d in TABLE_METRICS.items()]


# Extra axes plotted in the run history (not columns of the comparison table)
_EXTRA_TEXT = {
    "coef_error": ("Coefficient error", "lower", True,
                   "Relative error of the coefficients over the union of true and recovered "
                   "terms. Blank for models without named terms."),
    "stable": ("Fraction stable", "higher", False,
               "Share of runs whose model stayed bounded over a long simulation."),
}


def trend_metric_meta(keys):
    """Metadata for the metrics the history trend chart can plot, in order."""
    table = {m["key"]: m for m in metric_meta()}
    out = []
    for k in keys:
        if k in table:
            out.append(table[k])
        else:
            label, direction, log, desc = _EXTRA_TEXT[k]
            out.append({"key": k, "label": label, "direction": direction, "log": log,
                        "description": desc})
    return out
