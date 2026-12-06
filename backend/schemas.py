"""Request bodies and display metadata for the API."""
from typing import Annotated, Optional

from pydantic import BaseModel, Field, model_validator

from engine.harness import TABLE_METRICS

NOISE_CHOICES = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1]
DT_CHOICES = [0.005, 0.01, 0.02, 0.05]

Noise = Annotated[float, Field(ge=0.0, le=0.5)]
Dt = Annotated[float, Field(gt=0.0, le=0.1)]


class ComparisonRequest(BaseModel):
    """A grid of benchmark datasets (systems x noise levels x sampling
    intervals x seeds) and the models to fit to each: exactly what the CLI
    takes. Several seeds give independent noise draws; summaries report the
    median over them."""
    systems: list[str] = Field(min_length=1)
    models: list[str] = Field(min_length=1)
    noises: list[Noise] = Field([0.0], min_length=1)
    seeds: int = Field(1, ge=1, le=10)
    dts: list[Dt] = Field([0.01], min_length=1)
    n_samples: int = Field(5000, ge=500, le=20000)

    @model_validator(mode="before")
    @classmethod
    def _single_values(cls, data):
        """Accept the original one-dataset form {system, noise, dt} too."""
        if isinstance(data, dict):
            data = dict(data)
            for one, many in (("system", "systems"), ("noise", "noises"), ("dt", "dts")):
                if one in data and many not in data:
                    data[many] = [data.pop(one)]
        return data

    @model_validator(mode="after")
    def _dedupe(self):
        # keep the user's order, drop repeats (they would only duplicate runs)
        self.systems = list(dict.fromkeys(self.systems))
        self.models = list(dict.fromkeys(self.models))
        self.noises = sorted(set(self.noises))
        self.dts = sorted(set(self.dts))
        return self


class CsvComparisonRequest(BaseModel):
    """Compare models on the user's own data: one uploaded CSV, no known
    equations (same CSV fields as the Explorer's upload)."""
    csv: str = Field(max_length=20_000_000)
    name: str = Field("your data", min_length=1, max_length=60)
    time_column: Optional[str] = None
    dt: float = Field(0.01, gt=0, le=1e6)
    models: list[str] = Field(min_length=1)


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
