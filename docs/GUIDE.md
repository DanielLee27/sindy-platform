# videre: how it works, and how the code works

A guide to the whole project, written to be read from top to bottom.

- **Part 1** says what the app does and how the pieces fit together.
- **Part 2** explains the science (SINDy and its variants) in plain terms.
- **Part 3** walks through the important code, often line by line.
- **Part 4** collects the programming ideas the code uses, so you can look them up.
- **Part 5** has exercises to try on your own.

File references look like `engine/stls.py:41`. In VS Code you can Ctrl+click them.

---

## Part 1: What videre is

videre (Latin, "to see") takes measurements of something that changes over
time, such as a pendulum's angle or the populations of predators and prey, and
tries to recover the **differential equations** that produced them. The answer
is a readable formula like `dx/dt = -10x + 10y`, not a black box.

### 1.1 The features

| Where | What it does |
|---|---|
| **Front page** (`#/`) | Explains the idea and lets you play with it. A Lorenz attractor whose equations are recovered as you move a threshold slider. A playground with five systems, noise and threshold sliders. A heatmap of real benchmark results. A roadmap. The fits on this page run **in your browser** (TypeScript), with no server. |
| **Explorer** (`#/explorer`) | One dataset, one model, one fit. Pick a demo system (or upload a CSV), set noise, pick a model and its settings, and see the recovered equations, coefficients, R² score and a simulation of the recovered model next to the data. |
| **"Which method should I use?"** (in the Explorer) | Rules-based advice: measures your data (noise, length, how well each library fits) and ranks every method with reasons for and against. Beside it, the learned recommender's chance per method and the hybrid pick. |
| **SINDy (suggested)** (Explorer model) and **SINDy-suggested** (Compare) | SINDy where every setting is chosen from the data by the library suggester. |
| **Compare** (`#/compare`) | Runs several models on several datasets (systems × noise levels × seeds) in the background, scores them all the same way, and shows a comparison table and charts. It also takes a CSV of your own: with no true equations, only the scores that need none are filled in. |
| **History** (`#/history`) | Every comparison run ever made, from the run store (a SQLite file). Filter, see trends, open a run, download CSV. |
| **Learned recommender and hybrid pick** (in the advice panel) | A classifier trained on 928 datasets from 59 known systems predicts which method wins; the hybrid lets it choose among the rules' top 3 (`engine/hybrid.py`, results in `docs/learned_recommender.md`). All of it is checked on 16 further systems it was never built on (`engine/holdout.py`, `docs/holdout_validation.md`). |

### 1.2 The architecture in one picture

```
 Browser (React + TypeScript, frontend/)
 ├─ #/          Landing: static, runs its own small SINDy in TS (landing/sindy.ts)
 ├─ #/explorer  ──POST /api/explorer/fit──────┐
 ├─ advice      ──POST /api/explorer/recommend─┤
 ├─ #/compare   ──POST /api/comparisons───────┤
 └─ #/history   ──GET  /api/history/*, /api/runs
                                               ▼
 FastAPI server (backend/)  validates requests, never does science itself
   explorer.py ──► pipeline/runner.py ──► pipeline/models.py (run_sindy → PySINDy)
   explorer.py ──► engine/recommend.py ──► engine/suggest.py
   main.py ─────► jobs.py: starts a subprocess `python -m engine.run_benchmark`
                                               ▼
 Engine (engine/)  the science
   benchmarks.py / zoo.py   make datasets with known equations
   candidates*.py           the models (SINDy variants, PySR), one interface
   harness.py + metrics.py  fit, simulate, score every model the same way
   store.py                 save every run to results/runs.sqlite
   suggest.py, recommend.py rules; training.py, labels.py, learned.py classifier
```

Two layers are worth telling apart:

- **`pipeline/`** is the original single-fit code (it started as a Streamlit
  app, since removed). The Explorer uses it.
- **`engine/`** is the comparison engine: many models, many datasets, fair
  scoring. Compare, History and the recommenders use it.

### 1.3 What happens when you press "Fit" in the Explorer

1. React gathers the form into a JSON request and calls `explorerApi.fit(...)` (`frontend/src/api.ts`).
2. FastAPI receives it in `backend/explorer.py: fit()`. Pydantic checks the types; `_model_params` checks the ranges.
3. `_load()` turns the request into arrays. A demo system is simulated; a CSV is parsed.
4. `pipeline/runner.py: run_pipeline()` estimates derivatives, calls the model's fit function (e.g. `run_sindy`), re-scores, and simulates the recovered model.
5. The result is converted to JSON (`clean()`), thinned to at most a few thousand points per line (`_thin`), and sent back.
6. React draws the equations, the coefficient table and the plots.

### 1.4 What happens when you press "Run" in Compare

1. `POST /api/comparisons` → `backend/main.py: start_comparison()`.
2. `backend/jobs.py` starts a **separate process**: `python -m engine.run_benchmark --batch-id <id> ...`. It's a process rather than a function call because PySR (Julia) can't run inside the web server's threads, and a run can take minutes.
3. That process builds the datasets, then for every (model, dataset) pair calls `engine/harness.py: evaluate()`, which fits, scores, and writes one row to `results/runs.sqlite`.
4. The browser polls `GET /api/comparisons/<id>`, which reads the store and reports progress and results.

---

## Part 2: The science

### 2.1 SINDy in one paragraph

You observe a state `x(t)`, for example `(x, y, z)` for Lorenz, at many time
points. You assume its rate of change is a **sparse** combination of
candidate functions:

```
dx/dt = Θ(x) · ξ
```

- `Θ(x)` is the **library**: one column per candidate function, evaluated at
  every time point (`1, x, y, z, x², xy, xz, …`).
- `ξ` holds the **coefficients**: one column per state variable.
- *Sparse* means most coefficients are zero. That is what makes the result
  readable, and it matches how real physics usually looks: Lorenz has 7 terms
  out of the 60 a degree-3 library offers.

Four steps:

1. Estimate the derivatives `Ẋ` from the data (the data gives you `x`, not `dx/dt`).
2. Build `Θ(X)`.
3. Solve `Ẋ ≈ Θ(X) ξ` with a sparse regression, here **STLSQ**.
4. Read the equations off the nonzero entries of `ξ`.

### 2.2 STLSQ: sequentially thresholded least squares

The sparse regression from Brunton, Proctor & Kutz (2016). For each state
variable separately:

```
active = all library columns
repeat:
    ξ = least-squares fit of ẋ on the active columns
    drop every column whose |ξ| < threshold λ
until nothing more is dropped
```

The **threshold λ** is the main setting. Too small and noise terms survive;
too big and real terms are cut. The suggester's job is largely choosing it
well.

Real implementations add a **ridge** penalty `α‖ξ‖²` to the least-squares
step. It stabilizes the solve when columns are nearly collinear, but it
shrinks small true coefficients, sometimes under the threshold. The registry
uses `alpha=0` for that reason (see the comment in `engine/candidates.py`).

### 2.3 Why scaling matters (your thesis)

Library columns can differ in size by many orders of magnitude (`1` vs `z⁶`
on Lorenz). Your follow-up thesis found two things:

- Normalizing the columns before the solve rescues recovery.
- The threshold must still be applied **in the data's original units**.
  Thresholding the normalized coefficients collapses at any noise.

In this codebase the first effect is much weaker, because PySINDy 2.1 uses a
ridge solver, not `lstsq` with `rcond`. So normalization is an option the
suggester switches on only for huge libraries (`engine/stls.py`).

### 2.4 The variants

| Method | Idea | When it wins |
|---|---|---|
| **SINDy-poly** | Polynomial library up to degree 3, finite-difference derivatives, fixed threshold 0.15. | The fixed reference. Good on clean polynomial systems. |
| **SINDy-trig / poly+trig** | Library with sin/cos (Fourier) terms, alone or added to the polynomials. | Systems with angles (pendulum). |
| **SINDy-weak** | Never differentiates. Multiplies both sides by smooth "bump" test functions and integrates by parts, so the derivative moves onto the bump (exact) instead of the noisy data. | Noisy data. And, as the training data showed, often clean data too. |
| **SINDy-ensemble** | 40 STLSQ fits on resampled rows; keep the median coefficient of terms chosen in at least 60% of fits. | Gives a **confidence** for each term. Not more accurate on average. |
| **SINDy-suggested** | Library, degree, threshold and derivative method chosen per dataset by rules. | Wide range; it's the rules' favourite. |
| **PySR** | Symbolic regression: a genetic search over formulas, not a fixed library. | Clean data whose true terms aren't in any library. Slow (~1 min per variable). |

### 2.5 How models are scored (`engine/metrics.py`)

| Score | Meaning |
|---|---|
| **Term precision / recall / F1** | Did it find the right terms? Compared as sets of (variable, term) pairs. |
| **Coefficient error** | `‖ξ̂ − ξ‖ / ‖ξ‖` over all terms in either set. 0 is perfect; above 1 means wrong. |
| **Reconstruction error** | How far the model's `dx/dt` is from the true one, at the true states. |
| **Forecast NRMSE, valid time** | Simulate from the state at the train/test split. Valid time is how long the forecast stays within 0.5 normalized error, the fair measure for chaotic systems. |
| **Stability** | Does the recovered model blow up when simulated for a long time? |
| **Runtime** | Fit time in seconds. |

---

## Part 3: The code

### 3.1 Map of the repository

```
pipeline/          original single-fit code (used by the Explorer)
  loader.py        CSV loading, Lorenz generator
  preprocess.py    scaling, derivative estimation
  models.py        run_sindy(): one PySINDy fit
  registry.py      MODELS (Explorer's model list) and PLOTS
  runner.py        run_pipeline(): preprocess → fit → score → simulate
  systems.py       the 5 demo systems and their true equations
engine/            comparison engine
  terms.py         turn term names like 'x y^2' into numpy functions
  candidates.py    Candidate interface + SINDy candidates + registry
  candidates_extra.py   weak-form and ensemble SINDy
  candidates_pysr.py    PySR wrapper
  stls.py          NormalizedSTLSQ: our own STLSQ implementation
  benchmarks.py    make_dataset(): noisy data with known equations
  features.py      measurements of a dataset that need no ground truth
  metrics.py       scores
  harness.py       evaluate(): fit + score one model on one dataset
  store.py         RunStore: SQLite log of every run
  run_benchmark.py command-line entry point used by Compare jobs
  suggest.py       rules-based library suggester
  recommend.py     rules-based method recommender
  zoo.py           61 known systems for training data
  training.py      build training data for the classifier
  labels.py        who won each dataset
  learned.py       the classifier, predict() for new data, its evaluation
  hybrid.py        the hybrid pick: classifier within the rules' top 3
backend/           FastAPI server
frontend/src/      React app (views, components, landing page)
tests/             pytest tests, one file per module
scripts/           one-off tools (validation, training, data generation)
```

### 3.2 Estimating derivatives: `pipeline/preprocess.py`

SINDy needs `dx/dt`, and the data only gives `x`.

```python
def estimate_derivatives(X, t, method='finite_difference'):
    if method == 'finite_difference':
        dt = np.mean(np.diff(t))
        X_dot = np.gradient(X, dt, axis=0)
```

- `np.diff(t)` gives the gaps between consecutive times, and `np.mean` gives
  their average. The code assumes evenly spaced samples, which is why the
  recommender warns about uneven sampling.
- `np.gradient(X, dt, axis=0)` computes a **central difference**,
  `(x[i+1] − x[i−1]) / (2·dt)`, for every interior row, and one-sided
  differences at the two ends.
  - `axis=0` means "along time" (rows), separately for each variable (column).
  - The weakness: if each `x` has noise of size σ, the difference has noise
    of about `σ / dt`. With `dt = 0.01` that's a 70× amplification, and it's
    why noisy data needs something better.

```python
    elif method == 'smoothed_fd':
        X_smooth = savgol_filter(X, window_length=11, polyorder=3, axis=0)
        X_dot = np.gradient(X_smooth, dt, axis=0)
```

- A **Savitzky–Golay filter** slides a window of 11 samples along the data,
  fits a cubic polynomial in each window, and replaces the middle point with
  the polynomial's value.
- It smooths noise while keeping peaks sharp, much better than a moving
  average. Then the same central difference runs on the smoothed data.

Weak-form SINDy avoids this whole problem by never differentiating.

### 3.3 One SINDy fit: `pipeline/models.py: run_sindy`

```python
def run_sindy(X, t, X_dot=None, feature_names=None, threshold=0.1, alpha=0.05,
              degree=2, library=None, optimizer=None):
    if feature_names is None:
        feature_names = [f"x{i}" for i in range(X.shape[1])]
```
If no names are given, call the columns `x0, x1, …`. `X.shape[1]` is the number of columns (variables).

```python
    if library is None:
        library = ps.PolynomialLibrary(degree=degree)
    if optimizer is None:
        optimizer = ps.STLSQ(threshold=threshold, alpha=alpha)
```
These are **defaults with an override**. Callers that care (the engine's
candidates) pass their own library and optimizer; old callers keep working
unchanged. It's a common pattern for growing code without breaking it.

```python
    model = ps.SINDy(feature_library=library, optimizer=optimizer)
    model.fit(X, t=t, x_dot=X_dot, feature_names=feature_names)
```
PySINDy's `SINDy` object glues the parts together:
- `fit` builds `Θ(X)` from the library.
- It uses `X_dot` if we pass one, and otherwise differentiates `X` itself.
- It calls the optimizer to solve for `ξ`.

```python
    equations = model.equations(precision=3)
    score = model.score(X, t=t)
    return {"model": model, "equations": equations, "score": score,
            "coefficients": model.coefficients(),
            "feature_library_names": model.get_feature_names(), ...}
```
- `coefficients()` is the `ξ` matrix, shaped `[n_vars, n_terms]`.
- `get_feature_names()` gives the column names, such as `'1', 'x', 'x y', 'z^2'`.
- These names are the **shared language** of the whole project. The ground
  truth, the metrics and the term evaluator in `engine/terms.py` all use the
  same strings.

### 3.4 STLSQ, line by line

There are three STLSQ implementations in this project. Comparing them is instructive.

#### (a) PySINDy's `STLSQ._reduce` (the library we call)

Trimmed from `.venv/Lib/site-packages/pysindy/optimizers/stlsq.py`:

```python
for k in range(self.max_iter):                      # at most max_iter rounds
    if np.count_nonzero(ind) == 0:                  # threshold killed every term
        warnings.warn("Sparsity parameter is too big ...")
        break
    coef = np.zeros((n_targets, n_features))
    for i in range(n_targets):                      # each state variable separately
        if np.count_nonzero(ind[i]) == 0: continue
        coef_i = self._regress(x[:, ind[i]], y[:, i], ...)   # ridge fit on active columns
        coef_i, ind_i = self._sparse_coefficients(n_features, ind[i], coef_i, self.threshold)
        coef[i] = coef_i                            # small ones zeroed
        ind[i]  = ind_i                             # and removed from the active set
    self.history_.append(coef)
    if self._no_change():                           # same active set as last round?
        break                                       #   then we've converged
```

- `ind` is a **boolean mask**, shaped `[n_targets, n_features]`: `True` where
  a term is still active.
- `x[:, ind[i]]` is NumPy **boolean indexing**: all rows, only the columns
  where the mask is `True`.
- `_regress` calls scikit-learn's `ridge_regression`, which minimizes
  `‖y − xc‖² + α‖c‖²`.
- `_sparse_coefficients` puts the small fit back into a full-length vector,
  then `big_ind = np.abs(c) >= threshold` and `c[~big_ind] = 0`. The `~`
  means "not" on a boolean array.
- After `_reduce`, PySINDy's base class by default also **unbiases**: it refits
  ordinary least squares on the final active set, so the ridge shrinkage
  doesn't stay in the answer.

#### (b) Our `NormalizedSTLSQ` (`engine/stls.py`): the thesis's l2/original variant

This one is ours, so here it is in full:

```python
class NormalizedSTLSQ(ps.STLSQ):
```
It **inherits** from PySINDy's STLSQ, so it gets everything (fitting,
unbiasing, `coef_`, …) and replaces only one method.

```python
    def __init__(self, threshold=0.1, alpha=0.0, max_iter=20, **kw):
        kw.pop("normalize_columns", None)
        super().__init__(threshold=threshold, alpha=alpha, max_iter=max_iter,
                         normalize_columns=True, **kw)
```
- `**kw` collects any extra keyword arguments into a dictionary.
- `kw.pop("normalize_columns", None)` removes that key if a caller passed it, because this class forces it to `True`.
- `super().__init__` runs the parent's constructor.
- With `normalize_columns=True`, PySINDy divides every library column by its
  length (L2 norm) before calling `_reduce`, and converts the coefficients
  back afterwards.

```python
    def _reduce(self, x, y):
        norms = np.linalg.norm(np.asarray(self.Theta_), axis=0)
        norms[norms == 0] = 1.0
```
- `x` arrives **normalized**: every column has length 1.
- `self.Theta_` is the **raw** library, so `norms` holds each column's original length.
- `norms[norms == 0] = 1.0` guards against dividing by zero for an all-zero column.
- A coefficient `c` on the normalized column equals `c / norm` in data
  units. That conversion is the whole trick.

```python
        n_targets, n_feat = y.shape[1], x.shape[1]
        coef = np.zeros((n_targets, n_feat))
        for k in range(n_targets):            # one state variable at a time
            ind = np.ones(n_feat, dtype=bool) #   start with every term active
            c = np.zeros(n_feat)
```

```python
            for _ in range(self.max_iter):
                c = np.zeros(n_feat)
                if not ind.any():             # nothing left: answer is all zeros
                    break
                c[ind] = self._solve(x[:, ind], y[:, k])
```
- Solve least squares using only the active columns.
- `c[ind] = ...` writes the solution back into the active positions only;
  inactive ones stay 0.

```python
                keep = ind & (np.abs(c / norms) >= self.threshold)
```
- This is **the line that makes it the thesis's "l2/original"**: the
  threshold is compared with `c / norms`, the coefficient in **original
  units**, not with `c`.
- PySINDy's own `normalize_columns=True` compares `c` directly. That's the
  "l2/scaled" trap your thesis found collapses under noise.
- `&` is element-wise AND: keep a term only if it was active **and** is big enough.

```python
                if np.array_equal(keep, ind):  # nothing dropped: converged
                    break
                ind = keep
            else:
                c = np.zeros(n_feat)
                if ind.any():
                    c[ind] = self._solve(x[:, ind], y[:, k])
```
- Python's **`for … else`**: the `else` block runs only if the loop finished
  **without** `break`, meaning `max_iter` rounds ran out before converging.
- In that case `c` came from the second-to-last mask, so it is solved once
  more on the final mask. That keeps `c` and `ind` consistent.

```python
            coef[k] = np.where(ind, c, 0.0)
        self.coef_ = coef
        self.ind_ = coef != 0
        self.history_.append(coef)
```
- `np.where(mask, a, b)` picks `a` where the mask is `True` and `b` elsewhere.
- Set the attributes PySINDy expects. The base class then rescales
  `coef_` back to data units and unbiases.

```python
    def _solve(self, A, b):
        if self.alpha > 0:
            n = A.shape[1]
            return np.linalg.solve(A.T @ A + self.alpha * np.eye(n), A.T @ b)
        return np.linalg.lstsq(A, b, rcond=None)[0]
```
- With ridge, this solves the **normal equations** `(AᵀA + αI)c = Aᵀb`.
  `@` is matrix multiplication and `np.eye(n)` is the identity matrix.
- Without ridge, `lstsq` uses an SVD, which is more accurate when `A` is
  nearly rank-deficient. `[0]` takes the solution out of the tuple it returns.

#### (c) The suggester's fast STLSQ (`engine/suggest.py: _Lib.stlsq`)

```python
c[idx] = np.linalg.lstsq(self.G[np.ix_(idx, idx)], self.B[idx, k], rcond=None)[0]
keep = ind & (np.abs(c / self.norms) >= lam)
```
- It's the same algorithm, but it solves with the **Gram matrix**
  `G = AᵀA` (size p × p) and `B = AᵀY`, computed once, instead of the full
  `A` (size n × p).
- The suggester runs STLSQ for about 40 thresholds × several libraries, so
  shrinking each solve from 5000 rows to 20 makes the whole suggestion take
  about 0.2 s.
- `np.ix_(idx, idx)` picks the sub-matrix of rows `idx` and columns `idx`.

#### (d) Bonus: STLSQ in TypeScript (`frontend/src/landing/sindy.ts`)

The front page fits in the browser, with no NumPy. `fit()` runs the same loop:

```ts
let support = Array.from({ length: L }, (_, k) => k)     // all terms active
for (let it = 0; it < 10; it++) {
  const sol = solveSupport(prep, L, j, support)           // least squares on support
  for (let a = 0; a < support.length; a++)
    coef[support[a]] = sol[a] / prep.scale[support[a]]    // back to original units
  const next = support.filter((k) => Math.abs(coef[k]) >= thr)
  if (next.length === support.length) break               // converged
  support = next
}
```

`solveSupport` solves least squares by hand with a **Householder QR
decomposition**:
- It reflects the matrix column by column into upper-triangular form `R`,
  applying the same reflections to `y`, then **back-substitutes**
  (the last loop, going from `c = k−1` down to 0).
- It also appends `√ridge` rows under the matrix. Adding rows `√α·I` with
  zero targets is exactly the same as ridge regression; it's a neat trick
  worth remembering.

### 3.5 Term names → functions: `engine/terms.py`

The truth, the models and the metrics exchange equations as dictionaries:
`{'x': {'x': -10.0, 'y': 10.0}, 'y': {...}}`. To evaluate them we need code
that turns `'x y^2'` into a function.

```python
_TRIG = re.compile(r"^(sin|cos)\(([0-9.]+) (\w+)\)$")
_MONOMIAL = re.compile(r"^\w+(\^\d+)?( \w+(\^\d+)?)*$")
```
These are regular expressions:
- `_TRIG` matches `sin(1 x)` and captures `sin`, `1` and `x`.
- `_MONOMIAL` matches one or more `name` or `name^power` parts separated by spaces.

```python
def term_function(term, var_names):
    idx = {v: i for i, v in enumerate(var_names)}      # 'x'->0, 'y'->1, ...
    if term == "1":
        return lambda X: np.ones(np.shape(X)[:-1]) if np.ndim(X) > 1 else 1.0
```
- The constant term returns 1, or an array of ones for many states at once.
- `np.shape(X)[:-1]` means "every dimension except the last".

```python
    m = _TRIG.match(term)
    if m:
        fn, k, var = np.sin if m[1] == "sin" else np.cos, float(m[2]), idx[m[3]]
        return lambda X: fn(k * X[..., var])
```
- `X[..., var]` means "column `var` of the last axis", whether `X` is one
  state (shape `[n_vars]`) or many (`[n, n_vars]`). The `...` (Ellipsis) is
  what lets one function handle both.

```python
    if _MONOMIAL.match(term):
        factors = []
        for f in term.split():                    # 'x y^2' -> ['x', 'y^2']
            var, _, p = f.partition("^")          # 'y^2'   -> ('y', '^', '2')
            factors.append((idx[var], int(p) if p else 1))
        def mono(X):
            out = 1.0
            for i, p in factors:
                out = out * X[..., i] ** p
            return out
        return mono
```
- The term is parsed **once**. The returned `mono` function is a **closure**:
  it remembers `factors`, so evaluating it is fast.
- That matters because simulating a model calls it thousands of times.

`compile_rhs(coef, term_names, var_names)` uses this to build `dx/dt = f(x)`
from a coefficient matrix, evaluating only the active terms.
`engine/zoo.py` uses the same function to **simulate** the 61 training
systems from their true coefficients, so data and answer key can't disagree.

### 3.6 One interface for every model: `engine/candidates.py`

This is the most important design decision in the engine.

```python
@dataclass
class FittedModel:
    rhs: Callable[[np.ndarray], np.ndarray]  # x -> dx/dt
    n_terms: int
    symbolic: bool
    equations: Optional[list[str]] = None
    coefficients: Optional[dict] = None      # {var: {term: coef}}
    extra: dict = field(default_factory=dict)
```
- `@dataclass` writes `__init__`, `__repr__` and `__eq__` for you from the
  annotated fields.
- `field(default_factory=dict)` gives every instance its **own** empty
  dictionary. Writing `extra: dict = {}` would make all instances share one
  dictionary, a classic Python bug.

```python
class Candidate(ABC):
    family: str = "base"
    def __init__(self, name, **config):
        self.name = name
        self.config = config
    @abstractmethod
    def fit(self, t, X, var_names) -> FittedModel: ...
```
- `ABC` plus `@abstractmethod`: you can't create a `Candidate` directly, and
  every subclass **must** implement `fit`.
- Whatever the model is (SINDy, weak form, PySR), it hands back the same
  `FittedModel`, and above all an `rhs` function: given a state, here is
  `dx/dt`.
- The harness only ever calls `fit` and `rhs`, so it never needs to know
  which model it is scoring. Adding a model means writing one class and
  adding one line to `CANDIDATES`.
- This is the **strategy pattern** / plug-in architecture.

```python
CANDIDATES = {
    "SINDy-poly": SindyCandidate("SINDy-poly", library="poly", degree=3, threshold=0.15, alpha=0.0),
    ...
}
CANDIDATES["SINDy-weak"] = WeakSindyCandidate("SINDy-weak")
CANDIDATES["SINDy-ensemble"] = EnsembleSindyCandidate("SINDy-ensemble")
CANDIDATES["SINDy-suggested"] = SuggestedSindyCandidate("SINDy-suggested")
if pysr_available():
    CANDIDATES["PySR"] = PySRCandidate("PySR", timeout_per_equation=60)
```
The **registry**. Its order is also the order of the plot colours in the frontend.

#### `SindyCandidate.fit`, step by step

```python
DEFAULTS = dict(library="poly", degree=3, n_frequencies=1, threshold=0.1, alpha=0.05,
                deriv_method="finite_difference", scale=False, normalize=False,
                include_interaction=True)
def __init__(self, name, **config):
    super().__init__(name, **{**self.DEFAULTS, **config})
```
`{**a, **b}` merges two dictionaries, and `b` wins on clashes. So the
defaults apply unless the registry overrides them.

```python
def fit(self, t, X, var_names):
    c = self.config
    mu, sd = np.zeros(X.shape[1]), np.ones(X.shape[1])
    if c["scale"]:
        X, scaler = scale_data(X)
        mu, sd = scaler.mean_, scaler.scale_
```
With scaling on, the variables are z-scored. The mean and standard deviation
are remembered so the model can be converted back to data units.

```python
    library = _build_library(c["library"], c["degree"], c["n_frequencies"], c["include_interaction"])
    with contextlib.redirect_stdout(io.StringIO()):
        X_dot = estimate_derivatives(X, t, method=c["deriv_method"])
        result = run_sindy(X, t, X_dot=X_dot, feature_names=list(var_names),
                           threshold=c["threshold"], alpha=c["alpha"], library=library,
                           optimizer=NormalizedSTLSQ(...) if c["normalize"] else None)
```
- `with contextlib.redirect_stdout(io.StringIO()):` is a **context
  manager**. Inside the block, anything printed goes into a throwaway string
  buffer, because `run_sindy` prints and a benchmark loop would flood the
  terminal.
- `X if cond else Y` is Python's inline if-expression.

```python
    f = _fast_rhs(model, coef, names, var_names, X)
    def rhs(x):
        return sd * f((np.asarray(x, float) - mu) / sd)
```
- `_fast_rhs` compiles the model into plain NumPy (PySINDy's own `predict`
  checks its input on every call and was about 100× slower). It also
  **verifies** the compiled version matches `predict` on 20 states, and
  falls back to `predict` if not. Optimize, but check.
- The `rhs` closure converts units: if the model was fitted on `z = (x−μ)/σ`,
  then `dx/dt = σ · f(z)`. With scaling off, `μ=0` and `σ=1`, so this is just `f(x)`.

```python
    coefficients = None
    if not c["scale"]:
        coefficients = {v: {names[j]: float(coef[i, j]) for j in np.flatnonzero(coef[i])}
                        for i, v in enumerate(var_names)}
```
- A nested **dict comprehension**: for each variable `v` (row `i`), map each
  nonzero term name to its coefficient.
- `np.flatnonzero` returns the indices of the nonzero entries.
- Scaled coefficients aren't in the truth's units, so they aren't reported.

### 3.7 Weak-form and ensemble SINDy: `engine/candidates_extra.py`

**Weak form.** Take a smooth bump `φ(t)` that is zero outside a short window.
Multiply `ẋ = Θ(x)ξ` by `φ` and integrate:

```
∫ φ ẋ dt = ∫ φ Θ(x) dt · ξ      and by parts:   −∫ φ' x dt = ∫ φ Θ(x) dt · ξ
```

The left side now needs `φ'`, which we know exactly, instead of `ẋ`, which we
would have to estimate from noisy data. Integrals average noise away. With
`K = 400` windows this gives 400 rows instead of 5000, which STLSQ then solves.

```python
H = max(c["window_frac"] * (t[-1] - t[0]), c["min_window_pts"] * dt)
```
The window half-width: 1% of the duration, but at least 10 samples. This was
tuned by a small sweep, and that's disclosed in the registry comment.

```python
with _seeded_global_rng(c["random_state"]), warnings.catch_warnings():
    library = ps.WeakPDELibrary(function_library=ps.PolynomialLibrary(degree=c["degree"]),
                                spatiotemporal_grid=t, K=c["K"], p=c["p"], H_xt=[H])
```
- PySINDy places the windows at random, using NumPy's **global** random state.
- `_seeded_global_rng` is a small context manager written with
  `@contextlib.contextmanager`. It saves the global random state, seeds it,
  runs the block (`yield`), and **restores** it in `finally`, so the run is
  reproducible and the caller's random stream is untouched.

```python
plain = _poly_names(c["degree"], X, var_names)
if names != plain:
    raise RuntimeError(...)
```
A **defensive check**. We later evaluate the weak coefficients as if they
belonged to the plain polynomial library. If the column order ever differed
(after a PySINDy update, say), the equations would be silently wrong. Failing
loudly beats a wrong answer.

**Ensemble.**

```python
opt = ps.EnsembleOptimizer(ps.STLSQ(...), bagging=True, n_models=c["n_models"])
...
ensemble = np.asarray(opt.coef_list)            # [n_models, n_vars, n_terms]
prob = (ensemble != 0).mean(axis=0)              # how often each term was chosen
coef = np.median(ensemble, axis=0) * (prob >= c["inclusion_cutoff"])
```
- `(ensemble != 0)` is a boolean array, and `.mean(axis=0)` averages over the
  40 models, giving each term's **inclusion probability**.
- Multiplying by a boolean array zeroes the terms below the cutoff. This is
  NumPy **broadcasting**: `True` counts as 1 and `False` as 0.

### 3.8 Scoring: `engine/metrics.py: structure_recovery`

```python
rec = {(v, k) for v, terms in recovered.items() for k in terms}
tru = {(v, k) for v, terms in truth.items() for k in terms}
tp = len(rec & tru)
```
- Sets of (variable, term) pairs. `&` on sets is the intersection, so `tp` is
  the number of correct terms (true positives).

```python
precision = tp / len(rec) if rec else 0.0       # of the terms found, how many are real
recall = tp / len(tru) if tru else 0.0          # of the real terms, how many were found
f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
```

```python
pairs = rec | tru                                # union: every term in either
c_hat = np.array([recovered.get(v, {}).get(k, 0.0) for v, k in pairs])
c_true = np.array([truth.get(v, {}).get(k, 0.0) for v, k in pairs])
coef_err = np.linalg.norm(c_hat - c_true) / max(np.linalg.norm(c_true), 1e-12)
```
- `.get(key, default)` returns the default when the key is missing, so a term
  the model missed counts as 0 in `c_hat`, and a spurious term counts as 0 in
  `c_true`. Both errors land in the norm.
- This is the **relative coefficient error** used by the learned
  recommender's win rule.

### 3.9 The harness: `engine/harness.py: evaluate`

```python
t0 = time.perf_counter()
try:
    fitted = candidate.fit(d.t_train, d.X_train, d.var_names)
except Exception as exc:
    rec.update(status="failed", error=_short_error(exc), fit_seconds=...)
    return rec
rec["fit_seconds"] = time.perf_counter() - t0
```
- `perf_counter` is the right clock for measuring durations.
- A model that crashes is **recorded as failed, not allowed to stop the
  comparison**. Every score starts as `NaN` in `_base_record`, so a failure
  shows as missing, never as a fake number.
- The model only ever sees the **noisy training** part; scores use the clean
  data and the held-out test part.

Then: reconstruction error at 500 clean training states, a forecast from the
true state at the split, and a long simulation for stability. `metrics.simulate`
has a timeout and stops a trajectory that blows past 10× the data's range.

### 3.10 The library suggester: `engine/suggest.py`

It looks only at `(t, X)` and decides the derivative method, polynomial
degree, sin/cos terms, cross terms, normalization and threshold. Each choice
comes with a reason.

**`_Lib`** evaluates one candidate library once and caches everything:

```python
T = np.asarray(lib.transform(X), float)          # the library matrix Θ(X)
norms = np.linalg.norm(T, axis=0)                # column lengths
A = T / norms                                    # normalized columns (broadcasting)
sv = np.linalg.svd(A, compute_uv=False)          # singular values only
self.sigma_min = float(sv[-1])                   # smallest: your thesis's diagnostic
```
- `T / norms` divides each column by its own norm: shape `[n, p]` divided by
  `[p]`, broadcast across rows.
- `sigma_min` of the normalized library measures how close the columns are to
  being linearly dependent. Your thesis found it's the sensitive diagnostic,
  while mutual coherence is saturated.

```python
coef_n = np.linalg.lstsq(A, Y, rcond=None)[0]    # dense fit (every term)
self.dense_coef = coef_n / norms[:, None]        # back to original units
```
`norms[:, None]` turns the shape `[p]` into `[p, 1]`, so it divides row-wise,
because `coef_n` is shaped `[p, d]`.

**Cross-validation** (`_cv_unexpl`). Adding columns always lowers the
**in-sample** error, so comparing libraries in-sample would always favour
the biggest one. Instead:

```python
fold = (np.arange(n) // CV_BLOCK) % CV_FOLDS
```
- This splits the rows into **contiguous blocks** of `CV_BLOCK` rows and deals
  them round-robin into folds.
- Blocks, not random rows: neighbouring time points are nearly identical, so
  random splits would leak and flatter big libraries.
- Each fold is fitted on the others and scored on itself.

**Choosing the threshold** (`_choose_threshold`):
- Run STLSQ along 40 thresholds spaced on a log scale.
- Consecutive thresholds that give the same active set form a **plateau**. A
  wide plateau means a big gap between the smallest kept coefficient and the
  largest dropped one: a clear separation.
- Among plateaus whose held-out fit is still adequate, take the widest and
  put λ at its geometric middle, `√(lo·hi)`.
- The **margin** (smallest kept coefficient ÷ λ) is reported. That's your
  thesis's margin idea, computed without knowing the true equations.

**sin/cos or not** (`_trig_use`). A poly + sin/cos library is tried on every
dataset and taken only if all of these hold:
- it fits as well as the best library, and either needs fewer terms than the
  polynomial, or fits clearly better, or no polynomial fits at all;
- its sparse model really keeps a sin/cos term;
- no equation keeps `sin(v)` **together with** `v` itself.

The last rule is the "stand-in" check. On a small range `sin(v) ≈ v − v³/6`,
so `6c·v − 6c·sin(v)` imitates a cubic term `c·v³`. Noisy data cannot tell
the two apart, and the smaller library used to win on term count: it gave
wrong equations on 63 of 69 zoo datasets where sin/cos was chosen for a
polynomial system (`docs/suggester_validation.md`, "sin/cos stand-ins").
```python
both = (coef[names.index(sin)] != 0) & (coef[names.index(v)] != 0)
standins += [(var_names[k], v) for k in np.flatnonzero(both)]
```
- `coef` is shaped `[terms, equations]`, so `coef[i]` is one term's
  coefficient in every equation.
- `&` combines two boolean arrays element by element: `True` where an
  equation keeps both terms. `np.flatnonzero` gives those equations' indices.

### 3.11 The rules recommender: `engine/recommend.py`

The idea is a points system: each method starts at 0 and rules add or
subtract points, **each with a sentence**.

```python
elif name == "SINDy-weak":
    if noise >= NOISE_MID:
        pts += 3
        pro.append(f"Estimated noise is {noise:.0%}. Weak form never differentiates ...")
```
- Every threshold is a named **module constant** at the top of the file
  (`NOISE_MID = 0.05`), with a comment saying where the number comes from. No
  magic numbers buried in logic.
- `f"{noise:.0%}"` formats `0.05` as `5%`.

```python
picks.sort(key=lambda p: -p.points)
```
Sorts by points, highest first. `key=` takes a function that maps each item
to what it should be sorted by.

### 3.12 The learned recommender

It has four steps, one file each, so each can change without touching the others.

**1. `engine/zoo.py`: systems defined by their truth.**
```python
@dataclass(frozen=True)
class ZooSystem:
    name: str
    var_names: tuple
    coefficients: dict          # {var: {term: coef}}
    x0: tuple
    dt: float
    burn_in: float = 0.0
```
- `frozen=True` makes instances immutable, which is good for constants.
- `simulate()` integrates `rhs()`, which is built from `coefficients` via
  `term_function`. It discards the `burn_in` so the data shows the attractor,
  not the start-up transient.

**2. `engine/training.py`: run every method on every dataset.**
- `run_dataset` makes one dataset, measures data-only features (prefix `f_`
  for `features.py`, `sg_` for the suggester's diagnostics), records the
  rules' ranking, and fits every model.
- Records are appended to a **JSONL** file (one JSON object per line). It's
  easy to append, and if the run is killed, everything already written survives.
- `done_ids` reads the file back so a restart skips finished datasets.
- `scripts/build_training_data.py` runs datasets in parallel with
  `ProcessPoolExecutor`. It sets `OMP_NUM_THREADS=1` **before importing
  NumPy**, so parallel workers don't fight over cores and distort the runtimes
  we're measuring.

**3. `engine/labels.py`: who won.**
```python
best = float(most_accurate["coef_error"])
tol = max(abs_tol, rel_tol * best)
contenders = ok[ok["coef_error"] <= best + tol]
faster = contenders[(contenders["fit_seconds"] * speedup <= most_accurate["fit_seconds"])
                    & (most_accurate["fit_seconds"] - contenders["fit_seconds"] >= min_seconds)]
```
- **pandas boolean filtering**: `df[condition]` keeps the rows where the
  condition is `True`. Conditions combine with `&` and need parentheses.
- In words: the most accurate method wins, unless one within tolerance is at
  least 2× **and** 0.5 s faster.

**4. `engine/learned.py`: train and evaluate honestly.**
```python
for g in np.unique(groups):              # each system in turn
    test = groups == g                   # its datasets are the test set
    clf = make().fit(X[~test], y[~test]) # train on all OTHER systems
    pred[test] = clf.predict(X[test])
```
- **Leave-one-group-out** cross-validation. Training and testing on datasets
  of the same system would let the forest memorize "looks like Lorenz →
  weak", which tells you nothing about a user's new system.
- `tests/test_learned.py` has a test built to catch exactly that leak.

```python
def feature_matrix(df, cols):
    X = df[cols].astype(float).replace([np.inf, -np.inf], np.nan)
    return np.sign(X) * np.log10(1 + X.abs())
```
- A signed log: condition numbers reach 10⁴⁰, which overflows the forest's
  float32.
- A monotone transform doesn't change which splits a tree can make, so it
  only fixes the overflow.

```python
make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(...))
```
- A scikit-learn **Pipeline**: the imputer fills missing features with the
  column median, then the forest classifies.
- Because it's one object, the imputer's medians are learned only from the
  training fold. That avoids another subtle leak.

**5. `engine/holdout.py`: the test nobody studied for.** Leave-one-system-out
is honest about the classifier, but the *hybrid* (which variant, top 3 or
top 2) and the rules were chosen while looking at those same 61 systems.
So 16 more systems live in `engine/holdout.py` and are never used to choose
anything. `scripts/validate_holdout.py` scores the saved classifier, the
rules, the hybrid and the suggester on them
(`learned.evaluate(raw, lab, bundle=bundle)`: the same scoring code, with
the saved model's predictions in place of the leave-one-out ones) and writes
`docs/holdout_validation.md`. If a held-out system is ever used to tune
something, it has to move to the zoo.

### 3.13 The backend: FastAPI (`backend/`)

```python
class RecommendRequest(BaseModel):
    data: Annotated[Union[DemoData, CsvData], Field(discriminator="kind")]

@router.post("/recommend")
def recommend_methods(req: RecommendRequest):
    t, X, var_names, _ = _load(req.data)
    if len(X) < MIN_SAMPLES:
        raise HTTPException(422, f"Need at least {MIN_SAMPLES} samples, got {len(X)}.")
    rec = recommend(t, X, var_names)
    return clean(rec.to_dict())
```
- **Pydantic models** (`BaseModel`) describe the JSON body. FastAPI validates
  incoming requests against them and returns a 422 error with details if they
  don't match.
- `Union[DemoData, CsvData]` with `discriminator="kind"` means the body can be
  either kind, and the `"kind"` field (`"demo"` or `"csv"`) tells Pydantic which.
- `@router.post(...)` is a **decorator** that registers the function as the
  handler for that URL.
- `HTTPException(422, ...)` sends an error the frontend shows as-is, so error
  messages are written for users.
- `clean()` converts NumPy types and `NaN` into JSON-safe values. JSON has no
  `NaN`.
- The rule here: **the API adds no science of its own**. It validates and
  calls the engine. `tests/test_explorer_api.py` checks that its results equal
  calling `run_pipeline` directly.

### 3.14 The frontend: React + TypeScript (`frontend/src/`)

**Routing** (`route.ts`): the URL hash (`#/explorer`) selects the view.

```ts
export function useRoute(): Route {
  const [route, setRoute] = useState(() => parseHash(window.location.hash))
  useEffect(() => {
    const onChange = () => setRoute(parseHash(window.location.hash))
    window.addEventListener('hashchange', onChange)
    return () => window.removeEventListener('hashchange', onChange)
  }, [])
  return route
}
```
- A **custom hook** (React functions starting with `use`).
- `useState` holds a value that re-renders the component when it changes.
- `useEffect(fn, [])` runs once after the first render. Here it subscribes to
  URL changes, and the function it **returns** runs on unmount to
  unsubscribe. Forgetting that cleanup causes memory leaks.

**Talking to the backend** (`api.ts`): one `request()` helper wraps `fetch`,
turns error responses into thrown `Error`s with the server's message, and is
typed with generics (`request<Recommendation>(...)`), so TypeScript knows the
shape of every response.

**A component, `components/explorer/AdvicePanel.tsx`:**
```tsx
const [rec, setRec] = useState<Recommendation | null>(null)
const [busy, setBusy] = useState(false)
const ask = async () => {
  setBusy(true); setError(null)
  try {
    setRec(await explorerApi.recommend(data)); setRecKey(dataKey)
  } catch (e) {
    setError((e as Error).message)
  } finally {
    setBusy(false)
  }
}
```
- State for the result, a loading flag and an error.
- `try / catch / finally` makes sure the button re-enables whatever happens.
- `recKey` remembers **which data** the advice was for. If the user changes
  the data afterwards, a banner says the advice is stale.

```tsx
{rec.picks.map((p) => (
  <li key={p.model}>
    <button aria-expanded={open === p.model} onClick={() => setOpen(open === p.model ? null : p.model)}>
```
- Lists are rendered with `.map`, and each item needs a stable `key`.
- `aria-expanded` tells screen readers whether the row is open.

---

## Part 4: Programming ideas used in this code

| Idea | Where to see it | One-line meaning |
|---|---|---|
| Boolean masks | `stls.py`, `labels.py` | Arrays of True/False used to select or zero entries. |
| Broadcasting | `suggest.py: T / norms` | NumPy stretches shapes like `[p]` across `[n, p]` automatically. |
| Closures | `terms.py: mono`, `candidates.py: rhs` | A function that remembers variables from where it was created. |
| Dataclasses | `FittedModel`, `ZooSystem`, `Pick` | Classes for holding data, with boilerplate generated. |
| Abstract base classes | `Candidate` | Force subclasses to implement a method. |
| Inheritance with override | `NormalizedSTLSQ(ps.STLSQ)` | Reuse a class, change one method. |
| Context managers | `redirect_stdout`, `_seeded_global_rng` | Set something up, guarantee clean-up (`with`). |
| `for … else` | `stls.py` | `else` runs if the loop didn't `break`. |
| Comprehensions | `candidates.py`, `metrics.py` | Build lists, sets and dicts in one expression. |
| Registries | `CANDIDATES`, `MODELS` | One dict lists the plug-ins; the rest of the code loops over it. |
| Named constants | top of `recommend.py`, `labels.py` | Every threshold has a name and a source. |
| Fail loudly | weak-form name check | Raise on impossible states instead of returning wrong numbers. |
| Group cross-validation | `learned.py` | Hold out whole groups to measure generalization honestly. |
| Append-only logs | `training.py` JSONL, `store.py` | Never lose finished work; resume by reading what's there. |
| Subprocess jobs | `backend/jobs.py` | Run long work outside the web server. |
| React hooks | `useState`, `useEffect` | State and side effects in function components. |

---

## Part 5: Exercises

1. **Watch STLSQ converge.** In `engine/stls.py`, add a `print(k, ind.sum())`
   inside the loop, run `.venv/Scripts/python -m pytest tests/test_stls.py -s`,
   and see how many rounds each equation takes. (Remove it afterwards.)
2. **Break the threshold.** In the Explorer, fit Lorenz with SINDy (STLSQ) at
   threshold 0.01 and then 5. Read which terms appear and which vanish, and
   connect it to §3.4.
3. **Add a system to the zoo.** Pick one from the `dysts` list not already
   there. Write its coefficients, run `pytest tests/test_zoo.py -k <name>`,
   and fix `dt` / `burn_in` until it passes.
4. **Change the win rule.** In `engine/labels.py` set `MIN_SECONDS = 0.05`,
   rerun `scripts/train_recommender.py` (no re-fitting needed), and see how
   the winners shift.
5. **Write STLSQ yourself.** Without looking, write a 15-line STLSQ in NumPy
   that takes `Theta`, `X_dot` and a threshold, then compare it with
   `engine/stls.py`.
