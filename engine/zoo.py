"""
System zoo: many known ODE systems with KNOWN equations, for building the
training data of the learned recommender (engine/training.py).

Each system is defined only by its true coefficients {var: {term: coef}} in
PySINDy term names ('x', 'x y', 'z^2', 'sin(1 x)', '1'). The simulator is built
from those same coefficients (engine/terms.py), so the data and the answer key
can never disagree.

The five demo systems (pipeline/systems.py) are included under their own
names, so the zoo is a superset of the existing benchmark.

Rules for adding a system (see tests/test_zoo.py):
  * cite where the equations and parameter values come from (`source`),
  * pick x0 / dt / burn_in so the kept window shows the long-term behaviour
    (on the attractor or limit cycle, not a transient to a fixed point),
  * the trajectory must stay bounded and keep moving over n_samples * dt,
  * term names must be canonical: variables in var_names order, '^' powers,
    e.g. 'x y^2' (not 'y^2 x'); constants are '1'.
"""
import contextlib
import io
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

from engine.benchmarks import Dataset
from engine.features import measure_features
from engine.terms import term_function


@dataclass(frozen=True)
class ZooSystem:
    name: str
    var_names: tuple
    coefficients: dict          # {var: {term: coef}}
    x0: tuple
    dt: float
    n_samples: int = 5000
    burn_in: float = 0.0        # time integrated and DISCARDED before sampling
    kind: str = ""              # 'chaotic' | 'limit cycle' | 'damped' | 'conservative' | 'linear' | 'growth'
    source: str = ""
    description: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def max_degree(self):
        """Highest polynomial degree among the true terms (0 for constants)."""
        deg = 0
        for terms in self.coefficients.values():
            for term in terms:
                if term == "1" or "(" in term:
                    continue
                deg = max(deg, sum(int(f.partition("^")[2] or 1) for f in term.split()))
        return deg

    @property
    def has_trig(self):
        return any("(" in t for terms in self.coefficients.values() for t in terms)

    def rhs(self):
        names = list(self.var_names)
        parts = [(names.index(v), c, term_function(term, names))
                 for v, terms in self.coefficients.items() for term, c in terms.items()]
        n = len(names)

        def f(_t, x):
            out = np.zeros(n)
            for i, c, fn in parts:
                out[i] += c * fn(x)
            return out
        return f

    def simulate(self, n_samples=None, dt=None, x0=None):
        """Clean trajectory (t, X) after the burn-in, t starting at 0."""
        n = n_samples or self.n_samples
        dt = dt or self.dt
        x0 = np.asarray(x0 if x0 is not None else self.x0, float)
        t_eval = self.burn_in + np.arange(n) * dt
        sol = solve_ivp(self.rhs(), (0, t_eval[-1]), x0, t_eval=t_eval,
                        method="LSODA", rtol=1e-9, atol=1e-9)
        if sol.status != 0 or sol.y.shape[1] != n or not np.isfinite(sol.y).all():
            raise RuntimeError(f"{self.name}: simulation failed ({sol.message})")
        return t_eval - self.burn_in, sol.y.T


def _from_demo(name, kind, source):
    from pipeline.systems import DEMO_SYSTEMS
    s = DEMO_SYSTEMS[name]
    return ZooSystem(name=name, var_names=tuple(s.var_names),
                     coefficients=s.true_coefficients(**s.params), x0=tuple(s.x0),
                     dt=s.dt, kind=kind, source=source, description=s.description,
                     extra={"demo": True})


ZOO = {
    "Lorenz": _from_demo("Lorenz", "chaotic", "Lorenz (1963)"),
    "Lotka-Volterra": _from_demo("Lotka-Volterra", "conservative", "Lotka (1925); Volterra (1926)"),
    "Van der Pol": _from_demo("Van der Pol", "limit cycle", "van der Pol (1926)"),
    "Rossler": _from_demo("Rossler", "chaotic", "Rossler (1976)"),
    "Pendulum": _from_demo("Pendulum", "damped", "damped nonlinear pendulum"),
}


def _add(name, var_names, coefficients, x0, dt, kind, source, description,
         n_samples=5000, burn_in=0.0):
    """Register one zoo system; var_names is a space-separated string."""
    ZOO[name] = ZooSystem(
        name=name, var_names=tuple(var_names.split()), coefficients=coefficients,
        x0=tuple(float(v) for v in x0), dt=dt, n_samples=n_samples, burn_in=burn_in,
        kind=kind, source=source, description=description)


def _lorenz96(n, forcing):
    """Lorenz-96 on variables a, b, c, ...: x_i' = (x_{i+1} - x_{i-2}) x_{i-1} - x_i + F."""
    names = "abcdef"[:n]

    def mono(i, j):
        i, j = sorted((i % n, j % n))
        return f"{names[i]}^2" if i == j else f"{names[i]} {names[j]}"

    coefs = {}
    for i in range(n):
        eq = {names[i]: -1.0, "1": float(forcing)}
        for term, c in ((mono(i + 1, i - 1), 1.0), (mono(i - 2, i - 1), -1.0)):
            eq[term] = eq.get(term, 0.0) + c
        coefs[names[i]] = {k: v for k, v in eq.items() if v != 0}
    return " ".join(names), coefs


def _competitive_lv4():
    """Vano et al. (2006) chaotic 4-species competitive Lotka-Volterra."""
    names = ("x", "y", "z", "w")
    r = [1.0, 0.72, 1.53, 1.27]
    a = [[1.0, 1.09, 1.52, 0.0],
         [0.0, 1.0, 0.44, 1.36],
         [2.33, 0.0, 1.0, 0.47],
         [1.21, 0.51, 0.35, 1.0]]
    coefs = {}
    for i, v in enumerate(names):
        eq = {v: r[i]}
        for j in range(4):
            if a[i][j]:
                lo, hi = sorted((i, j))
                term = f"{v}^2" if i == j else f"{names[lo]} {names[hi]}"
                eq[term] = round(-r[i] * a[i][j], 10)
        coefs[v] = eq
    return " ".join(names), coefs


_DYSTS = "Gilpin (2021) dysts database"

# --- 3D quadratic chaotic flows -------------------------------------------
_add("Chen", "x y z",
     {"x": {"x": -35.0, "y": 35.0}, "y": {"x": -7.0, "y": 28.0, "x z": -1.0},
      "z": {"z": -3.0, "x y": 1.0}},
     (-10, 0, 37), 0.002, "chaotic", f"Chen & Ueta (1999); {_DYSTS}",
     "Lorenz-like double scroll, fast timescale", burn_in=10)
_add("Lu", "x y z",
     {"x": {"x": -36.0, "y": 36.0}, "y": {"y": 20.0, "x z": -1.0},
      "z": {"z": -3.0, "x y": 1.0}},
     (1, 1, 1), 0.003, "chaotic", "Lu & Chen (2002), a=36 b=3 c=20",
     "Bridge between Lorenz and Chen attractors", burn_in=10)
_add("Nose-Hoover", "x y z",
     {"x": {"y": 1.0}, "y": {"x": -1.0, "y z": 1.0}, "z": {"1": 1.0, "y^2": -1.0}},
     (0, 5, 0), 0.02, "conservative", "Hoover (1985); Sprott case A (Sprott 1994)",
     "Thermostatted oscillator (Sprott A), volume-preserving chaos")
_add("Sprott B", "x y z",
     {"x": {"y z": 1.0}, "y": {"x": 1.0, "y": -1.0}, "z": {"1": 1.0, "x y": -1.0}},
     (1.69, 1.48, -0.54), 0.05, "chaotic", "Sprott (1994) case B",
     "Simple quadratic chaotic flow", burn_in=50)
_add("Sprott D", "x y z",
     {"x": {"y": -1.0}, "y": {"x": 1.0, "z": 1.0}, "z": {"x z": 1.0, "y^2": 3.0}},
     (-1.34, -0.21, 0.33), 0.05, "chaotic", "Sprott (1994) case D",
     "Simple quadratic chaotic flow", burn_in=50)
_add("Sprott E", "x y z",
     {"x": {"y z": 1.0}, "y": {"x^2": 1.0, "y": -1.0}, "z": {"1": 1.0, "x": -4.0}},
     (0.62, 0.67, -1.66), 0.05, "chaotic", "Sprott (1994) case E",
     "Simple quadratic chaotic flow", burn_in=50)
_add("Sprott L", "x y z",
     {"x": {"y": 1.0, "z": 3.9}, "y": {"x^2": 0.9, "y": -1.0}, "z": {"1": 1.0, "x": -1.0}},
     (4.36, 13.7, -2.68), 0.05, "chaotic", "Sprott (1994) case L",
     "Simple quadratic chaotic flow, large amplitude", burn_in=50)
_add("Sprott R", "x y z",
     {"x": {"1": 0.9, "y": -1.0}, "y": {"1": 0.4, "z": 1.0}, "z": {"x y": 1.0, "z": -1.0}},
     (-1.69, -1.98, 1.98), 0.05, "chaotic", "Sprott (1994) case R",
     "Simple quadratic chaotic flow with constants", burn_in=50)
_add("Sprott S", "x y z",
     {"x": {"x": -1.0, "y": -4.0}, "y": {"x": 1.0, "z^2": 1.0}, "z": {"1": 1.0, "x": 1.0}},
     (0.13, 0.12, 1.22), 0.02, "chaotic", "Sprott (1994) case S",
     "Simple quadratic chaotic flow", burn_in=50)
_add("Sprott jerk", "x y z",
     {"x": {"y": 1.0}, "y": {"z": 1.0}, "z": {"x": -1.0, "y^2": 1.0, "z": -2.017}},
     (-0.54, 0.59, 0.45), 0.05, "chaotic", "Sprott (1997) simplest quadratic jerk",
     "x''' = -2.017 x'' + x'^2 - x", burn_in=50)
_add("Genesio-Tesi", "x y z",
     {"x": {"y": 1.0}, "y": {"z": 1.0}, "z": {"x": -1.0, "y": -1.1, "z": -0.44, "x^2": 1.0}},
     (-0.05, -0.26, 0.34), 0.05, "chaotic", f"Genesio & Tesi (1992); {_DYSTS}",
     "Quadratic jerk system", burn_in=100)
_add("Rucklidge", "x y z",
     {"x": {"x": -2.0, "y": 6.7, "y z": -1.0}, "y": {"x": 1.0}, "z": {"z": -1.0, "y^2": 1.0}},
     (1.93, 3.19, 5.78), 0.02, "chaotic", f"Rucklidge (1992); {_DYSTS}",
     "Double convection model", burn_in=50)
_add("Shimizu-Morioka", "x y z",
     {"x": {"y": 1.0}, "y": {"x": 1.0, "y": -0.85, "x z": -1.0}, "z": {"z": -0.5, "x^2": 1.0}},
     (0.1, 0.1, 0.35), 0.05, "chaotic", f"Shimizu & Morioka (1980); {_DYSTS}",
     "Lorenz-like slow chaotic flow", burn_in=100)
_add("Dadras", "x y z",
     {"x": {"x": -3.0, "y": 1.0, "y z": 2.7}, "y": {"y": 1.7, "z": 1.0, "x z": -1.0},
      "z": {"z": -9.0, "x y": 2.0}},
     (1.03, -3.53, -0.72), 0.01, "chaotic", f"Dadras & Momeni (2009); {_DYSTS}",
     "Multi-scroll quadratic attractor", burn_in=20)
_add("Burke-Shaw", "x y z",
     {"x": {"x": -10.0, "y": -10.0}, "y": {"y": -1.0, "x z": -10.0},
      "z": {"1": 4.272, "x y": 10.0}},
     (0.6, 0.0, 0.0), 0.003, "chaotic", "Shaw (1981); Sprott, Elegant Chaos (2010)",
     "Lorenz-like with constant forcing, fast", burn_in=10)
_add("Rikitake", "x y z",
     {"x": {"x": -1.0, "y z": 1.0}, "y": {"x": -1.0, "y": -1.0, "x z": 1.0},
      "z": {"1": 1.0, "x y": -1.0}},
     (-0.78, -0.63, 2.67), 0.05, "chaotic", f"Rikitake (1958) two-disc dynamo; {_DYSTS}",
     "Geomagnetic dynamo with polarity reversals", burn_in=100)
_add("Chen-Lee", "x y z",
     {"x": {"x": 5.0, "y z": -1.0}, "y": {"y": -10.0, "x z": 1.0},
      "z": {"z": -0.38, "x y": 1.0 / 3.0}},
     (0.17, 0.1, 6.26), 0.005, "chaotic", f"Chen & Lee (2004); {_DYSTS}",
     "Rigid-body (gyro) chaotic system", burn_in=20)
_add("Sakarya", "x y z",
     {"x": {"x": -1.0, "y": 1.0, "y z": 1.0}, "y": {"x": -1.0, "y": -1.0, "x z": 0.4},
      "z": {"z": 1.0, "x y": -0.3}},
     (-2.9, 3.89, 3.07), 0.01, "chaotic", f"Pehlivan & Uyaroglu (2010); {_DYSTS}",
     "Sakarya attractor", burn_in=20)
_add("Newton-Leipnik", "x y z",
     {"x": {"x": -0.4, "y": 1.0, "y z": 10.0}, "y": {"x": -1.0, "y": -0.4, "x z": 5.0},
      "z": {"z": 0.175, "x y": -5.0}},
     (0.349, 0.0, -0.16), 0.02, "chaotic", f"Leipnik & Newton (1981); {_DYSTS}",
     "Rigid-body motion with feedback, two strange attractors", burn_in=50)
_add("Wang-Sun", "x y z",
     {"x": {"x": 0.2, "y z": 1.0}, "y": {"x": -0.01, "y": -0.4, "x z": -1.0},
      "z": {"z": -1.0, "x y": -1.0}},
     (-0.55, 0.74, -0.005), 0.05, "chaotic", f"Wang & Sun (2005); {_DYSTS}",
     "Four-scroll quadratic attractor", burn_in=100)
_add("Lorenz-84", "x y z",
     {"x": {"1": 2.0, "x": -0.25, "y^2": -1.0, "z^2": -1.0},
      "y": {"1": 1.0, "y": -1.0, "x y": 1.0, "x z": -4.0},
      "z": {"z": -1.0, "x y": 4.0, "x z": 1.0}},
     (1.0, 1.0, 1.0), 0.02, "chaotic", "Lorenz (1984) Hadley circulation, a=1/4 b=4 F=8 G=1",
     "Atmospheric general circulation model", burn_in=50)
_add("Halvorsen", "x y z",
     {"x": {"x": -1.89, "y": -4.0, "z": -4.0, "y^2": -1.0},
      "y": {"x": -4.0, "y": -1.89, "z": -4.0, "z^2": -1.0},
      "z": {"x": -4.0, "y": -4.0, "z": -1.89, "x^2": -1.0}},
     (-1.48, -1.51, 2.04), 0.01, "chaotic", "Sprott, Elegant Chaos (2010), a=1.89",
     "Cyclically symmetric quadratic attractor, dense linear part", burn_in=20)

# --- cubic / higher-degree chaotic flows ----------------------------------
_add("Arneodo", "x y z",
     {"x": {"y": 1.0}, "y": {"z": 1.0}, "z": {"x": 5.5, "y": -4.5, "z": -1.0, "x^3": -1.0}},
     (-2.75, 0.19, 3.47), 0.02, "chaotic", f"Arneodo et al. (1981); {_DYSTS}",
     "Cubic jerk system", burn_in=50)
_add("Moore-Spiegel", "x y z",
     {"x": {"y": 1.0}, "y": {"z": 10.0}, "z": {"x": -4.0, "y": 9.0, "z": -1.0, "x^2 y": -1.0}},
     (-3.47, 19.67, -3.83), 0.01, "chaotic", f"Moore & Spiegel (1966); {_DYSTS}",
     "Thermally driven stellar convection, cubic", burn_in=50)
_add("Rabinovich-Fabrikant", "x y z",
     {"x": {"x": 0.87, "y": -1.0, "x^2 y": 1.0, "y z": 1.0},
      "y": {"x": 1.0, "y": 0.87, "x^3": -1.0, "x z": 3.0},
      "z": {"z": -2.2, "x y z": -2.0}},
     (-1.82, 0.83, 0.21), 0.01, "chaotic", f"Rabinovich & Fabrikant (1979); {_DYSTS}",
     "Plasma wave modulation, cubic, multiscale", burn_in=20)
_add("Aizawa", "x y z",
     {"x": {"x": -0.7, "y": -3.5, "x z": 1.0},
      "y": {"x": 3.5, "y": -0.7, "y z": 1.0},
      "z": {"1": 0.6, "z": 0.95, "z^3": -1.0 / 3.0, "x^2": -1.0, "y^2": -1.0,
            "x^2 z": -0.25, "y^2 z": -0.25, "x^3 z": 0.1}},
     (0.1, 0.0, 0.0), 0.01, "chaotic", "Aizawa (1982); Langford; Sprott, Elegant Chaos",
     "Torus-like attractor, degree 4, dense z equation", burn_in=50)

# --- trig flows -----------------------------------------------------------
_add("Thomas", "x y z",
     {"x": {"x": -0.208186, "sin(1 y)": 1.0}, "y": {"y": -0.208186, "sin(1 z)": 1.0},
      "z": {"z": -0.208186, "sin(1 x)": 1.0}},
     (0.1, 0.0, 0.0), 0.1, "chaotic", "Thomas (1999), b=0.208186",
     "Cyclically symmetric sine attractor, slow", burn_in=200)
_add("Adler", "p",
     {"p": {"1": 1.0, "sin(1 p)": -0.8}},
     (0.0,), 0.02, "limit cycle", "Adler (1946) phase-locking equation",
     "Drifting phase difference of two oscillators (Kuramoto pair), 1D")
_add("Josephson junction", "p v",
     {"p": {"v": 1.0}, "v": {"1": 1.2, "v": -0.5, "sin(1 p)": -1.0}},
     (0.0, 0.0), 0.01, "limit cycle", "RCSJ model, Stewart (1968); McCumber (1968)",
     "Biased damped pendulum in the running state", burn_in=20)

# --- 4D-6D chaotic flows --------------------------------------------------
_add("Rossler hyperchaos", "x y z w",
     {"x": {"y": -1.0, "z": -1.0}, "y": {"x": 1.0, "y": 0.25, "w": 1.0},
      "z": {"1": 3.0, "x z": 1.0}, "w": {"z": -0.5, "w": 0.05}},
     (-10.0, -6.0, 0.0, 10.0), 0.02, "chaotic", f"Rossler (1979); {_DYSTS}",
     "4D hyperchaos, spiky z", burn_in=100)
_add("Lorenz-Stenflo", "x y z w",
     {"x": {"x": -2.0, "y": 2.0, "w": 1.5}, "y": {"x": 26.0, "y": -1.0, "x z": -1.0},
      "z": {"z": -0.7, "x y": 1.0}, "w": {"x": -1.0, "w": -2.0}},
     (4.23, 9.09, 21.87, -1.41), 0.005, "chaotic", f"Stenflo (1996); {_DYSTS}",
     "Acoustic-gravity waves, 4D Lorenz extension", burn_in=20)
_add("Henon-Heiles", "x y p q",
     {"x": {"p": 1.0}, "y": {"q": 1.0}, "p": {"x": -1.0, "x y": -2.0},
      "q": {"y": -1.0, "x^2": -1.0, "y^2": 1.0}},
     (-0.062, 0.704, 0.188, 0.111), 0.05, "conservative", f"Henon & Heiles (1964); {_DYSTS}",
     "Hamiltonian galactic potential, 4D")
_names, _coefs = _lorenz96(4, 20.0)
_add("Lorenz-96 (N=4)", _names, _coefs, (-2.47, 0.1, 1.59, 10.21), 0.01, "chaotic",
     f"Lorenz (1996), F=20; {_DYSTS}", "Lorenz-96, 4 sites", burn_in=20)
_names, _coefs = _lorenz96(5, 8.0)
_add("Lorenz-96 (N=5)", _names, _coefs, (8.01, 8.0, 8.0, 8.0, 8.0), 0.01, "chaotic",
     "Lorenz (1996), F=8", "Lorenz-96, 5 sites", burn_in=30)
_names, _coefs = _lorenz96(6, 8.0)
_add("Lorenz-96 (N=6)", _names, _coefs, (8.01, 8.0, 8.0, 8.0, 8.0, 8.0), 0.01, "chaotic",
     "Lorenz (1996), F=8", "Lorenz-96, 6 sites", burn_in=30)
_names, _coefs = _competitive_lv4()
_add("Competitive LV (4 species)", _names, _coefs, (0.3, 0.4, 0.3, 0.4), 0.1, "chaotic",
     "Vano, Wildenberg, Anderson, Noel & Sprott (2006)",
     "Chaotic 4-species competition, slow", n_samples=8000, burn_in=500)

# --- neuron / chemical / limit-cycle oscillators --------------------------
_add("Hindmarsh-Rose", "x y z",
     {"x": {"1": 3.25, "y": 1.0, "z": -1.0, "x^2": 3.0, "x^3": -1.0},
      "y": {"1": 1.0, "y": -1.0, "x^2": -5.0},
      "z": {"1": 0.0384, "x": 0.024, "z": -0.006}},
     (-1.6, -10.0, 2.0), 0.05, "chaotic", "Hindmarsh & Rose (1984), I=3.25 r=0.006 s=4",
     "Bursting neuron, slow-fast (stiff)", n_samples=8000, burn_in=500)
_add("FitzHugh-Nagumo", "v w",
     {"v": {"1": 0.5, "v": 1.0, "w": -1.0, "v^3": -1.0 / 3.0},
      "w": {"1": 0.056, "v": 0.08, "w": -0.064}},
     (0.0, 0.0), 0.05, "limit cycle", "FitzHugh (1961); Nagumo (1962), I=0.5 a=0.7 b=0.8 eps=0.08",
     "Excitable neuron relaxation oscillation", burn_in=100)
_add("Brusselator", "x y",
     {"x": {"1": 1.0, "x": -4.0, "x^2 y": 1.0}, "y": {"x": 3.0, "x^2 y": -1.0}},
     (1.0, 1.0), 0.01, "limit cycle", "Prigogine & Lefever (1968), a=1 b=3",
     "Autocatalytic chemical oscillator", burn_in=30)
_add("Selkov", "x y",
     {"x": {"x": -1.0, "y": 0.08, "x^2 y": 1.0}, "y": {"1": 0.6, "y": -0.08, "x^2 y": -1.0}},
     (0.5, 1.5), 0.02, "limit cycle", "Sel'kov (1968); Strogatz (2015) Ex. 7.3.2, a=0.08 b=0.6",
     "Glycolysis oscillator", burn_in=100)
_add("Oregonator", "x y z",
     {"x": {"x": 77.27, "y": 77.27, "x y": -77.27, "x^2": -77.27 * 8.375e-6},
      "y": {"y": -1.0 / 77.27, "z": 1.0 / 77.27, "x y": -1.0 / 77.27},
      "z": {"x": 0.161, "z": -0.161}},
     (1.0, 2.0, 3.0), 0.1, "limit cycle", "Field & Noyes (1974) scaled Oregonator; Hairer & Wanner",
     "Belousov-Zhabotinsky reaction, very stiff", n_samples=12000, burn_in=50)
_add("Van der Pol (mu=5)", "x y",
     {"x": {"y": 1.0}, "y": {"x": -1.0, "y": 5.0, "x^2 y": -5.0}},
     (2.0, 0.0), 0.01, "limit cycle", "van der Pol (1926), mu=5",
     "Relaxation oscillation, stiff-ish", burn_in=20)
_add("Rayleigh", "x y",
     {"x": {"y": 1.0}, "y": {"x": -1.0, "y": 2.0, "y^3": -2.0 / 3.0}},
     (1.0, 0.0), 0.01, "limit cycle", "Rayleigh (1883) oscillator, mu=2",
     "x'' - mu (x' - x'^3/3) + x = 0", burn_in=20)
_add("Coupled Van der Pol", "x y u v",
     {"x": {"y": 1.0}, "y": {"x": -1.2, "y": 1.0, "u": 0.2, "x^2 y": -1.0},
      "u": {"v": 1.0}, "v": {"x": 0.2, "u": -1.7, "v": 1.0, "u^2 v": -1.0}},
     (2.0, 0.0, -1.0, 0.5), 0.02, "limit cycle", "Diffusively coupled van der Pol pair (Rand & Holmes 1980), mu=1 k=0.2",
     "Two detuned coupled relaxation oscillators", burn_in=20)
_add("Hopf normal form", "x y",
     {"x": {"x": 0.1, "y": -1.0, "x^3": -1.0, "x y^2": -1.0},
      "y": {"x": 1.0, "y": 0.1, "x^2 y": -1.0, "y^3": -1.0}},
     (0.02, 0.0), 0.02, "limit cycle", "Supercritical Hopf normal form (Guckenheimer & Holmes 1983), mu=0.1",
     "Slow growth onto a small circular limit cycle")
_add("Stuart-Landau", "x y",
     {"x": {"x": 1.0, "y": -2.0, "x^3": -1.0, "x^2 y": 1.0, "x y^2": -1.0, "y^3": 1.0},
      "y": {"x": 2.0, "y": 1.0, "x^3": -1.0, "x^2 y": -1.0, "x y^2": -1.0, "y^3": -1.0}},
     (0.01, 0.0), 0.01, "limit cycle", "Stuart (1960); Landau (1944), mu=1 omega=2 beta=1",
     "Complex Ginzburg-Landau oscillator with shear, dense cubic")
_add("Bautin normal form", "x y",
     {"x": {"x": 0.05, "y": -1.0, "x^3": 1.0, "x y^2": 1.0,
            "x^5": -1.0, "x^3 y^2": -2.0, "x y^4": -1.0},
      "y": {"x": 1.0, "y": 0.05, "x^2 y": 1.0, "y^3": 1.0,
            "x^4 y": -1.0, "x^2 y^3": -2.0, "y^5": -1.0}},
     (0.2, 0.0), 0.02, "limit cycle", "Generalised Hopf (Bautin) normal form, Kuznetsov (2004), mu=0.05 l1=1",
     "Quintic normal form, growth onto a large limit cycle")

# --- damped / conservative / linear / growth ------------------------------
_add("Linear damped oscillator", "x y",
     {"x": {"x": -0.1, "y": 2.0}, "y": {"x": -2.0, "y": -0.1}},
     (2.0, 0.0), 0.01, "linear", "Brunton, Proctor & Kutz (2016) PNAS, Fig. 2",
     "2D linear spiral sink")
_add("Linear 3D", "x y z",
     {"x": {"x": -0.1, "y": 2.0}, "y": {"x": -2.0, "y": -0.1}, "z": {"z": -0.3}},
     (2.0, 0.0, 1.0), 0.01, "linear", "Brunton, Proctor & Kutz (2016) PNAS, Fig. 2",
     "3D linear system, decaying z", n_samples=2500)
_add("Coupled springs", "x y u v",
     {"x": {"u": 1.0}, "y": {"v": 1.0}, "u": {"x": -2.0, "y": 1.0}, "v": {"x": 1.0, "y": -2.0}},
     (1.0, 0.0, 0.0, 0.0), 0.02, "linear", "Two equal masses, three equal springs (normal modes)",
     "Undamped 4D linear oscillator, beating")
_add("Cubic oscillator", "x y",
     {"x": {"x^3": -0.1, "y^3": 2.0}, "y": {"x^3": -2.0, "y^3": -0.1}},
     (2.0, 0.0), 0.01, "damped", "Brunton, Proctor & Kutz (2016) PNAS, Fig. 2",
     "Damped cubic oscillator, purely cubic terms", n_samples=2500)
_add("Duffing", "x y",
     {"x": {"y": 1.0}, "y": {"x": -1.0, "y": -0.1, "x^3": -5.0}},
     (2.0, 0.0), 0.02, "damped", "Duffing (1918), hardening spring, delta=0.1 alpha=1 beta=5",
     "Unforced damped hardening oscillator")
_add("Double-well Duffing", "x y",
     {"x": {"y": 1.0}, "y": {"x": 1.0, "y": -0.05, "x^3": -1.0}},
     (2.0, 0.0), 0.02, "damped", "Holmes (1979) double-well Duffing, unforced, delta=0.05",
     "Damped motion across and into a double well")
_add("Damped predator-prey", "x y",
     {"x": {"x": 1.0, "x^2": -0.02, "x y": -0.5}, "y": {"y": -1.0, "x y": 0.25}},
     (6.0, 3.0), 0.02, "damped", "Lotka-Volterra with logistic prey (Murray 2002, Ch. 3)",
     "Spiral into the coexistence equilibrium")
_add("SIRS", "s i",
     {"s": {"1": 0.02, "s": -0.02, "i": -0.02, "s i": -3.0}, "i": {"i": -1.0, "s i": 3.0}},
     (0.99, 0.01), 0.02, "damped", "Kermack & McKendrick (1927) SIR with waning immunity (Hethcote 2000), R=1-s-i",
     "Epidemic waves damping to the endemic state")
_add("Logistic", "x",
     {"x": {"x": 0.15, "x^2": -0.015}},
     (0.1,), 0.01, "growth", "Verhulst (1838), r=0.15 K=10",
     "1D sigmoid growth to carrying capacity")


def get_system(name):
    """A zoo system, or one of the held-out systems (engine/holdout.py)."""
    if name in ZOO:
        return ZOO[name]
    from engine.holdout import HOLDOUT
    return HOLDOUT[name]


def make_zoo_dataset(name, noise=0.0, n_samples=None, dt=None, seed=0,
                     train_frac=0.8, x0=None):
    """
    One Dataset (same class as engine.benchmarks.make_dataset) from a zoo
    (or held-out) system. Noise is RELATIVE to each variable's std, as in the
    benchmark.
    """
    s = get_system(name)
    n = n_samples or s.n_samples
    dt = dt or s.dt
    with contextlib.redirect_stdout(io.StringIO()):
        t, X_clean = s.simulate(n, dt, x0)
    rng = np.random.default_rng(seed)
    X = X_clean + rng.normal(size=X_clean.shape) * (noise * X_clean.std(axis=0))
    spec = dict(system=name, noise=float(noise), dt=float(dt), n_samples=int(n),
                seed=int(seed), train_frac=float(train_frac), params={},
                x0=[float(v) for v in (x0 if x0 is not None else s.x0)],
                burn_in=float(s.burn_in), source="zoo")
    return Dataset(system=name, var_names=list(s.var_names), t=t, X=X, X_clean=X_clean,
                   split=int(round(train_frac * n)), spec=spec,
                   true_coefficients={v: dict(c) for v, c in s.coefficients.items()},
                   features=measure_features(t, X))
