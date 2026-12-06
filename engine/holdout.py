"""
Held-out systems: known ODE systems that are NOT in the zoo (engine/zoo.py),
so nothing in the suggester, the rules or the learned recommender was tuned
or trained on them. scripts/validate_holdout.py scores everything here.

Rules for this file:
  * a system here must never be used to choose a rule, a cut-off or a model;
    if it is, move it to the zoo and say so in docs/holdout_validation.md,
  * the list was fixed on 2026-12-06 BEFORE any method was run on it. A
    system may only be dropped because it does not simulate (unbounded or
    stalling), never because of how the methods do on it,
  * same format and rules as the zoo (see engine/zoo.py).

The mix follows the zoo's: mostly polynomial, a few with sin/cos. "Coupled
pendulums" is here on purpose: it keeps sin(theta) and theta in one equation,
the pattern the suggester's stand-in rule refuses.
"""
from engine.zoo import ZOO, ZooSystem

HOLDOUT = {}


def _add(name, var_names, coefficients, x0, dt, kind, source, description, burn_in=0.0):
    assert name not in ZOO, name
    HOLDOUT[name] = ZooSystem(
        name=name, var_names=tuple(var_names.split()), coefficients=coefficients,
        x0=tuple(float(v) for v in x0), dt=dt, burn_in=burn_in,
        kind=kind, source=source, description=description)


# --- 3D quadratic chaotic flows -------------------------------------------
_add("Sprott C", "x y z",
     {"x": {"y z": 1.0}, "y": {"x": 1.0, "y": -1.0}, "z": {"1": 1.0, "x^2": -1.0}},
     (0.05, 0.05, 0.05), 0.05, "chaotic", "Sprott (1994) case C",
     "Simple quadratic chaotic flow", burn_in=50)
_add("Sprott F", "x y z",
     {"x": {"y": 1.0, "z": 1.0}, "y": {"x": -1.0, "y": 0.5}, "z": {"x^2": 1.0, "z": -1.0}},
     (0.05, 0.05, 0.05), 0.05, "chaotic", "Sprott (1994) case F",
     "Simple quadratic chaotic flow", burn_in=50)
_add("Sprott G", "x y z",
     {"x": {"x": 0.4, "z": 1.0}, "y": {"x z": 1.0, "y": -1.0}, "z": {"x": -1.0, "y": 1.0}},
     (0.05, 0.05, 0.05), 0.05, "chaotic", "Sprott (1994) case G",
     "Simple quadratic chaotic flow", burn_in=50)
_add("Sprott H", "x y z",
     {"x": {"y": -1.0, "z^2": 1.0}, "y": {"x": 1.0, "y": 0.5}, "z": {"x": 1.0, "z": -1.0}},
     (0.05, 0.05, 0.05), 0.05, "chaotic", "Sprott (1994) case H",
     "Simple quadratic chaotic flow", burn_in=50)
_add("Liu", "x y z",
     {"x": {"x": -10.0, "y": 10.0}, "y": {"x": 40.0, "x z": -1.0},
      "z": {"z": -2.5, "x^2": 4.0}},
     (2.2, 2.4, 28.0), 0.004, "chaotic", "Liu, Liu, Liu & Liu (2004), a=10 b=40 c=2.5 k=1 h=4",
     "Lorenz-like flow with an x^2 term instead of x y", burn_in=10)
_add("T system", "x y z",
     {"x": {"x": -2.1, "y": 2.1}, "y": {"x": 27.9, "x z": -2.1},
      "z": {"z": -0.6, "x y": 1.0}},
     (0.1, -0.3, 0.2), 0.01, "chaotic", "Tigan & Opris (2008), a=2.1 b=0.6 c=30",
     "Lorenz-like flow without the -y term", burn_in=20)

# --- cubic ------------------------------------------------------------------
_add("Cubic Chua", "x y z",
     {"x": {"x": 1.43, "y": 10.0, "x^3": -10.0}, "y": {"x": 1.0, "y": -1.0, "z": 1.0},
      "z": {"y": -16.0}},
     (0.1, 0.0, 0.0), 0.02, "chaotic", "Chua circuit with a cubic nonlinearity "
     "(Zhong 1994): alpha=10 beta=16 c=-0.143",
     "Double scroll from a smooth cubic resistor", burn_in=50)
_add("Van der Pol-Duffing", "x y",
     {"x": {"y": 1.0}, "y": {"x": -1.0, "y": 1.0, "x^2 y": -1.0, "x^3": -0.5}},
     (1.0, 0.0), 0.02, "limit cycle", "van der Pol oscillator with a Duffing spring, "
     "mu=1 beta=0.5", "Limit cycle with two cubic terms", burn_in=30)
_add("Pullen-Edmonds", "x y u v",
     {"x": {"u": 1.0}, "y": {"v": 1.0}, "u": {"x": -1.0, "x y^2": -2.0},
      "v": {"y": -1.0, "x^2 y": -2.0}},
     (1.0, 0.5, 0.0, 0.8), 0.02, "conservative", "Pullen & Edmonds (1981): "
     "H = (u^2+v^2)/2 + (x^2+y^2)/2 + x^2 y^2",
     "Two oscillators coupled by a quartic potential")

# --- quadratic, not chaotic -------------------------------------------------
_add("May-Leonard", "x y z",
     {"x": {"x": 1.0, "x^2": -1.0, "x y": -0.5, "x z": -1.5},
      "y": {"y": 1.0, "x y": -1.5, "y^2": -1.0, "y z": -0.5},
      "z": {"z": 1.0, "x z": -0.5, "y z": -1.5, "z^2": -1.0}},
     (0.6, 0.2, 0.2), 0.05, "conservative", "May & Leonard (1975), alpha=0.5 beta=1.5 "
     "(alpha+beta=2: periodic orbits)", "Three competitors chasing each other in a cycle",
     burn_in=50)
_add("Euler rigid body", "x y z",
     {"x": {"y z": -1.0}, "y": {"x z": 1.0}, "z": {"x y": -1.0 / 3.0}},
     (1.0, 0.5, 0.8), 0.02, "conservative", "Euler's equations for a free rigid body, "
     "moments of inertia 1, 2, 3", "Angular velocity of a tumbling body: cross terms only")
_add("Schnakenberg", "x y",
     {"x": {"1": 0.05, "x": -1.0, "x^2 y": 1.0}, "y": {"1": 0.5, "x^2 y": -1.0}},
     (1.0, 1.0), 0.05, "limit cycle", "Schnakenberg (1979), a=0.05 b=0.5",
     "Chemical oscillator with a cubic autocatalytic step", burn_in=50)

# --- linear -----------------------------------------------------------------
_add("Harmonic oscillator", "x y",
     {"x": {"y": 1.0}, "y": {"x": -4.0}},
     (1.0, 0.0), 0.01, "linear", "undamped linear oscillator, omega=2",
     "The simplest oscillation")

# --- sin/cos ----------------------------------------------------------------
_add("Coupled pendulums", "theta1 theta2 omega1 omega2",
     {"theta1": {"omega1": 1.0}, "theta2": {"omega2": 1.0},
      "omega1": {"sin(1 theta1)": -1.0, "theta1": -0.5, "theta2": 0.5},
      "omega2": {"sin(1 theta2)": -1.0, "theta1": 0.5, "theta2": -0.5}},
     (2.0, -0.5, 0.0, 0.0), 0.02, "conservative", "two pendulums joined by a torsion "
     "spring, k=0.5", "sin(theta) and theta in the same equation")
_add("Theta neuron", "theta",
     {"theta": {"1": 1.5, "cos(1 theta)": -0.5}},
     (0.0,), 0.02, "limit cycle", "Ermentrout & Kopell (1986) theta model, I=0.5",
     "A phase that keeps winding, with a cos term")
_add("Frictionless pendulum", "theta omega",
     {"theta": {"omega": 1.0}, "omega": {"sin(1 theta)": -1.0}},
     (2.5, 0.0), 0.02, "conservative", "undamped pendulum, released at 2.5 rad",
     "Large swings without damping")
