# Held-out validation

16 systems that are not in the zoo, 288 datasets (same noise / length / seed grid as the training data), 218 with a usable winner (70 where no method found the equations are left out of the recommender tables, as in training).

Nothing was tuned on these systems: the list was fixed before any method was run on it (engine/holdout.py), the classifier was trained on the zoo only (59 systems, 928 datasets), and the suggester's and the rules' cut-offs come from the zoo and the five demo systems.

## Reading the results (2026-12-06; hand-written, not regenerated)

**The sin/cos rule** (the reason this check was built; see
docs/suggester_validation.md, "sin/cos stand-ins").
- The stand-in failure did not come back. Of 234 datasets from the 13
  polynomial systems, sin/cos was chosen on 1 (T system, 10% noise, 1000
  samples), and that one is not wrong.
- Frictionless pendulum: sin/cos on 16 of 18, median error 0.002.
- Theta neuron (a phase that keeps winding, only tried since the fix):
  sin/cos on 10 of 18. Right on every 1000-sample dataset up to 5% noise;
  on most noisy 5000-sample datasets it stays polynomial (error 0.32).
- The predicted cost shows up. Coupled pendulums has sin(theta) and theta in
  one equation; the suggester read that as a stand-in and never chose
  sin/cos (0 of 18). No method does well there (16 of 18 datasets have no
  usable winner, and the fixed poly + sin/cos config has median error 3.7),
  so the rule is not what stands between this system and recovery. But the
  reason it gives ("a stand-in for a cubic term") is false for this system.

**New failures of the suggester.** Not fixed: fixing them against this list
would turn it into an in-sample check.
- Schnakenberg: wrong equations on all 18 datasets (median error 3.5), where
  SINDy-weak has median 0.05. It picked degree 4 on 9 datasets and degree 2
  on 8; the truth is degree 3.
- Euler rigid body: wrong on 10 of 18. The fixed methods are wrong on 16.
- May-Leonard: every method fails on every dataset. With alpha + beta = 2
  the total x + y + z settles at exactly 1, so the constant column equals
  x + y + z and the equations cannot be identified from one trajectory. It
  stays in the list (a system is dropped only if it does not simulate) as a
  case where the right answer is "this cannot be told from these data".

**Recommenders.**
- The hybrid has the fewest wrong equations (2.8%), then the classifier
  alone (3.2%) and the rules alone (4.1%). None of those gaps is
  demonstrated: every interval spans 0 except capped error against the
  rules, whose interval ends at -0.000. Read it as: the hybrid is no worse
  than either of its parts. It is not shown to be better.
- On wrong equations all three are close to always using SINDy-weak (4.6%).
  They name the exact winner more often (hybrid 63%, classifier 67%,
  always SINDy-weak 53%, rules 28%).
- The tables leave out 70 of 288 datasets where no method found the
  equations (24%, against 15% on the zoo). The recommenders are not scored
  on telling the user that nothing will work.
- 16 systems is a small sample: one system changes a rate by several points.

## Recommenders

| strategy | picks the winner | picks a contender | median extra coef error | mean extra coef error | worst extra coef error | capped extra coef error | wrong equations | mean extra seconds |
|---|---|---|---|---|---|---|---|---|
| classifier (unseen systems) | 0.665 | 0.853 | 0.000 | 0.106 | 3.801 | 0.071 | 0.032 | 0.053 |
| rules recommender | 0.280 | 0.798 | 0.001 | 0.377 | 52.362 | 0.096 | 0.041 | 0.075 |
| hybrid: classifier within rules' top 3 | 0.633 | 0.885 | 0.000 | 0.156 | 18.073 | 0.062 | 0.028 | 0.058 |
| always SINDy-poly | 0.165 | 0.523 | 0.014 | 1.170 | 76.481 | 0.252 | 0.128 | -0.294 |
| always SINDy-weak | 0.528 | 0.725 | 0.000 | 1.037 | 73.792 | 0.169 | 0.046 | 0.179 |
| always SINDy-suggested | 0.216 | 0.761 | 0.001 | 0.529 | 44.656 | 0.106 | 0.069 | 0.051 |

*Wrong equations* is the share of picks with coefficient error of 1 or more (an empty model scores exactly 1); *capped* counts any error above 1 as 1.

## The hybrid against the others

Negative = hybrid better. Intervals resample whole systems; one that spans 0 is not a demonstrated difference.

| hybrid vs | score | difference | 95% interval | shown? |
|---|---|---|---|---|
| rules recommender | capped extra coef error | -0.035 | [-0.086, -0.000] | yes |
| rules recommender | wrong equations | -0.014 | [-0.077, +0.034] | no (spans 0) |
| classifier (unseen systems) | capped extra coef error | -0.009 | [-0.039, +0.013] | no (spans 0) |
| classifier (unseen systems) | wrong equations | -0.005 | [-0.027, +0.013] | no (spans 0) |
| always SINDy-suggested | capped extra coef error | -0.044 | [-0.190, +0.055] | no (spans 0) |
| always SINDy-suggested | wrong equations | -0.041 | [-0.186, +0.043] | no (spans 0) |

## The suggester's library

Every dataset, including those where nothing worked.

- Chose sin/cos on 27 of 288 datasets, 1 of them from polynomial systems (234 polynomial datasets in all): the stand-in failure the 2026-12-06 rule was built to stop.
- Systems that truly have sin/cos: sin/cos chosen on 26 of 54 datasets.

| system | true | datasets | library_right | degree_right | wrong_equations |
|---|---|---|---|---|---|
| Sprott C | degree 2 | 18 | 1.00 | 1.00 | 0.00 |
| Sprott F | degree 2 | 18 | 1.00 | 1.00 | 0.00 |
| Sprott G | degree 2 | 18 | 1.00 | 1.00 | 0.00 |
| Sprott H | degree 2 | 18 | 1.00 | 1.00 | 0.00 |
| Liu | degree 2 | 18 | 1.00 | 1.00 | 0.00 |
| T system | degree 2 | 18 | 0.94 | 1.00 | 0.00 |
| Cubic Chua | degree 3 | 18 | 1.00 | 0.56 | 0.22 |
| Van der Pol-Duffing | degree 3 | 18 | 1.00 | 1.00 | 0.00 |
| Pullen-Edmonds | degree 3 | 18 | 1.00 | 0.89 | 0.22 |
| May-Leonard | degree 2 | 18 | 1.00 | 0.89 | 1.00 |
| Euler rigid body | degree 2 | 18 | 1.00 | 0.89 | 0.56 |
| Schnakenberg | degree 3 | 18 | 1.00 | 0.06 | 1.00 |
| Harmonic oscillator | degree 1 | 18 | 1.00 | 0.67 | 0.00 |
| Coupled pendulums | degree 1 + sin/cos | 18 | 0.00 | 1.00 | 0.00 |
| Theta neuron | degree 0 + sin/cos | 18 | 0.56 | 1.00 | 0.00 |
| Frictionless pendulum | degree 1 + sin/cos | 18 | 0.89 | 1.00 | 0.00 |

## Wrong equations per method and system

| system | SINDy-ensemble | SINDy-poly | SINDy-poly+trig | SINDy-suggested | SINDy-trig | SINDy-weak |
|---|---|---|---|---|---|---|
| Sprott C | 0.00 | 0.00 | 0.44 | 0.00 | 1.00 | 0.00 |
| Sprott F | 0.00 | 0.00 | 0.44 | 0.00 | 1.00 | 0.00 |
| Sprott G | 0.00 | 0.00 | 0.50 | 0.00 | 1.00 | 0.00 |
| Sprott H | 0.00 | 0.00 | 0.39 | 0.00 | 1.00 | 0.00 |
| Liu | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 |
| T system | 0.00 | 0.00 | 0.06 | 0.00 | 1.00 | 0.00 |
| Cubic Chua | 0.83 | 0.89 | 0.89 | 0.22 | 1.00 | 0.78 |
| Van der Pol-Duffing | 0.00 | 0.00 | 0.61 | 0.00 | 1.00 | 0.00 |
| Pullen-Edmonds | 0.39 | 0.33 | 0.83 | 0.22 | 1.00 | 0.28 |
| May-Leonard | 0.89 | 0.89 | 0.89 | 1.00 | 1.00 | 0.89 |
| Euler rigid body | 0.89 | 0.89 | 0.89 | 0.56 | 1.00 | 0.89 |
| Schnakenberg | 0.56 | 0.83 | 1.00 | 1.00 | 1.00 | 0.28 |
| Harmonic oscillator | 0.33 | 0.44 | 0.89 | 0.00 | 1.00 | 0.22 |
| Coupled pendulums | 0.72 | 0.72 | 0.78 | 0.00 | 1.00 | 0.33 |
| Theta neuron | 0.00 | 0.00 | 0.11 | 0.00 | 1.00 | 0.00 |
| Frictionless pendulum | 0.06 | 0.11 | 0.67 | 0.00 | 1.00 | 0.00 |
| ALL | 0.29 | 0.32 | 0.59 | 0.19 | 1.00 | 0.23 |
