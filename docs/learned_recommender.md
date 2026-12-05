# Learned recommender: first results

61 systems, 1098 datasets, 929 with a usable winner (169 where no method found the equations were left out).

Win rule (engine/labels.py): smallest coefficient error; a method within max(0.02, 10% of best) that is 2x and 0.5 s faster takes the win.

## Who wins

| winner | count |
|---|---|
| SINDy-weak | 537 |
| SINDy-suggested | 247 |
| SINDy-poly | 83 |
| SINDy-poly+trig | 37 |
| SINDy-ensemble | 25 |

## Classifier vs rules vs hybrid (classifier scored on systems it never saw)

| strategy | picks the winner | picks a contender | median extra coef error | mean extra coef error | worst extra coef error | capped extra coef error | wrong equations | mean extra seconds |
|---|---|---|---|---|---|---|---|---|
| classifier (unseen systems) | 0.615 | 0.773 | 0.000 | 1.161 | 171.080 | 0.146 | 0.112 | -0.003 |
| rules recommender | 0.332 | 0.770 | 0.001 | 0.546 | 104.009 | 0.114 | 0.087 | -0.034 |
| hybrid: classifier within rules' top 3 | 0.614 | 0.804 | 0.000 | 0.501 | 104.009 | 0.118 | 0.088 | 0.005 |
| always SINDy-poly | 0.089 | 0.489 | 0.022 | 1.147 | 32.391 | 0.304 | 0.231 | -0.265 |
| always SINDy-weak | 0.578 | 0.703 | 0.000 | 0.885 | 81.726 | 0.187 | 0.153 | 0.084 |
| always SINDy-suggested | 0.266 | 0.717 | 0.002 | 0.877 | 171.080 | 0.127 | 0.088 | -0.054 |

*Capped extra coef error* counts any coefficient error above 1 as 1 (an empty model scores exactly 1, so beyond that the equations are no better than none); *wrong equations* is the share of picks with error of 1 or more. The uncapped mean is decided by a few blow-ups (errors of 100+).

## The hybrid against the others

Negative = hybrid better. Intervals resample whole systems; one that spans 0 is not a demonstrated difference.

| hybrid vs | score | difference | 95% interval | shown? |
|---|---|---|---|---|
| rules recommender | capped extra coef error | 0.004 | [-0.029, +0.039] | no (spans 0) |
| rules recommender | wrong equations | 0.001 | [-0.029, +0.034] | no (spans 0) |
| classifier (unseen systems) | capped extra coef error | -0.028 | [-0.058, -0.005] | yes |
| classifier (unseen systems) | wrong equations | -0.024 | [-0.054, -0.001] | yes |
| always SINDy-suggested | capped extra coef error | -0.009 | [-0.057, +0.042] | no (spans 0) |
| always SINDy-suggested | wrong equations | 0.000 | [-0.046, +0.051] | no (spans 0) |

## How the hybrid was chosen (design notes, 2026-12-05; not regenerated)

Explored on the out-of-system results of the first 61-system run (59 systems
with a usable winner). Numbers below are from that exploration.

- **Disagreements.** The classifier's confidence barely separates the
  datasets where it beat the rules (median 0.46) from those where the rules
  beat it (0.42), so a confidence gate has little to work with. Its large
  losses come from picking SINDy-suggested over SINDy-weak and SINDy-poly+trig
  on a few systems (Logistic: poly+trig every time at 81% confidence, errors
  15 to 62); its wins are mostly SINDy-weak over SINDy-suggested at higher noise.
- **Variants tried** (capped extra error / wrong equations): classifier alone
  0.146 / 11.2%; rules alone 0.136 / 11.0%; confidence gate (classifier if
  p >= 0.5, else rules) 0.125 / 9.5%; classifier within the rules' top 2
  0.133 / 10.8%; within the rules' "worth trying or better" set 0.122 / 9.4%;
  **within the rules' top 3 0.117 / 8.8%** (adopted; the prototype broke ties
  in the rules' ranking slightly differently, so the table above, from the
  adopted code, shows 0.119 / 8.9%).
- **Cost-aware classifiers (not adopted).** Weighting each dataset by how much
  a wrong pick costs there: 0.141 / 10.9%. Predicting each method's capped
  error with a forest and picking the smallest: 0.144 / 11.4%. Neither beat
  the plain classifier inside the rules' top 3.
- **Selection optimism.** Choosing the variant on all other systems and
  scoring it on the held-out one picks top-3 for 58 of 59 systems but scores
  0.129 / 10.0%: much of top-3's edge comes from one system (Logistic, where
  the classifier's and the rules' first choices both blow up and the hybrid
  picks SINDy-suggested). Without Logistic the hybrid still beats the rules,
  by 1.6 points of wrong equations. A real check needs systems not in the zoo.
- These notes used the rules as they were then; the tables above rescore the
  rules as they are now (see the SINDy-weak rule below).

## SINDy-weak rule (2026-12-05; not regenerated)

The rules gave SINDy-weak 0 points on clean data ("ties with derivative-based
SINDy") although it won most datasets. Rule points are recomputed from each
dataset's stored suggester measurements (exact: it reproduces all stored
points), so variants were scored without re-running fits. Systems were split
by a hash of their name: 36 design systems (548 datasets) to choose the rule,
23 check systems (381) to test it.

- **What the design half showed.** The degree the suggester picks matters
  more than noise. SINDy-weak's library is fixed at degree 3: where the data
  need degree 3 or more it went wrong on 0-5% of datasets (SINDy-suggested
  11-20%); where degree 2 suffices, 12-19% (SINDy-suggested 0-6%), even at
  high noise, where the rules gave it +3. Its high win rate on clean data is
  mostly wins by tiny margins: SINDy-suggested lands close to the best more often.
- **Variants** (rules' first choice, wrong equations; design / check):
  current 12.2% / 9.2%; +2 at degree >= 3 and -2 at degree <= 2: 12.0% on
  design, and the hybrid got worse (8.6% -> 9.5%: SINDy-weak dropped out of
  its top 3, letting worse methods in); +2 at degree >= 3 only: 11.3% / 9.2%;
  **+2 at degree >= 3, -1 at >= 5% noise when degree <= 2: 10.0% / 6.8%**
  (adopted). A +1 on all clean data changed no pick and was dropped. The
  hybrid's picks are unchanged by the adopted rule in both halves.
- **Check half, adopted vs current** (system bootstrap): wrong equations
  -2.4 points [-5.4, 0.0]; capped extra error -0.027 [-0.057, -0.003]; first
  choices changed on 53 datasets in 17 of 23 systems.
- **Costs.** The rules name the exact winner less often (check half 36% ->
  32%): SINDy-weak often wins by tiny margins where SINDy-suggested is also
  right. On noisy Lorenz and Rossler (degree 2) SINDy-weak is better and no
  longer the rules' first choice, but it stays in their top 3, where the
  hybrid still picks it. Caveat: the final form was settled after a first
  look at the check half (the -1 part's check numbers had not been seen).

## Where they disagree

| better | count |
|---|---|
| tie | 387 |
| classifier | 122 |
| rules | 120 |

| system | noise | n_samples | seed | winner | classifier_pick | rules_top | classifier_extra_error | rules_extra_error | better |
|---|---|---|---|---|---|---|---|---|---|
| Adler | 0.100 | 1000 | 0 | SINDy-poly+trig | SINDy-suggested | SINDy-weak | 0.723 | 0.990 | classifier |
| Aizawa | 0.010 | 1000 | 0 | SINDy-poly | SINDy-poly | SINDy-suggested | 0.000 | 0.150 | classifier |
| Aizawa | 0.010 | 1000 | 1 | SINDy-poly | SINDy-poly | SINDy-suggested | 0.000 | 0.150 | classifier |
| Aizawa | 0.010 | 5000 | 0 | SINDy-ensemble | SINDy-weak | SINDy-suggested | 0.002 | 0.148 | classifier |
| Aizawa | 0.010 | 5000 | 1 | SINDy-ensemble | SINDy-weak | SINDy-suggested | 0.002 | 0.147 | classifier |
| Aizawa | 0.030 | 5000 | 0 | SINDy-poly | SINDy-weak | SINDy-suggested | 0.000 | 0.146 | classifier |
| Aizawa | 0.030 | 5000 | 1 | SINDy-poly | SINDy-weak | SINDy-suggested | 0.000 | 0.145 | classifier |
| Aizawa | 0.100 | 1000 | 0 | SINDy-suggested | SINDy-suggested | SINDy-weak | 0.000 | 0.787 | classifier |
| Aizawa | 0.100 | 1000 | 1 | SINDy-suggested | SINDy-suggested | SINDy-weak | 0.000 | 0.283 | classifier |
| Aizawa | 0.050 | 5000 | 0 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 0.144 | classifier |
| Aizawa | 0.050 | 5000 | 1 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 0.142 | classifier |
| Aizawa | 0.100 | 5000 | 0 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 0.133 | classifier |
| Aizawa | 0.100 | 5000 | 1 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 0.130 | classifier |
| Arneodo | 0.010 | 1000 | 1 | SINDy-poly | SINDy-weak | SINDy-suggested | 0.002 | 2.865 | classifier |
| Arneodo | 0.010 | 5000 | 0 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 2.513 | classifier |
| Arneodo | 0.010 | 5000 | 1 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 2.511 | classifier |
| Arneodo | 0.030 | 5000 | 0 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 2.494 | classifier |
| Arneodo | 0.030 | 5000 | 1 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 2.489 | classifier |
| Arneodo | 0.050 | 5000 | 0 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 2.451 | classifier |
| Arneodo | 0.100 | 1000 | 0 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 0.723 | classifier |
| Arneodo | 0.100 | 1000 | 1 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 0.718 | classifier |
| Burke-Shaw | 0.050 | 1000 | 1 | SINDy-suggested | SINDy-suggested | SINDy-weak | 0.000 | 2.021 | classifier |
| Burke-Shaw | 0.100 | 1000 | 0 | SINDy-suggested | SINDy-suggested | SINDy-weak | 0.000 | 4.944 | classifier |
| Chen | 0.030 | 5000 | 0 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 0.033 | classifier |
| Chen | 0.030 | 5000 | 1 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 0.029 | classifier |
| Chen | 0.050 | 1000 | 0 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 0.224 | classifier |
| Chen-Lee | 0.030 | 5000 | 0 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 0.139 | classifier |
| Chen-Lee | 0.030 | 5000 | 1 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 0.136 | classifier |
| Chen-Lee | 0.050 | 1000 | 0 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 0.207 | classifier |
| Chen-Lee | 0.050 | 1000 | 1 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 0.226 | classifier |
| Chen-Lee | 0.050 | 5000 | 0 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 0.352 | classifier |
| Chen-Lee | 0.050 | 5000 | 1 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 0.102 | classifier |
| Coupled Van der Pol | 0.050 | 1000 | 0 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 0.035 | classifier |
| Cubic oscillator | 0.030 | 1000 | 1 | SINDy-suggested | SINDy-suggested | SINDy-weak | 0.000 | 0.043 | classifier |
| Dadras | 0.100 | 1000 | 0 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 0.047 | classifier |
| Dadras | 0.100 | 1000 | 1 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 0.056 | classifier |
| Dadras | 0.100 | 5000 | 0 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 0.053 | classifier |
| Dadras | 0.100 | 5000 | 1 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 0.059 | classifier |
| Damped predator-prey | 0.100 | 1000 | 1 | SINDy-suggested | SINDy-suggested | SINDy-weak | 0.000 | 1.289 | classifier |
| Damped predator-prey | 0.100 | 5000 | 0 | SINDy-suggested | SINDy-suggested | SINDy-weak | 0.000 | 0.184 | classifier |

## Most used features (final model)

| index | 0 |
|---|---|
| sg_explainable_unexpl | 0.032 |
| f_scale_ratio | 0.032 |
| sg_column_norm_ratio | 0.030 |
| sg_scale_ratio | 0.029 |
| sg_plateau_hi | 0.027 |
| sg_min_kept_coef | 0.027 |
| f_std_min | 0.026 |
| f_std_max | 0.025 |
| f_n_periods | 0.024 |
| sg_threshold | 0.023 |
| sg_poly_r2 | 0.022 |
| sg_cond_raw | 0.022 |
