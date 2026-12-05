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
| rules recommender | 0.364 | 0.773 | 0.001 | 0.733 | 104.009 | 0.136 | 0.110 | -0.024 |
| hybrid: classifier within rules' top 3 | 0.611 | 0.803 | 0.000 | 0.507 | 104.009 | 0.119 | 0.089 | -0.003 |
| always SINDy-poly | 0.089 | 0.489 | 0.022 | 1.147 | 32.391 | 0.304 | 0.231 | -0.265 |
| always SINDy-weak | 0.578 | 0.703 | 0.000 | 0.885 | 81.726 | 0.187 | 0.153 | 0.084 |
| always SINDy-suggested | 0.266 | 0.717 | 0.002 | 0.877 | 171.080 | 0.127 | 0.088 | -0.054 |

*Capped extra coef error* counts any coefficient error above 1 as 1 (an empty model scores exactly 1, so beyond that the equations are no better than none); *wrong equations* is the share of picks with error of 1 or more. The uncapped mean is decided by a few blow-ups (errors of 100+).

## The hybrid against the others

Negative = hybrid better. Intervals resample whole systems; one that spans 0 is not a demonstrated difference.

| hybrid vs | score | difference | 95% interval | shown? |
|---|---|---|---|---|
| rules recommender | capped extra coef error | -0.017 | [-0.051, +0.019] | no (spans 0) |
| rules recommender | wrong equations | -0.020 | [-0.053, +0.014] | no (spans 0) |
| classifier (unseen systems) | capped extra coef error | -0.027 | [-0.056, -0.003] | yes |
| classifier (unseen systems) | wrong equations | -0.023 | [-0.052, -0.001] | yes |
| always SINDy-suggested | capped extra coef error | -0.008 | [-0.055, +0.043] | no (spans 0) |
| always SINDy-suggested | wrong equations | 0.001 | [-0.044, +0.052] | no (spans 0) |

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

## Where they disagree

| better | count |
|---|---|
| tie | 364 |
| classifier | 112 |
| rules | 109 |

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
| Arneodo | 0.010 | 1000 | 1 | SINDy-poly | SINDy-weak | SINDy-suggested | 0.002 | 2.865 | classifier |
| Arneodo | 0.010 | 5000 | 0 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 2.513 | classifier |
| Arneodo | 0.010 | 5000 | 1 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 2.511 | classifier |
| Arneodo | 0.030 | 5000 | 0 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 2.494 | classifier |
| Arneodo | 0.030 | 5000 | 1 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 2.489 | classifier |
| Arneodo | 0.050 | 5000 | 0 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 2.451 | classifier |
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
| Coupled springs | 0.100 | 1000 | 0 | SINDy-suggested | SINDy-suggested | SINDy-weak | 0.000 | 5.010 | classifier |
| Coupled springs | 0.100 | 1000 | 1 | SINDy-suggested | SINDy-suggested | SINDy-weak | 0.000 | 5.981 | classifier |
| Coupled springs | 0.100 | 5000 | 0 | SINDy-suggested | SINDy-suggested | SINDy-weak | 0.000 | 2.508 | classifier |
| Coupled springs | 0.100 | 5000 | 1 | SINDy-suggested | SINDy-suggested | SINDy-weak | 0.000 | 1.927 | classifier |
| Damped predator-prey | 0.100 | 1000 | 1 | SINDy-suggested | SINDy-suggested | SINDy-weak | 0.000 | 1.289 | classifier |
| Damped predator-prey | 0.100 | 5000 | 0 | SINDy-suggested | SINDy-suggested | SINDy-weak | 0.000 | 0.184 | classifier |
| Double-well Duffing | 0.050 | 1000 | 1 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 0.025 | classifier |
| Duffing | 0.030 | 1000 | 0 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 0.027 | classifier |
| Duffing | 0.050 | 1000 | 0 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 0.064 | classifier |
| Duffing | 0.050 | 1000 | 1 | SINDy-weak | SINDy-weak | SINDy-suggested | 0.000 | 0.045 | classifier |
| Genesio-Tesi | 0.050 | 1000 | 1 | SINDy-suggested | SINDy-suggested | SINDy-weak | 0.000 | 0.485 | classifier |
| Genesio-Tesi | 0.100 | 1000 | 0 | SINDy-suggested | SINDy-suggested | SINDy-weak | 0.000 | 2.114 | classifier |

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
