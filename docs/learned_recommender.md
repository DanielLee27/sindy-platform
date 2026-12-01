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

## Classifier vs rules (classifier scored on systems it never saw)

| strategy | picks the winner | picks a contender | median extra coef error | mean extra coef error | worst extra coef error | mean extra seconds |
|---|---|---|---|---|---|---|
| classifier (unseen systems) | 0.615 | 0.773 | 0.000 | 1.161 | 171.080 | -0.003 |
| rules recommender | 0.364 | 0.773 | 0.001 | 0.733 | 104.009 | -0.024 |
| always SINDy-poly | 0.089 | 0.489 | 0.022 | 1.147 | 32.391 | -0.265 |
| always SINDy-suggested | 0.266 | 0.717 | 0.002 | 0.877 | 171.080 | -0.054 |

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
