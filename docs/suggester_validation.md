# Library suggester validation

Rules-based suggester (`engine/suggest.py`) vs the fixed registry configs on the benchmark systems. The suggester saw only each dataset's training split; scores come from `engine.harness.evaluate` (nothing stored). Lengths [5000, 1000] samples (80% used for fitting), noise [0.0, 0.01, 0.05], seeds [0, 1, 2] (noise-free data are one dataset). term_f1 / coef_error / reconstruction_error are means over seeds.

**Read this first: this is an in-sample check, not a held-out test.** The suggester's cut-offs (noise levels, degree tolerance, trig gain, sigma_min floor) were set while looking at these same five systems, so the scores below are optimistic. They show the rules are consistent with the data they were built from; how well they generalise needs systems the rules never saw (part of the planned benchmark expansion).

## What the suggester chose

| n | system | noise | seed | suggestion | margin proxy | warnings | seconds |
|---|---|---|---|---|---|---|---|
| 5000 | Lorenz | 0 | 0 | poly d2 λ=0.17 fd | 5.64 | 0 | 0.44 |
| 1000 | Lorenz | 0 | 0 | poly d3 λ=0.17 fd | 5.50 | 0 | 0.32 |
| 5000 | Lorenz | 0.01 | 0 | poly d2 λ=0.41 fd | 2.31 | 0 | 0.45 |
| 5000 | Lorenz | 0.01 | 1 | poly d2 λ=0.36 fd | 2.64 | 0 | 0.28 |
| 5000 | Lorenz | 0.01 | 2 | poly d2 λ=0.11 fd | 2.57 | 0 | 0.24 |
| 1000 | Lorenz | 0.01 | 0 | poly d2 λ=0.045 fd | 1.53 | 1 | 0.21 |
| 1000 | Lorenz | 0.01 | 1 | poly d2 λ=0.058 fd | 3.52 | 0 | 0.16 |
| 1000 | Lorenz | 0.01 | 2 | poly d2 λ=0.046 fd | 1.67 | 1 | 0.21 |
| 5000 | Lorenz | 0.05 | 0 | poly d2 λ=0.13 sfd | 2.93 | 1 | 0.35 |
| 5000 | Lorenz | 0.05 | 1 | poly d2 λ=0.16 sfd | 1.70 | 2 | 0.31 |
| 5000 | Lorenz | 0.05 | 2 | poly d2 λ=0.27 sfd | 1.55 | 2 | 0.33 |
| 1000 | Lorenz | 0.05 | 0 | poly d2 λ=0.17 sfd | 1.76 | 1 | 0.44 |
| 1000 | Lorenz | 0.05 | 1 | poly+trig d2 λ=0.45 sfd | 1.24 | 1 | 0.34 |
| 1000 | Lorenz | 0.05 | 2 | poly d2 λ=0.46 sfd | 1.54 | 1 | 0.34 |
| 5000 | Lotka-Volterra | 0 | 0 | poly d2 λ=0.017 fd | 15.05 | 0 | 0.24 |
| 1000 | Lotka-Volterra | 0 | 0 | poly d2 λ=0.017 fd | 15.05 | 1 | 0.14 |
| 5000 | Lotka-Volterra | 0.01 | 0 | poly d2 λ=0.11 fd | 2.34 | 0 | 0.33 |
| 5000 | Lotka-Volterra | 0.01 | 1 | poly d2 λ=0.11 fd | 2.27 | 0 | 0.34 |
| 5000 | Lotka-Volterra | 0.01 | 2 | poly d2 λ=0.11 fd | 2.33 | 0 | 0.40 |
| 1000 | Lotka-Volterra | 0.01 | 0 | poly d2 λ=0.047 fd | 5.29 | 1 | 0.14 |
| 1000 | Lotka-Volterra | 0.01 | 1 | poly d2 λ=0.06 fd | 4.19 | 1 | 0.11 |
| 1000 | Lotka-Volterra | 0.01 | 2 | poly d2 λ=0.051 fd | 4.93 | 1 | 0.11 |
| 5000 | Lotka-Volterra | 0.05 | 0 | poly d2 λ=0.078 sfd | 3.17 | 0 | 0.12 |
| 5000 | Lotka-Volterra | 0.05 | 1 | poly d2 λ=0.089 sfd | 2.81 | 0 | 0.15 |
| 5000 | Lotka-Volterra | 0.05 | 2 | poly d2 λ=0.088 sfd | 2.83 | 0 | 0.13 |
| 1000 | Lotka-Volterra | 0.05 | 0 | poly d2 λ=0.082 sfd | 3.06 | 1 | 0.09 |
| 1000 | Lotka-Volterra | 0.05 | 1 | poly d2 λ=0.1 sfd | 2.47 | 1 | 0.12 |
| 1000 | Lotka-Volterra | 0.05 | 2 | poly d2 λ=0.077 sfd | 3.28 | 2 | 0.08 |
| 5000 | Van der Pol | 0 | 0 | poly d3 λ=0.032 fd | 31.57 | 0 | 0.12 |
| 1000 | Van der Pol | 0 | 0 | poly d3 λ=0.032 fd | 31.57 | 1 | 0.09 |
| 5000 | Van der Pol | 0.01 | 0 | poly d3 λ=0.16 fd | 5.92 | 0 | 0.20 |
| 5000 | Van der Pol | 0.01 | 1 | poly d3 λ=0.15 fd | 6.79 | 0 | 0.20 |
| 5000 | Van der Pol | 0.01 | 2 | poly d3 λ=0.14 fd | 6.87 | 0 | 0.17 |
| 1000 | Van der Pol | 0.01 | 0 | poly d3 λ=0.11 fd | 9.50 | 1 | 0.10 |
| 1000 | Van der Pol | 0.01 | 1 | poly d3 λ=0.073 fd | 13.65 | 1 | 0.12 |
| 1000 | Van der Pol | 0.01 | 2 | poly d3 λ=0.066 fd | 15.04 | 1 | 0.13 |
| 5000 | Van der Pol | 0.05 | 0 | poly d3 λ=0.16 sfd | 5.97 | 0 | 0.26 |
| 5000 | Van der Pol | 0.05 | 1 | poly d3 λ=0.2 sfd | 4.86 | 0 | 0.25 |
| 5000 | Van der Pol | 0.05 | 2 | poly d3 λ=0.17 sfd | 5.61 | 1 | 0.17 |
| 1000 | Van der Pol | 0.05 | 0 | poly d3 λ=0.18 sfd | 5.31 | 1 | 0.11 |
| 1000 | Van der Pol | 0.05 | 1 | poly d3 λ=0.18 sfd | 5.31 | 2 | 0.13 |
| 1000 | Van der Pol | 0.05 | 2 | poly d3 λ=0.2 sfd | 4.83 | 2 | 0.08 |
| 5000 | Rossler | 0 | 0 | poly d2 λ=0.035 fd | 5.72 | 0 | 0.18 |
| 1000 | Rossler | 0 | 0 | poly d2 λ=0.039 fd | 5.08 | 1 | 0.11 |
| 5000 | Rossler | 0.01 | 0 | poly d2 λ=0.079 fd | 2.53 | 0 | 0.25 |
| 5000 | Rossler | 0.01 | 1 | poly d2 λ=0.094 fd | 2.10 | 0 | 0.27 |
| 5000 | Rossler | 0.01 | 2 | poly d2 λ=0.07 fd | 2.85 | 0 | 0.30 |
| 1000 | Rossler | 0.01 | 0 | poly d2 λ=3.6 fd | 1.93 | 3 | 0.18 |
| 1000 | Rossler | 0.01 | 1 | poly d2 nocross λ=0.094 fd | 1.31 | 3 | 0.20 |
| 1000 | Rossler | 0.01 | 2 | poly d2 λ=0.92 fd | 1.08 | 3 | 0.22 |
| 5000 | Rossler | 0.05 | 0 | poly d2 λ=0.039 sfd | 2.59 | 1 | 0.31 |
| 5000 | Rossler | 0.05 | 1 | poly d2 λ=0.037 sfd | 3.09 | 1 | 0.28 |
| 5000 | Rossler | 0.05 | 2 | poly d2 λ=0.46 sfd | 2.09 | 1 | 0.33 |
| 1000 | Rossler | 0.05 | 0 | poly d2 nocross λ=0.58 sfd | 1.28 | 4 | 0.19 |
| 1000 | Rossler | 0.05 | 1 | poly d2 nocross λ=0.81 sfd | 1.01 | 4 | 0.19 |
| 1000 | Rossler | 0.05 | 2 | poly d2 nocross λ=0.36 sfd | 2.24 | 3 | 0.21 |
| 5000 | Pendulum | 0 | 0 | poly+trig d1 λ=0.029 fd | 6.83 | 0 | 0.09 |
| 1000 | Pendulum | 0 | 0 | poly+trig d1 λ=0.029 fd | 6.83 | 1 | 0.07 |
| 5000 | Pendulum | 0.01 | 0 | poly+trig d1 λ=0.072 fd | 2.68 | 0 | 0.10 |
| 5000 | Pendulum | 0.01 | 1 | poly+trig d1 λ=0.088 fd | 2.24 | 0 | 0.11 |
| 5000 | Pendulum | 0.01 | 2 | poly+trig d1 λ=0.088 fd | 2.32 | 0 | 0.16 |
| 1000 | Pendulum | 0.01 | 0 | poly+trig d1 λ=0.059 fd | 3.35 | 1 | 0.09 |
| 1000 | Pendulum | 0.01 | 1 | poly+trig d1 λ=0.029 fd | 6.84 | 1 | 0.08 |
| 1000 | Pendulum | 0.01 | 2 | poly+trig d1 λ=0.047 fd | 4.26 | 1 | 0.09 |
| 5000 | Pendulum | 0.05 | 0 | poly+trig d1 λ=0.062 sfd | 3.22 | 0 | 0.12 |
| 5000 | Pendulum | 0.05 | 1 | poly+trig d1 λ=0.083 sfd | 2.41 | 0 | 0.16 |
| 5000 | Pendulum | 0.05 | 2 | poly+trig d1 λ=0.062 sfd | 3.12 | 0 | 0.17 |
| 1000 | Pendulum | 0.05 | 0 | poly+trig d1 λ=0.43 sfd | 2.31 | 1 | 0.11 |
| 1000 | Pendulum | 0.05 | 1 | poly+trig d1 λ=0.48 sfd | 2.06 | 1 | 0.12 |
| 1000 | Pendulum | 0.05 | 2 | poly+trig d1 λ=0.093 sfd | 2.08 | 1 | 0.12 |

## Scores (mean over seeds)

| n | system | noise | metric | suggested | SINDy-poly | SINDy-poly+trig |
|---|---|---|---|---|---|---|
| 5000 | Lorenz | 0 | term_f1 | 1.000 | 1.000 | 1.000 |
| 5000 | Lorenz | 0 | coef_error | 0.006 | 0.006 | 0.006 |
| 5000 | Lorenz | 0 | reconstruction_error | 0.003 | 0.003 | 0.003 |
| 1000 | Lorenz | 0 | term_f1 | 1.000 | 1.000 | 1.000 |
| 1000 | Lorenz | 0 | coef_error | 0.008 | 0.008 | 0.008 |
| 1000 | Lorenz | 0 | reconstruction_error | 0.005 | 0.005 | 0.005 |
| 5000 | Lorenz | 0.01 | term_f1 | 1.000 | 1.000 | 0.919 |
| 5000 | Lorenz | 0.01 | coef_error | 0.008 | 0.008 | 0.011 |
| 5000 | Lorenz | 0.01 | reconstruction_error | 0.004 | 0.004 | 0.004 |
| 1000 | Lorenz | 0.01 | term_f1 | 0.869 | 0.956 | 0.877 |
| 1000 | Lorenz | 0.01 | coef_error | 0.040 | 0.013 | 0.015 |
| 1000 | Lorenz | 0.01 | reconstruction_error | 0.013 | 0.005 | 0.005 |
| 5000 | Lorenz | 0.05 | term_f1 | 0.828 | 0.888 | 0.483 |
| 5000 | Lorenz | 0.05 | coef_error | 0.079 | 0.062 | 0.092 |
| 5000 | Lorenz | 0.05 | reconstruction_error | 0.026 | 0.021 | 0.025 |
| 1000 | Lorenz | 0.05 | term_f1 | 0.917 | 0.875 | 0.478 |
| 1000 | Lorenz | 0.05 | coef_error | 0.043 | 0.043 | 0.117 |
| 1000 | Lorenz | 0.05 | reconstruction_error | 0.017 | 0.012 | 0.023 |
| 5000 | Lotka-Volterra | 0 | term_f1 | 1.000 | 1.000 | 1.000 |
| 5000 | Lotka-Volterra | 0 | coef_error | 0.000 | 0.000 | 0.000 |
| 5000 | Lotka-Volterra | 0 | reconstruction_error | 0.000 | 0.000 | 0.000 |
| 1000 | Lotka-Volterra | 0 | term_f1 | 1.000 | 1.000 | 1.000 |
| 1000 | Lotka-Volterra | 0 | coef_error | 0.000 | 0.000 | 0.000 |
| 1000 | Lotka-Volterra | 0 | reconstruction_error | 0.000 | 0.000 | 0.000 |
| 5000 | Lotka-Volterra | 0.01 | term_f1 | 1.000 | 0.833 | 0.657 |
| 5000 | Lotka-Volterra | 0.01 | coef_error | 0.000 | 0.508 | 23.166 |
| 5000 | Lotka-Volterra | 0.01 | reconstruction_error | 0.001 | 0.044 | 0.002 |
| 1000 | Lotka-Volterra | 0.01 | term_f1 | 1.000 | 1.000 | 0.385 |
| 1000 | Lotka-Volterra | 0.01 | coef_error | 0.002 | 0.002 | 29.716 |
| 1000 | Lotka-Volterra | 0.01 | reconstruction_error | 0.002 | 0.002 | 0.086 |
| 5000 | Lotka-Volterra | 0.05 | term_f1 | 1.000 | 0.690 | 0.291 |
| 5000 | Lotka-Volterra | 0.05 | coef_error | 0.003 | 4.564 | 117.687 |
| 5000 | Lotka-Volterra | 0.05 | reconstruction_error | 0.004 | 0.059 | 0.063 |
| 1000 | Lotka-Volterra | 0.05 | term_f1 | 1.000 | 0.729 | 0.276 |
| 1000 | Lotka-Volterra | 0.05 | coef_error | 0.013 | 3.576 | 170.267 |
| 1000 | Lotka-Volterra | 0.05 | reconstruction_error | 0.009 | 0.023 | 0.068 |
| 5000 | Van der Pol | 0 | term_f1 | 1.000 | 1.000 | 1.000 |
| 5000 | Van der Pol | 0 | coef_error | 0.000 | 0.000 | 0.000 |
| 5000 | Van der Pol | 0 | reconstruction_error | 0.000 | 0.000 | 0.000 |
| 1000 | Van der Pol | 0 | term_f1 | 1.000 | 1.000 | 1.000 |
| 1000 | Van der Pol | 0 | coef_error | 0.000 | 0.000 | 0.000 |
| 1000 | Van der Pol | 0 | reconstruction_error | 0.000 | 0.000 | 0.000 |
| 5000 | Van der Pol | 0.01 | term_f1 | 1.000 | 1.000 | 0.889 |
| 5000 | Van der Pol | 0.01 | coef_error | 0.002 | 0.002 | 0.426 |
| 5000 | Van der Pol | 0.01 | reconstruction_error | 0.001 | 0.001 | 0.021 |
| 1000 | Van der Pol | 0.01 | term_f1 | 1.000 | 1.000 | 0.857 |
| 1000 | Van der Pol | 0.01 | coef_error | 0.002 | 0.002 | 1.974 |
| 1000 | Van der Pol | 0.01 | reconstruction_error | 0.002 | 0.002 | 0.004 |
| 5000 | Van der Pol | 0.05 | term_f1 | 1.000 | 1.000 | 0.493 |
| 5000 | Van der Pol | 0.05 | coef_error | 0.021 | 0.021 | 3.959 |
| 5000 | Van der Pol | 0.05 | reconstruction_error | 0.019 | 0.019 | 0.080 |
| 1000 | Van der Pol | 0.05 | term_f1 | 1.000 | 1.000 | 0.391 |
| 1000 | Van der Pol | 0.05 | coef_error | 0.020 | 0.018 | 10.567 |
| 1000 | Van der Pol | 0.05 | reconstruction_error | 0.021 | 0.018 | 0.068 |
| 5000 | Rossler | 0 | term_f1 | 1.000 | 1.000 | 1.000 |
| 5000 | Rossler | 0 | coef_error | 0.000 | 0.000 | 0.000 |
| 5000 | Rossler | 0 | reconstruction_error | 0.000 | 0.000 | 0.000 |
| 1000 | Rossler | 0 | term_f1 | 0.933 | 0.778 | 0.483 |
| 1000 | Rossler | 0 | coef_error | 0.045 | 3.826 | 6.540 |
| 1000 | Rossler | 0 | reconstruction_error | 0.000 | 0.000 | 0.000 |
| 5000 | Rossler | 0.01 | term_f1 | 1.000 | 0.974 | 0.882 |
| 5000 | Rossler | 0.01 | coef_error | 0.002 | 0.013 | 0.041 |
| 5000 | Rossler | 0.01 | reconstruction_error | 0.003 | 0.009 | 0.017 |
| 1000 | Rossler | 0.01 | term_f1 | 0.313 | 0.254 | 0.206 |
| 1000 | Rossler | 0.01 | coef_error | 380.929 | 1273.751 | 306.367 |
| 1000 | Rossler | 0.01 | reconstruction_error | 0.247 | 0.042 | 0.046 |
| 5000 | Rossler | 0.05 | term_f1 | 0.900 | 0.872 | 0.648 |
| 5000 | Rossler | 0.05 | coef_error | 0.094 | 0.098 | 0.395 |
| 5000 | Rossler | 0.05 | reconstruction_error | 0.058 | 0.075 | 0.087 |
| 1000 | Rossler | 0.05 | term_f1 | 0.429 | 0.247 | 0.202 |
| 1000 | Rossler | 0.05 | coef_error | 127.819 | 4298.957 | 3167.995 |
| 1000 | Rossler | 0.05 | reconstruction_error | 0.155 | 0.237 | 0.267 |
| 5000 | Pendulum | 0 | term_f1 | 1.000 | 0.571 | 1.000 |
| 5000 | Pendulum | 0 | coef_error | 0.000 | 1.348 | 0.000 |
| 5000 | Pendulum | 0 | reconstruction_error | 0.000 | 0.028 | 0.000 |
| 1000 | Pendulum | 0 | term_f1 | 1.000 | 0.571 | 1.000 |
| 1000 | Pendulum | 0 | coef_error | 0.000 | 1.337 | 0.000 |
| 1000 | Pendulum | 0 | reconstruction_error | 0.000 | 0.026 | 0.000 |
| 5000 | Pendulum | 0.01 | term_f1 | 1.000 | 0.571 | 1.000 |
| 5000 | Pendulum | 0.01 | coef_error | 0.000 | 1.348 | 0.000 |
| 5000 | Pendulum | 0.01 | reconstruction_error | 0.000 | 0.028 | 0.000 |
| 1000 | Pendulum | 0.01 | term_f1 | 0.952 | 0.571 | 0.933 |
| 1000 | Pendulum | 0.01 | coef_error | 0.006 | 1.336 | 0.017 |
| 1000 | Pendulum | 0.01 | reconstruction_error | 0.002 | 0.026 | 0.035 |
| 5000 | Pendulum | 0.05 | term_f1 | 1.000 | 0.571 | 0.933 |
| 5000 | Pendulum | 0.05 | coef_error | 0.003 | 1.345 | 0.018 |
| 5000 | Pendulum | 0.05 | reconstruction_error | 0.003 | 0.029 | 0.035 |
| 1000 | Pendulum | 0.05 | term_f1 | 0.819 | 0.492 | 0.461 |
| 1000 | Pendulum | 0.05 | coef_error | 0.053 | 1.327 | 1.272 |
| 1000 | Pendulum | 0.05 | reconstruction_error | 0.074 | 0.055 | 0.155 |

## Summary

| n | model | mean term_f1 | exact recoveries (f1=1) | median coef_error | median recon. error |
|---|---|---|---|---|---|
| 5000 | SINDy-suggested | 0.977 | 29/35 | 0.0027 | 0.0034 |
| 5000 | SINDy-poly | 0.851 | 18/35 | 0.0286 | 0.0166 |
| 5000 | SINDy-poly+trig | 0.760 | 14/35 | 0.0343 | 0.0049 |
| 1000 | SINDy-suggested | 0.852 | 19/35 | 0.0170 | 0.0098 |
| 1000 | SINDy-poly | 0.735 | 14/35 | 0.0346 | 0.0136 |
| 1000 | SINDy-poly+trig | 0.562 | 8/35 | 2.4476 | 0.0241 |

- n=5000: suggested beats the better fixed config on term_f1 in 7 dataset(s), loses in 3, ties in 25 (of 35).
- n=1000: suggested beats the better fixed config on term_f1 in 12 dataset(s), loses in 4, ties in 19 (of 35).

### Datasets where the suggester is worse (term_f1)

| n | system | noise | seed | suggested | SINDy-poly | SINDy-poly+trig |
|---|---|---|---|---|---|---|
| 1000 | Lorenz | 0.01 | 0 | 0.800 | 1.000 | 0.933 |
| 1000 | Lorenz | 0.01 | 1 | 0.875 | 0.933 | 0.875 |
| 1000 | Rossler | 0.01 | 0 | 0.154 | 0.231 | 0.215 |
| 1000 | Rossler | 0.01 | 2 | 0.154 | 0.318 | 0.190 |
| 5000 | Lorenz | 0.05 | 0 | 0.800 | 0.875 | 0.467 |
| 5000 | Lorenz | 0.05 | 1 | 0.750 | 0.857 | 0.444 |
| 5000 | Rossler | 0.05 | 2 | 0.833 | 0.923 | 0.778 |

## Reading the results

Where the suggester wins, and why:
- **Lotka-Volterra with noise** (f1 1.00 vs 0.69-0.83 for SINDy-poly): it picks
  degree 2, not the fixed degree 3. Degree-3 columns on a closed LV orbit are
  close to linearly dependent (normalized sigma_min 2e-5 clean, ~1e-3 noisy),
  so noise spreads weight onto spurious cubic terms.
- **Pendulum** (f1 1.00 at every noise level): poly + one harmonic at degree 1
  instead of degree 3. SINDy-poly cannot express sin(theta); SINDy-poly+trig
  (degree 3) loses a term at 5% noise because sin(theta) overlaps theta, theta^3.
- **Rossler / Lorenz at 1% noise**: a data-driven threshold and degree 2 give
  exact recovery on every seed.

Where it loses (honest failures):
- **Lorenz, 5% noise, seeds 0 and 1** (0.80/0.75 vs 0.875/0.857). Noise in the
  regressors attenuates the true -y term in dy/dt and creates spurious constant
  terms of size 0.2-0.45. The weakest true and strongest spurious coefficients
  are within ~2x of each other, so no single threshold separates them (the
  margin is gone); the suggester flags this with its "small margin" warning on
  seeds 1 and 2. The fixed config (degree 3, plain finite differences,
  lambda=0.15) lands on a slightly better side of the same knife edge; switching
  the suggestion to finite differences changes f1 by at most one term.
- **Rossler, 5% noise, seed 2** (0.83 vs 0.92). The widest gap sat ABOVE the two
  true 0.2 coefficients (a*y in dy/dt and the constant b in dz/dt): under 5%
  noise their estimates sit close to the spurious ones, and dropping them costs
  less than the 5% fit tolerance, so the adequacy check did not veto it.
  Small true coefficients near the noise level are exactly the thesis's margin
  problem; a weak-form model is the better tool there.

Short data (n=1000, 8 s of training data). This length exposed a bug, now
fixed: on short clean Lorenz the suggester dropped ALL cross terms (term F1
0.43). Its "is the library without x*y, x*z as good?" test accepted anything
within 5% of the explainable residual, and with a badly fitting degree-1
library that 5% was 0.066, while the library without cross terms left 0.05
against 1e-5 with them. The fix: library comparisons now use held-out
residuals (4-fold, 20-row blocks), adequacy also requires the residual to be
within 1.5x of the best library's, and dropping cross terms requires a
held-out fit within 2% and no more active terms. The threshold's adequacy
check also uses held-out residuals now; in-sample, the dense fit always wins
by ~p/n, which on 800 rows pushed lambda down and kept 16-20 terms on noisy
short Lorenz. With 5000 samples every result is unchanged.
- **Lorenz, n=1000, 1% noise** (0.80/0.875 vs 1.00/0.93 for SINDy-poly): the
  suggester keeps degree 2 but lands on a small lambda (0.045-0.058) with 9-10
  terms; seed 0 carries a "small margin" warning (1.5). At 5% noise it does
  better than SINDy-poly (0.92 vs 0.875).
- **Rossler, n=1000**: every config fails (f1 0.15-0.32 with noise). In 8 s
  Rossler makes about one orbit and z stays near 0 (range ~0.1), so the z
  equation is not identifiable from these data. The suggester warns ("only ~1
  oscillation", and on noisy data "no sparse model fits as well as the full
  library"), but its configuration is not meaningful. Until 2026-12-06 it
  picked poly+trig degree 1 with lambda 170-200 on the 5%-noise data (huge
  coefficients on the almost-constant z columns); the stand-in rule below now
  keeps it polynomial (degree 2, no cross terms), which is still wrong. Treat
  its output as "not enough data", not as a recommendation.
- **Pendulum, n=1000, 5% noise** (0.82 vs 0.49/0.46): better than either fixed
  config, but on two seeds lambda lands above the 0.2 damping term and drops it.

The noise estimate never exceeded 10% in this grid, so the weak-form warning
never fired here; it is covered by tests at 20% noise.

## sin/cos stand-ins (2026-12-06; not regenerated)

Found on the zoo (61 systems, 1098 datasets; `engine/zoo.py`), not on the
five systems above. Before the fix the suggester chose poly + sin/cos on 105
datasets. On the 36 from systems that really have a sine (Pendulum, Thomas)
SINDy-suggested was never wrong. On the other 69, all polynomial systems, it
gave wrong equations (coefficient error of 1 or more) on 63.

- **Cause.** On a limited range sin(v) is close to v - v^3/6, so
  c*v^3 = 6c*v - 6c*sin(v): a degree-1 library plus sin/cos can imitate a
  cubic term. Under noise the held-out fit cannot tell the two apart (noisy
  FitzHugh-Nagumo: residual 0.600 for degree 3, 0.600 for degree 1 + sin/cos),
  so the choice fell to the term count, and the smaller library (7 columns per
  equation against 10) keeps fewer spurious terms. The imitation needs large
  opposite coefficients on v and sin(v), which is what makes the coefficient
  error 2.5 and more.
- **Fix 1: refuse stand-ins.** If the sparse model on the poly + sin/cos
  library keeps sin(v) together with v itself in one equation, stay
  polynomial. A model that keeps no sin/cos term at all is refused too. No
  cut-off was tuned: the rule comes from the mechanism.
- **Fix 2: angles that wind.** sin/cos was only tried when some variable
  spanned under a full turn. That skipped the angles that keep turning (Adler,
  Josephson junction), where a polynomial fails outright. sin/cos is now
  tried on every dataset.
- **Fix 3: a polynomial that explains nothing.** sin/cos was refused when it
  needed more terms than the polynomial model, even when that model was
  empty (clean Josephson junction: 1 polynomial term explaining nothing
  against the exact 4-term sine model). When no polynomial degree is
  adequate and a sin/cos library is, sin/cos is taken.

Result, every method refitted on the whole zoo (`results/training/runs.jsonl`
before and after):

| | before | after |
|---|---|---|
| datasets where sin/cos is chosen | 105 | 53 |
| of those, polynomial systems | 69 | 2 |
| SINDy-suggested wrong on those 69 datasets | 63 | 20 |
| SINDy-suggested wrong, all 1098 datasets | 200 (18.2%) | 153 (13.9%) |
| ... 40 systems, 720 datasets (hash of the name, sha1 mod 5 < 3) | 105 (14.6%) | 74 (10.3%) |
| ... the other 21 systems, 378 datasets | 95 (25.1%) | 79 (20.9%) |
| Adler (winds): sin/cos chosen / wrong, of 18 | 0 / 5 | 14 / 0 |
| Pendulum: sin/cos chosen / wrong, of 18 | 18 / 0 | 17 / 1 |
| Thomas: sin/cos chosen / wrong, of 18 | 18 / 0 | 18 / 0 |

What this does not show:
- The two halves are reported for comparison with earlier notes, but the
  rule was written after looking at all 61 systems, so neither half is a
  blind test. The blind test is `docs/holdout_validation.md`.
- 20 of the 69 are still wrong with a polynomial library: the stand-in was
  one failure on top of others (Hindmarsh-Rose and the 4-species competition
  model fail for every method).
- **Cost.** One Pendulum dataset (10% noise, 5000 samples, seed 1) keeps a
  spurious theta next to sin(theta), is read as a stand-in and goes wrong
  (error 0.04 -> 1.34). A system that truly has sin(v) and v in one equation
  (a pendulum on a torsion spring) will be refused the same way.
- The Josephson junction is fixed only on clean data (error 0.85 -> 0.0001).
  With noise it is as bad as before (errors 0.85-1.0): its angle winds over
  hundreds of radians, the benchmark's noise is relative to that spread, and
  sin(p) is lost.
- The suggestion takes longer: 4 more libraries are fitted (median
  suggestion + fit 0.18 s -> 0.27 s in the training runs).
- A new, rare false positive. With sin/cos tried on every dataset, a noisy
  polynomial dataset now and then gets a library whose model keeps one
  sin/cos term and shows no stand-in pattern: Lu and Shimizu-Morioka in the
  zoo (1 dataset each), short Lorenz at 5% noise above (seed 1), the T system
  in the held-out set (1 dataset). Only the Shimizu-Morioka one gives wrong
  equations, and it did before.

