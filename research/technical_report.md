# Stochastic Volatility Laboratory — Technical research report

**Computational study · Established 2026 · Synthetic model data only**

## Abstract

This project evaluates risk-neutral European option valuation under the Heston stochastic volatility model. The study combines a half-shifted Fourier reference, full-truncation Euler and martingale-corrected quadratic-exponential (QE-M) simulation, Black–Scholes implied volatility inversion, and constrained parameter estimation. The recorded experiment contains 128 paired-payoff observation rows across 16 groups, 21 volatility nodes, and two synthetic calibration cases. The uncertainty comparison examines the expected inverse-square-root scaling with the number of paths. Calibration tests sensitivity to noisy quotes rather than real-market forecasting. These results are conditional on a limited design and do not establish the superiority of either simulation method.

## 1. Research questions

1. How does sampling uncertainty change as the simulated path budget increases?
2. How do pricing errors against a Fourier reference vary with discretization scheme and time resolution?
3. How does model-implied volatility vary with strike and maturity?
4. How does additive price noise affect recovery of initial variance and return–variance correlation on a controlled synthetic panel?

## 2. Mathematical framework

Under the risk-neutral measure, the Heston process satisfies

```math
 dS_t=(r-q)S_t\,dt+\sqrt{v_t}S_t\,dW_t^S,\qquad
 dv_t=\kappa(\theta-v_t)\,dt+\xi\sqrt{v_t}\,dW_t^v,
 \qquad d\langle W^S,W^v\rangle_t=\rho\,dt.
```

Here initial variance is $v_0$, mean-reversion speed is $\kappa$, long-run variance is $\theta$, volatility of variance is $\xi$, and correlation is $\rho$. The Feller inequality $2\kappa\theta\geq\xi^2$ is a sufficient nonattainment condition for a strictly positive CIR variance starting above zero, not a requirement for defining the Heston model. The simulations approximate the continuous process; nonnegative returned variances do not imply exact transition sampling.

For European payoffs, $C=e^{-rT}E[(S_T-K)^+]$ and $P=e^{-rT}E[(K-S_T)^+]$. The benchmark uses the half-shifted characteristic-function integral with discounted spot $A=S_0 e^{-qT}$, discounted strike $B=K e^{-rT}$, and $m=\log(B/A)$. If $\phi$ denotes the characteristic function of the normalized terminal log-forward price, then

```math
 I=\int_0^\infty \frac{\operatorname{Re}[e^{-ium}\phi(u-i/2)]}{u^2+1/4}\,du,\quad
 C=A-\frac{\sqrt{AB}}{\pi}I,\quad P=B-\frac{\sqrt{AB}}{\pi}I.
```

Composite Gauss–Legendre quadrature controls an empirical convergence indicator; it is not a rigorous error bound. The OTM option value is computed first and the other recovered by parity. In Monte Carlo, discounted payoff observations are averaged and their sample standard deviation divided by $\sqrt{N}$ estimates the standard error. The two-sided normal interval is approximate and excludes discretization and quadrature errors. QE-M approximates the first two conditional variance moments and uses a one-step martingale adjustment where the relevant exponential moment exists; Euler retains a raw variance state with nonnegative truncation in coefficients.

Black–Scholes implied volatility is the annual volatility making the constant-volatility price equal to the Heston option value. A bracketed bisection solver checks price and volatility tolerances. Near the price bounds, small vega makes the inverse poorly conditioned. Calibration minimizes weighted squared price residuals subject to parameter bounds; a local optimizer need not recover a unique global solution.

## 3. Experimental design

- Simulation parameters: `v0=0.04, kappa=2, theta=0.04, xi=0.3, rho=-0.7`.
- Spot 100, strike 100, maturity 1 year(s), annual rate 5.00%, dividend yield 0.00%.
- Fourier reference call **10.39421857**, put **5.51716102** (price units).
- Schemes: Euler and QE-M; path budgets [2000, 8000]; time steps [16, 64]; 8 independent replications per scheme/budget/step cell. Both payoffs share paths, so call and put rows are paired rather than independent experiments.
- Seed 2026; nominal interval level 95.0%; batch size 2048.
- Calibration generating parameters: `v0=0.05, kappa=2, theta=0.04, xi=0.3, rho=-0.6`. Only $v_0$ and $\rho$ are estimated in this recorded experiment. Other parameters are fixed at the generating values. The training set has 6 quotes and the disjoint clean holdout has 3 quotes. Noisy training data add Gaussian price noise with standard deviation 0.05; the same Heston model generates and fits the observations.

Define signed error as estimate minus Fourier reference; RMSE is the square root of the mean squared signed error across replications. Coverage is the fraction of sampling intervals containing the Fourier reference, not necessarily the exact continuous-time price.

## 4. Monte Carlo sampling uncertainty

![Mean standard errors across path budgets](../results/figures/sampling_uncertainty.svg)

Call estimates at 64 time steps:

| Scheme | SE at 2,000 paths | SE at 8,000 paths | Ratio |
|---|---:|---:|---:|
| Full-truncation Euler | 0.274442 | 0.136992 | 0.4992 |
| QE-M | 0.274606 | 0.136550 | 0.4973 |

The independent-path scaling prediction is $\sqrt{2000/8000}$ = 0.5000. The ratios above compare estimated sampling standard errors, not total numerical error. Discretization bias need not shrink when increasing the path count at fixed time resolution.

## 5. Pricing error and discretization

![RMSE across simulation settings](../results/figures/simulation_rmse.svg)

| Scheme | Paths | Steps | Payoff | Mean error | RMSE | Coverage |
|---|---:|---:|---|---:|---:|---:|
| Full-truncation Euler | 2,000 | 16 | call | 0.036348 | 0.158770 | 100.0% |
| Full-truncation Euler | 2,000 | 16 | put | 0.151013 | 0.243168 | 100.0% |
| Full-truncation Euler | 2,000 | 64 | call | -0.057044 | 0.260435 | 100.0% |
| Full-truncation Euler | 2,000 | 64 | put | 0.053649 | 0.261253 | 87.5% |
| Full-truncation Euler | 8,000 | 16 | call | -0.041168 | 0.128734 | 100.0% |
| Full-truncation Euler | 8,000 | 16 | put | -0.036232 | 0.099884 | 87.5% |
| Full-truncation Euler | 8,000 | 64 | call | 0.003317 | 0.120333 | 87.5% |
| Full-truncation Euler | 8,000 | 64 | put | -0.014881 | 0.137913 | 75.0% |
| QE-M | 2,000 | 16 | call | 0.000375 | 0.279351 | 100.0% |
| QE-M | 2,000 | 16 | put | 0.077559 | 0.196147 | 100.0% |
| QE-M | 2,000 | 64 | call | -0.003223 | 0.335969 | 87.5% |
| QE-M | 2,000 | 64 | put | 0.048755 | 0.113400 | 100.0% |
| QE-M | 8,000 | 16 | call | -0.005813 | 0.102664 | 100.0% |
| QE-M | 8,000 | 16 | put | -0.020620 | 0.159221 | 87.5% |
| QE-M | 8,000 | 64 | call | -0.035820 | 0.179018 | 87.5% |
| QE-M | 8,000 | 64 | put | 0.025272 | 0.085798 | 100.0% |

The overall descriptive coverage fraction is 93.75% across the recorded payoff rows. This pooled statistic is not a binomial confidence assessment because call and put share paths; per-cell coverage is based on only 8 replications. Differences in RMSE combine finite-sample variation and time-discretization error. The small experiment does not support a universal scheme ranking or an empirical weak-order estimate. Runtime is not benchmarked.

## 6. Implied volatility geometry

![Model-implied volatility curves](../results/figures/volatility_skew.svg)

21 of 21 nodes resolved; 0 failed nodes are retained as missing values. Endpoint comparisons:

| Maturity (years) | Low strike | High strike | Low-strike IV | High-strike IV | Difference |
|---:|---:|---:|---:|---:|---:|
| 0.5 | 85 | 115 | 22.7915% | 17.1132% | -5.6783 pp |
| 1 | 85 | 115 | 22.1480% | 17.8157% | -4.3324 pp |
| 2 | 85 | 115 | 21.5464% | 18.7136% | -2.8328 pp |

Strike-dependent model-implied volatility illustrates why a constant-volatility model cannot generally reproduce an entire stochastic-volatility option panel with one parameter. The displayed grid is discrete, not interpolated or certified arbitrage-free. Fixed strikes across maturities do not represent fixed forward moneyness.

## 7. Synthetic calibration and held-out pricing

![Signed residuals for noisy calibration](../results/figures/calibration_residuals.svg)

| Case | Fitted v0 | Fitted rho | Initial RMSE | Training RMSE | Held-out RMSE | Optimizer success |
|---|---:|---:|---:|---:|---:|---|
| clean | 0.05000000 | -0.59999999 | 0.35753046 | 7.826736e-09 | 5.9326891e-09 | True |
| noisy | 0.05019051 | -0.65633740 | 0.35026643 | 0.04037187 | 0.025465109 | True |

The generating values are $v_0=0.05$ and $\rho=-0.6$. In the noisy experiment, the correlation changes by -0.056337 from its generating value. Low in-sample pricing error need not imply accurate parameter recovery. The held-out evaluation uses only three clean quotes from the same model, not independent observed market data. Optimizer success denotes a stopping criterion, not global optimality or identifiability.

## 8. Limitations and further validation

- Use more replications and multiple parameter regimes, including Feller violations, longer maturities and stronger correlations, before comparing schemes statistically.
- Quantify runtime and memory separately from pricing error; introduce finer time grids and test convergence against independent benchmarks.
- Investigate parameter sensitivity, multiple initial guesses, Jacobian conditioning, and repeated noise realizations before making identification claims.
- Investigate surface convexity, calendar constraints at fixed forward moneyness, interpolation and quadrature behavior for extreme strikes.
- The study contains no observed market quotes, transaction costs, trading strategy or performance evidence. It is educational numerical research only.

## 9. Reproducibility and provenance

The study was generated with Python `3.14.6`, NumPy `2.5.5` and SciPy `1.18.1`. From the repository root, install dependencies and execute:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python experiments.py --output results/reproduction --repetitions 8 --seed 2026
python research_report.py --data results/data
```

The experiment runner refuses a nonempty output directory. Figures and report are regenerated from the supplied dataset, not by rerunning simulation. Compare reproduced data using numerical tolerances; floating-point and library-version differences can occur. The report generator reconciles summary statistics with detailed rows and records source file SHA-256 hashes below. The code and documentation were developed with AI assistance; results should be reviewed and understood by the maintainer before external presentation.

| Input file (in `results/data`) | SHA-256 |
|---|---|
| `manifest.json` | `bf59f22f22e4b207a1cc878c8c8f9a45d423f7db27a6b5de6e89cc3bd7654477` |
| `simulation_replications.csv` | `da1d37ef1b02f87e237ade1a53a8b81a6000fd18267f24889e80d15f3a81dc26` |
| `simulation_summary.csv` | `70f4b8cb48dea521c1e66c4eca7f3708f222746059ba14d1743827601bc7862e` |
| `volatility_surface.csv` | `57ea16148fbc938b09e2958252a0fa7d7f64d9ef3915ff8b2995b0bccb2817bb` |
| `calibration_summary.csv` | `f321787a678a4f54e55283b83d7237c4be87f9d0c524da2c5e4b436e279ae177` |
| `calibration_quotes.csv` | `e4b92d8890ab851d02dea296e7d748e36461d5e05d463f875f94bdebaa521092` |

## References

- Heston, S. L. (1993). A Closed-Form Solution for Options with Stochastic Volatility with Applications to Bond and Currency Options. *Review of Financial Studies*, 6(2), 327–343.
- Andersen, L. (2008). Simple and efficient simulation of the Heston stochastic volatility model. *Journal of Computational Finance*, 11(3), 1–42.
- Black, F., and Scholes, M. (1973). The Pricing of Options and Corporate Liabilities. *Journal of Political Economy*, 81(3), 637–654.
- Cox, J. C., Ingersoll, J. E., and Ross, S. A. (1985). A Theory of the Term Structure of Interest Rates. *Econometrica*, 53(2), 385–407.
