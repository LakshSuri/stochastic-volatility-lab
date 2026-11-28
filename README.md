# Stochastic Volatility Laboratory

A research project investigating stochastic variance dynamics and numerical methods for the Heston model. Established 2026.

**[Coding Journey — Portfolio Hub](https://lakshsuri.github.io/coding-journey/#projects) · [Technical report](research/technical_report.md) · [Releases](https://github.com/LakshSuri/stochastic-volatility-lab/releases)**

[![Continuous integration](https://github.com/LakshSuri/stochastic-volatility-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/LakshSuri/stochastic-volatility-lab/actions/workflows/ci.yml)

## Overview

| Component | Implemented scope |
|---|---|
| Simulation | Full-truncation Euler and QE-M |
| European option valuation | Fourier integration and Monte Carlo |
| Volatility analysis | Black–Scholes inversion and strike/maturity grids |
| Calibration | Bounded fitting of selected Heston parameters |
| Recorded experiments | 128 payoff observations, 16 summary groups, 21 surface nodes, 2 calibration cases |
| Research documentation | Technical report, five CSV datasets, JSON manifest and four SVG figures |
| Application | Seven Streamlit workspaces |
| Automated validation | 141 test cases, including two Streamlit smoke tests |

Counts describe the recorded design and test suite, not a guarantee of successful execution in every environment. Call and put observations are paired. The project was developed with AI assistance.

## Installation and interactive application

From a local clone, use Python 3.14:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
python -m streamlit run app.py --server.address 127.0.0.1
```

The seven workspaces cover overview, variance dynamics, Fourier pricing, Monte Carlo comparison, volatility surfaces, synthetic calibration and the research library. All inputs are hypothetical; the interactive calibration demo fits initial variance and correlation only. The existing mathematical modules supply the calculations. Run the analysis after changing inputs; stale results are not presented as current.

## Project architecture

| Module | Responsibility |
|---|---|
| heston.py | Parameters and exact variance moments |
| simulation.py, quadratic_exponential.py | Numerical simulation |
| characteristic.py, pricing.py | Characteristic function and Fourier valuation |
| monte_carlo.py | Sampling estimators and comparison diagnostics |
| implied_volatility.py, volatility_surface.py | Inversion and grid generation |
| calibration.py | Bounded least-squares fitting |
| experiments.py, research_report.py | Reproducible experiments and reporting |
| app.py, dashboard.py, static/ | Interactive presentation and assets |

## Mathematical foundations

- Validated Heston model parameters and Feller condition diagnostic.
- Exact conditional mean and variance of the Cox–Ingersoll–Ross variance process.
- Tests for initial conditions, mean reversion, limiting cases and invalid parameters.

## Simulation engine

- Vectorized full-truncation Euler simulation using log asset prices and correlated Brownian shocks.
- Reproducible random seeds, explicit input validation and bounded path storage.
- Tests against analytical variance moments and the constant-variance limit.

```python
from heston import HestonParameters
from simulation import simulate_heston

result = simulate_heston(HestonParameters(), paths=1000, steps=252, seed=42)
print(result.prices[:, -1].mean())
```

Rates and dividend yields in the simulation API are decimals. Returned variance is nonnegative; the raw Euler variance state may become negative and is retained internally. Full truncation is an approximation with discretization bias.

## Quadratic-exponential simulation

The second simulation engine uses Andersen's quadratic-exponential variance approximation with a martingale-corrected log-price update (QE-M). It matches the first two conditional CIR variance moments, selecting a quadratic Gaussian or exponential-mixture approximation using a threshold of 1.5. The price update corrects the one-step conditional expected growth when the required exponential moment exists. This is not exact Heston sampling and does not guarantee unbiased option prices. A missing exponential moment raises a validation error; use a finer time grid or a supported parameter regime. With zero vol-of-vol, the deterministic integrated variance is used instead.

```python
from heston import HestonParameters
from quadratic_exponential import simulate_heston_qe

result = simulate_heston_qe(HestonParameters(), paths=1000, steps=252, seed=42)
print(result.prices[:, -1].mean())
```

Reference: Leif Andersen, “Simple and efficient simulation of the Heston stochastic volatility model,” Journal of Computational Finance, 11(3), 2008, pp. 1–42.

## Heston characteristic function

The scalar `heston_characteristic` function evaluates the risk-neutral terminal log-price characteristic function at real frequencies and at complex frequencies in the first-moment pricing strip. The implementation uses a decaying-exponential Riccati representation, rationalization near zero vol-of-vol, and exact deterministic variance and first-moment limits. It has been compared with independent numerical Riccati integration across selected parameter regimes; this is not exhaustive validation over all possible inputs.

```python
from heston import HestonParameters
from characteristic import heston_characteristic

print(heston_characteristic(2.0, HestonParameters()))
```

Rates and dividend yields use annual decimal units. This module supplies the transform for Fourier integration. The pricing, calibration and research interface described below use this transform.

## Semi-analytical European option pricing

`heston_prices` evaluates European call and put prices using a half-shifted Fourier integral of the normalized terminal log-forward price. With discounted spot `A = S exp(-qT)`, discounted strike `B = K exp(-rT)` and `m = log(B/A)`, the common integral is

`I = integral_0^infinity Re[exp(-i u m) phi(u - i/2)] / (u^2 + 1/4) du`,

where `phi` is the characteristic function of `log(S_T/F)`. The call and put values are `A - sqrt(A B) I/pi` and `B - sqrt(A B) I/pi`. The implementation computes the out-of-the-money value first, then recovers the other via put-call parity.

Composite Gauss–Legendre quadrature uses successive frequency-cutoff blocks and compares 16-point and 32-point quadrature. The reported error indicator measures empirical convergence, not a rigorous error bound. The routine rejects unsupported numerical regimes and unmet convergence tolerances; extreme strikes, very short maturities and slowly decaying transforms can require a larger cutoff or different method. Expiry and zero vol-of-vol use analytical limits without quadrature.

```python
from heston import HestonParameters
from pricing import heston_prices, heston_price

result = heston_prices(HestonParameters(), spot=100, strike=100, maturity=1, rate=.05)
print(result.call, result.put, result.estimated_error)
print(heston_price(HestonParameters(), kind="put"))
```

For the default Heston parameters, the call is approximately 10.3942185652 and the put is 5.5171610152. Four selected stochastic-volatility benchmarks were cross-checked against the separate P1/P2 probability-integral representation using adaptive quadrature; the tests also cover the Black–Scholes limit, deterministic mean reversion, put-call parity, price bounds, strike monotonicity and convexity, and convergence failures. These checks do not establish correctness across every possible parameter combination. No market prices or trading recommendations are provided.

## Monte Carlo European option valuation

The `monte_carlo_prices` routine estimates discounted European call and put payoffs from shared terminal Heston paths. It supports full-truncation Euler (`scheme="euler"`) and martingale-corrected quadratic-exponential (`scheme="qe"`, the default). Independent batches use child seeds generated from NumPy's `SeedSequence`. Batch storage and total simulation work are bounded; changing batch size changes the random stream. Reproducibility requires matching settings and numerical-library versions.

For each payoff, the estimator reports the sample mean, sample standard deviation divided by the square root of the path count, and a two-sided normal-approximation confidence interval. The discounted underlying mean and its deviation from the theoretical discounted spot provide a martingale and paired put-call parity diagnostic. Intervals are not clipped to price bounds. Zero sampled variance can occur for rare-event payoffs and is not evidence that the true sampling uncertainty vanishes.

```python
from heston import HestonParameters
from monte_carlo import compare_to_fourier

result = compare_to_fourier(HestonParameters(), paths=20_000, steps=128, seed=42)
print(result.monte_carlo.call)
print(result.reference.call, result.call_error, result.call_z)
```

The comparison reports signed deviations from the semi-analytical Fourier result and deviations divided by estimated sampling standard errors (undefined when the standard error is zero). Sampling intervals do not account for time-discretization bias or Fourier quadrature error. Tests cover deterministic payoffs, discounting, expiry, reproducibility, batching, parity, interval construction, selected reference comparisons and invalid inputs. This is an educational model-validation tool rather than a market pricing or trading service.

## Numerical implied volatility inversion

The `implied_volatility` function solves the Black–Scholes equation for annual decimal volatility using bracket expansion followed by bisection. It evaluates out-of-the-money time value first and checks both the price residual and the final volatility bracket. `black_scholes_price` provides the corresponding European pricing function. Prices at the exact discounted intrinsic bound return zero volatility; prices outside the finite-volatility no-arbitrage interval, unbracketed roots and expired contracts raise errors. The maximum search volatility defaults to 10 (1,000%), not a theoretical model bound.

`heston_implied_volatility` inverts the out-of-the-money Heston Fourier price, rejecting time values not resolved by its empirical quadrature error indicator. The reported inversion residual measures repricing agreement, not the uncertainty in the original Heston price. Near price bounds or with very small vega, implied volatility can be poorly conditioned even when the price residual is tiny. The routine is designed for ordinary finite numerical inputs and is not a specialized extreme-tail inversion algorithm.

```python
from heston import HestonParameters
from implied_volatility import heston_implied_volatility

result = heston_implied_volatility(HestonParameters(), strike=100, maturity=1)
print(result.volatility, result.residual, result.bracket)
```

Tests cover known Black–Scholes values, 54 round-trip combinations, parity, expiry and no-arbitrage limits, search failures, deterministic variance limits and selected Heston benchmarks. All inputs remain hypothetical; no market data or trading functionality is introduced.

## Implied volatility surface generation

`generate_surface` evaluates a Cartesian product of strictly increasing positive strike and maturity axes (up to 400 nodes), using the Heston Fourier engine and out-of-the-money Black–Scholes inversion. Each node retains its annual decimal volatility, total variance `sigma^2 T`, log-forward moneyness `log(K/F)`, selected option price, numerical error indicator, inversion residual and evaluation count. The returned volatility grid has maturity rows and strike columns. Constant rates and dividend yields are annual decimals.

```python
from pathlib import Path
from heston import HestonParameters
from volatility_surface import generate_surface

surface = generate_surface(HestonParameters(), [85, 100, 115], [.5, 1, 2])
print(surface.volatility_grid)
Path("surface.csv").write_text(surface.to_csv(), encoding="utf-8")
```

The default `on_error="raise"` aborts on a failed pricing or inversion node. Use `on_error="record"` to retain failed nodes with missing implied volatility and an explanatory message. Invalid inputs still raise errors. CSV export includes model parameters and financial inputs on every row for reproducibility. The grid is not interpolated or independently certified arbitrage-free; a small inversion residual does not guarantee accurate implied volatility when vega is low. Extreme or short-dated contracts may be unresolved. Tests cover deterministic variance, stochastic skew, scalar agreement, repricing, grid orientation, CSV export and failure handling. All calculations use hypothetical inputs.

## Bounded Heston parameter calibration

`calibrate_heston` fits selected Heston parameters to hypothetical European option prices using SciPy's bounded trust-region reflective least-squares solver. The objective is the sum of squared price residuals weighted by quote weights and normalized by squared spot. Parameters are rescaled to a unit box for optimization. Unselected parameters remain fixed; the Feller condition remains diagnostic rather than a hard constraint. Default bounds are numerical search choices, not universal financial restrictions. The evaluation budget includes finite-difference objective calls, not merely optimizer iterations. Budget exhaustion returns the best evaluated candidate with `success=False`; unresolved trial prices raise an explicit error.

```python
from heston import HestonParameters
from calibration import synthetic_quotes, calibrate_heston

truth = HestonParameters(v0=.05, kappa=1.6, theta=.045, xi=.35, rho=-.6)
quotes = synthetic_quotes(truth, [85, 100, 115], [.5, 1, 2])
result = calibrate_heston(quotes, HestonParameters(), max_evaluations=120)
print(result.parameters, result.rmse, result.success)
```

In one noiseless nine-quote experiment, all five parameters were recovered to approximately six decimal places; initial price RMSE was 0.505647 and fitted RMSE was about 7.55e-9 (37 residual-vector evaluations, Python 3.13, NumPy 2.3.5, SciPy 1.17.0). Exact results may vary across numerical-library versions. This is an in-sample recovery experiment using the same pricing engine for generation and fitting, not independent pricing validation. Optimizer termination does not imply a global optimum or unique parameters. Sparse, noisy or poorly distributed quotes can produce weak identification, and the empirical Fourier error indicator limits meaningful calibration precision. No market data or trading functionality is provided. Tests cover selected-parameter recovery, quote validation, fixed parameters, weighted residuals, numerical failures, bounds and evaluation budgets.

## Reproducible numerical experiments

Run the benchmark suite after installing the requirements:

```bash
python experiments.py --output results/reproduction --repetitions 8 --seed 2026
```

The runner refuses to overwrite a nonempty output directory. It produces five CSV datasets and a JSON manifest with the seed, versions, model assumptions and simulation settings. The default factorial design uses Euler and QE-M, 2,000 and 8,000 paths, 16 and 64 time steps, and eight independent replications per setting. Both paired payoffs are recorded, yielding 128 option-estimate rows and 16 summary groups. RMSE combines sampling variability and discretization bias; reported confidence intervals account only for approximate sampling uncertainty. Eight replications are too few to establish reliable coverage rates or scheme rankings.

A 21-node implied-volatility grid spans strikes 85 to 115 and maturities 0.5, 1 and 2 years. The calibration study fits initial variance and correlation to six synthetic training quotes, comparing clean quotes with additive Gaussian price noise (standard deviation 0.05); three disjoint 1.5-year quotes serve as a clean held-out set. Other parameters remain fixed. Invalid noisy quotes are rejected rather than clipped. This is a controlled same-model experiment, not real-market predictive validation. Results depend on the seed, numerical settings and library versions. The separate manifest records the assumptions; it does not certify numerical accuracy.

## Technical research report and scientific figures

The [technical research report](research/technical_report.md) documents the mathematical framework, numerical experiment design, simulation results, implied volatility geometry, calibration sensitivity and limitations. Four vector figures are generated from the recorded CSV files rather than hard-coded values. The generator reconciles the simulation summaries and calibration residuals with the detailed observations, validates the surface grid, and records input SHA-256 hashes. It does not certify model correctness or market applicability.

```bash
python research_report.py --data results/data
```

This regenerates the report and figures without rerunning simulations. Review the report and reproduce the results before presenting them externally. The project was developed with AI assistance.

## Run the tests

```bash
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
```

## References

- Heston, S. L. (1993). A Closed-Form Solution for Options with Stochastic Volatility with Applications to Bond and Currency Options. *Review of Financial Studies*, 6(2), 327–343.
- Cox, J. C., Ingersoll, J. E., and Ross, S. A. (1985). A Theory of the Term Structure of Interest Rates. *Econometrica*, 53(2), 385–407.

Educational research only; no live market data or trading functionality.

## Engineering and license

The CI workflow installs the pinned direct dependencies, checks imports and dependency compatibility, compiles the Python modules, runs the full unittest suite and regenerates figures and the report in temporary storage. CodeQL configuration and weekly Dependabot update configuration are included; their successful operation depends on GitHub repository settings and workflow results. See [SECURITY.md](SECURITY.md) for vulnerability reporting. Source code is under the [MIT License](LICENSE); the bundled Barlow Condensed font has its own [license](static/barlow-condensed-LICENSE.txt).

Before external use, review the code, reproduce the results and understand the methodological limitations. This is not a production pricing or trading system.
