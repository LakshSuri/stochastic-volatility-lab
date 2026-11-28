# Stochastic Volatility Laboratory

A research project investigating stochastic variance dynamics and numerical methods for the Heston model. Established 2026.

## Current scope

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

Rates and dividend yields use annual decimal units. This module supplies the transform for Fourier integration. Calibration and a research interface are not yet implemented.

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

## Run the tests

```bash
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
```

## References

- Heston, S. L. (1993). A Closed-Form Solution for Options with Stochastic Volatility with Applications to Bond and Currency Options. *Review of Financial Studies*, 6(2), 327–343.
- Cox, J. C., Ingersoll, J. E., and Ross, S. A. (1985). A Theory of the Term Structure of Interest Rates. *Econometrica*, 53(2), 385–407.

Educational research only; no live market data or trading functionality.
