# Stochastic Volatility Laboratory

A research project investigating stochastic variance dynamics and numerical methods for the Heston model. Established 2026.

## Current scope

- Validated Heston model parameters and Feller condition diagnostic.
- Exact conditional mean and variance of the Cox–Ingersoll–Ross variance process.
- Tests for initial conditions, mean reversion, limiting cases and invalid parameters.

The project is in its mathematical foundation stage. Simulation, option pricing, calibration and a research interface are not implemented yet.

## Run the tests

```bash
python3 -m unittest discover -s tests -v
```

## References

- Heston, S. L. (1993). A Closed-Form Solution for Options with Stochastic Volatility with Applications to Bond and Currency Options. *Review of Financial Studies*, 6(2), 327–343.
- Cox, J. C., Ingersoll, J. E., and Ross, S. A. (1985). A Theory of the Term Structure of Interest Rates. *Econometrica*, 53(2), 385–407.

Educational research only; no live market data or trading functionality.
