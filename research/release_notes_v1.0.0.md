# v1.0.0 release candidate

Initial release of the Stochastic Volatility Laboratory, pending validation of the release commit.

- Heston variance dynamics, Euler and QE-M simulation, characteristic function and Fourier valuation.
- Monte Carlo estimates, implied volatility inversion, surfaces and bounded calibration.
- Reproducible synthetic experiments, technical report, scientific figures and seven interactive Streamlit workspaces.
- 141 automated test cases, including interface smoke tests.
- Python 3.14, pinned direct dependencies, CI, CodeQL and Dependabot configuration.

The recorded experiment uses synthetic data, not market observations. Optimizer success does not imply uniqueness, and sampling intervals exclude discretization error. See the [technical report](technical_report.md) for reproducibility and data provenance. No live trading or production pricing claims.

Publish only after reviewing successful CI, testing the local application and confirming repository security settings.
