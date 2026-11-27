"""Vectorized Heston simulation using full-truncation Euler and log prices."""
from dataclasses import dataclass
import math
import numpy as np
from heston import HestonParameters, _finite


@dataclass(frozen=True)
class SimulationResult:
    times: np.ndarray
    prices: np.ndarray
    variances: np.ndarray


def _integer(value, name, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}].")
    return value


def correlated_normals(rng, size, rho):
    """Return standard normal shocks for asset price and variance respectively."""
    rho = _finite(rho, "Correlation")
    if not -1 <= rho <= 1:
        raise ValueError("Correlation must be in [-1, 1].")
    z_v = rng.standard_normal(size)
    z_i = rng.standard_normal(size)
    z_s = rho * z_v + math.sqrt(max(0.0, 1 - rho * rho)) * z_i
    return z_s, z_v


def simulate_heston(params, spot=100.0, maturity=1.0, rate=0.05,
                    dividend=0.0, paths=1000, steps=252, seed=42):
    """Simulate under risk-neutral dynamics; rates use decimal units.

    Arrays have shape (paths, steps+1). Returned variance is max(raw, 0);
    the internal raw Euler state is retained between steps, as required by
    full truncation. The scheme approximates, rather than exactly samples,
    the continuous-time Heston process.
    """
    if not isinstance(params, HestonParameters):
        raise ValueError("Expected HestonParameters.")
    spot = _finite(spot, "Spot")
    maturity = _finite(maturity, "Maturity")
    rate = _finite(rate, "Rate")
    dividend = _finite(dividend, "Dividend yield")
    if spot <= 0 or maturity <= 0 or dividend < 0:
        raise ValueError("Spot and maturity must be positive; dividend nonnegative.")
    paths = _integer(paths, "Paths", 1, 1_000_000)
    steps = _integer(steps, "Steps", 1, 10_000)
    if paths * (steps + 1) > 5_000_000:
        raise ValueError("Path storage budget exceeded (5 million observations).")
    if seed is not None:
        _integer(seed, "Seed", 0, 2**64 - 1)
    rng = np.random.default_rng(seed)
    dt = maturity / steps
    if dt == 0:
        raise ValueError("Time step underflow.")
    times = np.linspace(0, maturity, steps + 1)
    prices = np.empty((paths, steps + 1))
    variances = np.empty_like(prices)
    prices[:, 0] = spot
    variances[:, 0] = params.v0
    raw = np.full(paths, params.v0)
    log_s = np.full(paths, math.log(spot))
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for j in range(1, steps + 1):
                v = np.maximum(raw, 0.0)
                z_s, z_v = correlated_normals(rng, paths, params.rho)
                diffusion = np.sqrt(v * dt)
                log_s += (rate - dividend - 0.5 * v) * dt + diffusion * z_s
                raw += params.kappa * (params.theta - v) * dt + params.xi * diffusion * z_v
                prices[:, j] = np.exp(log_s)
                variances[:, j] = np.maximum(raw, 0.0)
                if not np.all(np.isfinite(raw)) or not np.all(np.isfinite(log_s)) or np.any(prices[:, j] <= 0):
                    raise ValueError("Simulation exceeded floating-point limits.")
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError("Simulation exceeded floating-point limits.") from exc
    return SimulationResult(times, prices, variances)
