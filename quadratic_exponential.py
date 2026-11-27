"""Andersen-style quadratic-exponential simulation with martingale correction.

Variance uses a two-moment approximation (quadratic Gaussian or exponential
mixture). Log prices use trapezoidal variance weights and a conditional
martingale correction. This is an approximate scheme, not exact Heston sampling.
"""
import math
import numpy as np
from heston import HestonParameters, _finite
from simulation import SimulationResult, _integer


def _variance_step(v, p, dt, rng, a_mgf):
    """Return QE variance and log conditional moment E[exp(a_mgf*v_next)]."""
    loss = -math.expm1(-p.kappa * dt)
    decay = math.exp(-p.kappa * dt)
    m = v * decay + p.theta * loss
    s2 = (p.xi ** 2 / p.kappa) * (v * decay * loss + .5 * p.theta * loss**2)
    psi = s2 / m**2
    result = np.empty_like(v)
    log_mgf = np.empty_like(v)
    low = psi <= 1.5
    if np.any(low):
        # Equivalent to a*(b+Z)^2, avoiding division by very small psi.
        ml, pl = m[low], psi[low]
        a = ml * pl / (2 * (1 + np.sqrt(1 - pl / 2)))
        bterm = ml - a
        denom = 1 - 2 * a_mgf * a
        if np.any(denom <= 0):
            raise ValueError("QE exponential moment unavailable; increase time resolution or change parameters.")
        result[low] = (np.sqrt(bterm) + np.sqrt(a) * rng.standard_normal(ml.size))**2
        log_mgf[low] = -.5 * np.log1p(-2 * a_mgf * a) + a_mgf * bterm / denom
    if np.any(~low):
        mh, ph = m[~low], psi[~low]
        weight = 2 / (ph + 1)
        beta = weight / mh
        if np.any(beta <= a_mgf):
            raise ValueError("QE exponential moment unavailable; increase time resolution or change parameters.")
        # Exponential component is selected with probability weight.
        active = rng.random(mh.size) < weight
        result[~low] = np.where(active, rng.exponential(size=mh.size) / beta, 0.)
        log_mgf[~low] = np.log1p(weight * a_mgf / (beta - a_mgf))
    return result, log_mgf


def simulate_heston_qe(params, spot=100., maturity=1., rate=.05,
                       dividend=0., paths=1000, steps=252, seed=42):
    """Return paths with the same shape and decimal-rate convention as Euler.

    Uses the QE-M price correction where its conditional exponential moment
    exists; otherwise raises ValueError. With xi=0, samples log prices using
    exact deterministic integrated variance, including nonconstant variance.
    """
    if not isinstance(params, HestonParameters):
        raise ValueError("Expected HestonParameters.")
    spot, maturity, rate, dividend = [_finite(x, n) for x, n in zip(
        (spot, maturity, rate, dividend), ("Spot", "Maturity", "Rate", "Dividend"))]
    if spot <= 0 or maturity <= 0 or dividend < 0:
        raise ValueError("Spot and maturity must be positive; dividend nonnegative.")
    paths = _integer(paths, "Paths", 1, 1_000_000)
    steps = _integer(steps, "Steps", 1, 10_000)
    if paths * (steps + 1) > 5_000_000:
        raise ValueError("Path storage budget exceeded (5 million observations).")
    if seed is not None:
        _integer(seed, "Seed", 0, 2**64 - 1)
    dt = maturity / steps
    if dt == 0 or params.kappa * dt == 0:
        raise ValueError("Time step underflow.")
    rng = np.random.default_rng(seed)
    times = np.linspace(0, maturity, steps + 1)
    prices = np.empty((paths, steps + 1))
    variances = np.empty_like(prices)
    prices[:, 0], variances[:, 0] = spot, params.v0
    v = np.full(paths, params.v0)
    log_s = np.full(paths, math.log(spot))
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if params.xi != 0:
                ratio = params.rho / params.xi
                k2 = .5 * dt * (params.kappa * ratio - .5) + ratio
                k3 = k4 = .5 * dt * max(0., 1 - params.rho**2)
                a_mgf = k2 + .5 * k4
                if not math.isfinite(a_mgf):
                    raise ValueError("QE coefficients exceed floating-point limits.")
            for j in range(1, steps + 1):
                if params.xi == 0:
                    loss = -math.expm1(-params.kappa * dt)
                    decay = math.exp(-params.kappa * dt)
                    w = loss / params.kappa
                    integrated = np.maximum(0., v * w + params.theta * (dt - w))
                    new_v = v * decay + params.theta * loss
                    log_s += (rate - dividend) * dt - .5 * integrated + np.sqrt(integrated) * rng.standard_normal(paths)
                else:
                    new_v, log_mgf = _variance_step(v, params, dt, rng, a_mgf)
                    log_s += ((rate - dividend) * dt + k2 * new_v - .5 * k3 * v - log_mgf
                              + np.sqrt(k3 * v + k4 * new_v) * rng.standard_normal(paths))
                v = new_v
                prices[:, j], variances[:, j] = np.exp(log_s), v
                if not np.all(np.isfinite(v)) or not np.all(np.isfinite(log_s)) or np.any(prices[:, j] <= 0):
                    raise ValueError("Simulation exceeded floating-point limits.")
    except (FloatingPointError, OverflowError, ZeroDivisionError) as exc:
        raise ValueError("Simulation exceeded floating-point limits.") from exc
    return SimulationResult(times, prices, variances)
