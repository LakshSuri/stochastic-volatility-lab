"""Batched Monte Carlo European valuation using existing Heston simulators."""
from dataclasses import dataclass
import math
from statistics import NormalDist

import numpy as np

from heston import HestonParameters, _finite
from simulation import simulate_heston, _integer
from quadratic_exponential import simulate_heston_qe
from pricing import heston_prices, PricingResult


@dataclass(frozen=True)
class Estimate:
    value: float
    standard_error: float
    lower: float
    upper: float


@dataclass(frozen=True)
class MonteCarloResult:
    call: Estimate
    put: Estimate
    discounted_spot: Estimate
    parity_error: float
    paths: int
    steps: int
    scheme: str
    confidence: float


@dataclass(frozen=True)
class BenchmarkResult:
    monte_carlo: MonteCarloResult
    reference: PricingResult
    call_error: float
    put_error: float
    call_z: float | None
    put_z: float | None


def _estimate(values, z):
    mean = float(np.mean(values))
    se = float(np.std(values, ddof=1) / math.sqrt(values.size))
    low, high = mean - z * se, mean + z * se
    if not all(math.isfinite(x) for x in (mean, se, low, high)):
        raise ValueError('Sampling statistics exceed floating-point limits.')
    return Estimate(mean, se, low, high)


def monte_carlo_prices(params, spot=100., strike=100., maturity=1., rate=.05,
                       dividend=0., *, paths=20_000, steps=252, seed=42,
                       scheme='qe', confidence=.95, batch_size=2048):
    """Estimate paired European prices on shared independent simulated paths.

    Normal-approximation intervals quantify sampling uncertainty only, not
    time-discretization bias. Zero sampled variance does not prove zero risk.
    The effective batch size is capped by the simulator's storage budget;
    reproducibility requires matching seed, settings and NumPy version.
    """
    if not isinstance(params, HestonParameters):
        raise ValueError('Expected HestonParameters.')
    s, k, t, r, q, conf = (_finite(x, n) for x, n in zip(
        (spot, strike, maturity, rate, dividend, confidence),
        ('Spot', 'Strike', 'Maturity', 'Rate', 'Dividend', 'Confidence')))
    if s <= 0 or k <= 0 or t < 0 or q < 0 or not 0 < conf < 1:
        raise ValueError('Positive spot and strike, nonnegative maturity and dividend, and confidence in (0, 1) required.')
    n = _integer(paths, 'Paths', 2, 1_000_000)
    steps = _integer(steps, 'Steps', 1, 10_000)
    batch_size = _integer(batch_size, 'Batch size', 1, 1_000_000)
    if seed is not None:
        _integer(seed, 'Seed', 0, 2**64-1)
    if scheme not in ('qe', 'euler'):
        raise ValueError('Scheme must be qe or euler.')
    if t == 0:
        def exact(x):
            return Estimate(x, 0., x, x)
        return MonteCarloResult(exact(max(s-k, 0.)), exact(max(k-s, 0.)),
                                exact(s), 0., 0, 0, 'expiry', conf)
    if n * steps > 100_000_000:
        raise ValueError('Simulation work budget exceeded (100 million path steps).')
    batch_size = min(batch_size, 2_000_000 // (steps+1))
    simulator = simulate_heston_qe if scheme == 'qe' else simulate_heston
    root = np.random.SeedSequence(seed)
    discounted = np.empty(n)
    try:
        discount = math.exp(-r*t)
        target = s*math.exp(-q*t)
        discounted_strike = k*discount
        if not all(math.isfinite(x) and x > 0 for x in (discount, target, discounted_strike)):
            raise ValueError('Discounted inputs exceed numerical limits.')
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            for start in range(0, n, batch_size):
                count = min(batch_size, n-start)
                child = root.spawn(1)[0]
                child_seed = int(child.generate_state(1, dtype=np.uint64)[0])
                sample = simulator(params, spot=s, maturity=t, rate=r, dividend=q,
                                   paths=count, steps=steps, seed=child_seed)
                discounted[start:start+count] = discount*sample.prices[:, -1]
                del sample
            if not np.all(np.isfinite(discounted)) or np.any(discounted <= 0):
                raise ValueError('Discounted terminal prices exceed numerical limits.')
            z = -NormalDist().inv_cdf((1-conf)/2)
            stock = _estimate(discounted, z)
            call = _estimate(np.maximum(discounted-discounted_strike, 0.), z)
            put = _estimate(np.maximum(discounted_strike-discounted, 0.), z)
            return MonteCarloResult(call, put, stock, stock.value-target,
                                    n, steps, scheme, conf)
    except (FloatingPointError, OverflowError, ZeroDivisionError) as exc:
        raise ValueError('Monte Carlo valuation exceeds numerical limits.') from exc


def compare_to_fourier(params, spot=100., strike=100., maturity=1., rate=.05,
                       dividend=0., *, paths=20_000, steps=252, seed=42,
                       scheme='qe', confidence=.95, batch_size=2048,
                       tolerance=1e-7, max_cutoff=4096.):
    """Compare sampling estimates with the semi-analytical model reference."""
    reference = heston_prices(params, spot, strike, maturity, rate, dividend,
                              tolerance=tolerance, max_cutoff=max_cutoff)
    mc = monte_carlo_prices(params, spot, strike, maturity, rate, dividend,
                            paths=paths, steps=steps, seed=seed, scheme=scheme,
                            confidence=confidence, batch_size=batch_size)
    ce, pe = mc.call.value-reference.call, mc.put.value-reference.put
    return BenchmarkResult(mc, reference, ce, pe,
                           ce/mc.call.standard_error if mc.call.standard_error else None,
                           pe/mc.put.standard_error if mc.put.standard_error else None)
