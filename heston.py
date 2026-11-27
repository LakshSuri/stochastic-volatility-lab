"""Heston model parameters and exact CIR conditional variance moments."""

from dataclasses import dataclass
from math import exp, expm1, isfinite


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{name} must be a finite real number.")
    return float(value)


@dataclass(frozen=True)
class HestonParameters:
    v0: float = 0.04
    kappa: float = 2.0
    theta: float = 0.04
    xi: float = 0.30
    rho: float = -0.70

    def __post_init__(self):
        for name in ("v0", "kappa", "theta", "xi", "rho"):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        if self.v0 < 0 or self.xi < 0:
            raise ValueError("Initial variance and vol-of-vol must be nonnegative.")
        if self.kappa <= 0 or self.theta <= 0:
            raise ValueError("Mean-reversion speed and long-run variance must be positive.")
        if not -1 <= self.rho <= 1:
            raise ValueError("Correlation must be in [-1, 1].")

    @property
    def satisfies_feller(self):
        return 2 * self.kappa * self.theta >= self.xi ** 2


def variance_moments(params, t):
    """Return exact conditional mean and variance of v(t), given v(0)."""
    t = _finite(t, "Time")
    if t < 0:
        raise ValueError("Time must be nonnegative.")
    decay_loss = -expm1(-params.kappa * t)
    decay = exp(-params.kappa * t)
    mean = params.v0 * decay + params.theta * decay_loss
    variance = (params.xi ** 2 / params.kappa) * (
        params.v0 * decay * decay_loss + 0.5 * params.theta * decay_loss ** 2
    )
    return mean, variance
