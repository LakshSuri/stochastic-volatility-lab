"""Risk-neutral Heston log-price characteristic function (scalar frequencies).

Uses the decaying-exponential Riccati representation. Supports real frequencies
and the pricing strip -1 <= Im(u) <= 0. Rates are annual decimals.
"""
import cmath
import math
from heston import HestonParameters, _finite


def _loss(z):
    # 1-exp(-z), with a short series to avoid cancellation near zero.
    if abs(z) < 1e-4:
        return z * (1 - z/2 + z*z/6 - z**3/24 + z**4/120)
    return 1 - cmath.exp(-z)


def _log1p_ratio(z):
    # log(1+z)/z, including its removable singularity.
    if abs(z) < 1e-4:
        return 1-z/2+z*z/3-z**3/4+z**4/5
    return cmath.log(1+z)/z


def integrated_variance(params, maturity):
    """Expected integrated variance; exact path integral when xi=0."""
    if not isinstance(params, HestonParameters):
        raise ValueError('Expected HestonParameters.')
    t = _finite(maturity, 'Maturity')
    if t < 0:
        raise ValueError('Maturity must be nonnegative.')
    x = params.kappa*t
    if x < 1e-4:
        remainder = t*x*(.5-x/6+x*x/24-x**3/120)
        w = t-remainder
    else:
        w = -math.expm1(-x)/params.kappa
        remainder = t-w
    value = params.v0*w+params.theta*remainder
    if not math.isfinite(value):
        raise ValueError('Integrated variance exceeds numerical limits.')
    return value


def heston_characteristic(u, params, spot=100., maturity=1., rate=.05, dividend=0.):
    """Return E[exp(i*u*log(S_T))] under the risk-neutral model.

    For pricing, complex arguments in the closed first-moment strip are allowed.
    At expiry, zero frequency and the first moment, use exact identities.
    Raises ValueError on unsupported frequencies or numerical overflow.
    """
    if not isinstance(params, HestonParameters):
        raise ValueError('Expected HestonParameters.')
    if isinstance(u,bool) or not isinstance(u,(int,float,complex)):
        raise ValueError('Frequency must be a finite scalar.')
    u = complex(u)
    if not (math.isfinite(u.real) and math.isfinite(u.imag) and -1 <= u.imag <= 0):
        raise ValueError('Frequency must be finite with imaginary part in [-1, 0].')
    spot,t,r,q = (_finite(x,n) for x,n in zip((spot,maturity,rate,dividend),('Spot','Maturity','Rate','Dividend')))
    if spot <= 0 or t < 0 or q < 0:
        raise ValueError('Spot must be positive; maturity and dividend nonnegative.')
    try:
        if u == 0:
            return 1+0j
        drift = math.log(spot)+(r-q)*t
        if u == -1j:
            result = complex(math.exp(drift))
        elif t == 0:
            result = cmath.exp(1j*u*math.log(spot))
        elif params.xi == 0:
            result = cmath.exp(1j*u*drift - .5*(u*u+1j*u)*integrated_variance(params,t))
        else:
            a = u*u+1j*u
            b = params.kappa-params.rho*params.xi*1j*u
            xi2 = params.xi**2
            if xi2 == 0:
                raise ValueError('Vol-of-vol squared underflows.')
            d = cmath.sqrt(b*b+xi2*a)
            # Rationalize b-d when cancellation is possible.
            if abs(b+d) > abs(b-d):
                m = -a/(b+d)
                bd = xi2*m
            else:
                bd = b-d
                m = bd/xi2
            h = t if d == 0 else _loss(d*t)/d
            z = bd*h/2
            D = -a*h/(2*(1+z))
            C = params.kappa*params.theta*m*(t-h*_log1p_ratio(z))
            result = cmath.exp(1j*u*drift+C+D*params.v0)
        if not (math.isfinite(result.real) and math.isfinite(result.imag)):
            raise ValueError('Characteristic function exceeds numerical limits.')
        return result
    except (OverflowError,ZeroDivisionError) as exc:
        raise ValueError('Characteristic function exceeds numerical limits.') from exc
