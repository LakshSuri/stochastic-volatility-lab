"""Black–Scholes inversion of European model prices (annual decimal volatility)."""
from dataclasses import dataclass
import math
from heston import _finite
from simulation import _integer
from pricing import heston_prices


@dataclass(frozen=True)
class ImpliedVolatilityResult:
    volatility: float
    repriced: float
    residual: float
    iterations: int
    bracket: tuple[float, float]


def _discounted(spot, strike, maturity, rate, dividend):
    s,k,t,r,q = (_finite(x,n) for x,n in zip(
        (spot,strike,maturity,rate,dividend),('Spot','Strike','Maturity','Rate','Dividend')))
    if s <= 0 or k <= 0 or t < 0 or q < 0:
        raise ValueError('Positive spot and strike; nonnegative maturity and dividend required.')
    try:
        a,b = s*math.exp(-q*t), k*math.exp(-r*t)
    except OverflowError as exc:
        raise ValueError('Discounted inputs exceed numerical limits.') from exc
    if not (math.isfinite(a) and math.isfinite(b) and a > 0 and b > 0):
        raise ValueError('Discounted inputs exceed numerical limits.')
    return a,b,t


def _cdf(x):
    return .5*math.erfc(-x/math.sqrt(2))


def _otm(a,b,w):
    # Evaluate the out-of-the-money payoff first, avoiding ITM cancellation.
    if w == 0:
        return 0.
    m = math.log(a)-math.log(b)
    d1,d2 = m/w+w/2, m/w-w/2
    if a <= b:
        value = a*_cdf(d1)-b*_cdf(d2)
    else:
        value = b*_cdf(-d2)-a*_cdf(-d1)
    return min(a,b,max(0.,value))


def _intrinsic(a,b,kind):
    if kind not in ('call','put'):
        raise ValueError('Option kind must be call or put.')
    return max(0.,a-b) if kind == 'call' else max(0.,b-a)


def black_scholes_price(volatility, spot=100., strike=100., maturity=1., rate=.05,
                        dividend=0., *, kind='call'):
    """Black–Scholes price, including zero-volatility and expiry limits."""
    a,b,t = _discounted(spot,strike,maturity,rate,dividend)
    intrinsic = _intrinsic(a,b,kind)
    sigma = _finite(volatility,'Volatility')
    if sigma < 0:
        raise ValueError('Volatility must be nonnegative.')
    w = sigma*math.sqrt(t)
    if not math.isfinite(w):
        raise ValueError('Total volatility exceeds numerical limits.')
    return intrinsic+_otm(a,b,w)


def implied_volatility(price, spot=100., strike=100., maturity=1., rate=.05,
                       dividend=0., *, kind='call', price_tolerance=1e-9,
                       volatility_tolerance=1e-10, max_volatility=10., max_iterations=200):
    """Invert a European price by bracketed bisection; return diagnostics.

    Expiry has no identifiable volatility. Exact lower-bound prices map to
    zero; exact upper-bound prices have no finite solution. Prices near a
    bound can be poorly conditioned because time value or vega is tiny.
    The chosen maximum volatility is a numerical search limit, not a model cap.
    """
    a,b,t = _discounted(spot,strike,maturity,rate,dividend)
    intrinsic = _intrinsic(a,b,kind)
    value,ptol,vtol,cap = (_finite(x,n) for x,n in zip(
        (price,price_tolerance,volatility_tolerance,max_volatility),
        ('Price','Price tolerance','Volatility tolerance','Maximum volatility')))
    count = _integer(max_iterations,'Maximum iterations',1,10000)
    if t <= 0 or ptol <= 0 or vtol <= 0 or cap <= 0:
        raise ValueError('Positive maturity, tolerances and maximum volatility required.')
    upper = a if kind == 'call' else b
    if value < intrinsic or value >= upper:
        raise ValueError('Price outside the finite-volatility no-arbitrage interval.')
    if value == intrinsic:
        return ImpliedVolatilityResult(0.,intrinsic,0.,0,(0.,0.))
    target = value-intrinsic
    root_t = math.sqrt(t)
    if not math.isfinite(cap*root_t):
        raise ValueError('Total volatility exceeds numerical limits.')
    lo,hi = 0., min(.5,cap)
    while _otm(a,b,hi*root_t) < target and hi < cap:
        hi = min(cap,2*hi)
    if _otm(a,b,hi*root_t) < target:
        raise ValueError('Price requires volatility above the search limit.')
    for iteration in range(1,count+1):
        mid = lo+(hi-lo)/2
        otm = _otm(a,b,mid*root_t)
        if otm < target:
            lo = mid
        else:
            hi = mid
        # Require both a narrow volatility bracket and a small price residual.
        if hi-lo <= vtol and abs(otm-target) <= ptol:
            repriced = intrinsic+otm
            return ImpliedVolatilityResult(mid,repriced,repriced-value,iteration,(lo,hi))
        if mid == 0 or math.nextafter(lo,hi) >= hi:
            break
    raise ValueError('Implied volatility did not converge at requested tolerances.')


def heston_implied_volatility(params, spot=100., strike=100., maturity=1.,
                              rate=.05, dividend=0., *, pricing_tolerance=1e-7,
                              max_cutoff=4096., **solver_options):
    """Invert the Heston OTM price, avoiding subtraction of ITM time value."""
    a,b,t = _discounted(spot,strike,maturity,rate,dividend)
    if t <= 0:
        raise ValueError('Implied volatility is undefined at expiry.')
    result = heston_prices(params,spot,strike,maturity,rate,dividend,
                           tolerance=pricing_tolerance,max_cutoff=max_cutoff)
    kind = 'call' if a <= b else 'put'
    value = result.call if kind == 'call' else result.put
    if value <= result.estimated_error and result.method == 'Fourier half-shift':
        raise ValueError('Option time value is not resolved by Fourier error indicator.')
    return implied_volatility(value,spot,strike,maturity,rate,dividend,
                              kind=kind,**solver_options)
