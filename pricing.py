"""European Heston option valuation using the half-shifted Fourier integral."""
from dataclasses import dataclass
from math import exp, log, sqrt, erfc, pi, cos, sin, fsum, isfinite, ceil
from numpy.polynomial.legendre import leggauss
from characteristic import heston_characteristic, integrated_variance
from heston import HestonParameters, _finite


@dataclass(frozen=True)
class PricingResult:
    call: float
    put: float
    estimated_error: float
    cutoff: float
    evaluations: int
    method: str


def _normal(x):
    return .5 * erfc(-x / sqrt(2))


def heston_prices(params, spot=100., strike=100., maturity=1., rate=.05,
                  dividend=0., *, tolerance=1e-7, max_cutoff=4096.):
    """Return paired European prices and numerical convergence diagnostics.

    Absolute tolerance is in price units. The error indicator compares
    successive cutoff blocks and quadrature orders; it is not a rigorous bound.
    Raises ValueError for invalid inputs or unsupported numerical regimes.
    """
    if not isinstance(params, HestonParameters):
        raise ValueError('Expected HestonParameters.')
    s,k,t,r,q,tol,limit = (_finite(x,n) for x,n in zip(
        (spot,strike,maturity,rate,dividend,tolerance,max_cutoff),
        ('Spot','Strike','Maturity','Rate','Dividend','Tolerance','Cutoff')))
    if s <= 0 or k <= 0 or t < 0 or q < 0 or tol <= 0 or not 32 <= limit <= 8192:
        raise ValueError('Positive spot, strike and tolerance; nonnegative maturity and dividend; cutoff in [32, 8192] required.')
    if t == 0:
        return PricingResult(max(s-k,0.),max(k-s,0.),0.,0.,0,'expiry')
    try:
        a,b = s*exp(-q*t), k*exp(-r*t)
        if not (isfinite(a) and isfinite(b) and a > 0 and b > 0):
            raise ValueError('Discounted prices exceed numerical limits.')
        m = log(b)-log(a)
        scale = sqrt(a)*sqrt(b)/pi
        if not isfinite(scale) or scale == 0 or tol < 32*2.220446049250313e-16*max(a,b):
            raise ValueError('Requested tolerance exceeds floating-point resolution.')
        if params.xi == 0:
            var = integrated_variance(params,t)
            if var == 0:
                call,put = max(a-b,0.),max(b-a,0.)
            else:
                sd = sqrt(var)
                d1 = -m/sd+.5*sd
                d2 = d1-sd
                otm = max(0.,a*_normal(d1)-b*_normal(d2)) if a <= b else max(0.,b*_normal(-d2)-a*_normal(-d1))
                call,put = otm+max(a-b,0.),otm+max(b-a,0.)
            return PricingResult(call,put,0.,0.,0,'deterministic variance')
        if abs(m)>10:
            raise ValueError('Log-forward moneyness outside supported numerical range.')
        # Center on the forward: characteristic function of log(S_T/F).
        # C = A - sqrt(A*B)/pi * integral; P = B - same integral.
        width = min(1., pi/(2*max(1.,abs(m))))
        evaluations = 0
        def integrate(lo,hi,order):
            nonlocal evaluations
            nodes,weights = leggauss(order)
            panels = ceil((hi-lo)/width)
            h = (hi-lo)/panels/2
            if evaluations+panels*order > 1_500_000:
                raise ValueError('Quadrature evaluation budget exceeded.')
            evaluations += panels*order
            def panel(j):
                mid = lo+(2*j+1)*h
                terms = []
                for x,w in zip(nodes,weights):
                    u = float(mid+h*x)
                    phi = heston_characteristic(u-.5j,params,spot=1.,maturity=t,rate=0.,dividend=0.)
                    integrand = (phi.real*cos(u*m)+phi.imag*sin(u*m))/(u*u+.25)
                    terms.append(float(w)*integrand)
                return h*fsum(terms)
            return fsum(panel(j) for j in range(panels))
        cutoff = 16.
        blocks = [integrate(0.,cutoff,16)]
        tail = []
        while cutoff < limit:
            upper = min(2*cutoff,limit)
            block = integrate(cutoff,upper,16)
            blocks.append(block)
            tail.append(abs(block)*scale)
            cutoff = upper
            if len(tail)>=2 and sum(tail[-2:]) <= tol/4:
                coarse = fsum(blocks)
                fine = integrate(0.,cutoff,32)
                error = abs(fine-coarse)*scale+sum(tail[-2:])
                if error <= tol:
                    otm = min(a,b)-scale*fine
                    if not isfinite(otm) or otm < -tol or otm > min(a,b)+tol:
                        raise ValueError('Quadrature violates option price bounds.')
                    otm = min(min(a,b),max(0.,otm))
                    return PricingResult(otm+max(a-b,0.),otm+max(b-a,0.),error,cutoff,evaluations,'Fourier half-shift')
        raise ValueError('Fourier integral did not converge within cutoff; increase cutoff or relax tolerance.')
    except (OverflowError,ZeroDivisionError) as exc:
        raise ValueError('Pricing exceeds numerical limits.') from exc


def heston_price(params, spot=100., strike=100., maturity=1., rate=.05,
                 dividend=0., *, kind='call', tolerance=1e-7,max_cutoff=4096.):
    """Return a single European call or put price."""
    if kind not in ('call','put'):
        raise ValueError('Option kind must be call or put.')
    result = heston_prices(params,spot,strike,maturity,rate,dividend,
                           tolerance=tolerance,max_cutoff=max_cutoff)
    return result.call if kind=='call' else result.put
