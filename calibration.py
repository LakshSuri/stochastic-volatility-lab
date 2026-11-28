"""Bounded least-squares calibration to hypothetical European option prices."""
from dataclasses import dataclass, asdict
from itertools import islice
import math
import numpy as np
from scipy.optimize import least_squares
from heston import HestonParameters, _finite
from simulation import _integer
from implied_volatility import _discounted
from pricing import heston_prices


_NAMES = ('v0', 'kappa', 'theta', 'xi', 'rho')
_DEFAULT_BOUNDS = ((.001, .5), (.1, 10.), (.001, .5), (.01, 2.), (-.95, .95))


@dataclass(frozen=True)
class OptionQuote:
    strike: float
    maturity: float
    price: float
    kind: str = 'call'
    weight: float = 1.

    def __post_init__(self):
        for name in ('strike', 'maturity', 'price', 'weight'):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        if self.strike <= 0 or self.maturity <= 0 or self.price < 0 or not 1e-6 <= self.weight <= 1e6:
            raise ValueError('Positive strike/maturity, nonnegative price, weight in [1e-6, 1e6] required.')
        if self.kind not in ('call', 'put'):
            raise ValueError('Option kind must be call or put.')


@dataclass(frozen=True)
class CalibrationResult:
    parameters: HestonParameters
    fitted_parameters: tuple[str, ...]
    initial_rmse: float
    rmse: float
    weighted_rmse: float
    model_prices: tuple[float, ...]
    residuals: tuple[float, ...]
    evaluations: int
    success: bool
    message: str


class _BudgetExceeded(Exception):
    pass


def synthetic_quotes(params, strikes, maturities, spot=100., rate=.05, dividend=0., *,
                     pricing_tolerance=1e-7, max_cutoff=4096.):
    """Generate noiseless OTM quotes using the existing surface pricing conventions."""
    from volatility_surface import _axis
    if not isinstance(params, HestonParameters):
        raise ValueError('Expected HestonParameters.')
    ks, ts = _axis(strikes, 'Strikes'), _axis(maturities, 'Maturities')
    if len(ks)*len(ts) > 60:
        raise ValueError('Calibration supports at most 60 quotes.')
    result = []
    for t in ts:
        for k in ks:
            a,b,_ = _discounted(spot,k,t,rate,dividend)
            p = heston_prices(params,spot,k,t,rate,dividend,tolerance=pricing_tolerance,max_cutoff=max_cutoff)
            kind = 'call' if a <= b else 'put'
            result.append(OptionQuote(k,t,p.call if kind == 'call' else p.put,kind))
    return tuple(result)


def calibrate_heston(quotes, initial, spot=100., rate=.05, dividend=0., *,
                     fit=_NAMES, bounds=None, max_evaluations=200,
                     pricing_tolerance=1e-7, max_cutoff=4096., optimizer_tolerance=1e-8):
    """Fit selected parameters by weighted price least squares.

    The objective is sqrt(weight)*price_error/spot. The budget counts every
    residual-vector evaluation, including finite-difference Jacobian calls.
    Failure to price any trial is explicit; budget exhaustion returns the best
    evaluated candidate with success=False. Optimizer success is not evidence
    of uniqueness or predictive quality. Feller is diagnostic, not enforced.
    """
    if not isinstance(initial,HestonParameters):
        raise ValueError('Expected initial HestonParameters.')
    try:
        rows = tuple(islice(iter(quotes),61))
        names = tuple(islice(iter(fit),6))
    except TypeError as exc:
        raise ValueError('Quotes and fit must be iterables.') from exc
    if not 1 <= len(names) <= 5 or any(not isinstance(n,str) or n not in _NAMES for n in names) or len(set(names)) != len(names):
        raise ValueError('Select unique Heston parameter names to fit.')
    if not len(names) <= len(rows) <= 60 or any(not isinstance(q,OptionQuote) for q in rows):
        raise ValueError('Require valid quotes, at least as many as fitted parameters and at most 60.')
    if len({(q.strike,q.maturity) for q in rows}) != len(rows):
        raise ValueError('Duplicate strike/maturity quotes are not independent calibration inputs.')
    s,r,d,tol,cut,otol = (_finite(x,n) for x,n in zip(
        (spot,rate,dividend,pricing_tolerance,max_cutoff,optimizer_tolerance),
        ('Spot','Rate','Dividend','Pricing tolerance','Cutoff','Optimizer tolerance')))
    if s <= 0 or d < 0 or tol <= 0 or not 32 <= cut <= 8192 or not 1e-12 <= otol <= .01:
        raise ValueError('Invalid calibration settings.')
    budget = _integer(max_evaluations,'Maximum evaluations',1,1000)
    for q in rows:
        a,b,_ = _discounted(s,q.strike,q.maturity,r,d)
        lower,upper = (max(a-b,0.),a) if q.kind=='call' else (max(b-a,0.),b)
        if not lower <= q.price < upper:
            raise ValueError(f'Quote violates price bounds: T={q.maturity:g}, K={q.strike:g}.')
    limits = dict(zip(_NAMES,_DEFAULT_BOUNDS))
    if bounds is not None:
        if not isinstance(bounds,dict) or any(n not in names for n in bounds):
            raise ValueError('Bounds must map fitted parameter names to pairs.')
        limits.update(bounds)
    base = asdict(initial)
    lo,hi = [],[]
    for n in names:
        try:
            a,b = limits[n]
        except (ValueError,TypeError) as exc:
            raise ValueError(f'Invalid bounds for {n}.') from exc
        a,b = _finite(a,n),_finite(b,n)
        if not a < b or not a <= base[n] <= b:
            raise ValueError(f'Initial {n} must lie inside ordered bounds.')
        if (n=='rho' and (a < -1 or b > 1)) or (n in ('v0','xi') and a < 0) or (n in ('kappa','theta') and a <= 0):
            raise ValueError(f'Bounds for {n} violate Heston parameter restrictions.')
        lo.append(a); hi.append(b)
    lo,hi = np.array(lo),np.array(hi)
    weights = np.array([q.weight for q in rows])
    targets = np.array([q.price for q in rows])
    x0 = np.array([base[n] for n in names])
    span = hi-lo
    if not np.all(np.isfinite(span)):
        raise ValueError('Parameter ranges exceed numerical limits.')
    count = 0
    best = None
    initial_rmse = None
    def objective(z):
        nonlocal count,best,initial_rmse
        if count >= budget:
            raise _BudgetExceeded
        count += 1
        values = np.clip(lo+span*z,lo,hi)
        p = HestonParameters(**{**base,**dict(zip(names,map(float,values)))})
        prices = []
        for q in rows:
            try:
                priced = heston_prices(p,s,q.strike,q.maturity,r,d,tolerance=tol,max_cutoff=cut)
            except ValueError as exc:
                raise ValueError(f'Calibration trial pricing failed at T={q.maturity:g}, K={q.strike:g}: {exc}') from exc
            prices.append(priced.call if q.kind=='call' else priced.put)
        prices = np.asarray(prices)
        errors = prices-targets
        residual = np.sqrt(weights)*(errors/s)
        if not np.all(np.isfinite(residual)):
            raise ValueError('Calibration residual exceeds numerical limits.')
        cost = float(residual@residual)
        if not math.isfinite(cost):
            raise ValueError('Calibration objective exceeds numerical limits.')
        if initial_rmse is None:
            initial_rmse = float(np.linalg.norm(errors)/math.sqrt(len(rows)))
        if best is None or cost < best[0]:
            best = (cost,p,prices.copy(),errors.copy())
        return residual
    z0 = (x0-lo)/span
    # Evaluate the exact initial point before SciPy may move a boundary inward.
    objective(z0)
    try:
        opt = least_squares(objective,z0,bounds=(0.,1.),method='trf',
                            ftol=otol,xtol=otol,gtol=otol,max_nfev=budget)
        success,message = bool(opt.success),str(opt.message)
    except _BudgetExceeded:
        success,message = False,'Residual evaluation budget exhausted.'
    _,p,prices,errors = best
    rmse = float(np.linalg.norm(errors)/math.sqrt(len(rows)))
    weighted = float(np.linalg.norm(np.sqrt(weights)*errors)/math.sqrt(float(weights.sum())))
    if not math.isfinite(rmse) or not math.isfinite(weighted):
        raise ValueError('Calibration metrics exceed numerical limits.')
    return CalibrationResult(p,names,initial_rmse,rmse,weighted,tuple(map(float,prices)),
                             tuple(map(float,errors)),count,success,message)
