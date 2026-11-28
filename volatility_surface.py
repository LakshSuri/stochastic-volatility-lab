"""Reproducible Heston implied-volatility grids and CSV serialization."""
from dataclasses import dataclass, asdict
import csv
import io
import math
from itertools import islice
from heston import HestonParameters, _finite
from implied_volatility import _discounted, implied_volatility
from pricing import heston_prices


@dataclass(frozen=True)
class SurfacePoint:
    maturity: float
    strike: float
    log_forward_moneyness: float
    kind: str
    price: float | None = None
    implied_volatility: float | None = None
    total_variance: float | None = None
    pricing_error: float | None = None
    inversion_residual: float | None = None
    evaluations: int | None = None
    status: str = 'ok'
    message: str = ''


@dataclass(frozen=True)
class VolatilitySurface:
    parameters: HestonParameters
    spot: float
    rate: float
    dividend: float
    strikes: tuple[float, ...]
    maturities: tuple[float, ...]
    points: tuple[SurfacePoint, ...]

    @property
    def failed_count(self):
        return sum(p.status != 'ok' for p in self.points)

    @property
    def volatility_grid(self):
        """Rows = maturities; columns = strikes. Missing values remain None."""
        n = len(self.strikes)
        return tuple(tuple(p.implied_volatility for p in self.points[i:i+n])
                     for i in range(0, len(self.points), n))

    def to_csv(self):
        """Return portable long-form CSV, including inputs and failure diagnostics."""
        out = io.StringIO(newline='')
        metadata = {'spot': self.spot, 'rate': self.rate, 'dividend': self.dividend,
                    **asdict(self.parameters)}
        fields = list(metadata) + list(SurfacePoint.__dataclass_fields__)
        writer = csv.DictWriter(out, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        for point in self.points:
            writer.writerow({**metadata, **asdict(point)})
        return out.getvalue()


def _axis(values, name):
    if isinstance(values, (str, bytes, dict)):
        raise ValueError(f'{name} must be an ordered iterable of numbers.')
    try:
        raw = tuple(islice(iter(values), 401))
    except TypeError as exc:
        raise ValueError(f'{name} must be an ordered iterable of numbers.') from exc
    if not 1 <= len(raw) <= 400:
        raise ValueError(f'{name} must contain 1 to 400 values.')
    axis = tuple(_finite(x, name) for x in raw)
    if any(x <= 0 for x in axis) or any(a >= b for a,b in zip(axis, axis[1:])):
        raise ValueError(f'{name} must be positive and strictly increasing.')
    return axis


def generate_surface(params, strikes, maturities, spot=100., rate=.05, dividend=0., *,
                     pricing_tolerance=1e-7, max_cutoff=4096.,
                     price_tolerance=1e-9, volatility_tolerance=1e-10,
                     max_volatility=10., on_error='raise'):
    """Price each node once, invert its OTM payoff, and retain diagnostics.

    'raise' aborts on unresolved nodes; 'record' stores explicit missing values.
    A grid is not an interpolated or certified arbitrage-free surface.
    """
    if not isinstance(params, HestonParameters):
        raise ValueError('Expected HestonParameters.')
    ks, ts = _axis(strikes, 'Strikes'), _axis(maturities, 'Maturities')
    if len(ks)*len(ts) > 400:
        raise ValueError('Surface exceeds 400-node budget.')
    if on_error not in ('raise', 'record'):
        raise ValueError('on_error must be raise or record.')
    s,r,q,tol,cut,ptol,vtol,cap = (_finite(x,n) for x,n in zip(
        (spot,rate,dividend,pricing_tolerance,max_cutoff,price_tolerance,volatility_tolerance,max_volatility),
        ('Spot','Rate','Dividend','Pricing tolerance','Cutoff','Price tolerance','Volatility tolerance','Maximum volatility')))
    if s <= 0 or q < 0 or min(tol,ptol,vtol,cap) <= 0 or not 32 <= cut <= 8192:
        raise ValueError('Invalid surface pricing or solver settings.')
    points = []
    for t in ts:
        for k in ks:
            a,b,_ = _discounted(s,k,t,r,q)
            m = math.log(b)-math.log(a)
            kind = 'call' if a <= b else 'put'
            data = dict(maturity=t, strike=k, log_forward_moneyness=m, kind=kind)
            try:
                result = heston_prices(params,s,k,t,r,q,tolerance=tol,max_cutoff=cut)
                value = result.call if kind == 'call' else result.put
                data.update(price=value,pricing_error=result.estimated_error,evaluations=result.evaluations)
                if result.method == 'Fourier half-shift' and value <= result.estimated_error:
                    raise ValueError('Option time value unresolved by Fourier error indicator.')
                iv = implied_volatility(value,s,k,t,r,q,kind=kind,price_tolerance=ptol,
                                        volatility_tolerance=vtol,max_volatility=cap)
                total = (iv.volatility*math.sqrt(t))**2
                if not math.isfinite(total):
                    raise ValueError('Total variance exceeds numerical limits.')
                data.update(implied_volatility=iv.volatility,total_variance=total,inversion_residual=iv.residual)
            except (ValueError, OverflowError) as exc:
                if on_error == 'raise':
                    raise ValueError(f'Surface node T={t:g}, K={k:g}: {exc}') from exc
                data.update(status='failed',message=str(exc))
            points.append(SurfacePoint(**data))
    return VolatilitySurface(params,s,r,q,ks,ts,tuple(points))
