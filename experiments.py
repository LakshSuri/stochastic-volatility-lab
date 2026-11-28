"""Reproducible, hypothetical Heston research studies; no market data."""
import argparse
import csv
import json
import math
import platform
from dataclasses import asdict
from pathlib import Path
import numpy as np
import scipy
from heston import HestonParameters
from simulation import _integer
from pricing import heston_prices
from monte_carlo import monte_carlo_prices
from volatility_surface import generate_surface
from calibration import synthetic_quotes, calibrate_heston, OptionQuote
from implied_volatility import _discounted


PARAMETERS = HestonParameters()
TRUTH = HestonParameters(v0=.05, rho=-.6)
SPOT, RATE, DIVIDEND = 100., .05, 0.


def write_csv(path, rows):
    if not rows:
        raise ValueError('Cannot export an empty study.')
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def simulation_study(repetitions=8, seed=2026, budgets=(2000, 8000), steps=(16, 64)):
    """Independent replications across a fixed path/time-step factorial design."""
    repetitions = _integer(repetitions, 'Repetitions', 2, 50)
    seed = _integer(seed, 'Seed', 0, 2**64-1)
    budgets, steps = tuple(budgets), tuple(steps)
    if not budgets or not steps or len(budgets)>5 or len(steps)>5:
        raise ValueError('Require 1 to 5 path budgets and time resolutions.')
    budgets = tuple(_integer(n,'Paths',2,100000) for n in budgets)
    steps = tuple(_integer(n,'Steps',1,256) for n in steps)
    if len(set(budgets))!=len(budgets) or len(set(steps))!=len(steps):
        raise ValueError('Study settings must be unique.')
    if 2*repetitions*sum(budgets)*sum(steps)>100_000_000:
        raise ValueError('Study exceeds 100 million path steps.')
    ref = heston_prices(PARAMETERS,SPOT,100,1,RATE,DIVIDEND)
    root = np.random.SeedSequence(seed)
    rows = []
    for scheme in ('euler','qe'):
        for n in budgets:
            for m in steps:
                for rep in range(repetitions):
                    child = int(root.spawn(1)[0].generate_state(1,dtype=np.uint64)[0])
                    result = monte_carlo_prices(PARAMETERS,SPOT,100,1,RATE,DIVIDEND,
                        paths=n,steps=m,seed=child,scheme=scheme)
                    for kind in ('call','put'):
                        est, target = getattr(result,kind),getattr(ref,kind)
                        rows.append(dict(scheme=scheme,paths=n,steps=m,replication=rep+1,
                            seed=child,kind=kind,estimate=est.value,reference=target,
                            error=est.value-target,standard_error=est.standard_error,
                            lower=est.lower,upper=est.upper,covered=int(est.lower<=target<=est.upper),
                            parity_error=result.parity_error,reference_error_indicator=ref.estimated_error))
    return rows


def summarize_simulation(rows):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ('scheme','paths','steps','kind'))
        groups.setdefault(key,[]).append(row)
    result = []
    for (scheme,n,m,kind),group in groups.items():
        errors = np.array([r['error'] for r in group])
        result.append(dict(scheme=scheme,paths=n,steps=m,kind=kind,replications=len(group),
            mean_signed_error=float(errors.mean()),rmse=float(np.sqrt(np.mean(errors**2))),
            mean_standard_error=float(np.mean([r['standard_error'] for r in group])),
            coverage_fraction=float(np.mean([r['covered'] for r in group])),
            mean_abs_parity_error=float(np.mean([abs(r['parity_error']) for r in group]))))
    return result


def calibration_study(seed=2026):
    """Fit v0 and rho to clean/noisy training quotes; evaluate clean held-out quotes."""
    seed = _integer(seed,'Seed',0,2**64-1)
    train = synthetic_quotes(TRUTH,[85,100,115],[.5,1.])
    held = synthetic_quotes(TRUTH,[90,105,110],[1.5])
    rng = np.random.default_rng(seed)
    summaries, detail = [],[]
    for label,noise_sd in (('clean',0.),('noisy',.05)):
        quotes = []
        for q in train:
            a,b,_ = _discounted(SPOT,q.strike,q.maturity,RATE,DIVIDEND)
            lower,upper = (max(a-b,0.),a) if q.kind=='call' else (max(b-a,0.),b)
            price = q.price+float(rng.normal(0,noise_sd)) if noise_sd else q.price
            # Explicitly reject out-of-bound synthetic observations rather than silently clipping.
            if not lower <= price < upper:
                raise ValueError('Synthetic noise produced an invalid quote.')
            quotes.append(OptionQuote(q.strike,q.maturity,price,q.kind))
        fit = calibrate_heston(quotes,PARAMETERS,fit=('v0','rho'),max_evaluations=80)
        hold_errors = []
        for q in held:
            p = heston_prices(fit.parameters,SPOT,q.strike,q.maturity,RATE,DIVIDEND)
            value = getattr(p,q.kind)
            hold_errors.append(value-q.price)
            detail.append(dict(case=label,split='holdout',strike=q.strike,maturity=q.maturity,
                kind=q.kind,clean_price=q.price,target=q.price,fitted_price=value,error=value-q.price))
        for clean,q,value in zip(train,quotes,fit.model_prices):
            detail.append(dict(case=label,split='train',strike=q.strike,maturity=q.maturity,
                kind=q.kind,clean_price=clean.price,target=q.price,fitted_price=value,error=value-q.price))
        summaries.append(dict(case=label,noise_sd=noise_sd,train_quotes=len(train),holdout_quotes=len(held),
            initial_rmse=fit.initial_rmse,train_rmse=fit.rmse,
            holdout_rmse=math.sqrt(sum(e*e for e in hold_errors)/len(hold_errors)),
            true_v0=TRUTH.v0,true_rho=TRUTH.rho,fitted_v0=fit.parameters.v0,fitted_rho=fit.parameters.rho,
            evaluations=fit.evaluations,success=fit.success,message=fit.message))
    return summaries,detail


def run(output, repetitions=8, seed=2026):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output directory must be empty to prevent overwriting results.')
    rows = simulation_study(repetitions,seed)
    summary = summarize_simulation(rows)
    surface = generate_surface(PARAMETERS,[85,90,95,100,105,110,115],[.5,1.,2.])
    cal, quotes = calibration_study(seed)
    output.mkdir(parents=True,exist_ok=True)
    write_csv(output/'simulation_replications.csv',rows)
    write_csv(output/'simulation_summary.csv',summary)
    (output/'volatility_surface.csv').write_text(surface.to_csv(),encoding='utf-8')
    write_csv(output/'calibration_summary.csv',cal)
    write_csv(output/'calibration_quotes.csv',quotes)
    manifest = dict(seed=seed,repetitions=repetitions,python=platform.python_version(),numpy=np.__version__,
        scipy=scipy.__version__,spot=SPOT,rate=RATE,dividend=DIVIDEND,simulation_parameters=asdict(PARAMETERS),
        calibration_truth=asdict(TRUTH),strike=100.,maturity=1.,confidence=.95,
        path_budgets=[2000,8000],time_steps=[16,64],batch_size=2048,
        notes='Hypothetical data. Sampling intervals exclude discretization and quadrature error. Calibration uses the same model to generate and fit quotes.')
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    return summary,cal


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='results/data')
    parser.add_argument('--repetitions',type=int,default=8)
    parser.add_argument('--seed',type=int,default=2026)
    args=parser.parse_args()
    summary,cal=run(args.output,args.repetitions,args.seed)
    print(f'Wrote {len(summary)} simulation groups and {len(cal)} calibration cases to {args.output}')
