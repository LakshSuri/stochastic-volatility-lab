"""Generate a reproducible Markdown research report and SVG figures from study CSVs."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from collections import defaultdict
from statistics import mean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


SOURCES = ('manifest.json', 'simulation_replications.csv', 'simulation_summary.csv',
           'volatility_surface.csv', 'calibration_summary.csv', 'calibration_quotes.csv')
COLORS = {'euler': '#32638a', 'qe': '#a45b35'}
LABELS = {'euler': 'Full-truncation Euler', 'qe': 'QE-M'}


def _rows(path):
    with path.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f'Empty dataset: {path.name}')
    return rows


def number(row, key):
    x = float(row[key])
    if not math.isfinite(x):
        raise ValueError(f'Nonfinite {key}')
    return x


def _near(a, b):
    if not math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-10):
        raise ValueError('Inconsistent experiment summary and underlying observations.')


def _key(row):
    return row['scheme'], int(row['paths']), int(row['steps']), row['kind']


def _rmse(values):
    return math.sqrt(mean(x*x for x in values))


def load_study(directory):
    """Read all six artifacts and reconcile key aggregates against detail rows."""
    directory = Path(directory)
    files = {name: directory/name for name in SOURCES}
    manifest = json.loads(files['manifest.json'].read_text(encoding='utf-8'))
    rep, summary, surface, calibration, quotes = (_rows(files[n]) for n in SOURCES[1:])
    groups = defaultdict(list)
    seen = set()
    for r in rep:
        key = _key(r)
        identity = (*key, int(r['replication']))
        if identity in seen:
            raise ValueError('Duplicate simulation observation.')
        seen.add(identity)
        _near(number(r,'error'), number(r,'estimate')-number(r,'reference'))
        low, high = number(r,'lower'), number(r,'upper')
        if low > high or number(r,'standard_error') < 0:
            raise ValueError('Invalid simulation uncertainty.')
        _near(number(r,'covered'), float(low <= number(r,'reference') <= high))
        groups[key].append(r)
    expected = {(scheme,int(n),int(m),kind) for scheme in LABELS
                for n in manifest['path_budgets'] for m in manifest['time_steps']
                for kind in ('call','put')}
    if set(groups) != expected or len(summary) != len(expected) or {_key(r) for r in summary} != expected:
        raise ValueError('Simulation factorial design does not match manifest.')
    for r in summary:
        rows = groups[_key(r)]
        if len(rows) != int(r['replications']) or len(rows) != int(manifest['repetitions']):
            raise ValueError('Replication count mismatch.')
        errors = [number(x,'error') for x in rows]
        for k, v in [('mean_signed_error',mean(errors)), ('rmse',_rmse(errors)),
                     ('mean_standard_error',mean(number(x,'standard_error') for x in rows)),
                     ('coverage_fraction',mean(number(x,'covered') for x in rows)),
                     ('mean_abs_parity_error',mean(abs(number(x,'parity_error')) for x in rows))]:
            _near(number(r,k),v)
    nodes = {(number(r,'maturity'),number(r,'strike')) for r in surface}
    if len(nodes)!=len(surface) or len(nodes)!=len({t for t,k in nodes})*len({k for t,k in nodes}):
        raise ValueError('Surface must contain a unique rectangular grid.')
    for r in surface:
        if r['status']=='ok':
            iv = number(r,'implied_volatility')
            if iv < 0 or number(r,'maturity') <= 0 or number(r,'strike') <= 0:
                raise ValueError('Invalid surface node.')
            _near(number(r,'total_variance'),iv*iv*number(r,'maturity'))
        elif r['status']!='failed':
            raise ValueError('Unknown surface status.')
    cases = {r['case']:r for r in calibration}
    if len(calibration)!=2 or set(cases)!= {'clean','noisy'}:
        raise ValueError('Expected clean and noisy calibration cases.')
    if any(r['case'] not in cases or r['split'] not in ('train','holdout') for r in quotes):
        raise ValueError('Unknown calibration quote case or split.')
    for case,r in cases.items():
        splits = {s:[x for x in quotes if x['case']==case and x['split']==s] for s in ('train','holdout')}
        keys = [{(number(x,'strike'),number(x,'maturity'),x['kind']) for x in splits[s]} for s in splits]
        if keys[0]&keys[1] or any(len(keys[i])!=len(splits[s]) for i,s in enumerate(splits)):
            raise ValueError('Duplicate or overlapping calibration quotes.')
        for s,items in splits.items():
            if len(items)!=int(r['train_quotes' if s=='train' else 'holdout_quotes']) or not items:
                raise ValueError('Calibration quote count mismatch.')
            for x in items:
                _near(number(x,'error'),number(x,'fitted_price')-number(x,'target'))
                if s=='holdout': _near(number(x,'target'),number(x,'clean_price'))
            _near(number(r,'train_rmse' if s=='train' else 'holdout_rmse'),_rmse([number(x,'error') for x in items]))
    return dict(manifest=manifest, replications=rep, summary=summary, surface=surface,
                calibration=calibration, quotes=quotes,
                hashes={n:hashlib.sha256(p.read_bytes()).hexdigest() for n,p in files.items()})


def create_figures(study, directory):
    """Write four vector plots; failed surface nodes appear as gaps."""
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    settings={'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
              'axes.spines.right':False,'axes.grid':True,'grid.alpha':.20,
              'axes.axisbelow':True,'svg.hashsalt':'heston-research-2026','svg.fonttype':'none'}
    names=[]
    def save(fig, name):
        fig.savefig(directory/name, format='svg', bbox_inches='tight', metadata={'Date':None})
        plt.close(fig)
        names.append(name)
    with plt.rc_context(settings):
        for metric,title,ylabel,filename in [('mean_standard_error','Sampling uncertainty by path count','Mean standard error ($)','sampling_uncertainty.svg'),
                                             ('rmse','Pricing error across simulation settings','RMSE vs Fourier ($)','simulation_rmse.svg')]:
            fig,axes=plt.subplots(1,2,figsize=(10,3.9),sharey=True,layout='constrained')
            for kind,ax in zip(('call','put'),axes):
                for scheme,color in COLORS.items():
                    for steps in sorted({int(r['steps']) for r in study['summary']}):
                        rows=sorted([r for r in study['summary'] if r['scheme']==scheme and r['kind']==kind and int(r['steps'])==steps],key=lambda r:int(r['paths']))
                        ax.plot([int(r['paths']) for r in rows],[number(r,metric) for r in rows], marker='o',color=color,
                                linestyle='-' if steps==max(study['manifest']['time_steps']) else '--',label=f'{LABELS[scheme]} · {steps} steps')
                ax.set_title(kind.capitalize());ax.set_xlabel('Simulated paths');ax.set_ylim(bottom=0)
                ax.set_xticks(sorted(study['manifest']['path_budgets']))
            axes[0].set_ylabel(ylabel);axes[1].legend(fontsize=8,loc='best');fig.suptitle(title,fontsize=14,fontweight='bold')
            save(fig,filename)
        fig,ax=plt.subplots(figsize=(7.6,4.4),layout='constrained')
        for t in sorted({number(r,'maturity') for r in study['surface']}):
            rows=sorted([r for r in study['surface'] if number(r,'maturity')==t],key=lambda r:number(r,'strike'))
            ax.plot([number(r,'strike') for r in rows],[100*number(r,'implied_volatility') if r['status']=='ok' else math.nan for r in rows],marker='o',label=f'{t:g} years')
        ax.set(xlabel='Strike ($)',ylabel='Annual implied volatility (%)',title='Model-implied volatility by strike and maturity');ax.legend()
        save(fig,'volatility_skew.svg')
        fig,ax=plt.subplots(figsize=(8.0,4.2),layout='constrained')
        rows=[r for r in study['quotes'] if r['case']=='noisy'];rows.sort(key=lambda r:(r['split']!='train',number(r,'maturity'),number(r,'strike')))
        ax.bar(range(len(rows)),[number(r,'error') for r in rows],color=['#32638a' if r['split']=='train' else '#a45b35' for r in rows])
        ax.axhline(0,color='#333333',linewidth=.8);ax.set_xticks(range(len(rows)),[f"{number(r,'maturity'):g}y\nK={number(r,'strike'):g}" for r in rows]);ax.set_ylabel('Model − target ($)');ax.set_title('Noisy calibration residuals (blue: training; copper: held out)')
        save(fig,'calibration_residuals.svg')
    return names


def render_report(study):
    """Render a data-derived technical report, without claiming market validation."""
    m=study['manifest'];rows=study['summary'];sur=study['surface'];ca={r['case']:r for r in study['calibration']}
    budgets=sorted(m['path_budgets']);steps=sorted(m['time_steps']);n0,n1=budgets[0],budgets[-1];step=steps[-1]
    callrows={_key(r):r for r in rows};valid=[r for r in sur if r['status']=='ok'];failed=len(sur)-len(valid)
    coverage=mean(number(r,'covered') for r in study['replications']);clean,noisy=ca['clean'],ca['noisy']
    ratio_lines=[]
    for scheme in LABELS:
        lo=number(callrows[scheme,n0,step,'call'],'mean_standard_error');hi=number(callrows[scheme,n1,step,'call'],'mean_standard_error')
        ratio_lines.append(f'| {LABELS[scheme]} | {lo:.6f} | {hi:.6f} | {hi/lo:.4f} |')
    rmse_lines=[f"| {LABELS[r['scheme']]} | {int(r['paths']):,} | {r['steps']} | {r['kind']} | {number(r,'mean_signed_error'):.6f} | {number(r,'rmse'):.6f} | {number(r,'coverage_fraction'):.1%} |" for r in rows]
    cal_lines=[f"| {r['case']} | {number(r,'fitted_v0'):.8f} | {number(r,'fitted_rho'):.8f} | {number(r,'initial_rmse'):.8g} | {number(r,'train_rmse'):.8g} | {number(r,'holdout_rmse'):.8g} | {r['success']} |" for r in study['calibration']]
    skew_lines=[]
    for t in sorted({number(r,'maturity') for r in sur}):
        rr=sorted([r for r in sur if number(r,'maturity')==t],key=lambda r:number(r,'strike'))
        a,b=rr[0],rr[-1]
        if a['status']==b['status']=='ok':
            v0,v1=100*number(a,'implied_volatility'),100*number(b,'implied_volatility')
            skew_lines.append(f"| {t:g} | {number(a,'strike'):g} | {number(b,'strike'):g} | {v0:.4f}% | {v1:.4f}% | {v1-v0:+.4f} pp |")
        else: skew_lines.append(f'| {t:g} | — | — | — | — | unresolved endpoint |')
    reference={r['kind']:number(r,'reference') for r in study['replications']}
    hashes='\n'.join(f'| `{n}` | `{h}` |' for n,h in study['hashes'].items())
    params=', '.join(f'{k}={v:g}' for k,v in m['simulation_parameters'].items())
    truth=', '.join(f'{k}={v:g}' for k,v in m['calibration_truth'].items())
    return f'''# Stochastic Volatility Laboratory — Technical research report

**Computational study · Established 2026 · Synthetic model data only**

## Abstract

This project evaluates risk-neutral European option valuation under the Heston stochastic volatility model. The study combines a half-shifted Fourier reference, full-truncation Euler and martingale-corrected quadratic-exponential (QE-M) simulation, Black–Scholes implied volatility inversion, and constrained parameter estimation. The recorded experiment contains {len(study['replications'])} paired-payoff observation rows across {len(rows)} groups, {len(sur)} volatility nodes, and two synthetic calibration cases. The uncertainty comparison examines the expected inverse-square-root scaling with the number of paths. Calibration tests sensitivity to noisy quotes rather than real-market forecasting. These results are conditional on a limited design and do not establish the superiority of either simulation method.

## 1. Research questions

1. How does sampling uncertainty change as the simulated path budget increases?
2. How do pricing errors against a Fourier reference vary with discretization scheme and time resolution?
3. How does model-implied volatility vary with strike and maturity?
4. How does additive price noise affect recovery of initial variance and return–variance correlation on a controlled synthetic panel?

## 2. Mathematical framework

Under the risk-neutral measure, the Heston process satisfies

```math
 dS_t=(r-q)S_t\\,dt+\\sqrt{{v_t}}S_t\\,dW_t^S,\\qquad
 dv_t=\\kappa(\\theta-v_t)\\,dt+\\xi\\sqrt{{v_t}}\\,dW_t^v,
 \\qquad d\\langle W^S,W^v\\rangle_t=\\rho\\,dt.
```

Here initial variance is $v_0$, mean-reversion speed is $\\kappa$, long-run variance is $\\theta$, volatility of variance is $\\xi$, and correlation is $\\rho$. The Feller inequality $2\\kappa\\theta\\geq\\xi^2$ is a sufficient nonattainment condition for a strictly positive CIR variance starting above zero, not a requirement for defining the Heston model. The simulations approximate the continuous process; nonnegative returned variances do not imply exact transition sampling.

For European payoffs, $C=e^{{-rT}}E[(S_T-K)^+]$ and $P=e^{{-rT}}E[(K-S_T)^+]$. The benchmark uses the half-shifted characteristic-function integral with discounted spot $A=S_0 e^{{-qT}}$, discounted strike $B=K e^{{-rT}}$, and $m=\\log(B/A)$. If $\\phi$ denotes the characteristic function of the normalized terminal log-forward price, then

```math
 I=\\int_0^\\infty \\frac{{\\operatorname{{Re}}[e^{{-ium}}\\phi(u-i/2)]}}{{u^2+1/4}}\\,du,\\quad
 C=A-\\frac{{\\sqrt{{AB}}}}{{\\pi}}I,\\quad P=B-\\frac{{\\sqrt{{AB}}}}{{\\pi}}I.
```

Composite Gauss–Legendre quadrature controls an empirical convergence indicator; it is not a rigorous error bound. The OTM option value is computed first and the other recovered by parity. In Monte Carlo, discounted payoff observations are averaged and their sample standard deviation divided by $\\sqrt{{N}}$ estimates the standard error. The two-sided normal interval is approximate and excludes discretization and quadrature errors. QE-M approximates the first two conditional variance moments and uses a one-step martingale adjustment where the relevant exponential moment exists; Euler retains a raw variance state with nonnegative truncation in coefficients.

Black–Scholes implied volatility is the annual volatility making the constant-volatility price equal to the Heston option value. A bracketed bisection solver checks price and volatility tolerances. Near the price bounds, small vega makes the inverse poorly conditioned. Calibration minimizes weighted squared price residuals subject to parameter bounds; a local optimizer need not recover a unique global solution.

## 3. Experimental design

- Simulation parameters: `{params}`.
- Spot {m['spot']:g}, strike {m['strike']:g}, maturity {m['maturity']:g} year(s), annual rate {m['rate']:.2%}, dividend yield {m['dividend']:.2%}.
- Fourier reference call **{reference['call']:.8f}**, put **{reference['put']:.8f}** (price units).
- Schemes: Euler and QE-M; path budgets {budgets}; time steps {steps}; {m['repetitions']} independent replications per scheme/budget/step cell. Both payoffs share paths, so call and put rows are paired rather than independent experiments.
- Seed {m['seed']}; nominal interval level {m['confidence']:.1%}; batch size {m['batch_size']}.
- Calibration generating parameters: `{truth}`. Only $v_0$ and $\\rho$ are estimated in this recorded experiment. Other parameters are fixed at the generating values. The training set has {clean['train_quotes']} quotes and the disjoint clean holdout has {clean['holdout_quotes']} quotes. Noisy training data add Gaussian price noise with standard deviation {number(noisy,'noise_sd'):g}; the same Heston model generates and fits the observations.

Define signed error as estimate minus Fourier reference; RMSE is the square root of the mean squared signed error across replications. Coverage is the fraction of sampling intervals containing the Fourier reference, not necessarily the exact continuous-time price.

## 4. Monte Carlo sampling uncertainty

![Mean standard errors across path budgets](../results/figures/sampling_uncertainty.svg)

Call estimates at {step} time steps:

| Scheme | SE at {n0:,} paths | SE at {n1:,} paths | Ratio |
|---|---:|---:|---:|
{chr(10).join(ratio_lines)}

The independent-path scaling prediction is $\\sqrt{{{n0}/{n1}}}$ = {math.sqrt(n0/n1):.4f}. The ratios above compare estimated sampling standard errors, not total numerical error. Discretization bias need not shrink when increasing the path count at fixed time resolution.

## 5. Pricing error and discretization

![RMSE across simulation settings](../results/figures/simulation_rmse.svg)

| Scheme | Paths | Steps | Payoff | Mean error | RMSE | Coverage |
|---|---:|---:|---|---:|---:|---:|
{chr(10).join(rmse_lines)}

The overall descriptive coverage fraction is {coverage:.2%} across the recorded payoff rows. This pooled statistic is not a binomial confidence assessment because call and put share paths; per-cell coverage is based on only {m['repetitions']} replications. Differences in RMSE combine finite-sample variation and time-discretization error. The small experiment does not support a universal scheme ranking or an empirical weak-order estimate. Runtime is not benchmarked.

## 6. Implied volatility geometry

![Model-implied volatility curves](../results/figures/volatility_skew.svg)

{len(valid)} of {len(sur)} nodes resolved; {failed} failed nodes are retained as missing values. Endpoint comparisons:

| Maturity (years) | Low strike | High strike | Low-strike IV | High-strike IV | Difference |
|---:|---:|---:|---:|---:|---:|
{chr(10).join(skew_lines)}

Strike-dependent model-implied volatility illustrates why a constant-volatility model cannot generally reproduce an entire stochastic-volatility option panel with one parameter. The displayed grid is discrete, not interpolated or certified arbitrage-free. Fixed strikes across maturities do not represent fixed forward moneyness.

## 7. Synthetic calibration and held-out pricing

![Signed residuals for noisy calibration](../results/figures/calibration_residuals.svg)

| Case | Fitted v0 | Fitted rho | Initial RMSE | Training RMSE | Held-out RMSE | Optimizer success |
|---|---:|---:|---:|---:|---:|---|
{chr(10).join(cal_lines)}

The generating values are $v_0={number(clean,'true_v0'):g}$ and $\\rho={number(clean,'true_rho'):g}$. In the noisy experiment, the correlation changes by {number(noisy,'fitted_rho')-number(noisy,'true_rho'):+.6f} from its generating value. Low in-sample pricing error need not imply accurate parameter recovery. The held-out evaluation uses only three clean quotes from the same model, not independent observed market data. Optimizer success denotes a stopping criterion, not global optimality or identifiability.

## 8. Limitations and further validation

- Use more replications and multiple parameter regimes, including Feller violations, longer maturities and stronger correlations, before comparing schemes statistically.
- Quantify runtime and memory separately from pricing error; introduce finer time grids and test convergence against independent benchmarks.
- Investigate parameter sensitivity, multiple initial guesses, Jacobian conditioning, and repeated noise realizations before making identification claims.
- Investigate surface convexity, calendar constraints at fixed forward moneyness, interpolation and quadrature behavior for extreme strikes.
- The study contains no observed market quotes, transaction costs, trading strategy or performance evidence. It is educational numerical research only.

## 9. Reproducibility and provenance

The study was generated with Python `{m['python']}`, NumPy `{m['numpy']}` and SciPy `{m['scipy']}`. From the repository root, install dependencies and execute:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python experiments.py --output results/reproduction --repetitions {m['repetitions']} --seed {m['seed']}
python research_report.py --data results/data
```

The experiment runner refuses a nonempty output directory. Figures and report are regenerated from the supplied dataset, not by rerunning simulation. Compare reproduced data using numerical tolerances; floating-point and library-version differences can occur. The report generator reconciles summary statistics with detailed rows and records source file SHA-256 hashes below. The code and documentation were developed with AI assistance; results should be reviewed and understood by the maintainer before external presentation.

| Input file (in `results/data`) | SHA-256 |
|---|---|
{hashes}

## References

- Heston, S. L. (1993). A Closed-Form Solution for Options with Stochastic Volatility with Applications to Bond and Currency Options. *Review of Financial Studies*, 6(2), 327–343.
- Andersen, L. (2008). Simple and efficient simulation of the Heston stochastic volatility model. *Journal of Computational Finance*, 11(3), 1–42.
- Black, F., and Scholes, M. (1973). The Pricing of Options and Corporate Liabilities. *Journal of Political Economy*, 81(3), 637–654.
- Cox, J. C., Ingersoll, J. E., and Ross, S. A. (1985). A Theory of the Term Structure of Interest Rates. *Econometrica*, 53(2), 385–407.
'''


def generate(data='results/data', report='research/technical_report.md', figures='results/figures'):
    study=load_study(data)
    report=Path(report);figures=Path(figures)
    # Validate and render before writing any output.
    content=render_report(study)
    names=create_figures(study,figures)
    import os
    for name in names:
        content=content.replace('../results/figures/'+name,Path(os.path.relpath(figures/name,report.parent)).as_posix())
    report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(content,encoding='utf-8')
    return names


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='results/data')
    p.add_argument('--report',default='research/technical_report.md')
    p.add_argument('--figures',default='results/figures')
    a=p.parse_args()
    print(f'Generated {len(generate(a.data,a.report,a.figures))} figures and {a.report}')
