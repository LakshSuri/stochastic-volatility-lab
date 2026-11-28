"""Interactive educational stochastic-volatility research workspace."""
import math
from dataclasses import asdict
from pathlib import Path
import streamlit as st
from heston import HestonParameters
from monte_carlo import compare_to_fourier
from volatility_surface import generate_surface
from calibration import synthetic_quotes, calibrate_heston
from dashboard import (ROOT, moments_figure, path_figure, simulate, paired_price,
                       comparison_figure, surface_figure, skew_figure,
                       calibration_figure, recorded_study)

st.set_page_config(page_title='Stochastic Volatility Laboratory', layout='wide', initial_sidebar_state='expanded')
st.html(ROOT / 'static' / 'laboratory.css')

REPOSITORY = 'https://github.com/LakshSuri/stochastic-volatility-lab'
PORTFOLIO = 'https://lakshsuri.github.io/coding-journey/#projects'

PAGES=('Overview','Variance Dynamics','Fourier Pricing','Monte Carlo Comparison','Volatility Surface','Synthetic Calibration','Research Library')
with st.sidebar:
    st.markdown("""
    <div style="display:flex;align-items:center;gap:12px;">
      <svg width="40" height="40" viewBox="0 0 40 40"
           xmlns="http://www.w3.org/2000/svg" aria-hidden="true" focusable="false">
        <rect width="40" height="40" rx="5" fill="#30283F"/>
        <ellipse cx="20" cy="20" rx="15" ry="9" transform="rotate(-34 20 20)"
                 fill="none" stroke="#9B87CC" stroke-width="1" stroke-dasharray="2 3"/>
        <path d="M28 15 H19 C14 15 12 19 12 23 C12 28 16 30 20 28 C24 26 25 21 22 18 L20 15"
              fill="none" stroke="#C8B2FF" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
        <circle cx="31.5" cy="10.5" r="2.5" fill="#C8B2FF"/>
        <circle cx="8" cy="29.5" r="1.7" fill="#9B87CC"/>
      </svg>
      <div><div class="laboratory-wordmark">VOLATILITY LAB</div>
      <div class="laboratory-subtitle">Computational Research</div></div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()
    page=st.radio('Research workspace',PAGES)
    st.divider()
    with st.expander('Model parameters', expanded=False):
        v0=st.slider('Initial volatility (%)',5.,60.,20.,1.)
        theta=st.slider('Long-run volatility (%)',5.,60.,20.,1.)
        kappa=st.slider('Mean-reversion speed',.2,5.,2.,.1)
        xi=st.slider('Volatility of variance',0.,1.,.3,.05)
        rho=st.slider('Correlation',-.95,.95,-.70,.05)
        params=HestonParameters(v0=(v0/100)**2,theta=(theta/100)**2,kappa=kappa,xi=xi,rho=rho)
        st.caption('Feller condition: '+('satisfied' if params.satisfies_feller else 'not satisfied (boundary may be reached)'))
    st.divider()
    st.caption('RESOURCES')
    st.markdown(f'[Coding Journey — Portfolio Hub]({PORTFOLIO})')
    st.markdown(f'[GitHub Repository]({REPOSITORY})')
    st.markdown(f'[Technical Report]({REPOSITORY}/blob/main/research/technical_report.md)')
    st.markdown(f'[Release History]({REPOSITORY}/releases)')
    st.divider()
    st.caption('Laksh Suri · Established 2026 · AI-assisted development')


def hero(n,title,desc):
    st.caption(f'STOCHASTIC VOLATILITY LABORATORY / {n} / {page.upper()}')
    st.title(title)
    st.markdown(desc)
    st.divider()


def contract(strike=True):
    cols=st.columns(5 if strike else 4)
    spot=cols[0].number_input('Underlying ($)',min_value=50.,max_value=200.,value=100.,step=5.)
    i=1
    if strike:
        k=cols[i].number_input('Strike ($)',min_value=40.,max_value=250.,value=100.,step=5.);i+=1
    t=cols[i].number_input('Maturity (years)',min_value=.25,max_value=3.,value=1.,step=.25)
    r=cols[i+1].number_input('Rate (%)',min_value=-5.,max_value=15.,value=5.,step=.5)/100
    q=cols[i+2].number_input('Dividend (%)',min_value=0.,max_value=10.,value=0.,step=.5)/100
    return (spot,k,t,r,q) if strike else (spot,t,r,q)


def compute(key, settings, fn):
    # Only execute expensive work on explicit request. Suppress stale output.
    if st.button('Run analysis',key='run_'+key,type='primary'):
        st.session_state.pop(key,None)
        try:
            with st.spinner('Evaluating numerical model…'):
                result=fn()
            st.session_state[key]=(settings,result)
        except (ValueError,ArithmeticError) as exc:
            st.error(str(exc))
    saved=st.session_state.get(key)
    if saved and saved[0]==settings:
        return saved[1]
    if saved:
        st.info('Inputs changed. Run analysis again to refresh the results.')
    else:
        st.caption('Set the parameters and run the analysis.')
    return None


def plot(fig):
    st.plotly_chart(fig,theme=None,use_container_width=True,config={'displaylogo':False})


if page=='Overview':
    hero('01','Stochastic Volatility Laboratory','A computational study of stochastic variance, risk-neutral valuation and numerical calibration under the Heston model.')
    st.subheader('Variance, reverting to its mean')
    st.write('Explore how the conditional expectation approaches long-run variance. Change the horizon or expand Model parameters in the sidebar to explore mean reversion.')
    horizon=st.select_slider('Study horizon (years)', options=[.5,1.,2.,3.,5.], value=2.)
    if st.button('Replay mean reversion', key='replay_study'):
        st.session_state['study_take']=not st.session_state.get('study_take',False)
    take='b' if st.session_state.get('study_take') else 'a'
    with st.container(key=f'study-{take}'):
        plot(moments_figure(params,horizon))
    st.caption('Exact conditional variance expectation and its long-run level, not a simulated price forecast.')
    a,b,c=st.columns(3)
    a.metric('Initial variance',f'{params.v0:.4f}');b.metric('Long-run variance',f'{params.theta:.4f}');c.metric('Correlation',f'{params.rho:+.2f}')
    st.subheader('Research architecture')
    left,right=st.columns(2)
    with left:
        with st.container(border=True):
            st.subheader('Variance Dynamics')
            st.write('Exact variance moments and two simulation schemes.')
        with st.container(border=True):
            st.subheader('Fourier Pricing & Monte Carlo')
            st.write('Characteristic-function integration and simulated payoff comparisons.')
    with right:
        with st.container(border=True):
            st.subheader('Volatility Surface')
            st.write('Implied volatility inversion and interactive strike/maturity surfaces.')
        with st.container(border=True):
            st.subheader('Synthetic Calibration & Research')
            st.write('Bounded parameter fitting and recorded numerical validation studies.')
    st.latex(r'dS_t=(r-q)S_t\,dt+\sqrt{v_t}S_t\,dW_t^S')
    st.latex(r'dv_t=\kappa(\theta-v_t)\,dt+\xi\sqrt{v_t}\,dW_t^v')
    st.caption('Risk-neutral dynamics; correlation between Brownian increments is ρ. All inputs are hypothetical.')
elif page=='Variance Dynamics':
    hero('02','Variance dynamics.','Compare full-truncation Euler and martingale-corrected quadratic-exponential sampling.')
    spot,t,r,q=contract(False)
    a,b,c,d=st.columns(4);scheme=a.selectbox('Scheme',('qe','euler'));n=b.selectbox('Paths',(250,1000,2000),index=1);steps=c.selectbox('Time steps',(32,64,128,252),index=2);seed=d.number_input('Seed',0,2**31-1,42)
    settings=(params,spot,t,r,q,n,steps,seed,scheme)
    result=compute('dynamics',settings,lambda:simulate(*settings))
    if result is not None:
        plot(path_figure(result));plot(path_figure(result,True));plot(moments_figure(params,t))
        st.caption('Quantile bands describe simulated paths, not confidence intervals for a price or a forecast.')
elif page=='Fourier Pricing':
    hero('03','Fourier valuation.','Semi-analytical European prices from a half-shifted characteristic-function integral.')
    settings=(params,*contract())
    result=compute('fourier',settings,lambda:paired_price(*settings))
    if result is not None:
        p,iv=result;a,b,c=st.columns(3);a.metric('Call',f'${p.call:.6f}');b.metric('Put',f'${p.put:.6f}');c.metric('Implied volatility',f'{iv.volatility:.3%}' if iv is not None else 'Unresolved')
        st.json(asdict(p));st.caption('The quadrature error indicator is empirical, not a rigorous error bound.')
elif page=='Monte Carlo Comparison':
    hero('04','Independent estimates.','Compare simulated discounted payoffs with the Fourier reference and inspect sampling uncertainty.')
    args=contract();a,b,c,d=st.columns(4);scheme=a.selectbox('Scheme',('qe','euler'));n=b.selectbox('Paths',(2000,8000,20000),index=1);steps=c.selectbox('Time steps',(16,64,128,252),index=1);seed=d.number_input('Seed',0,2**31-1,42)
    settings=(params,*args,scheme,n,steps,seed)
    result=compute('mc',settings,lambda:compare_to_fourier(params,*args,scheme=scheme,paths=n,steps=steps,seed=seed))
    if result is not None:
        plot(comparison_figure(result));st.dataframe([{'Option':k,'Estimate':getattr(result.monte_carlo,k).value,'Std. error':getattr(result.monte_carlo,k).standard_error,'Reference':getattr(result.reference,k),'Signed error':getattr(result,k+'_error')} for k in ('call','put')],hide_index=True)
        st.metric('Paired parity error',f'${result.monte_carlo.parity_error:+.6f}');st.caption('95% normal-approximation intervals exclude discretization and Fourier errors.')
elif page=='Volatility Surface':
    hero('05','Geometry of volatility.','Rotate the computed surface and compare strike slices. Failed numerical nodes remain missing.')
    a,b,c=st.columns(3);spot=a.number_input('Underlying ($)',50.,200.,100.,5.);r=b.number_input('Rate (%)',-5.,15.,5.,.5)/100;q=c.number_input('Dividend (%)',0.,10.,0.,.5)/100
    width=st.select_slider('Strike range around spot (%)',options=[10,15,20],value=15);nodes=st.selectbox('Strike nodes',(5,7,9),index=1)
    ks=tuple(spot*(1-width/100+2*width/100*i/(nodes-1)) for i in range(nodes));ts=(.5,1.,2.)
    settings=(params,ks,ts,spot,r,q)
    result=compute('surface',settings,lambda:generate_surface(*settings,on_error='record'))
    if result is not None:
        st.metric('Resolved nodes',f'{len(result.points)-result.failed_count}/{len(result.points)}');plot(surface_figure(result));plot(skew_figure(result));st.dataframe([asdict(p) for p in result.points],hide_index=True);st.download_button('Download surface CSV',result.to_csv(),'volatility_surface.csv','text/csv');st.caption('Discrete model grid, not a certified arbitrage-free interpolated surface.')
elif page=='Synthetic Calibration':
    hero('06','Recover the parameters.','Fit initial variance and correlation to six synthetic quotes. The other three parameters stay fixed.')
    st.caption('The sidebar supplies the initial parameter guess. The generating model shares its fixed parameters.')
    a,b=st.columns(2);true_v=a.slider('Generating initial volatility (%)',5.,60.,23.,1.);true_rho=b.slider('Generating correlation',-.95,.95,-.60,.05)
    truth=HestonParameters(v0=(true_v/100)**2,kappa=params.kappa,theta=params.theta,xi=params.xi,rho=true_rho)
    def fit_model():
        quotes=synthetic_quotes(truth,[85.,100.,115.],[.5,1.])
        fit=calibrate_heston(quotes,params,fit=('v0','rho'),max_evaluations=60,optimizer_tolerance=1e-7)
        return quotes,fit
    result=compute('calibration',(params,truth),fit_model)
    if result is not None:
        quotes,fit=result;a,b,c=st.columns(3);a.metric('Initial RMSE',f'${fit.initial_rmse:.6f}');b.metric('Fitted RMSE',f'${fit.rmse:.6f}');c.metric('Evaluations',fit.evaluations)
        st.write('Optimizer status:',fit.message);st.dataframe([{'Parameter':k,'Initial':getattr(params,k),'Generating':getattr(truth,k),'Fitted':getattr(fit.parameters,k)} for k in ('v0','rho')],hide_index=True);plot(calibration_figure(quotes,fit));st.caption('Same-model synthetic recovery is not evidence of unique market calibration.')
else:
    hero('07','Research library.','Recorded benchmark data, source provenance, and the technical report.')
    try:
        study=recorded_study();m=study['manifest'];a,b,c=st.columns(3);a.metric('Simulation observations',len(study['replications']));b.metric('Surface nodes',len(study['surface']));c.metric('Seed',m['seed'])
        st.subheader('Simulation comparison');st.dataframe(study['summary'],hide_index=True)
        st.subheader('Calibration results');st.dataframe(study['calibration'],hide_index=True)
        for f in ('sampling_uncertainty.svg','simulation_rmse.svg','volatility_skew.svg','calibration_residuals.svg'):
            st.image(str(ROOT/'results/figures'/f))
        st.markdown('[Read the technical report](https://github.com/LakshSuri/stochastic-volatility-lab/blob/main/research/technical_report.md)')
        for f in ('simulation_replications.csv','simulation_summary.csv','volatility_surface.csv','calibration_summary.csv','calibration_quotes.csv','manifest.json'):
            st.download_button('Download '+f,(ROOT/'results/data'/f).read_bytes(),f,key=f)
    except (ValueError,OSError) as exc:
        st.error(f'Recorded study unavailable: {exc}')

st.divider()
st.caption('Stochastic Volatility Laboratory | Educational and computational research')
st.markdown(f'[Coding Journey]({PORTFOLIO}) · [Source code]({REPOSITORY}) · [Technical report]({REPOSITORY}/blob/main/research/technical_report.md)')
st.caption('Laksh Suri · Established 2026 · AI-assisted development. Hypothetical inputs only; no market data, trading functionality or investment recommendations.')
