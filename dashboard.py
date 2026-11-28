"""Presentation adapters: figures and data for the educational Heston dashboard."""
from pathlib import Path
import numpy as np
import plotly.graph_objects as go
from heston import variance_moments
from pricing import heston_prices
from implied_volatility import implied_volatility, _discounted
from simulation import simulate_heston
from quadratic_exponential import simulate_heston_qe
from research_report import load_study

INK = '#F1EFE7'
MUTED = '#BDC2B3'
COPPER = '#FF925F'
TEAL = '#A5D5BD'
BG = '#191A17'
GRID = '#44473D'
ROOT = Path(__file__).resolve().parent


def themed(fig, title, x='', y='', height=400):
    fig.update_layout(template='plotly_dark', paper_bgcolor=BG, plot_bgcolor=BG,
                      font=dict(family='Arial, sans-serif',color=INK,size=12),
                      title=dict(text=title,x=.035,font=dict(size=19)),
                      height=height, margin=dict(l=55,r=25,t=65,b=55),
                      legend=dict(orientation='h', y=-.22), colorway=[COPPER,'#99BCE8',TEAL,'#D1CCBA'],
                      hoverlabel=dict(bgcolor='#23251F',font_color=INK),
                      xaxis=dict(title=x,gridcolor=GRID,zerolinecolor=GRID),
                      yaxis=dict(title=y,gridcolor=GRID,zerolinecolor=GRID))
    return fig


def moments_figure(params, maturity):
    times = np.linspace(0,maturity,81)
    moments = [variance_moments(params,float(t)) for t in times]
    fig = go.Figure(go.Scatter(x=times,y=[x[0] for x in moments],name='Expected variance',line=dict(color=COPPER,width=3)))
    fig.add_trace(go.Scatter(x=times,y=[params.theta]*len(times),name='Long-run variance',line=dict(color=TEAL,dash='dash')))
    return themed(fig,'Mean-reversion profile','Time (years)','Variance')


def path_figure(sample, variance=False):
    values = sample.variances if variance else sample.prices
    fig = go.Figure()
    for i in range(min(12,len(values))):
        fig.add_trace(go.Scatter(x=sample.times,y=values[i],mode='lines',line=dict(color='rgba(153,188,232,.25)',width=1),showlegend=False,hoverinfo='skip'))
    low, med, high = np.quantile(values,[.1,.5,.9],axis=0)
    fig.add_trace(go.Scatter(x=sample.times,y=low,line=dict(width=0),showlegend=False,hoverinfo='skip'))
    fig.add_trace(go.Scatter(x=sample.times,y=high,fill='tonexty',fillcolor='rgba(255,146,95,.14)',line=dict(width=0),name='10–90% path quantiles'))
    fig.add_trace(go.Scatter(x=sample.times,y=med,name='Median path',line=dict(color=COPPER,width=3)))
    return themed(fig,'Variance trajectories' if variance else 'Underlying trajectories','Time (years)','Variance' if variance else 'Model price ($)')


def simulate(params, spot, maturity, rate, dividend, paths, steps, seed, scheme):
    if scheme not in ('qe','euler'):
        raise ValueError('Unknown simulation scheme.')
    fn = simulate_heston_qe if scheme=='qe' else simulate_heston
    return fn(params,spot,maturity,rate,dividend,paths=paths,steps=steps,seed=seed)


def paired_price(params, spot, strike, maturity, rate, dividend):
    result=heston_prices(params,spot,strike,maturity,rate,dividend)
    a,b,_=_discounted(spot,strike,maturity,rate,dividend)
    kind='call' if a<=b else 'put'
    value=getattr(result,kind)
    iv=None
    if maturity>0 and (result.method!='Fourier half-shift' or value>result.estimated_error):
        try:
            iv=implied_volatility(value,spot,strike,maturity,rate,dividend,kind=kind)
        except ValueError:
            pass
    return result,iv


def comparison_figure(benchmark):
    mc,ref=benchmark.monte_carlo,benchmark.reference
    labels=['Call','Put']; estimates=[mc.call,mc.put]
    fig=go.Figure(go.Scatter(x=[x.value for x in estimates],y=labels,mode='markers',name='Monte Carlo',marker=dict(color=COPPER,size=12),error_x=dict(type='data',array=[x.upper-x.value for x in estimates],arrayminus=[x.value-x.lower for x in estimates],symmetric=False,color=COPPER)))
    fig.add_trace(go.Scatter(x=[ref.call,ref.put],y=labels,mode='markers',name='Fourier reference',marker=dict(color=TEAL,symbol='diamond',size=11)))
    return themed(fig,'Simulated price vs. Fourier reference','Model price ($)','',350)


def surface_figure(surface):
    z=np.array([[np.nan if v is None else v*100 for v in row] for row in surface.volatility_grid])
    fig=go.Figure(go.Surface(x=list(surface.strikes),y=list(surface.maturities),z=z,connectgaps=False,colorscale=[[0,'#405879'],[.5,'#99BCE8'],[1,'#FF925F']],colorbar=dict(title='IV (%)'),hovertemplate='Strike: %{x:.2f}<br>Maturity: %{y:.2f}y<br>IV: %{z:.2f}%<extra></extra>'))
    themed(fig,'Implied volatility geometry',height=520)
    fig.update_layout(scene=dict(xaxis_title='Strike ($)',yaxis_title='Maturity (years)',zaxis_title='IV (%)',camera=dict(eye=dict(x=1.5,y=-1.5,z=.9))))
    return fig


def skew_figure(surface):
    fig=go.Figure()
    colors=[COPPER,TEAL,'#99BCE8','#D1CCBA','#BDC2B3']
    for i,(t,row) in enumerate(zip(surface.maturities,surface.volatility_grid)):
        fig.add_trace(go.Scatter(x=surface.strikes,y=[None if v is None else v*100 for v in row],mode='lines+markers',connectgaps=False,name=f'{t:g} years',line=dict(color=colors[i%len(colors)])))
    return themed(fig,'Strike slices','Strike ($)','Implied volatility (%)')


def calibration_figure(quotes,fit):
    fig=go.Figure(go.Scatter(x=[q.price for q in quotes],y=list(fit.model_prices),mode='markers',name='Fitted quotes',marker=dict(color=COPPER,size=11),text=[f'K={q.strike:g}, T={q.maturity:g}' for q in quotes],hovertemplate='%{text}<br>Target %{x:.5f}<br>Fit %{y:.5f}<extra></extra>'))
    hi=max(max(q.price for q in quotes),max(fit.model_prices))
    fig.add_trace(go.Scatter(x=[0,hi],y=[0,hi],line=dict(color=TEAL,dash='dash'),name='Exact agreement'))
    return themed(fig,'Calibration agreement','Synthetic target ($)','Fitted price ($)')


def recorded_study():
    return load_study(ROOT/'results/data')
