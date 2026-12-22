import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from model import HORIZONS,prepare,rolling_forecasts,evaluate,simulate

st.set_page_config(page_title='USD/NOK Adaptive FX Lab',layout='wide')
st.title('USD/NOK Adaptive FX Research Lab')
st.caption('5, 10, 15 and 30-minute forecasts | virtual NOK/USD exchanges | 1% assumed round-trip cost')
st.warning('Indicative Yahoo Finance USDNOK=X data, NOT executable Revolut Premium buy/sell quotes. No live orders. Historical results do not establish future profitability.')
@st.cache_data(ttl=300,show_spinner=False)
def load(period):
    raw=yf.download('USDNOK=X',period=period,interval='5m',auto_adjust=True,progress=False,threads=False)
    if raw.empty:raise ValueError('No USD/NOK 5-minute data returned. Try a shorter period.')
    if isinstance(raw.columns,pd.MultiIndex):raw.columns=raw.columns.get_level_values(0)
    raw.columns=[str(c).lower() for c in raw.columns]
    return prepare(raw)

with st.sidebar:
    st.header('Research settings')
    period=st.selectbox('History',['5d','1mo'],index=1)
    window=st.selectbox('Adaptive training observations',[120,240,360],index=1)
    alpha=st.selectbox('Ridge regularization',[0.1,1.,10.,100.],index=2)
    cost=st.number_input('Total round-trip cost (%)',min_value=0.,max_value=10.,value=1.,step=.1)/100
    capital=st.number_input('Starting NOK',min_value=100.,max_value=10000000.,value=10000.,step=1000.)
    allocation=st.slider('Allocation per virtual exchange (%)',5,100,25)/100
    chosen=st.selectbox('Trading horizon (fixed, not optimized)',HORIZONS,index=3)
    margin=st.number_input('Additional entry margin (%)',min_value=0.,max_value=10.,value=0.,step=.1)/100
    run=st.button('Run historical research',type='primary')

if run:
    try:
        with st.spinner('Loading market data and fitting rolling models...'):
            d=load(period)
            forecasts=rolling_forecasts(d,window=window,alpha=alpha)
        if forecasts.empty:st.error('Not enough history to train the models. Use 1mo and a smaller window.');st.stop()
        complete=forecasts.dropna(subset=['actual'])
        # Chronological split; final 20% never used for choosing trading settings.
        times=sorted(complete.time.unique())
        cutoff=times[int(len(times)*.8)] if len(times)>10 else times[-1]
        validation=complete[complete.time<cutoff]
        holdout=complete[complete.time>=cutoff]
        st.metric('Latest indicative USD/NOK rate',f'{d.close.iloc[-1]:.4f} NOK per USD')
        st.caption(f'Latest completed market bar: {d.index[-1]} | Final test begins: {cutoff}')
        st.subheader('Accuracy by forecast horizon: untouched final 20%')
        metrics=evaluate(holdout)
        st.dataframe(metrics.style.format({'direction_accuracy':'{:.1%}','majority_baseline':'{:.1%}',
                                           'return_mae':'{:.3%}','return_rmse':'{:.3%}'}),use_container_width=True)
        st.subheader('Latest model forecasts')
        latest=forecasts.sort_values('time').groupby('horizon').tail(1).sort_values('horizon')
        latest=latest.assign(predicted_nok_per_usd=latest.rate*(1+latest.prediction))
        st.dataframe(latest[['horizon','time','rate','prediction','predicted_nok_per_usd']].style.format({'rate':'{:.4f}',
             'prediction':'{:+.3%}','predicted_nok_per_usd':'{:.4f}'}),use_container_width=True)
        st.subheader('Virtual trading test')
        st.caption('Trading rule: buy USD only when forecast exceeds 1% assumed round-trip cost plus margin; otherwise hold NOK. One position at a time. Execution uses next recorded five-minute price as a proxy.')
        val_balance,val_trades=simulate(validation,capital,cost,allocation,margin,str(chosen))
        test_balance,test_trades=simulate(holdout,capital,cost,allocation,margin,str(chosen))
        a,b,c,dcol=st.columns(4)
        a.metric('Validation ending NOK',f'{val_balance:,.2f}')
        b.metric('Holdout ending NOK',f'{test_balance:,.2f}')
        c.metric('Holdout net return',f'{test_balance/capital-1:+.2%}')
        dcol.metric('Holdout trades',len(test_trades))
        if not test_trades.empty:
            st.metric('Holdout win rate',f'{(test_trades.pnl_nok>0).mean():.1%}')
            st.line_chart(test_trades.set_index('exit_time').balance_nok)
            st.dataframe(test_trades,use_container_width=True)
        else:st.info('No qualifying virtual trades on the final test. Cash-only result is 0%, not evidence of predictive profitability.')
        st.download_button('Download all forecasts',forecasts.to_csv(index=False),'usdnok_forecasts.csv')
        st.download_button('Download final-test trades',test_trades.to_csv(index=False),'usdnok_trades.csv')
        st.caption('Research caveat: labels are based on indicative five-minute closes; execution prices, actual Revolut spread, holidays, and quote latency are not captured. The fixed trading rule is deliberately conservative.')
    except Exception as e:st.error(f'Research failed: {e}')
else:
    st.info('Choose your settings and click **Run historical research**. No API keys are required.')
