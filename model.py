"""USD/NOK research model. Rates are indicative market quotes, NOT Revolut quotes."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HORIZONS = (5, 10, 15, 30)
FEATURES = ['r1','r2','r3','r6','r12','r24','vol3','vol6','vol12','vol24',
            'ma3','ma6','ma12','ma24','range','hour_sin','hour_cos','weekday_sin','weekday_cos']

def prepare(raw):
    if not {'open','high','low','close'}.issubset(raw.columns):
        raise ValueError('Data must have open, high, low, close columns.')
    d = raw[['open','high','low','close']].copy().sort_index()
    if d.index.tz is None: d.index = d.index.tz_localize('UTC')
    else: d.index = d.index.tz_convert('UTC')
    d = d[~d.index.duplicated(keep='last')]
    d = d.replace([np.inf,-np.inf],np.nan).dropna()
    d = d[(d[['open','high','low','close']]>0).all(axis=1)]
    c = d.close
    for n in (1,2,3,6,12,24): d[f'r{n}'] = c.pct_change(n,fill_method=None)
    for n in (3,6,12,24):
        d[f'vol{n}'] = c.pct_change(fill_method=None).rolling(n).std()
        d[f'ma{n}'] = c/c.rolling(n).mean()-1
    d['range'] = (d.high-d.low)/c
    h = d.index.hour+d.index.minute/60
    d['hour_sin'] = np.sin(2*np.pi*h/24)
    d['hour_cos'] = np.cos(2*np.pi*h/24)
    d['weekday_sin'] = np.sin(2*np.pi*d.index.dayofweek/7)
    d['weekday_cos'] = np.cos(2*np.pi*d.index.dayofweek/7)
    for minutes in HORIZONS:
        k = minutes//5
        target_time = pd.Series(d.index,index=d.index).shift(-k)
        # Do not treat Friday -> Sunday or missing bars as a 5-30 minute move.
        valid = (target_time-d.index.to_series()).between(pd.Timedelta(minutes=minutes-1),pd.Timedelta(minutes=minutes+1))
        d[f'target_{minutes}'] = (c.shift(-k)/c-1).where(valid)
        d[f'target_end_{minutes}'] = target_time
    return d.replace([np.inf,-np.inf],np.nan)

def rolling_forecasts(d,window=240,alpha=10.,recency=0.7):
    """Each fit uses only labels matured at the signal time; 5-min grid signals."""
    valid = d.dropna(subset=FEATURES)
    output=[]
    if len(valid)<window//2+30: return pd.DataFrame()
    for horizon in HORIZONS:
        target=f'target_{horizon}';end=f'target_end_{horizon}'
        for i in range(max(80,window//2),len(valid)):
            now=valid.index[i]
            history=valid.iloc[:i]
            history=history[(history[end]<=now)&history[target].notna()].tail(window)
            if len(history)<max(60,window//2):continue
            scaler=StandardScaler().fit(history[FEATURES])
            ages=np.arange(len(history)-1,-1,-1)
            weights=recency**(ages/max(1,len(history)-1))
            reg=Ridge(alpha=alpha).fit(scaler.transform(history[FEATURES]),history[target],sample_weight=weights)
            pred=float(reg.predict(scaler.transform(valid.iloc[[i]][FEATURES]))[0])
            row=valid.iloc[i]
            output.append({'time':now,'horizon':horizon,'rate':float(row.close),
                           'prediction':pred,'actual':float(row[target]) if pd.notna(row[target]) else np.nan,
                           'target_time':row[end]})
    return pd.DataFrame(output).sort_values(['time','horizon']).reset_index(drop=True)

def evaluate(preds):
    rows=[]
    for horizon,group in preds.groupby('horizon'):
        x=group.dropna(subset=['actual'])
        if x.empty:continue
        p=x.prediction.to_numpy();y=x.actual.to_numpy()
        accuracy=float(np.mean((p>0)==(y>0)))
        baseline=float(max(np.mean(y>0),np.mean(y<=0)))
        rows.append({'horizon_minutes':int(horizon),'forecasts':len(x),'direction_accuracy':accuracy,
                     'majority_baseline':baseline,'return_mae':float(np.mean(np.abs(p-y))),
                     'return_rmse':float(np.sqrt(np.mean((p-y)**2)))})
    return pd.DataFrame(rows)

def simulate(preds,initial_nok=10000.,cost=0.01,allocation=0.25,margin=0.,selection='30'):
    """Long USD / flat NOK, no overlapping positions. Next observed 5m bar for entry and exit.
    Uses prediction at time t; enters at next available 5m quote, exits at/after horizon.
    Selection is fixed in advance; never optimize using final test outcomes.
    """
    p=preds[preds.horizon==int(selection)].sort_values('time').copy()
    p=p.dropna(subset=['actual'])
    cash=float(initial_nok);next_free=None;trades=[]
    rates=p.set_index('time').rate
    for row in p.itertuples(index=False):
        if next_free is not None and row.time<next_free:continue
        if row.prediction<=cost+margin:continue
        future=rates.index[rates.index>row.time]
        if len(future)<2:continue
        entry_time=future[0]
        exit_candidates=rates.index[rates.index>=entry_time+pd.Timedelta(minutes=int(selection))]
        if len(exit_candidates)==0:continue
        exit_time=exit_candidates[0]
        if (entry_time-row.time)>pd.Timedelta(minutes=6) or (exit_time-entry_time)>pd.Timedelta(minutes=int(selection)+6):continue
        entry=float(rates.loc[entry_time]);exit_rate=float(rates.loc[exit_time])
        gross=exit_rate/entry-1;net=gross-cost
        stake=cash*allocation;pnl=stake*net;cash+=pnl;next_free=exit_time
        trades.append({'signal_time':row.time,'entry_time':entry_time,'exit_time':exit_time,
                       'entry_nok_per_usd':entry,'exit_nok_per_usd':exit_rate,'gross_return':gross,
                       'assumed_cost':cost,'net_return':net,'stake_nok':stake,'pnl_nok':pnl,'balance_nok':cash})
    return cash,pd.DataFrame(trades)
