
import warnings, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
warnings.filterwarnings('ignore')

METRICS=['opd_visits','admissions','lab_tests','billing_inr']

def normalize_and_aggregate(raw):
    df=raw.copy(); df['encounter_date']=pd.to_datetime(df.encounter_date,errors='coerce')
    df=df.dropna(subset=['encounter_date']); df['age_years']=pd.to_numeric(df.age_or_dob,errors='coerce')
    dob=pd.to_datetime(df.age_or_dob,errors='coerce'); is_dob=df.age_or_dob.astype(str).str.match(r'^\d{4}-\d{2}-\d{2}$')
    df.loc[is_dob,'age_years']=(df.loc[is_dob,'encounter_date']-dob[is_dob]).dt.days/365.25
    df['age_years']=df.age_years.clip(0,110)
    dx=df.diagnosis_text.fillna('').str.lower()
    df['diagnosis_group']=np.select([dx.str.contains('dengue|fever|viral'),dx.str.contains('respir|cough'),dx.str.contains('diabetes'),dx.str.contains('hypertension'),dx.str.contains('gastro'),dx.str.contains('injury')],['febrile','respiratory','diabetes','hypertension','gastrointestinal','injury'],default='other')
    df['week']=df.encounter_date.dt.to_period('W-SUN').dt.start_time
    agg=df.groupby(['hospital','week']).agg(opd_visits=('encounter_id','count'),admissions=('admission_flag','sum'),lab_tests=('lab_test_flag','sum'),billing_inr=('billing_amount_inr','sum')).reset_index()
    hospitals=sorted(df.hospital.unique()); weeks=pd.date_range(agg.week.min(),agg.week.max(),freq='W-MON')
    full=pd.MultiIndex.from_product([hospitals,weeks],names=['hospital','week']).to_frame(index=False)
    agg=full.merge(agg,on=['hospital','week'],how='left').fillna(0).sort_values(['hospital','week'])
    # Robust winsorization per hospital-metric with rolling median and MAD, limited replacement
    for m in METRICS:
        for h in hospitals:
            ix=agg.hospital.eq(h); x=agg.loc[ix,m].astype(float)
            med=x.rolling(13,min_periods=5,center=True).median().fillna(x.median())
            mad=(x-med).abs().rolling(13,min_periods=5,center=True).median().fillna((x-med).abs().median())
            upper=med+6*1.4826*mad
            agg.loc[ix,m]=np.minimum(x,upper).clip(lower=0).values
    return agg,df

HOLIDAYS=pd.to_datetime(['2024-03-25','2024-11-01','2025-03-14','2025-10-20','2026-03-04','2026-11-08','2024-01-26','2025-01-26','2026-01-26'])
def holiday_flag(week):
    w=pd.Timestamp(week); return int(any(abs((h-w).days)<=7 for h in HOLIDAYS))

def seasonal_naive(y,h=13,season=52):
    y=np.asarray(y,float); return np.array([y[-season+i] if len(y)>=season else y[-min(len(y),h)][i%min(len(y),h)] for i in range(h)])
def forecast_model(name,y,h=13):
    y=np.asarray(y,float); y=np.maximum(y,0)
    if name=='SeasonalNaive': return seasonal_naive(y,h)
    if name=='ETS':
        try: return np.maximum(0,ExponentialSmoothing(y,trend='add',seasonal='add',seasonal_periods=52 if len(y)>=104 else max(2,min(12,len(y)//3)),damped_trend=True).fit(optimized=True).forecast(h))
        except: return np.repeat(y[-1],h)
    if name=='SARIMA':
        try: return np.maximum(0,SARIMAX(y,order=(1,1,1),seasonal_order=(0,0,0,0),enforce_stationarity=False,enforce_invertibility=False).fit(disp=False,maxiter=8).forecast(h))
        except: return forecast_model('ETS',y,h)
    if name=='RandomForest':
        if len(y)<60: return forecast_model('ETS',y,h)
        lags=[1,2,3,4,8,13,26,52]
        X=[]; yy=[]
        for t in range(max(lags),len(y)):
            X.append([y[t-l] for l in lags]); yy.append(y[t])
        model=RandomForestRegressor(n_estimators=35,max_depth=6,min_samples_leaf=2,random_state=42,n_jobs=-1).fit(X,yy)
        hist=list(y); out=[]
        for _ in range(h):
            out.append(max(0,model.predict([[hist[-l] for l in lags]])[0])); hist.append(out[-1])
        return np.array(out)
    if name=='Prophet':
        try:
            from prophet import Prophet
            ds=pd.DataFrame({'ds':pd.date_range('2019-01-01',periods=len(y),freq='W-MON'),'y':y})
            p=Prophet(yearly_seasonality=True,weekly_seasonality=False,daily_seasonality=False); p.fit(ds)
            future=p.make_future_dataframe(periods=h,freq='W-MON'); return np.maximum(0,p.predict(future).tail(h).yhat.values)
        except Exception: return None
    return None

def mape(y,p):
    y=np.asarray(y); p=np.asarray(p); return float(np.mean(np.abs(y-p)/np.maximum(np.abs(y),1))*100)
def bias_pct(y,p): return float(np.mean((np.asarray(p)-np.asarray(y))/np.maximum(np.abs(y),1))*100)

def rolling_backtest(y,initial=104,horizon=13,step=26):
    y=np.asarray(y,float); results=[]
    models=['SeasonalNaive','ETS','SARIMA','RandomForest','Prophet']
    starts=list(range(initial,len(y)-horizon+1,step))
    if not starts: starts=[max(12,len(y)-horizon)]
    for start in starts:
        train=y[:start]; test=y[start:start+horizon]
        for name in models:
            pred=forecast_model(name,train,len(test))
            if pred is None: continue
            results.append({'model':name,'origin_index':start,'mape_pct':mape(test,pred),'bias_pct':bias_pct(test,pred)})
    return pd.DataFrame(results)
