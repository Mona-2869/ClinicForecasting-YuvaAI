
import numpy as np, pandas as pd
from pathlib import Path
RNG=np.random.default_rng(20261126)
HOSPITALS=['Pune Central','Hadapsar Community','Pimpri Outreach','Kothrud Clinic']
DIAG=['fever / viral syndrome','dengue suspected','respiratory infection','diabetes follow-up','hypertension','gastroenteritis','injury','routine wellness']
START=pd.Timestamp('2023-01-01'); END=pd.Timestamp('2026-11-22')

def create_raw(path='data/synthetic_encounters.csv.gz', n=500_000):
    dates=pd.date_range(START,END,freq='D')
    # seasonal encounter intensity, monsoon/dengue signal + weekday rhythm
    doy=dates.dayofyear.to_numpy(); monsoon=((dates.month>=6)&(dates.month<=9))
    weights=1+0.32*np.sin(2*np.pi*doy/365.25-1.0)+0.30*monsoon
    weights=np.clip(weights,0.2,None); weights/=weights.sum()
    idx=RNG.choice(len(dates),n,p=weights)
    event_dates=dates[idx]
    hospital=RNG.choice(HOSPITALS,n,p=[.34,.26,.22,.18])
    diag=RNG.choice(DIAG,n,p=[.20,.10,.15,.13,.12,.12,.08,.10])
    age=RNG.integers(0,91,n)
    dob=event_dates-pd.to_timedelta(age*365+RNG.integers(0,365,n),unit='D')
    dobstr=dob.strftime('%Y-%m-%d').to_numpy(dtype=object)
    # Some DOB missing; age entered as DOB-like string in 70%; otherwise age numeric
    dobstr[RNG.random(n)<.12]=''
    age_input=np.where(RNG.random(n)<.70,dobstr,age.astype(str))
    admitted=(RNG.random(n)<np.where(np.isin(diag,['dengue suspected','injury']),.12,.035)).astype(int)
    admission=admitted
    discharge=(event_dates+pd.to_timedelta(RNG.integers(1,8,n),unit='D')).to_numpy()
    discharge=discharge.astype('datetime64[ns]'); discharge[RNG.random(n)<.18]=np.datetime64('NaT')
    lab=(RNG.random(n)<.63).astype(int)
    bill=np.maximum(100,RNG.gamma(2.1,480,n)*(1+0.15*admission+0.2*lab))
    df=pd.DataFrame({'encounter_id':np.arange(1,n+1),'hospital':hospital,'encounter_date':event_dates.strftime('%Y-%m-%d'),'diagnosis_text':diag,'age_or_dob':age_input,'admission_flag':admission,'lab_test_flag':lab,'billing_amount_inr':np.round(bill,2),'discharge_date':pd.Series(discharge).dt.strftime('%Y-%m-%d').fillna('')})
    Path(path).parent.mkdir(parents=True,exist_ok=True); df.to_csv(path,index=False,compression='gzip')
    print('Generated',len(df),'synthetic encounters ->',path)
if __name__=='__main__': create_raw()
