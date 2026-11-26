
from pathlib import Path
import sys, pandas as pd, numpy as np, matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parent))
from generate_data import create_raw
from forecasting import normalize_and_aggregate, METRICS, rolling_backtest, forecast_model, mape, bias_pct
BASE=Path(__file__).resolve().parents[1]
raw_path=BASE/'data/synthetic_encounters.csv.gz'
if not raw_path.exists(): create_raw(raw_path)
raw=pd.read_csv(raw_path,compression='gzip')
weekly,clean=normalize_and_aggregate(raw)
weekly.to_csv(BASE/'outputs/weekly_aggregates.csv',index=False)
# segment model selection, forecasts, error-derived empirical intervals
metrics=[]; forecast_rows=[]; bestmap={}
for hospital,g in weekly.groupby('hospital'):
  for metric in METRICS:
    y=g[metric].to_numpy(float); bt=rolling_backtest(y)
    if bt.empty: best='ETS'; score=np.nan; b_bias=np.nan
    else:
      summary=bt.groupby('model').agg(mape_pct=('mape_pct','mean'),bias_pct=('bias_pct','mean')).sort_values('mape_pct')
      best=summary.index[0]; score=summary.iloc[0].mape_pct; b_bias=summary.iloc[0].bias_pct
      for model,row in summary.iterrows(): metrics.append({'hospital':hospital,'metric':metric,'model':model,'mape_pct':row.mape_pct,'bias_pct':row.bias_pct,'selected':model==best})
    bestmap[(hospital,metric)]=best
    preds=forecast_model(best,y,13)
    # Empirical residual spread from best model rolling backtest; if sparse use 8% scale
    chosen=bt[bt.model==best] if not bt.empty else pd.DataFrame()
    sigma=(chosen.mape_pct.mean()/100*np.nanmedian(y)) if len(chosen) else max(np.nanmedian(y)*.08,1)
    weeks=pd.date_range(weekly.week.max()+pd.Timedelta(days=7),periods=13,freq='W-MON')
    for i,(wk,p) in enumerate(zip(weeks,preds),1):
      lo80=max(0,p-1.28*sigma); hi80=max(lo80,p+1.28*sigma); lo95=max(0,p-1.96*sigma); hi95=max(lo95,p+1.96*sigma)
      # Capacity heuristics: OPD staff 1 per 18 patients/day; admission bed planning, tests and call-back
      if metric=='opd_visits': staff=max(1,int(np.ceil((p/5)/18))); beds=int(np.ceil(p*.045)); calls=int(np.ceil(p*.12))
      elif metric=='admissions': staff=max(1,int(np.ceil(p/25))); beds=int(np.ceil(p*1.10)); calls=int(np.ceil(p*.18))
      elif metric=='lab_tests': staff=max(1,int(np.ceil(p/100))); beds=0; calls=int(np.ceil(p*.04))
      else: staff=0; beds=0; calls=0
      forecast_rows.append({'hospital':hospital,'metric':metric,'week_start':wk.date(),'forecast':round(float(p),2),'lower_80':round(lo80,2),'upper_80':round(hi80,2),'lower_95':round(lo95,2),'upper_95':round(hi95,2),'selected_model':best,'planning_staff_units':staff,'planning_beds_or_capacity':beds,'followup_calls':calls})
# metrics output
pd.DataFrame(metrics).to_csv(BASE/'outputs/backtest_metrics.csv',index=False)
fc=pd.DataFrame(forecast_rows)
# Scenario fields: illustrative +10% campaign demand and -5% price/billing sensitivity
fc['promotion_scenario_forecast']=np.where(fc.metric=='opd_visits',fc.forecast*1.10,fc.forecast)
fc['price_change_minus5pct_scenario']=np.where(fc.metric=='billing_inr',fc.forecast*.95,fc.forecast)
fc.to_csv(BASE/'outputs/forecasts_13w.csv',index=False)
# total reconciliation: hospital sums by metric; add totals CSV. Reconciliation by summation is exact by construction.
total=fc.groupby(['metric','week_start']).agg(forecast=('forecast','sum'),lower_80=('lower_80','sum'),upper_80=('upper_80','sum'),lower_95=('lower_95','sum'),upper_95=('upper_95','sum')).reset_index(); total['hospital']='ALL_HOSPITALS'; total['selected_model']='Bottom-up sum'; total['planning_staff_units']=fc.groupby(['metric','week_start']).planning_staff_units.sum().values; total['planning_beds_or_capacity']=fc.groupby(['metric','week_start']).planning_beds_or_capacity.sum().values; total['followup_calls']=fc.groupby(['metric','week_start']).followup_calls.sum().values; total['promotion_scenario_forecast']=fc.groupby(['metric','week_start']).promotion_scenario_forecast.sum().values; total['price_change_minus5pct_scenario']=fc.groupby(['metric','week_start']).price_change_minus5pct_scenario.sum().values
fc=pd.concat([fc,total[fc.columns]],ignore_index=True); fc.to_csv(BASE/'outputs/forecasts_13w.csv',index=False)
# plots
out=BASE/'outputs/charts'; out.mkdir(exist_ok=True)
for hospital,g in weekly.groupby('hospital'):
  fig,ax=plt.subplots(figsize=(10,4)); ax.plot(g.week,g.opd_visits,label='OPD'); ax.plot(g.week,g.admissions,label='Admissions'); ax.plot(g.week,g.lab_tests,label='Lab tests'); ax.legend(); ax.set_title(hospital+' — weekly demand'); ax.set_xlabel('Week'); fig.tight_layout(); fig.savefig(out/(hospital.replace(' ','_')+'_weekly.png'),dpi=140); plt.close(fig)
fig,ax=plt.subplots(figsize=(10,4)); scores=pd.DataFrame(metrics); 
if not scores.empty: scores.groupby('model').mape_pct.mean().sort_values().plot(kind='bar',ax=ax); ax.set_ylabel('Mean rolling MAPE (%)'); ax.set_title('Model comparison across segments')
fig.tight_layout(); fig.savefig(out/'model_comparison.png',dpi=140); plt.close(fig)
fig,ax=plt.subplots(figsize=(10,4)); allopd=fc[(fc.hospital=='ALL_HOSPITALS')&(fc.metric=='opd_visits')]; ax.plot(allopd.week_start,allopd.forecast,marker='o',label='Forecast'); ax.fill_between(pd.to_datetime(allopd.week_start),allopd.lower_80,allopd.upper_80,alpha=.2,label='80% interval'); ax.fill_between(pd.to_datetime(allopd.week_start),allopd.lower_95,allopd.upper_95,alpha=.1,label='95% interval'); ax.legend(); ax.set_title('All hospitals — 13-week OPD forecast'); ax.set_xlabel('Week'); fig.tight_layout(); fig.savefig(out/'total_opd_forecast.png',dpi=140); plt.close(fig)
# quick success diagnostics; synthetic experiment should not be claimed to pass real-data criteria
scores=pd.DataFrame(metrics); baseline=scores[scores.model=='SeasonalNaive']; selected=scores[scores.selected]
if not baseline.empty and not selected.empty:
  # segments count model selected beats seasonal naive
  comp=selected.merge(baseline[['hospital','metric','mape_pct']],on=['hospital','metric'],suffixes=('_selected','_baseline'))
  beating=(comp.mape_pct_selected<comp.mape_pct_baseline).mean()*100
else: beating=np.nan
print(f'Pipeline complete. Synthetic data rows={len(raw):,}; forecast rows={len(fc):,}; selected beats seasonal naive on {beating:.1f}% of segments (demo only).')
