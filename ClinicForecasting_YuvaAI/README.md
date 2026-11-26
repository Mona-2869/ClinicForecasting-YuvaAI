# Clinic Demand Forecasting — YuvaAI Internship Project

**Important data note:** This package contains a fully synthetic, privacy-safe demonstration dataset. It is not actual Pune clinic/hospital data and no real clinical records were provided. The synthetic raw dataset has 500,000 rows.

## Goal
Forecast 13 weeks of OPD visits, admissions, lab tests and billing across four fictional hospitals. Weekly aggregates, missing/outlier handling, holiday indicators, seasonal-naive/ETS/SARIMA/Prophet (optional)/Random Forest lag models, rolling-origin evaluation, prediction intervals, planning outputs and a two-page memo are included.

## Quick start (Windows PowerShell)
```powershell
cd ClinicForecasting_YuvaAI
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/run_pipeline.py
jupyter notebook notebooks/clinic_forecasting.ipynb
```
On first run, synthetic raw data is generated if missing. Prophet is optional and is gracefully skipped unless installed. Forecast CSVs and charts are written under `outputs/`; the planning memo is under `reports/`.

## Data pipeline
1. Raw encounter events: free-text diagnosis, date-of-birth or age, missing discharge dates, visits/admission/lab/billing fields.
2. Normalize dates/age and diagnosis into broad categories using keyword mapping (illustrative, not clinical coding).
3. Weekly aggregation by hospital and metric. Fill gaps, cap extreme outliers using robust rolling median/MAD.
4. Holiday features (Diwali, Holi, national holidays) are illustrative India calendar dates and can be updated.
5. Candidate models: seasonal naive, ETS, SARIMA, Prophet if available, Random Forest lag features. Rolling-origin backtest selects the model by segment using lowest MAPE, with bias as a diagnostic.
6. Forecast horizon: 13 weeks. Approximate 80% and 95% prediction intervals are derived from rolling forecast errors; intervals are empirical, not guaranteed coverage.
7. Planning guidance: forecast demand, safety buffers, and staffing / beds / follow-up calls are heuristic and must be reviewed by hospital operations.

## Limitations
Synthetic series have planted seasonality and trend, so results demonstrate methodology—not real-world performance or the success criteria on real data. MAPE is unstable near zero; billing is modeled as positive. Prophet may not be installed. Hospital-level forecasts may be noisy. Promotion/price scenarios are simple sensitivity assumptions, not causal estimates.

## Files
- `data/synthetic_encounters.csv.gz`: 500k synthetic rows
- `notebooks/clinic_forecasting.ipynb`: notebook walkthrough
- `src/`: reproducible pipeline
- `outputs/forecasts_13w.csv`: forecasts + intervals + planning
- `outputs/backtest_metrics.csv`: segment model scores
- `outputs/charts/`: chart images
- `reports/planning_memo.pdf` and `.md`: two-page planning memo
