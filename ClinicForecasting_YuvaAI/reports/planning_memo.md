# Planning memo: 13-week clinic demand forecast

**To:** Pune Community Clinics Network — Operations & Planning  
**From:** YuvaAI Forecasting Intern (demo project)  
**Date:** 26 November 2026  
**Scope:** Four fictional clinics; weekly OPD, admissions, laboratory tests and billing.

## Executive recommendation
Use the weekly forecasts as a planning starting point, not as clinical truth. The pipeline selects a model separately for each hospital/metric from seasonal-naive, ETS, SARIMA and Random Forest lag features. The optional Prophet candidate is enabled only when the package is installed. All hospital forecasts are aggregated to a network total, so segment sums reconcile by construction.

## Capacity planning
- **OPD:** plan clinician shifts using forecast OPD / 5 operating days / 18 patients per staff-unit-day (a configurable heuristic). Add flexible surge cover for weeks where the upper 80% band exceeds normal capacity.
- **Beds:** admission capacity uses an illustrative 10% buffer on admission forecast; OPD-based beds are a rough 4.5% proxy. Replace with average length of stay, occupancy, acuity and actual bed-turnover data before operational use.
- **Laboratory:** use forecast tests to schedule technician and consumable availability; planning staff-unit heuristic is one unit per 100 tests/week.
- **Follow-up:** use forecast OPD/admissions as call-volume proxies; prioritize clinically indicated follow-up, not automated patient selection.

## Scenarios
The exported file contains an illustrative +10% OPD campaign scenario and a -5% billing price scenario. These are simple multipliers, not causal estimates. Model the response to promotions or price changes from historical intervention data before using them for budget decisions.

## Reliability and caveats
Forecasts are least reliable for low-volume admissions, rare diagnosis groups, missing/incorrect dates, changes in clinic hours or referral pathways, outbreaks, extreme weather, and holiday periods. DOB parsing and diagnosis keyword mapping are deliberately broad and not clinical coding. Empirical intervals based on backtest error are approximate; coverage must be measured on untouched future data. MAPE can be misleading for near-zero values, so consider WAPE/MAE and bias too.

## Acceptance criteria
The project reports whether selected models beat seasonal-naive on segments and the holdout MAPE. The success target (at least 70% of segments beating baseline and network MAPE below 15%) cannot be asserted for synthetic data or before testing on genuine, time-stamped clinic data.
