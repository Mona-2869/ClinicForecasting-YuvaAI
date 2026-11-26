# Demo results snapshot

- Synthetic rows: 500,000
- Forecast segments: 16 (4 hospitals x 4 measures)
- Selected mean rolling MAPE: 8.04%
- Selected mean rolling bias: 0.12%
- Selected models beat seasonal naive: 81.2% of segments
- Selection: {'RandomForest': 9, 'ETS': 4, 'SeasonalNaive': 3}
- The 70% criterion is met in this synthetic demonstration; the holdout MAPE criterion is **not independently validated** because this is rolling-origin summary and synthetic data.
