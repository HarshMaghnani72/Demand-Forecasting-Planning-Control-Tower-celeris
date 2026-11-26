# Submission text (copy into the hackathon form)

**Title:** Celeris Planning Control Tower: clean data, explained anomalies, coherent 19-month forecasts and a decision dashboard

**Theme:** Demand Forecasting & Planning Control Tower

**Description**
End-to-end demand forecasting for 600 SKUs / 7 families / 6 regions.
- **Cleaning:** ~20 issue types repaired and logged in a machine-readable data-quality report (duplicate loads, malformed SKUs/dates/labels, price and unit errors, revenue mismatches, missing rows kept as missing, not zero).
- **Anomalies:** every flagged point is classed as a fixed data error or a real event (stockouts, COVID, strike, price pull-forward, one-off orders); stockout-adjusted unconstrained demand; structural breaks, cycle changes, customer switches, lost accounts, master-data conflicts.
- **Drivers:** indicator lead/lag by family, stability across eras, ICE/EV mix.
- **Forecast:** global LightGBM (direct 19-month horizon) with lag, order-cycle, seasonality, macro, holiday, price-rise and lifecycle features; rules for EOL, lost accounts, launches ramped from predecessors, planned shutdowns. Rolling-origin backtest (4 origins): SKU-region WAPE 0.288 vs 0.364 seasonal naive; bias -1.8%.
- **Hierarchy that adds up:** bottom-up point forecasts are exactly coherent at every level (verified by test); aggregate P10/P90 come from one joint model with shared shocks, calibrated so 80% bands cover 75-83% of backtest actuals at every level.
- **Dashboard (Streamlit):** shared filters, history + forecast on one timeline, the 5 required views plus lead/lag heatmap, what-if, procurement plan, lifecycle, stockouts, planner exceptions, data download, hierarchy view, click-through drill-down and an auto-generated insights panel.

**Instructions to run**
1. Python 3.11+. `pip install -r requirements.txt`
2. `streamlit run app/app.py` and open http://localhost:8501 (results are included in `outputs/`).
3. Full rebuild: put the dataset CSVs in `data_raw/student_data/`, `pip install -r requirements-pipeline.txt`, then `python run_pipeline.py` (~10 min on 1 CPU).
4. Tests: `pytest -q`
Submission file: `outputs/forecast/submission.csv`.

**Limits and how each was addressed**
- Unlisted stockouts: learned estimator trained on listed rows (CV WAPE ~0.12 vs ~0.35 baseline) plus a sensitivity run of the forecast without the correction.
- SKU-month noise bounds SKU-level accuracy: accuracy reported at every hierarchy level; 3-model ensemble.
- Band weights: fitted on 25 monthly walk-forward origins and validated on held-out retrain blocks.
- Planned Orion shutdown (EV-062): base case = midpoint between no effect and the strike analogue, both ends exposed as a dashboard scenario and in P10-P90; launch ranges use the empirical spread across six past replacements.
