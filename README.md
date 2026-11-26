# Celeris Demand Forecasting & Planning Control Tower

Python 3.11+, Windows/Mac/Linux. Raw CSVs go in `data_raw/student_data/` (unzipped).

**Just view the dashboard** (results are included in `outputs/`): `pip install -r requirements.txt` then `streamlit run app/app.py`.
**Live demo:** deploy on Streamlit Community Cloud with main file `app/app.py`.

```bash
pip install -r requirements-pipeline.txt   # full pipeline (dashboard only needs requirements.txt)
python run_pipeline.py          # clean -> anomalies -> drivers/backtest/forecast -> dashboard data (~20 min, 1 CPU)
streamlit run app/app.py        # dashboard; all numbers come from outputs/
pytest -q                       # invariants + submission format
```
`python run_pipeline.py --skip-forecast` reuses the saved model outputs.

## Outputs
| Path | Content |
|---|---|
| `outputs/clean/dq_report.json/csv` | machine-readable data-quality log (issue, file, rows affected, action) |
| `outputs/anomalies/anomaly_register.csv` | flagged points: type, error-vs-real class, reason, action |
| `outputs/anomalies/structural_breaks.csv`, `master_conflicts.csv` | level shifts, cycle changes, customer switches, lost accounts, master vs transactions |
| `outputs/forecast/submission.csv` | required submission |
| `outputs/forecast/forecast.parquet` | P10/P50/P90 per row + method |
| `outputs/forecast/backtest_*.csv`, `model_summary.json` | rolling-origin accuracy, interval coverage |
| `outputs/forecast/forecast_hierarchy.csv`, `hierarchy_calibration.json` | coherent forecasts at every level + calibrated P10/P90 |
| `outputs/drivers/*.csv` | indicator lead/lag, stability, powertrain mix |

## Approach
1. **Cleaning** (`clean.py`): ~20 issue types fixed and counted; missing rows are NaN, not zero.
2. **Anomalies** (`anomalies.py`): seasonal baseline per series; errors fixed, real events (stockouts, COVID, strike, price pull-forward, one-offs) classified; unconstrained demand from Requested_Units, catch-up removal and baseline inference.
3. **Features/drivers**: lags, rolling stats, order-cycle phase, seasonality, lagged macro, holidays, price rises, lifecycle; lead/lag stability by era.
4. **Forecast**: global LightGBM (Tweedie, direct 19-month horizon) vs seasonal naive / seasonal level / Croston-style; rules for EOL, launches via `Replaces_SKU`, lost accounts, planned Orion shutdown; P10/P90 from backtest error quantiles.
5. **Hierarchy**: bottom-up point forecasts add up exactly at every level; aggregate P10/P90 use one joint model with shared shocks, calibrated on the backtest (independence would give 10-20% coverage at Family/Total).
6. **Dashboard**: Streamlit + Plotly, shared filters, history and forecast on one timeline.

## Limits and how each was addressed
- **Unlisted stockouts:** a model trained on the listed rows (true `Requested_Units`) estimates demand for unlisted chip-window rows (5-fold CV WAPE ~0.12 vs ~0.35 for the plain baseline); a sensitivity run shows how much the forecast would move without the correction (`model_summary.json`).
- **SKU-month noise:** cannot be removed; accuracy is reported at every hierarchy level and an ensemble of 3 variants is used.
- **Band weights:** fitted on 25 monthly walk-forward origins (retrain every 6 months) and validated out-of-sample on held-out retrain blocks.
- **Planned shutdown (EV-062) and launch ramps:** the shutdown is a *planned* stop, so the base case is the midpoint between no effect and the strike analogue, with both ends exposed as a dashboard scenario and as the P10-P90 range; launch ranges are the empirical spread across the six past replacement pairs.
- Still true: the synthetic data's monthly randomness bounds SKU-level accuracy, and results are one dataset only.
