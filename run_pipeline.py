"""One command: raw CSVs -> clean -> anomalies -> features/forecast -> dashboard marts.
Usage:  python run_pipeline.py [--skip-forecast]     then:  streamlit run app/app.py
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from celeris import anomalies, clean, export, hierarchy, run_forecast  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--skip-forecast", action="store_true", help="re-run cleaning/anomalies/export only (reuse saved model outputs)")
a = ap.parse_args()
t = time.time()
step = lambda n: print(f"\n=== {n} ({time.time() - t:.0f}s)", flush=True)
step("1/5 cleaning"); clean.run(verbose=False)
step("2/5 anomalies"); anomalies.run(verbose=False)
if not a.skip_forecast:
    step("3/5 drivers + backtest + forecast (~15 min on 1 CPU)"); run_forecast.run()
step("4/5 hierarchy (coherent forecasts + calibrated bands)"); hierarchy.run()
step("5/5 dashboard marts"); export.run()
print("\nDone. Launch dashboard:  streamlit run app/app.py")
