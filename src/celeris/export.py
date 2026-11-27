"""Stage 5 - dashboard data marts. The app reads ONLY these files (no hand-typed numbers)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C
from .features import MIDX, MONTHS, T_HIST
from .forecast import VARIANTS
from .run_forecast import load_dataset

D = C.OUT / "dashboard"


def scenario_pmi(ds, shift=-3.0):
    """Re-score the trained ensemble with PMI shifted in the forecast window."""
    import lightgbm as lgb
    models = [lgb.Booster(model_file=str(C.FCST / f"lgb_final_{v['name']}.txt")) for v in VARIANTS]
    base = ds.build([T_HIST - 1], with_target=False)
    ds.MAC[T_HIST:, 0] += shift
    scn = ds.build([T_HIST - 1], with_target=False)
    ds.MAC[T_HIST:, 0] -= shift
    b = np.mean([m.predict(base[m.feature_name()]) for m in models], axis=0)
    s_ = np.mean([m.predict(scn[m.feature_name()]) for m in models], axis=0)
    return base.assign(ratio=np.where(b > 1e-6, s_ / np.maximum(b, 1e-6), 1.0))[["series", "target_idx", "ratio"]]


def run():
    D.mkdir(parents=True, exist_ok=True)
    ds = load_dataset()
    st = ds.static
    p = pd.read_parquet(C.ANOM / "demand_panel.parquet")
    hist = p[["Date", "SKU_ID", "Region", "Family", "Customer", "Channel", "Units", "Demand", "Demand_Model", "Price_USD",
              "Stockout_Gap", "Anom_Type", "Row_Missing"]].copy()
    hist["Units"] = hist.Units.astype(float)
    hist["Revenue"] = hist.Units.fillna(0) * hist.Price_USD
    hist["Demand_Revenue"] = hist.Demand * hist.Price_USD
    hist.to_parquet(D / "hist.parquet", index=False)

    F = pd.read_parquet(C.FCST / "forecast.parquet")
    last_price = p[p.Date >= "2026-01"].groupby("SKU_ID").Price_USD.last()
    rise = ds.RISE
    F["Price_USD"] = F.SKU_ID.map(last_price)
    F["Price_USD"] = F.Price_USD.fillna(F.SKU_ID.map(p.groupby("SKU_ID").Price_USD.last()))
    yr = F.Date.str[:4].astype(int)
    F["Price_USD"] *= np.where(yr >= 2027, 1 + rise.get(2027, 4.5) / 100, 1.0) * np.where(yr >= 2028, 1 + rise.get(2028, 4.0) / 100, 1.0)
    for c in ["P10", "P50", "P90"]:
        F[c + "_Rev"] = F[c] * F.Price_USD
    sid = {(a, b): i for i, (a, b) in enumerate(zip(st.SKU_ID, st.Region))}
    F["series"] = [sid[(a, b)] for a, b in zip(F.SKU_ID, F.Region)]
    F["target_idx"] = F.Date.map(MIDX)
    sc = scenario_pmi(ds)
    F = F.merge(sc, on=["series", "target_idx"], how="left")
    F["P50_PMIm3"] = F.P50 * F.ratio.fillna(1.0)
    F = F.drop(columns=["series", "target_idx", "ratio"])
    # planner exceptions
    # compare with the 24-month event-neutral average (removes one-off orders, stockouts and order-cycle phase artefacts)
    r24 = hist[hist.Date >= "2024-11"]
    h12 = (r24.groupby(["SKU_ID", "Region"]).Demand_Model.mean() * 12).rename("Hist12")
    zs = r24.groupby(["SKU_ID", "Region"]).Units.apply(lambda x: (x.fillna(1) == 0).mean()).rename("Zero_Share")
    f12 = F[F.Date <= "2027-10"].groupby(["SKU_ID", "Region", "Family", "Customer"]).agg(Fc12=("P50", "sum"), P90=("P90", "sum"),
                                                                                       P10=("P10", "sum"), Method=("Method", "first")).reset_index()
    ex = f12.merge(h12, on=["SKU_ID", "Region"], how="left").merge(zs, on=["SKU_ID", "Region"], how="left")
    ex["Change_pct"] = np.where(ex.Hist12 > 50, (ex.Fc12 / ex.Hist12 - 1) * 100, np.nan)
    ex["Range_Width"] = (ex.P90 - ex.P10) / ex.Fc12.clip(lower=1)
    UP = "Forecast >35% ABOVE the 24-month average (backtest: such increases usually materialise)"
    DOWN = "Forecast >35% BELOW the 24-month average (backtest: declines this large were overstated - review before acting)"
    ex["Reason"] = np.select(
        [ex.Method.str.startswith("launch"), ex.Method.eq("rule_post_EOL"), ex.Method.eq("rule_lost_account"),
         ex.Change_pct > 35, ex.Change_pct < -35, ex.Range_Width > 1.5],
        ["New launch - no history, ramp from predecessor", "Past EOL - forecast zero", "Lost account - forecast zero",
         UP, DOWN, "Very wide uncertainty range"], "")
    cyc = ex.Reason.isin([UP, DOWN]) & (ex.Zero_Share > 0.3)
    ex.loc[cyc, "Reason"] += " [ordering-cycle series: check order timing]"
    ex = ex[ex.Reason != ""].sort_values("Fc12", ascending=False)
    ex.to_parquet(D / "exceptions.parquet", index=False)
    F.to_parquet(D / "forecast.parquet", index=False)
    # backtest with attributes
    P = pd.read_parquet(C.FCST / "backtest_predictions.parquet")
    P = P[P.fold == P.cutoff]            # dashboard shows the 5 retrain origins (full 25-origin file stays in outputs/forecast)
    bt = pd.DataFrame({"Date": [MONTHS[i] for i in P.target_idx], "fold": P.fold, "h": P.h.astype(int),
                       "SKU_ID": st.SKU_ID.values[P.series], "Region": st.Region.values[P.series],
                       "Family": st.Family.values[P.series], "Customer": st.Customer.values[P.series],
                       "Channel": st.Channel.values[P.series], "Actual": P.y_eval.values, "Forecast": P.lgb.values,
                       "SeasonalNaive": P.snaive.values})
    bt.to_parquet(D / "backtest.parquet", index=False)
    # do large predicted changes actually happen? (series level, first 12 months of each backtest origin)
    Q = pd.read_parquet(C.FCST / "backtest_predictions.parquet")
    Q = Q[Q.h <= 12]
    g = Q.groupby(["series", "fold"]).agg(y=("y_eval", "sum"), lgb=("lgb", "sum"), sl=("seasonal_level", "sum"), n=("h", "size")).reset_index()
    g = g[(g.n >= 12) & (g.sl > 50)]
    g["dev"], g["real"] = g.lgb / g.sl - 1, g.y / g.sl - 1
    wp = lambda x, c: float((x.y - x[c]).abs().sum() / x.y.sum())
    val = {}
    for k, m_ in (("up", g.dev > .35), ("down", g.dev < -.35)):
        x = g[m_]
        val[k] = dict(n=int(len(x)), predicted_median_pct=float(x.dev.median() * 100), realised_median_pct=float(x.real.median() * 100),
                      corr=float(x.dev.corr(x.real)), wape_model=wp(x, "lgb"), wape_trailing_level=wp(x, "sl"))
    (D / "exception_validation.json").write_text(json.dumps(val, indent=2))
    # lifecycle
    m = pd.read_parquet(C.CLEAN / "sku_master.parquet")
    m.to_parquet(D / "sku_master.parquet", index=False)
    for src, name in [(C.CLEAN / "dq_report.csv", "dq.parquet")]:
        pd.read_csv(src).to_parquet(D / name, index=False)
    pd.read_parquet(C.ANOM / "anomaly_register.parquet").to_parquet(D / "anomalies.parquet", index=False)
    pd.read_parquet(C.CLEAN / "stockouts_clean.parquet").to_parquet(D / "stockouts.parquet", index=False)
    print({k: len(v) for k, v in dict(hist=hist, fcst=F, bt=bt, exceptions=ex).items()})


if __name__ == "__main__":
    run()
