"""Stage 4b - orchestrates drivers, walk-forward backtest, final ensemble, business rules, intervals, outputs."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C
from . import drivers
from .features import MIDX, MONTHS, T_HIST, Dataset
from .forecast import (CUTOFFS, VARIANTS, aggregate_metrics, apply_intervals, apply_rules, backtest, family_region_ets,
                       feature_list, fit_ensemble, fit_variant, interval_table, make_train, metrics, predict_ensemble)


def load_dataset() -> Dataset:
    A, K = C.ANOM, C.CLEAN
    return Dataset(pd.read_parquet(A / "demand_panel.parquet"), pd.read_parquet(K / "test.parquet"),
                   pd.read_parquet(K / "sku_master.parquet"), pd.read_parquet(K / "macro_clean.parquet"),
                   pd.read_parquet(K / "events.parquet"), pd.read_parquet(A / "seasonal_index.parquet"))


# ------------------------------------------------------------------ launches via Replaces_SKU
def launch_curve(ds: Dataset, kmax=18):
    """Ratio of a replacement SKU's deseasonalised demand to its predecessor's pre-launch level, by months since launch.
    Returns the mean curve and the P10/P90 spread across (pair x region) observations at the same age."""
    st = ds.static
    rat = {k: [] for k in range(kmax + 1)}
    for i, r in st[st.Replaces.notna() & (ds.first_obs < 10_000)].iterrows():
        old = ds.sid.get((r.Replaces, r.Region))
        if old is None:
            continue
        L = ds.launch_idx[i]
        lvl = np.nanmean(ds.Y[old, max(0, L - 12):L])
        if not np.isfinite(lvl) or lvl <= 0:
            continue
        for k in range(kmax + 1):
            if L + k < T_HIST and np.isfinite(ds.Y[i, L + k]):
                rat[k].append(ds.Y[i, L + k] / ds.SEAS[i, ds.mon[L + k] - 1] / lvl)
    sm = lambda x: x.interpolate(limit_direction="both").rolling(3, center=True, min_periods=1).mean()
    mean = sm(pd.Series({k: np.mean(v) if len(v) >= 3 else np.nan for k, v in rat.items()}))
    q10 = sm(pd.Series({k: np.quantile(v, .1) if len(v) >= 5 else np.nan for k, v in rat.items()}))
    q90 = sm(pd.Series({k: np.quantile(v, .9) if len(v) >= 5 else np.nan for k, v in rat.items()}))
    lo = (q10 / mean).clip(0.05, 1.0)
    hi = (q90 / mean).clip(1.0, 5.0)
    n = {k: len(v) for k, v in rat.items()}
    return mean, lo, hi, n


def orion_factors() -> dict:
    """EV-062 is a PLANNED retooling shutdown. The only observed plant stoppage is the Nexon strike (full impact).
    Planned stoppages are usually partly absorbed (pre-builds, rescheduling), so the base case is the midpoint of
    'no effect' and 'strike-sized effect'; both ends are exposed as scenarios and as the P10/P90 range."""
    p = pd.read_parquet(C.ANOM / "demand_panel.parquet")
    s = p[p.Ev_Strike & (p.Baseline > 0)]
    full = float(np.clip(s.Units.fillna(0).sum() / s.Baseline.sum(), 0.05, 1.0))
    return {"full_impact": full, "base": (1 + full) / 2, "none": 1.0, "analogue": "EV-038 Nexon strike (observed ratio of orders to baseline)"}


def forecast_rows(ds: Dataset, test: pd.DataFrame) -> pd.DataFrame:
    keys = test[["Date", "SKU_ID", "Region"]].copy()
    keys["series"] = [ds.sid[(a, b)] for a, b in zip(keys.SKU_ID, keys.Region)]
    keys["target_idx"] = keys.Date.map(MIDX)
    return keys


def run(log=print):
    out = C.FCST
    out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset()
    test = pd.read_parquet(C.CLEAN / "test.parquet")
    st = ds.static

    best, full, roll = drivers.run(ds)
    log("drivers done")

    # ---------------- walk-forward backtest (25 monthly origins, 19-month horizon, retrain every 6 months)
    P, imps = backtest(ds, log)
    P.to_parquet(out / "backtest_predictions.parquet", index=False)
    imps.mean(axis=1).sort_values(ascending=False).rename("gain").to_csv(out / "feature_importance.csv")
    models = ["snaive", "seasonal_level", "croston_sba", "lgb_v1", "lgb"]
    M = metrics(P, ds, models)
    M.to_csv(out / "backtest_metrics.csv", index=False)
    AM = aggregate_metrics(P, ds, models)
    AM.to_csv(out / "backtest_hierarchy.csv", index=False)
    R = P[P.lgb_rec25.notna()]
    AMr = aggregate_metrics(R, ds, ["lgb", "lgb_rec25", "lgb_rec50", "lgb_rec75"])
    AMr.to_csv(out / "backtest_reconciliation.csv", index=False)
    log(AM.pivot(index="model", columns="level", values="wape").round(4).to_string())
    log(AMr.pivot(index="model", columns="level", values="wape").round(4).to_string())
    ov = M[(M.dim == "overall") & (M.target == "event-neutral demand")].set_index("model")[["wape", "bias"]]
    log(ov.round(4).to_string())

    # ---------------- out-of-fold row-level interval check (calibrate on other cutoff blocks, test on the held-out one)
    P["pred"] = P.lgb
    cov_blocks = []
    for cb in sorted(P.cutoff.unique()):
        m = (P.cutoff == cb).values
        q = interval_table(P[~m], "pred")
        lo, hi = apply_intervals(P[m], "pred", q)
        sel = P.pred.values[m] > 0.5
        cov_blocks.append(float(((P.y_eval.values[m] >= lo) & (P.y_eval.values[m] <= hi))[sel].mean()))
    q_all = interval_table(P, "pred")
    q_all.to_csv(out / "interval_table.csv", index=False)

    orion = orion_factors()
    summary = {"models_overall": ov.round(4).to_dict(), "backtest_origins": f"{MONTHS[CUTOFFS[0]]} .. {MONTHS[74]} (25 monthly origins)",
               "retrain_cutoffs": [MONTHS[c] for c in CUTOFFS], "horizon": 19,
               "reconciliation": "bottom-up (ETS top-down blending tested in backtest_reconciliation.csv)",
               "p10_p90_row_coverage_by_heldout_block": cov_blocks, "p10_p90_row_coverage_mean": float(np.mean(cov_blocks)),
               "p10_p90_coverage_holdout_fold": float(np.mean(cov_blocks)), "nominal_coverage": 0.8, "orion_shutdown": orion,
               "ensemble_gain_wape": float(ov.loc["lgb_v1", "wape"] - ov.loc["lgb", "wape"])}

    # ---------------- final ensemble + forecast
    o = T_HIST - 1
    tr = make_train(ds, o)
    log(f"final train rows {len(tr):,}")
    models_f = fit_ensemble(tr, o)
    for name, m, _ in models_f:
        m.save_model(str(out / f"lgb_final_{name}.txt"))
    fut = ds.build([o], with_target=False)
    pm = predict_ensemble(models_f, fut)
    fut["lgb"] = apply_rules(fut.assign(lgb=pm.mean(1)), ds, "lgb")
    fut["lgb_v1"] = apply_rules(fut.assign(lgb=pm[:, 0]), ds, "lgb")
    fut["pred"] = fut.lgb.values

    # ---------------- sensitivity: what if the learned stockout corrections were NOT applied to the training target?
    del tr
    Y0 = ds.Y
    ds.Y = ds.Y_alt
    tr2 = make_train(ds, o)
    m_alt, f_alt = fit_variant(tr2, VARIANTS[0], o)
    fut_alt = ds.build([o], with_target=False)
    ds.Y = Y0
    del tr2
    fut["alt_nocorr"] = apply_rules(fut.assign(lgb=m_alt.predict(fut_alt[f_alt])), ds, "lgb")
    sens = fut.assign(Family=st.Family.values[fut.series]).groupby("Family")[["lgb_v1", "alt_nocorr"]].sum()
    sens["pct_change_without_correction"] = (sens.alt_nocorr / sens.lgb_v1 - 1) * 100
    summary["sensitivity_unlisted_stockout_correction"] = {
        "total_pct_change_if_not_corrected": float((sens.alt_nocorr.sum() / sens.lgb_v1.sum() - 1) * 100),
        "by_family_pct": sens.pct_change_without_correction.round(2).to_dict()}
    log("sensitivity " + json.dumps(summary["sensitivity_unlisted_stockout_correction"]))

    keys = forecast_rows(ds, test)
    F = keys.merge(fut[["series", "target_idx", "h", "pred", "lgb", "since_last", "n_orders12", "mean12"]], on=["series", "target_idx"], how="left")
    F["Method"] = "lgb_ensemble"
    F["pred"] = F.pred.fillna(0)

    # --- launches with no history (Replaces_SKU): ramp curve + empirical spread across past launches
    cur, lo_c, hi_c, nobs = launch_curve(ds)
    summary["launch_curve_obs_per_age"] = nobs
    log("launch curve " + str(cur.round(2).to_dict()))
    nolaunch = ds.first_obs[F.series.values] >= 10_000
    F["lo_mult"], F["hi_mult"] = np.nan, np.nan
    for i in np.unique(F.series.values[nolaunch]):
        r = st.loc[i]
        old = ds.sid.get((r.Replaces, r.Region))
        L = ds.launch_idx[i]
        if old is None:
            old = ds.sid[(r.Replaces, st.Region[st.SKU_ID == r.Replaces].iloc[0])]
        lvl = np.nanmean(ds.Y[old, T_HIST - 12:T_HIST])
        m = F.series.values == i
        k = np.clip(F.target_idx.values[m] - L, 0, 18).astype(int)
        sea = ds.SEAS[i, ds.mon[F.target_idx.values[m]] - 1]
        F.loc[m, "pred"] = np.where(F.target_idx.values[m] - L >= 0, cur.reindex(k).values * lvl * sea, 0.0)
        F.loc[m, "lo_mult"], F.loc[m, "hi_mult"] = lo_c.reindex(k).values, hi_c.reindex(k).values
        F.loc[m, "Method"] = "launch_ramp_from_" + str(r.Replaces)

    # --- lifecycle / account rules
    t, s = F.target_idx.values, F.series.values
    post_eol = t > ds.eol_idx[s]
    F.loc[post_eol, "pred"] = 0
    F.loc[post_eol, "Method"] = "rule_post_EOL"
    lost = (F.n_orders12.fillna(1).values == 0) & (F.since_last.fillna(99).values >= 12) & (F.Method == "lgb_ensemble").values
    F.loc[lost, "pred"] = 0
    F.loc[lost, "Method"] = "rule_lost_account"

    # --- intervals from the unscaled forecast, then the planned-shutdown scenarios
    F["h"] = F.target_idx - o
    lo, hi = apply_intervals(F, "pred", q_all)
    lau = F.Method.str.startswith("launch").values
    lo[lau], hi[lau] = F.pred.values[lau] * F.lo_mult.values[lau], F.pred.values[lau] * F.hi_mult.values[lau]
    F["P50"], F["P10"], F["P90"] = F.pred.values, lo, hi
    F["P50_Orion_None"] = F.P50.values
    shut = ((st.Customer.values[s] == "Orion Driveline") & (st.Region.values[s] == "North America") &
            np.isin(t, [MIDX["2027-07"], MIDX["2027-08"]]))
    F["P50_Orion_Full"] = np.where(shut, F.P50 * orion["full_impact"], F.P50)
    F["P50"] = np.where(shut, F.P50 * orion["base"], F.P50)
    F["P10"] = np.where(shut, np.minimum(F.P10 * orion["full_impact"], F.P50), F.P10)   # range spans both ends
    F["P90"] = np.where(shut, np.maximum(F.P90, F.P50), F.P90)
    F.loc[shut, "Method"] += "+orion_shutdown_base"
    F["Units_Sold_Forecast"] = np.maximum(np.rint(F.P50.values), 0).astype(int)
    F["Family"], F["Customer"], F["Channel"], F["Region"] = (st.Family.values[s], st.Customer.values[s], st.Channel.values[s], st.Region.values[s])
    cols = ["Date", "SKU_ID", "Region", "Family", "Customer", "Channel", "h", "P10", "P50", "P90", "P50_Orion_Full", "P50_Orion_None",
            "Units_Sold_Forecast", "Method"]
    F[cols].to_parquet(out / "forecast.parquet", index=False)
    sub = F[["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]]
    assert len(sub) == len(test) and sub.Units_Sold_Forecast.ge(0).all() and not sub.isna().any().any()
    sub.to_csv(out / "submission.csv", index=False)
    (out / "model_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log(json.dumps(summary, indent=1, default=str))
    return F


if __name__ == "__main__":
    run()
