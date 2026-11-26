"""Stage 2 - anomalies, unconstrained demand, structural breaks, master-data conflicts.

Principle: after stage 1 every remaining oddity is either
  * a DATA error that survived (treated: capped / re-estimated), or
  * a REAL event (stockout, COVID, strike, price pull-forward, one-off order ...),
    which is either modelled (features) or excluded from model training - and always explained.

Outputs (outputs/anomalies/):
  anomaly_register.parquet|csv   one row per flagged point: type, class, reason, action
  demand_panel.parquet           panel + Seasonal, Baseline, Demand (unconstrained), Demand_Model (training target)
  structural_breaks.csv          level shifts, cycle changes, customer switches, lost accounts, region ramp
  master_conflicts.csv           reference data vs transactions
  stockout_validation.json       how well the baseline recovers the known Requested_Units
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

from . import config as C

COVID = {"Asia Pacific": ("2020-02", "2020-08"), "Europe": ("2020-03", "2020-10"), "India": ("2020-04", "2020-11"),
         "Latin America": ("2020-04", "2020-11"), "North America": ("2020-04", "2020-11")}
CHIP = ("2021-03", "2022-09")
PRICE_PULL = ("2022-11", "2023-02")   # 9% rise announced 15-Nov-2022 -> pull-forward then dip
STRIKE = ("2023-10", "2023-11")        # Nexon Motor Group | Europe
REDSEA = ("2024-01", "2024-03")        # Export channel, Europe & MEA
ERP = ("2023-03", "2023-05")           # Latin America
K_WIN = 9                              # positives used for the local level


def _mper(d):
    return pd.PeriodIndex(d, freq="M")


def _between(s, a, b):
    return (s >= a) & (s <= b)


# ------------------------------------------------------------------------ event masks
def event_masks(p: pd.DataFrame, stock: pd.DataFrame) -> pd.DataFrame:
    p = p.copy()
    d = p.Date
    p["Ev_Covid"] = False
    for reg, (a, b) in COVID.items():
        p.loc[(p.Region == reg) & _between(d, a, b), "Ev_Covid"] = True
    p["Ev_Chip"] = (p.Family == "Electrical Assemblies") & _between(d, *CHIP)
    p["Ev_PricePull"] = _between(d, *PRICE_PULL)
    p["Ev_Strike"] = (p.Customer == "Nexon Motor Group") & (p.Region == "Europe") & _between(d, *STRIKE)
    p["Ev_RedSea"] = (p.Channel == "Export") & p.Region.isin(["Europe", "Middle East & Africa"]) & _between(d, *REDSEA)
    p["Ev_ERP"] = (p.Region == "Latin America") & _between(d, *ERP)
    # stockout file
    s = stock[["Date", "SKU_ID", "Region", "Requested_Units", "Carried_In_Units", "Shipped_Units",
               "Backordered_Units", "Lost_Units", "Reason"]].copy()
    s["Stockout_Listed"] = True
    p = p.merge(s, on=["Date", "SKU_ID", "Region"], how="left")
    p["Stockout_Listed"] = p.Stockout_Listed.fillna(False).astype(bool)
    # month after a back-order: units shipped include carried-in units
    nxt = s[s.Backordered_Units > 0][["Date", "SKU_ID", "Region", "Backordered_Units"]].copy()
    nxt["Date"] = _mper(nxt.Date).__add__(1).strftime("%Y-%m")
    nxt = nxt.rename(columns={"Backordered_Units": "CarryIn_Est"})
    p = p.merge(nxt, on=["Date", "SKU_ID", "Region"], how="left")
    p["CarryIn_Est"] = p.CarryIn_Est.fillna(0)
    p.loc[p.Carried_In_Units.notna(), "CarryIn_Est"] = p.Carried_In_Units
    return p


# ------------------------------------------------------------------------ seasonality
def seasonal_index(p: pd.DataFrame, excl: pd.Series) -> pd.DataFrame:
    """Multiplicative Family x Region x month index from STL on log aggregate (event months interpolated)."""
    rows = []
    q = p.assign(Y=p.Units.where(~excl))
    agg = q.groupby(["Family", "Region", "Date"]).Y.sum(min_count=1).unstack("Date")
    for (fam, reg), s in agg.iterrows():
        s = s.dropna() if reg == "Middle East & Africa" else s
        s = s[s.index >= "2022-01"] if reg == "Middle East & Africa" else s
        if s.isna().all():
            continue
        s = np.log(s.replace(0, np.nan)).interpolate(limit_direction="both")
        res = STL(s.values, period=12, robust=True, seasonal=13).fit()
        sea = pd.Series(res.seasonal, index=s.index)
        mon = sea.groupby(sea.index.str[5:].astype(int)).mean()
        mon -= mon.mean()
        for m, v in mon.items():
            rows.append((fam, reg, m, float(np.exp(v))))
    return pd.DataFrame(rows, columns=["Family", "Region", "Month", "Seasonal"])


# ------------------------------------------------------------------------ per-series baseline
def _series_baseline(y, s, ok, k=K_WIN):
    """Local level of de-seasonalised positive, trusted observations (rolling median of k nearest)."""
    n = len(y)
    adj = np.where(y > 0, y / s, np.nan)
    use = ok & np.isfinite(adj)
    idx = np.flatnonzero(use)
    lvl = np.full(n, np.nan)
    if len(idx) == 0:
        return lvl
    vals = adj[idx]
    pos = np.searchsorted(idx, np.arange(n))
    for t in range(n):
        lo = max(0, min(pos[t] - k // 2, len(idx) - k))
        hi = min(len(idx), lo + k)
        lvl[t] = np.median(vals[lo:hi])
    return lvl


def detect(p: pd.DataFrame, seas: pd.DataFrame):
    p = p.merge(seas, left_on=["Family", "Region", p.Date.str[5:].astype(int)], right_on=["Family", "Region", "Month"],
                how="left").drop(columns=["Month"])
    p["Seasonal"] = p.Seasonal.fillna(1.0)
    p["Units"] = p.Units.astype(float)
    p = p.sort_values(["SKU_ID", "Region", "Date"]).reset_index(drop=True)
    p["Known_Event"] = p.Ev_Covid | p.Ev_Chip | p.Ev_PricePull | p.Ev_Strike | p.Ev_RedSea | p.Stockout_Listed | \
        (p.CarryIn_Est > 0)
    base = np.full(len(p), np.nan)
    z = np.full(len(p), np.nan)
    unexp0 = np.zeros(len(p), bool)
    sigma_s = np.full(len(p), np.nan)
    grp = p.groupby(["SKU_ID", "Region"], sort=False).indices
    for _, ix in grp.items():
        y = p.Units.values[ix]
        s = p.Seasonal.values[ix]
        ok = ~p.Known_Event.values[ix] & ~np.isnan(y)
        for it in range(2):  # 2nd pass excludes first-pass spikes
            lv = _series_baseline(y, s, ok)
            if np.isnan(lv).all():
                break
            res = np.log(np.where(y > 0, y / s / lv, np.nan))
            r_ok = res[ok & np.isfinite(res)]
            sig = max(1.4826 * np.median(np.abs(r_ok - np.median(r_ok))), 0.12) if len(r_ok) > 5 else 0.3
            zz = res / sig
            ok = ok & ~(np.abs(np.nan_to_num(zz)) > 4)
        base[ix] = lv * s
        z[ix] = zz
        sigma_s[ix] = sig
        # unexpected zero: series almost always orders (monthly cycle) around the point but this month is 0
        yz = (y == 0).astype(float)
        yn = ~np.isnan(y)
        for t in np.flatnonzero(yz == 1):
            lo, hi = max(0, t - 6), min(len(y), t + 7)
            w = [j for j in range(lo, hi) if j != t and yn[j]]
            if len(w) >= 8 and np.mean(y[w] > 0) >= 0.9:
                unexp0[ix[t]] = True
    p["Baseline"], p["Z"], p["Sigma"], p["Unexpected_Zero"] = base, z, sigma_s, unexp0
    p["Ratio"] = p.Units / p.Baseline
    return p


# ------------------------------------------------------------------------ classify
def infer_unlisted(p: pd.DataFrame):
    """Estimate true demand for chip-window rows missing from inventory_stockouts.csv.

    Evidence: shipped/baseline for UNLISTED rows in the window (median ~0.62) matches LISTED rows (~0.61) and differs
    from normal months (~0.97), so unlisted rows are constrained too. The listed rows give ground truth (Requested_Units),
    so a small model learns Requested from shipped, baseline, neighbours and season; 5-fold CV measures its error.
    """
    import lightgbm as lgb
    from sklearn.model_selection import KFold

    p = p.copy()
    p["_ratio"] = p.Units / p.Baseline
    g = p.groupby(["SKU_ID", "Region"], sort=False)._ratio
    p["_prev"], p["_next"] = g.shift(1), g.shift(-1)

    def X(d):
        return pd.DataFrame({"u": d.Units, "b": d.Baseline, "r": d._ratio, "pr": d._prev, "nx": d._next, "s": d.Seasonal,
                             "m": d.Date.str[5:].astype(float), "t": pd.PeriodIndex(d.Date, freq="M").asi8.astype(float)})

    par = dict(n_estimators=250, learning_rate=0.04, num_leaves=15, min_child_samples=20, objective="tweedie",
               tweedie_variance_power=1.05, verbose=-1, n_jobs=1)
    L = p[p.Ev_Chip & p.Stockout_Listed & (p.Requested_Units > 0) & p.Baseline.notna() & p.Units.notna()]
    cv = np.zeros(len(L))
    XL, yL = X(L), L.Requested_Units.values
    for tr, te in KFold(5, shuffle=True, random_state=1).split(XL):
        cv[te] = lgb.LGBMRegressor(**par).fit(XL.iloc[tr], yL[tr]).predict(XL.iloc[te])
    w = lambda a, b: float(np.abs(a - b).sum() / a.sum())
    val = {"estimator_cv_n": int(len(L)), "estimator_cv_wape": w(yL, cv), "estimator_cv_bias": float((cv.sum() - yL.sum()) / yL.sum()),
           "baseline_only_wape": w(yL, L.Baseline.values), "baseline_only_bias": float((L.Baseline.sum() - yL.sum()) / yL.sum()),
           "shipped_as_demand_wape": w(yL, L.Units.values)}
    m = lgb.LGBMRegressor(**par).fit(XL, yL)
    U = p[p.Ev_Chip & ~p.Stockout_Listed & p.Baseline.notna() & p.Units.notna()]
    est = pd.Series(np.nan, index=p.index)
    est[U.index] = np.maximum(m.predict(X(U)), U.Units.values)
    p["Est_Demand"] = est
    val["unlisted_rows_estimated"] = int(len(U))
    val["unlisted_median_ratio"] = float(U._ratio.median())
    val["listed_median_ratio"] = float(L.Units.div(L.Baseline).median())
    return p.drop(columns=["_ratio", "_prev", "_next"]), val


def classify(p: pd.DataFrame):
    """Assign type/class/reason/action in priority order and derive treated demand."""
    for c in ["Flag_Units_Missing_Raw", "Region_Inferred", "Price_Was_Fixed", "Flag_Post_EOL", "Flag_Pre_Launch", "Row_Missing"]:
        p[c] = p[c].fillna(False).astype(bool)
    p["Units_Fix"] = p.Units_Fix.fillna("")
    n = len(p)
    typ = np.array([""] * n, dtype=object)
    cls = np.array([""] * n, dtype=object)
    why = np.array([""] * n, dtype=object)
    act = np.array([""] * n, dtype=object)
    dem = p.Units.values.copy()
    dmod = p.Units.values.copy()
    exp = p.Baseline.values
    free = np.ones(n, bool)

    def put(mask, t, c, w, a, demand=None, model=None):
        m = mask & free
        typ[m], cls[m], act[m] = t, c, a
        why[m] = w[m] if hasattr(w, '__len__') and not isinstance(w, str) else w
        if demand is not None:
            dem[m] = demand[m] if hasattr(demand, "__len__") else demand
        if model is not None:
            dmod[m] = model[m] if hasattr(model, "__len__") else model
        free[m] = False

    U = p.Units.values
    req = p.Requested_Units.values
    # --- 1. stockouts from the file: true demand = Requested_Units
    m = p.Stockout_Listed.values
    put(m, "stockout_listed", "real_event_supply", "Shipped below requested (inventory_stockouts.csv): " + p.Reason.fillna("").values,
        "Demand := Requested_Units (unconstrained)", demand=req, model=req)
    # --- 2. month after back-order: units include carried-in units
    m = (p.CarryIn_Est.values > 0) & ~p.Stockout_Listed.values
    put(m, "backorder_catchup", "real_event_supply", "Shipment inflated by units back-ordered last month",
        "Demand := Units - carried-in", demand=np.maximum(U - p.CarryIn_Est.values, 0), model=np.maximum(U - p.CarryIn_Est.values, 0))
    # --- 3. chip-shortage window, unlisted rows (file is incomplete): infer from baseline
    est = p.Est_Demand.values if "Est_Demand" in p.columns else np.full(n, np.nan)
    m = p.Ev_Chip.values & ~np.isnan(est) & (est > U * 1.02)
    put(m, "stockout_inferred", "real_event_supply", "EV-019 semiconductor allocation; row missing from stockout file, demand estimated by a model trained on the listed rows",
        "Demand := learned estimate (CV WAPE ~0.12 on listed rows)", demand=est, model=est)
    # --- 4. generic unlisted dip with rebound next month (catch-up)
    r = p.Ratio.values
    nxt_r = pd.Series(r).groupby([p.SKU_ID.values, p.Region.values]).shift(-1).values
    m = (p.Z.values < -3.5) & (nxt_r > 1.25) & p.Known_Event.eq(False).values
    put(m, "stockout_inferred", "real_event_supply", "Isolated drop followed by rebound (typical back-order catch-up), not in stockout file",
        "Demand := baseline", demand=exp, model=exp)
    # --- 5. customer strike
    put(p.Ev_Strike.values, "customer_event", "real_event_customer", "EV-038 labour strike at Nexon Motor Group Europe plants (-75% orders)",
        "Kept in history; excluded from training (non-recurring) - target := baseline", model=exp)
    # --- 6. COVID
    put(p.Ev_Covid.values & (r < 0.9), "covid_disruption", "real_event_macro", "EV-009..013 COVID-19 lockdown / recovery window",
        "Kept in history; excluded from training (non-recurring) - target := baseline", model=exp)
    # --- 7. Red Sea
    put(p.Ev_RedSea.values & ((r < 0.85) | (r > 1.2)), "logistics_delay", "real_event_logistics",
        "EV-039 Red Sea disruption delays export shipments (timing shift)", "Excluded from training - target := baseline", model=exp)
    # --- 8. price pull-forward (modelled with price features, not excluded)
    pre = p.Date.isin(["2022-11", "2022-12"]).values & (r > 1.15)
    post = p.Date.isin(["2023-01", "2023-02"]).values & (r < 0.9)
    put(pre, "early_buying", "real_event_pricing", "Customers buy ahead of the ~9% price rise effective Jan-2023 (EV-030/031)",
        "Kept as real demand; modelled via price-rise-ahead feature")
    put(post, "post_price_dip", "real_event_pricing", "Demand borrowed from pre-buying after the 9% rise",
        "Kept as real demand; modelled via price-rise feature")
    # --- 9. ERP migration
    put(p.Ev_ERP.values & ((p.Z.values < -3) | p.Row_Missing.values), "erp_migration", "data_error_system",
        "EV-033 LatAm ERP migration: transactions not migrated", "Re-estimated from baseline", demand=exp, model=exp)
    # --- 10. residual statistical outliers
    zz = p.Z.values
    put((zz > 4) & (r > 2.0), "one_off_order", "real_event_one_off", "Isolated order > 2x seasonal baseline, no event explains it",
        "Kept in history; excluded from training - target := baseline", model=exp)
    put((zz < -4) & (r < 0.4) & (U > 0), "unexplained_drop", "unknown", "Large drop vs baseline with no known cause",
        "Kept as real demand (rare tail of normal noise); flagged for planner review")
    put(p.Unexpected_Zero.values, "unexpected_zero", "unknown", "Zero in a series that orders every month (no listed stockout)",
        "Kept as real 'no order' month; flagged for planner review")
    put(p.Row_Missing.values & p.Ev_ERP.eq(False).values, "missing_row", "data_error_missing", "Row absent from ERP extract (missing is not zero)",
        "Imputed from baseline", demand=exp, model=exp)
    put(p.Flag_Units_Missing_Raw.values & p.Units_Fix.eq("").values & p.Units.isna().values, "missing_value", "data_error_missing",
        "Units blank in source and not recoverable from revenue", "Imputed from baseline", demand=exp, model=exp)
    p["Anom_Type"], p["Anom_Class"], p["Anom_Reason"], p["Anom_Action"] = typ, cls, why, act
    p["Demand"] = np.where(np.isnan(dem), exp, dem)
    p["Demand_Model"] = np.where(np.isnan(dmod), exp, dmod)
    # leading months of a not-yet-ramped series may have no baseline: fall back to observed
    p["Demand"] = p.Demand.fillna(p.Units)
    p["Demand_Model"] = p.Demand_Model.fillna(p.Units).fillna(0)
    p["Demand"] = p.Demand.fillna(0)
    p["Stockout_Gap"] = (p.Demand - p.Units.fillna(0)).clip(lower=0)
    # data-quality items that stage 1 already repaired are logged too
    fixed = p.Units_Fix.ne("") | p.Region_Inferred.fillna(False)
    p["Stage1_Fix"] = fixed
    return p


# ------------------------------------------------------------------------ structural breaks
def structural_breaks(p: pd.DataFrame, master: pd.DataFrame) -> pd.DataFrame:
    out = []
    p = p.copy()
    p["adj"] = np.where(p.Demand_Model > 0, p.Demand_Model / p.Seasonal, np.nan)
    for (s, reg), g in p.groupby(["SKU_ID", "Region"], sort=False):
        g = g.sort_values("Date")
        dates = g.Date.values
        y = g.Demand_Model.values
        n = len(y)
        # (a) lost account: orders stop >=12 months before end of history
        lastpos = np.flatnonzero(y > 0)
        if len(lastpos) and n - 1 - lastpos[-1] >= 12 and pd.isna(master.set_index("SKU_ID").EOL_Date.get(s)):
            out.append((s, reg, dates[lastpos[-1] + 1], "lost_account", f"No orders since {dates[lastpos[-1]]}",
                        "Forecast zero; flag to sales/account team"))
        # (b) customer switch
        c = g.Customer.values
        ch = np.flatnonzero(c[1:] != c[:-1]) + 1
        for i in ch:
            pre, post = g.adj.values[max(0, i - 12):i], g.adj.values[i:i + 12]
            ratio = np.nanmedian(post) / np.nanmedian(pre) if np.isfinite(pre).any() and np.isfinite(post).any() else np.nan
            out.append((s, reg, dates[i], "customer_switch", f"{c[i - 1]} -> {c[i]}; level x{ratio:.2f}",
                        "Use post-switch level only"))
        # (c) level shift via best split (post/pre median ratio, >=18 obs each side)
        a = g.adj.values
        ok = np.isfinite(a)
        if ok.sum() >= 48:
            best = (0, None)
            la = np.log(a)
            for i in range(18, n - 12):
                l, r_ = la[:i][ok[:i]], la[i:][ok[i:]]
                if len(l) < 18 or len(r_) < 12:
                    continue
                d = np.median(r_) - np.median(l)
                sd = max(1.4826 * np.median(np.abs(np.concatenate([l - np.median(l), r_ - np.median(r_)]))), 0.1)
                t = abs(d) / (sd * np.sqrt(1 / len(l) + 1 / len(r_)))
                if t > best[0] and abs(d) > 0.18:
                    best = (t, i, d)
            if best[1] is not None and best[0] > 8 and not any(o[0] == s and o[1] == reg and o[3] == "customer_switch" for o in out):
                out.append((s, reg, dates[best[1]], "level_shift", f"Median level x{np.exp(best[2]):.2f} (t={best[0]:.0f})",
                            "Train on post-break level"))
        # (d) ordering-cycle change: share of order months in first vs last 24 months
        yy = np.where(np.isnan(y), 0, y)
        if n >= 60:
            z0 = np.mean(yy[:24] == 0)
            z1 = np.mean(yy[-24:] == 0)
            if abs(z0 - z1) > 0.25:
                # month of change: first 12-mo window whose order share is closer to the recent one
                share = pd.Series(yy > 0).rolling(12).mean().values
                tgt = (1 - z1)
                idx = np.flatnonzero(np.abs(share - tgt) < 0.1)
                when = dates[idx[0]] if len(idx) else dates[-12]
                out.append((s, reg, when, "cycle_change", f"Order frequency {1 - z0:.0%} -> {1 - z1:.0%} of months",
                            "Use recent cycle for order-month phase"))
    br = pd.DataFrame(out, columns=["SKU_ID", "Region", "Date", "Break_Type", "Detail", "Action"])
    # region ramp (market entry)
    out2 = [("ALL", "Middle East & Africa", "2022-01", "region_launch", "EV-024 MEA region opened; volumes ramp for ~2 years",
             "Level estimated from trailing history only")]
    return pd.concat([br, pd.DataFrame(out2, columns=br.columns)], ignore_index=True)


def master_conflicts(p: pd.DataFrame, master: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pos = p[p.Units > 0]
    first, last = pos.groupby("SKU_ID").Date.min(), pos.groupby("SKU_ID").Date.max()
    m = master.set_index("SKU_ID")
    for s, r in m.iterrows():
        if s in first.index and first[s] < r.Launch_Date and r.Launch_Date > C.HIST_START:
            rows.append((s, "sales_before_launch", f"Master Launch_Date {r.Launch_Date}, first sale {first[s]}",
                         "Master launch date treated as stale; transactions trusted"))
        if isinstance(r.EOL_Date, str) and s in last.index and last[s] > r.EOL_Date:
            rows.append((s, "sales_after_eol", f"EOL {r.EOL_Date}, last sale {last[s]}", "Treat EOL as slipped"))
        if r.Lifecycle_Status == "Active" and s in last.index and last[s] < "2025-10" and s in set(test.SKU_ID):
            rows.append((s, "active_but_silent", f"Status Active, last sale {last[s]}", "Forecast low / check with product mgmt"))
        if r.Lifecycle_Status == "Discontinued" and s in set(test.SKU_ID):
            rows.append((s, "discontinued_in_test", "Discontinued but present in test.csv", "Forecast 0"))
    # transaction customers/regions vs test
    return pd.DataFrame(rows, columns=["SKU_ID", "Conflict", "Detail", "Resolution"])


def run(clean_dir=C.CLEAN, out_dir=C.ANOM, verbose=True):
    out_dir.mkdir(parents=True, exist_ok=True)
    p = pd.read_parquet(clean_dir / "panel.parquet")
    stock = pd.read_parquet(clean_dir / "stockouts_clean.parquet")
    master = pd.read_parquet(clean_dir / "sku_master.parquet")
    test = pd.read_parquet(clean_dir / "test.parquet")
    p = event_masks(p, stock)
    excl = p.Ev_Covid | p.Ev_Chip | p.Ev_PricePull | p.Ev_Strike | p.Ev_RedSea | p.Stockout_Listed | (p.CarryIn_Est > 0)
    seas = seasonal_index(p.assign(Units=p.Units.astype(float)), excl)
    p = detect(p, seas)
    p, est_val = infer_unlisted(p)
    p = classify(p)
    # validation of the baseline against ground-truth requested units (listed stockouts)
    v = p[p.Stockout_Listed & p.Baseline.notna() & (p.Requested_Units > 0)]
    val = {"n": int(len(v)),
           "baseline_vs_requested_wape": float((v.Baseline - v.Requested_Units).abs().sum() / v.Requested_Units.sum()),
           "baseline_vs_requested_bias": float((v.Baseline.sum() - v.Requested_Units.sum()) / v.Requested_Units.sum()),
           "shipped_fill_rate": float(v.Units.sum() / v.Requested_Units.sum())}
    val.update(est_val)
    (out_dir / "stockout_validation.json").write_text(json.dumps(val, indent=2))
    # register
    reg = p[p.Anom_Type != ""][["Date", "SKU_ID", "Region", "Family", "Customer", "Channel", "Units_Raw", "Units", "Baseline",
                               "Requested_Units", "Demand", "Anom_Type", "Anom_Class", "Anom_Reason", "Anom_Action", "Z"]].copy()
    fixes = p[p.Stage1_Fix][["Date", "SKU_ID", "Region", "Family", "Customer", "Channel", "Units_Raw", "Units", "Baseline", "Units_Fix"]].copy()
    fixes["Anom_Type"] = np.where(fixes.Units_Fix == "", "region_inferred", "data_error_" + fixes.Units_Fix)
    fixes["Anom_Class"] = "data_error_fixed"
    fixes["Anom_Reason"] = "Stage-1 cleaning repaired a corrupted value (see data-quality report)"
    fixes["Anom_Action"] = "Value corrected; no impact on modelling"
    fixes["Demand"] = fixes.Units
    reg = pd.concat([reg, fixes.drop(columns=["Units_Fix"])], ignore_index=True)
    reg.to_parquet(out_dir / "anomaly_register.parquet", index=False)
    reg.to_csv(out_dir / "anomaly_register.csv", index=False)
    cols = [c for c in p.columns if c not in ("Z",)]
    p.to_parquet(out_dir / "demand_panel.parquet", index=False)
    br = structural_breaks(p, master)
    br.to_csv(out_dir / "structural_breaks.csv", index=False)
    mc = master_conflicts(p, master, test)
    mc.to_csv(out_dir / "master_conflicts.csv", index=False)
    seas.to_parquet(out_dir / "seasonal_index.parquet", index=False)
    if verbose:
        print(json.dumps(val, indent=1))
        print(reg.groupby(["Anom_Class", "Anom_Type"]).size())
        print(br.Break_Type.value_counts())
        print(mc.Conflict.value_counts())
    return p


if __name__ == "__main__":
    run()
