"""Stage 4 - forecasting engine.

Models compared in a rolling-origin backtest (19-month horizon, 4 origins, expanding window):
  B1 seasonal naive            same month last year (or last observed year for h>12)
  B2 seasonal level            trailing-12m mean x Family/Region/month seasonal index
  B3 Croston-SBA (windowed)    intermittent-demand benchmark: size x order-rate x (1 - alpha/2)
  M1 LightGBM global           direct multi-horizon, Tweedie loss, lags + cycle phase + macro + events + lifecycle
  M2 LightGBM + hierarchy      M1 reconciled to Family x Region ETS forecasts (shrinkage chosen in backtest)
Then business rules (EOL, launches via Replaces_SKU, lost accounts, planned customer shutdown) and
P10/P50/P90 from backtest error quantiles.
"""
from __future__ import annotations

import json
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config as C
from .features import (CAT_COLS, FEATURES_EXCLUDE, MIDX, MONTHS, T_ALL, T_HIST, Dataset)

warnings.filterwarnings("ignore")

FOLDS = [56, 62, 68, 74]          # origin indices -> 2023-09, 2024-03, 2024-09, 2025-03
TRAIN_STEP = 3
PARAMS = dict(objective="tweedie", tweedie_variance_power=1.05, learning_rate=0.04, num_leaves=63, min_data_in_leaf=60,
              feature_fraction=0.7, bagging_fraction=0.6, bagging_freq=1, lambda_l2=5.0, max_bin=63, num_threads=1,
              verbose=-1, seed=7)
N_TREES = 350


def wape(a, f):
    a, f = np.asarray(a, float), np.asarray(f, float)
    return float(np.abs(a - f).sum() / max(a.sum(), 1e-9))


def bias(a, f):
    a, f = np.asarray(a, float), np.asarray(f, float)
    return float((f.sum() - a.sum()) / max(a.sum(), 1e-9))


# --------------------------------------------------------------------------- baselines
def baselines(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["snaive"] = df.ly1.fillna(df.mean12).fillna(0)
    out["seasonal_level"] = (df.mean12 * df.seas_t).fillna(0)
    out["croston_sba"] = (df.pos_mean12 * (df.n_orders12 / 12.0) * 0.95).fillna(0)
    return out


# --------------------------------------------------------------------------- LightGBM
def feature_list(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in FEATURES_EXCLUDE and c != "w"]


def fit_lgb(train: pd.DataFrame, n_trees=N_TREES, params=None):
    feats = feature_list(train)
    w = train["w"].values if "w" in train.columns else None
    ds = lgb.Dataset(train[feats], label=train.y.values, weight=w, categorical_feature=[c for c in CAT_COLS if c in feats],
                     free_raw_data=True)
    m = lgb.train({**PARAMS, **(params or {})}, ds, num_boost_round=n_trees)
    return m, feats


def make_train(ds: Dataset, cutoff: int) -> pd.DataFrame:
    origins = list(range(12, cutoff, TRAIN_STEP))
    return ds.build(origins, cutoff=cutoff)


# --------------------------------------------------------------------------- hierarchy (Family x Region)
def ets_forecast(series: np.ndarray, h: int) -> np.ndarray:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    s = pd.Series(series)
    s = s[s.notna()]
    s = s.iloc[np.argmax(s.values > 0):] if (s > 0).any() else s
    try:
        if len(s) >= 30:
            m = ExponentialSmoothing(np.maximum(s.values, 1.0), trend="add", damped_trend=True, seasonal="mul",
                                     seasonal_periods=12, initialization_method="estimated").fit()
        else:
            m = ExponentialSmoothing(np.maximum(s.values, 1.0), trend="add", damped_trend=True, initialization_method="estimated").fit()
        return np.maximum(m.forecast(h), 0)
    except Exception:
        return np.repeat(s.tail(12).mean(), h)


def family_region_ets(ds: Dataset, o: int, h=C.HORIZON) -> pd.DataFrame:
    st = ds.static
    rows = []
    for (fam, reg), idx in st.groupby(["Family", "Region"]).indices.items():
        agg = np.nansum(ds.Y[idx, :o + 1], axis=0)
        started = np.where(agg > 0)[0]
        agg = agg[started[0]:] if len(started) else agg
        f = ets_forecast(agg, h)
        rows += [(fam, reg, o + k + 1, f[k]) for k in range(h)]
    return pd.DataFrame(rows, columns=["Family", "Region", "target_idx", "ets"])


def reconcile(df: pd.DataFrame, pred_col: str, ets: pd.DataFrame, ds: Dataset, w: float) -> np.ndarray:
    """Scale bottom-up forecasts so each Family x Region x month total moves a fraction w towards the ETS aggregate."""
    st = ds.static
    d = df[["series", "target_idx", pred_col]].copy()
    d["Family"] = st.Family.values[d.series.values]
    d["Region"] = st.Region.values[d.series.values]
    tot = d.groupby(["Family", "Region", "target_idx"])[pred_col].transform("sum")
    m = d.merge(ets, on=["Family", "Region", "target_idx"], how="left")
    top = m.ets.values
    f = np.where((tot.values > 0) & np.isfinite(top), (1 - w) + w * top / np.maximum(tot.values, 1e-9), 1.0)
    return d[pred_col].values * np.clip(f, 0.5, 2.0)


# --------------------------------------------------------------------------- ensemble
VARIANTS = [
    dict(name="v1", params={}, drop=[], recency=None),
    dict(name="v2", params=dict(seed=11, tweedie_variance_power=1.1, feature_fraction=0.6), drop=["trend", "mean12_prev"], recency=30.0),
    dict(name="v3", params=dict(seed=23, num_leaves=47, min_data_in_leaf=90), drop=[], recency=40.0),
]


def fit_variant(train: pd.DataFrame, v: dict, cutoff: int):
    feats = [c for c in feature_list(train) if not any(c.startswith(d) for d in v["drop"])]
    w = np.exp(-(cutoff - train.target_idx.values) / v["recency"]) if v["recency"] else None
    d = lgb.Dataset(train[feats], label=train.y.values, weight=w, categorical_feature=[c for c in CAT_COLS if c in feats],
                    free_raw_data=True)
    return lgb.train({**PARAMS, **v["params"]}, d, num_boost_round=N_TREES), feats


def fit_ensemble(train: pd.DataFrame, cutoff: int):
    return [(v["name"],) + fit_variant(train, v, cutoff) for v in VARIANTS]


def predict_ensemble(models, df: pd.DataFrame) -> np.ndarray:
    return np.column_stack([m.predict(df[f]) for _, m, f in models])


# --------------------------------------------------------------------------- backtest
CUTOFFS = [50, 56, 62, 68, 74]     # model re-trained every 6 months (data up to the cutoff only)
LAST_ORIGIN = T_HIST - 1 - 19      # 74: latest origin with a full 19-month horizon
KEEP = ["series", "target_idx", "h", "y", "y_eval", "snaive", "seasonal_level", "croston_sba", "lgb_v1", "lgb",
        "lgb_rec25", "lgb_rec50", "lgb_rec75", "zero12", "n_orders12", "due", "fold", "cutoff"]


def backtest(ds: Dataset, log=print):
    """Walk-forward: every month from 2023-03 to 2025-03 is a forecast origin (25 origins x 19 horizons).
    Each origin uses the latest model trained on data up to its cutoff (cutoff <= origin < cutoff + 6)."""
    parts, imps = [], []
    cache = C.FCST / "_cache"
    cache.mkdir(parents=True, exist_ok=True)
    for c in CUTOFFS:
        cf, ci = cache / f"bt_{c}.parquet", cache / f"imp_{c}.csv"
        if cf.exists() and ci.exists():                     # resumable: a finished retrain block is never recomputed
            parts.append(pd.read_parquet(cf))
            imps.append(pd.read_csv(ci, index_col=0).iloc[:, 0].rename(MONTHS[c]))
            log(f"cutoff {MONTHS[c]}: loaded from cache")
            continue
        blk = []
        tr = make_train(ds, c)
        models = fit_ensemble(tr, c)
        log(f"cutoff {MONTHS[c]}: train rows {len(tr):,}")
        del tr
        imps.append(pd.Series(models[0][1].feature_importance("gain"), index=models[0][2], name=MONTHS[c]))
        for o in range(c, min(c + 6, LAST_ORIGIN + 1)):
            te = ds.build([o], cutoff=T_HIST - 1)
            te = te[te.y_eval.notna()].copy()
            for k, v in baselines(te).items():
                te[k] = v
            P = predict_ensemble(models, te)
            te["lgb_v1"] = apply_rules(te.assign(lgb=P[:, 0]), ds, "lgb")
            te["lgb"] = apply_rules(te.assign(lgb=P.mean(1)), ds, "lgb")
            for w in (25, 50, 75):
                te[f"lgb_rec{w}"] = np.nan
            if o == c:   # hierarchy-reconciliation experiment at the retrain origins (ETS fits are slow)
                ets = family_region_ets(ds, o)
                for w in (25, 50, 75):
                    te[f"lgb_rec{w}"] = reconcile(te, "lgb", ets, ds, w / 100)
            te["fold"], te["cutoff"] = MONTHS[o], MONTHS[c]
            blk.append(te[KEEP])
        blk = pd.concat(blk, ignore_index=True)
        blk.to_parquet(cf, index=False)
        imps[-1].to_csv(ci)
        parts.append(blk)
    return pd.concat(parts, ignore_index=True), pd.concat(imps, axis=1)


def apply_rules(df: pd.DataFrame, ds: Dataset, col: str) -> np.ndarray:
    p = df[col].values.copy()
    s = df.series.values
    t = df.target_idx.values
    p[t > ds.eol_idx[s]] = 0
    p[t < ds.launch_idx[s]] = 0
    lost = (df.n_orders12.values == 0) & (df.since_last.fillna(99).values >= 12)
    p[lost] = 0
    return np.maximum(p, 0)


def metrics(P: pd.DataFrame, ds: Dataset, models: list[str]) -> pd.DataFrame:
    st = ds.static.reset_index(drop=True)
    P = P.copy()
    for c in ["Family", "Region", "Channel"]:
        P[c + "_n"] = st[c].values[P.series.values]
    P["h"] = P.h.astype(int)
    P["hb"] = pd.cut(P.h, [0, 3, 6, 12, 19], labels=["1-3", "4-6", "7-12", "13-19"])
    rows = []
    for target, label in (("y", "event-neutral demand"), ("y_eval", "unconstrained demand incl. events")):
        for name in models:
            for dim in [None, "Family_n", "Region_n", "Channel_n", "hb", "fold"]:
                gs = [("ALL", P)] if dim is None else list(P.groupby(dim, observed=True))
                for key, g in gs:
                    rows.append(dict(target=label, model=name, dim=dim or "overall", key=str(key), n=len(g),
                                     wape=wape(g[target], g[name]), bias=bias(g[target], g[name])))
    return pd.DataFrame(rows)


def aggregate_metrics(P: pd.DataFrame, ds: Dataset, models: list[str]) -> pd.DataFrame:
    """WAPE at SKU-Region / SKU / Family-Region / Family / Total level (hierarchy view)."""
    st = ds.static
    P = P.copy()
    P["Family"] = st.Family.values[P.series.values]
    P["Region"] = st.Region.values[P.series.values]
    P["SKU"] = st.SKU_ID.values[P.series.values]
    levels = {"SKU-Region": ["series"], "SKU": ["SKU"], "Family-Region": ["Family", "Region"], "Family": ["Family"], "Total": []}
    rows = []
    for lv, keys in levels.items():
        g = P.groupby(keys + ["target_idx", "fold"]).agg({**{"y": "sum"}, **{m: "sum" for m in models}}).reset_index()
        for m in models:
            rows.append(dict(level=lv, model=m, wape=wape(g.y, g[m]), bias=bias(g.y, g[m])))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- prediction intervals
def interval_table(P: pd.DataFrame, col: str, target="y_eval") -> pd.DataFrame:
    """Quantiles of actual/forecast by horizon bucket and forecast-size bucket, from backtest."""
    d = P[(P[col] > 0.5)].copy()
    d["hb"] = pd.cut(d.h, [0, 3, 6, 12, 19], labels=["1-3", "4-6", "7-12", "13-19"])
    d["sb"] = pd.cut(d[col], [0, 15, 40, 90, 1e9], labels=["<15", "15-40", "40-90", ">90"])
    d["ratio"] = d[target] / d[col]
    q = d.groupby(["hb", "sb"], observed=True).ratio.quantile([0.1, 0.5, 0.9]).unstack().reset_index()
    q.columns = ["hb", "sb", "q10", "q50", "q90"]
    return q


def apply_intervals(df: pd.DataFrame, col: str, q: pd.DataFrame):
    hb = pd.cut(df.h, [0, 3, 6, 12, 19], labels=["1-3", "4-6", "7-12", "13-19"])
    sb = pd.cut(df[col], [0, 15, 40, 90, 1e9], labels=["<15", "15-40", "40-90", ">90"])
    m = pd.DataFrame({"hb": hb.astype(str).values, "sb": sb.astype(str).values}).merge(
        q.assign(hb=q.hb.astype(str), sb=q.sb.astype(str)), on=["hb", "sb"], how="left")
    p = df[col].values
    lo = p * m.q10.fillna(0.5).values
    hi = p * m.q90.fillna(1.6).values
    # zero forecasts: no interval
    lo[p <= 0.5] = 0
    hi[p <= 0.5] = 0
    return np.minimum(lo, p), np.maximum(hi, p)


def coverage(P, lo, hi, target="y_eval"):
    ok = P[target].values
    sel = P.lgb.values > 0.5
    return float(((ok >= lo - 1e-9) & (ok <= hi + 1e-9))[sel].mean())
