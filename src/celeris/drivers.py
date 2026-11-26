"""Stage 3b - demand drivers: which indicator leads which family, at what lag, and is it stable?

Method: YoY log growth of (event-neutral) demand per Family / Powertrain group vs 12-month change of each
indicator, cross-correlated at lags 0..12 (indicator leading). Stability = same statistic in rolling
36-month windows and in two eras (2019-2022 vs 2023-2026). EV shift = ICE vs EV vs Universal SKUs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .features import MACRO_COLS, MIDX, MONTHS, T_HIST, Dataset, macro_matrix

LAGS = list(range(0, 13))


def _growth(series: np.ndarray) -> pd.Series:
    s = pd.Series(series[:T_HIST], index=MONTHS[:T_HIST])
    s = s.where(s > 0)
    return np.log(s / s.shift(12))


def _ind(ds: Dataset) -> pd.DataFrame:
    m = pd.DataFrame(ds.MAC, index=MONTHS, columns=MACRO_COLS)
    out = m.diff(12)
    out["Auto_Production_YoY_Pct"] = m["Auto_Production_YoY_Pct"]
    return out


def lag_corr(g: pd.Series, x: pd.DataFrame, lo="2020-01", hi=C.HIST_END, lags=LAGS) -> pd.DataFrame:
    rows = {}
    for c in x.columns:
        rows[c] = [g.loc[lo:hi].corr(x[c].shift(L).loc[lo:hi]) for L in lags]
    return pd.DataFrame(rows, index=lags)


def run(ds: Dataset, out_dir=C.OUT / "drivers"):
    out_dir.mkdir(parents=True, exist_ok=True)
    x = _ind(ds)
    st = ds.static
    groups = {f: np.nansum(ds.Y[(st.Family == f).values], axis=0) for f in sorted(st.Family.unique())}
    groups["ALL"] = np.nansum(ds.Y, axis=0)
    for pt in ["ICE", "EV", "Universal"]:
        groups[f"PT:{pt}"] = np.nansum(ds.Y[(st.Powertrain == pt).values], axis=0)
    full, best, stab = [], [], []
    for name, arr in groups.items():
        g = _growth(arr)
        # exclude the pandemic / chip shock window where YoY is dominated by one-off dynamics
        g = g.where(~g.index.to_series().between("2020-02", "2021-06"))
        lc = lag_corr(g, x, lo="2019-01")
        for c in lc.columns:
            for L, v in lc[c].items():
                full.append((name, c, L, v))
            L = int(lc[c].abs().idxmax())
            # stability: correlation at that lag in each era / rolling 36m
            e1 = g.loc["2019-01":"2022-12"].corr(x[c].shift(L).loc["2019-01":"2022-12"])
            e2 = g.loc["2023-01":C.HIST_END].corr(x[c].shift(L).loc["2023-01":C.HIST_END])
            bl = {}
            for era, (a, b) in {"2019-2022": ("2019-01", "2022-12"), "2023-2026": ("2023-01", C.HIST_END)}.items():
                lce = lag_corr(g, x[[c]], lo=a, hi=b)
                bl[era] = int(lce[c].abs().idxmax())
            best.append((name, c, L, lc[c].loc[L], e1, e2, bl["2019-2022"], bl["2023-2026"]))
    full = pd.DataFrame(full, columns=["Group", "Indicator", "Lag", "Corr"])
    best = pd.DataFrame(best, columns=["Group", "Indicator", "Best_Lag", "Corr_at_Best", "Corr_2019_22", "Corr_2023_26",
                                       "Best_Lag_2019_22", "Best_Lag_2023_26"])
    best["Lag_Shift"] = best.Best_Lag_2023_26 - best.Best_Lag_2019_22
    best["Stable"] = (best.Lag_Shift.abs() <= 2) & (np.sign(best.Corr_2019_22) == np.sign(best.Corr_2023_26))
    # rolling 36m correlation of ALL-demand growth with each indicator at its overall best lag
    g_all = _growth(groups["ALL"]).where(lambda s: ~s.index.to_series().between("2020-02", "2021-06"))
    roll = {}
    for c in x.columns:
        L = int(best[(best.Group == "ALL") & (best.Indicator == c)].Best_Lag.iloc[0])
        roll[c] = g_all.rolling(36, min_periods=24).corr(x[c].shift(L))
    roll = pd.DataFrame(roll)
    full.to_csv(out_dir / "lag_corr_full.csv", index=False)
    best.to_csv(out_dir / "lead_lag_summary.csv", index=False)
    roll.to_csv(out_dir / "rolling_corr_36m.csv")
    # EV mix over time
    mix = pd.DataFrame({k: groups[k] for k in ["PT:ICE", "PT:EV", "PT:Universal"]}, index=MONTHS)[:T_HIST]
    mix.to_csv(out_dir / "powertrain_mix.csv")
    return best, full, roll
