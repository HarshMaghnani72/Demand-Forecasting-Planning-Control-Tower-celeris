"""Stage 3 - feature engineering on a dense [series x month] matrix.

Design: *direct multi-horizon* model. One training row = (series, forecast origin o, horizon h).
Every feature uses only information available at origin o, except calendar/event/macro values for the
target month, which are known in advance (macro_indicators.csv covers the forecast window).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import config as C

MONTHS = pd.period_range(C.HIST_START, C.FCST_END, freq="M").strftime("%Y-%m").tolist()
T_HIST = MONTHS.index(C.HIST_END) + 1          # 94 months of history
T_ALL = len(MONTHS)                            # 113
MIDX = {m: i for i, m in enumerate(MONTHS)}
MACRO_COLS = ["ISM_Manufacturing_PMI", "Auto_Production_YoY_Pct", "Vehicle_Inventory_Days", "Raw_Material_Cost_Index",
              "New_Vehicle_Orders_Index", "Industrial_Util_Rate_Pct", "Fuel_Price_Index", "EV_Adoption_Index"]
CAT_COLS = ["Family", "Region", "Channel", "Customer", "Powertrain", "Size_Class"]


# --------------------------------------------------------------------------- calendar / events
def price_rises(events: pd.DataFrame) -> dict[int, float]:
    out = {}
    for _, r in events[(events.Event_Type == "Price Change") & (events.Scope_Type == "Global")].iterrows():
        m = re.search(r"about ([\d.]+)%", r.Description)
        if m and "surcharge" not in r.Description.lower():
            out[int(r.Start_Date[:4])] = float(m.group(1))
    return out


def holiday_days(events: pd.DataFrame) -> np.ndarray:
    """[region, month] -> days of holiday / shutdown (LNY, Ramadan, summer retooling, plant shutdowns)."""
    H = np.zeros((len(C.REGIONS), T_ALL))
    ev = events[events.Event_Type == "Holiday"]
    for _, r in ev.iterrows():
        ri = C.REGIONS.index(r.Scope_Value)
        a = pd.Timestamp(r.Start_Date)
        b = pd.Timestamp(r.End_Date) if isinstance(r.End_Date, str) else a
        if len(r.Start_Date) == 7:                    # whole month events (summer retooling)
            b = a + pd.offsets.MonthEnd(0)
        for d in pd.date_range(a, b):
            k = d.strftime("%Y-%m")
            if k in MIDX:
                H[ri, MIDX[k]] += 1
    return H


def macro_matrix(macro: pd.DataFrame) -> np.ndarray:
    m = macro.set_index("Date").reindex(MONTHS)[MACRO_COLS].interpolate(limit_direction="both")
    return m.values.astype(float)


# --------------------------------------------------------------------------- dataset
class Dataset:
    """Dense matrices + static attributes for every series that appears in train or test."""

    def __init__(self, panel: pd.DataFrame, test: pd.DataFrame, master: pd.DataFrame, macro: pd.DataFrame,
                 events: pd.DataFrame, seasonal: pd.DataFrame):
        self.master = master.set_index("SKU_ID")
        keys = pd.concat([panel[["SKU_ID", "Region"]], test[["SKU_ID", "Region"]]]).drop_duplicates()
        keys = keys.sort_values(["SKU_ID", "Region"]).reset_index(drop=True)
        self.keys = keys
        S = len(keys)
        self.sid = {(a, b): i for i, (a, b) in enumerate(zip(keys.SKU_ID, keys.Region))}
        self.Y = np.full((S, T_ALL), np.nan)    # training target (events/errors neutralised)
        self.D = np.full((S, T_ALL), np.nan)    # unconstrained demand (for evaluation)
        self.U = np.full((S, T_ALL), np.nan)    # shipped units
        ii = panel.set_index(["SKU_ID", "Region"]).index.map(self.sid).values
        jj = panel.Date.map(MIDX).values
        self.Y[ii, jj] = panel.Demand_Model.astype(float).values
        self.D[ii, jj] = panel.Demand.astype(float).values
        self.U[ii, jj] = panel.Units.astype(float).values
        alt = panel.Demand_Model.astype(float).where(panel.Anom_Type != "stockout_inferred", panel.Units.astype(float))
        self.Y_alt = np.full((S, T_ALL), np.nan)
        self.Y_alt[ii, jj] = alt.fillna(panel.Demand_Model.astype(float)).values
        self.zeroed = ~np.isnan(self.Y)
        # static attributes (customer/channel: latest value; test.csv is authoritative for the forecast window)
        last = panel.sort_values("Date").groupby(["SKU_ID", "Region"]).agg(Customer=("Customer", "last"), Channel=("Channel", "last"),
                                                                           Family=("Family", "last"))
        tl = test.sort_values("Date").groupby(["SKU_ID", "Region"]).agg(Customer=("Customer_Name", "last"),
                                                                        Channel=("Sales_Channel", "last"),
                                                                        Family=("Product_Family", "last"))
        st = tl.combine_first(last).reindex(pd.MultiIndex.from_frame(keys))
        st = st.reset_index(drop=True)
        self.static = pd.concat([keys, st], axis=1)
        self.static["Powertrain"] = self.static.SKU_ID.map(self.master.Powertrain_Application)
        self.static["Size_Class"] = self.static.SKU_ID.map(self.master.Size_Class)
        self.static["Launch"] = self.static.SKU_ID.map(self.master.Launch_Date)
        self.static["EOL"] = self.static.SKU_ID.map(self.master.EOL_Date)
        self.static["Replaces"] = self.static.SKU_ID.map(self.master.Replaces_SKU)
        self.launch_idx = self.static.Launch.map(lambda x: MIDX.get(x, -999)).values
        self.eol_idx = self.static.EOL.map(lambda x: MIDX.get(x, 10_000) if isinstance(x, str) else 10_000).values
        self.region_idx = self.static.Region.map(C.REGIONS.index).values
        self.cat = {c: pd.Categorical(self.static[c]).codes.astype(np.int16) for c in CAT_COLS}
        self.cat_levels = {c: list(pd.Categorical(self.static[c]).categories) for c in CAT_COLS}
        # seasonal index lookup [series, month-of-year]
        sidx = seasonal.set_index(["Family", "Region", "Month"]).Seasonal
        self.SEAS = np.ones((S, 12))
        for i, (f, r) in enumerate(zip(self.static.Family, self.static.Region)):
            for m in range(1, 13):
                self.SEAS[i, m - 1] = sidx.get((f, r, m), 1.0)
        self.MAC = macro_matrix(macro)
        self.HOL = holiday_days(events)
        self.RISE = price_rises(events)
        self.mon = np.array([int(m[5:]) for m in MONTHS])
        self.yr = np.array([int(m[:4]) for m in MONTHS])
        # series with an observed start: first non-NaN index (before it, NaN = "not yet selling")
        self.first_obs = np.where(np.isnan(self.Y).all(1), 10_000, np.argmax(~np.isnan(self.Y), axis=1))

    # ---------------------------------------------------------------- origin-level features
    def origin_block(self, o: int) -> dict[str, np.ndarray]:
        Y = self.Y
        S = Y.shape[0]
        f: dict[str, np.ndarray] = {}
        win = lambda k: Y[:, max(0, o - k + 1):o + 1]
        for k in range(1, 13):
            f[f"lag{k}"] = Y[:, o - k + 1] if o - k + 1 >= 0 else np.full(S, np.nan)
        with np.errstate(all="ignore"):
            for k in (3, 6, 12, 24):
                w = win(k)
                f[f"mean{k}"] = np.nanmean(w, 1)
                f[f"zero{k}"] = np.sum(w == 0, 1) / np.maximum(np.sum(~np.isnan(w), 1), 1)
            w12 = win(12)
            f["std12"] = np.nanstd(w12, 1)
            f["max12"] = np.nanmax(w12, 1)
            wp = np.where(w12 > 0, w12, np.nan)
            f["pos_mean12"] = np.nanmean(wp, 1)
            f["pos_med12"] = np.nanmedian(wp, 1)
            f["n_orders12"] = np.sum(w12 > 0, 1).astype(float)
            w24 = win(24)
            f["n_orders24"] = np.sum(w24 > 0, 1).astype(float)
            f["mean12_prev"] = np.nanmean(Y[:, max(0, o - 23):max(0, o - 11)], 1) if o >= 12 else np.full(S, np.nan)
            f["trend12"] = f["mean12"] / (f["mean12_prev"] + 1e-3)
            f["trend6_12"] = f["mean6"] / (f["mean12"] + 1e-3)
        # months since last order, last order size, cycle length & next-due phase
        since = np.full(S, np.nan)
        lastsz = np.full(S, np.nan)
        cyc = np.full(S, np.nan)
        for i in range(S):
            seg = Y[i, max(0, o - 35):o + 1]
            pos = np.flatnonzero(np.nan_to_num(seg) > 0)
            if len(pos):
                since[i] = len(seg) - 1 - pos[-1]
                lastsz[i] = seg[pos[-1]]
                rec = pos[pos >= len(seg) - 18]
                if len(rec) >= 3:
                    cyc[i] = np.median(np.diff(rec))
                elif len(rec) == 2:
                    cyc[i] = rec[1] - rec[0]
        f["since_last"], f["last_order"], f["cycle"] = since, lastsz, cyc
        f["age"] = np.where(self.first_obs <= o, o - self.first_obs, np.nan).astype(float)
        f["origin_month"] = np.full(S, self.mon[o], dtype=float)
        # EV / ICE exposure drift at origin
        f["ev_adopt_o"] = np.full(S, self.MAC[o, 7])
        return f

    # ---------------------------------------------------------------- target-level features
    def target_block(self, o: int, h: int, ob: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        Y, S = self.Y, self.Y.shape[0]
        t = o + h
        mt = int(self.mon[t])
        f: dict[str, np.ndarray] = {"h": np.full(S, float(h)), "t_month": np.full(S, float(mt))}
        k1 = int(np.ceil(h / 12))
        def at(idx):  # value at absolute month index idx (NaN outside)
            return Y[:, idx] if 0 <= idx <= o else np.full(S, np.nan)
        f["ly1"], f["ly2"], f["ly3"] = at(t - 12 * k1), at(t - 12 * (k1 + 1)), at(t - 12 * (k1 + 2))
        f["ly1_prev"], f["ly1_next"] = at(t - 12 * k1 - 1), at(t - 12 * k1 + 1) if (t - 12 * k1 + 1) <= o else np.full(S, np.nan)
        with np.errstate(all="ignore"):
            f["ly_mean"] = np.nanmean(np.vstack([f["ly1"], f["ly2"], f["ly3"]]), 0)
        # cycle-phase: is target month an expected order month?
        cyc, since = ob["cycle"], ob["since_last"]
        phase = np.where(np.isfinite(cyc) & (cyc > 0), (since + h) % np.maximum(cyc, 1), np.nan)
        f["phase"] = phase
        f["due"] = np.where(np.isfinite(phase), (np.abs(phase) < 0.5).astype(float), np.nan)
        f["lag12_pos"] = np.where(np.isnan(f["ly1"]), np.nan, (f["ly1"] > 0).astype(float))
        # seasonality (Family x Region x month)
        f["seas_t"] = self.SEAS[:, mt - 1]
        f["seas_o"] = self.SEAS[:, self.mon[o] - 1]
        f["mean12_dsea"] = ob["mean12"] * f["seas_t"]
        # macro at the target month, lagged (known / forecast values exist for the whole window)
        for j, c in enumerate(MACRO_COLS):
            for L in (3, 6):
                f[f"m_{c[:8]}_L{L}"] = np.full(S, self.MAC[t - L, j])
            f[f"m_{c[:8]}_d6"] = np.full(S, self.MAC[t - 3, j] - self.MAC[t - 9, j])
        # events
        f["hol_days"] = self.HOL[self.region_idx, t]
        yr_t = int(MONTHS[t][:4]) if t < T_ALL else 2028
        nxt_year = yr_t + (1 if mt > 1 else 0)
        to_jan = (13 - mt) % 12
        f["months_to_jan"] = np.full(S, float(to_jan))
        f["rise_next"] = np.full(S, self.RISE.get(nxt_year, 4.0))
        f["pull_fwd"] = np.full(S, self.RISE.get(nxt_year, 4.0) * (1.0 if 1 <= to_jan <= 2 else 0.0))
        f["post_rise"] = np.full(S, self.RISE.get(yr_t, 4.0) * (1.0 if mt in (1, 2) else 0.0))
        f["surcharge"] = np.full(S, 1.0 if "2022-07" <= MONTHS[t] <= "2022-12" else 0.0)
        # lifecycle
        f["months_to_eol"] = np.clip(self.eol_idx - t, -1, 60).astype(float)
        f["since_launch"] = np.clip(t - self.launch_idx, -1, 120).astype(float)
        f["ev_adopt_t"] = np.full(S, self.MAC[t - 3, 7])
        f["ev_x_pt"] = f["ev_adopt_t"] * (self.static.Powertrain.map({"EV": 1.0, "ICE": -1.0, "Universal": 0.0}).values)
        for c in CAT_COLS:
            f[c] = self.cat[c]
        return f

    def build(self, origins: list[int], horizons=range(1, C.HORIZON + 1), with_target=True, cutoff: int | None = None,
              series_mask: np.ndarray | None = None) -> pd.DataFrame:
        parts = []
        for o in origins:
            ob = self.origin_block(o)
            for h in horizons:
                t = o + h
                if cutoff is not None and with_target and t > cutoff:
                    continue
                tb = self.target_block(o, h, ob)
                d = {**ob, **tb}
                df = pd.DataFrame(d)
                df["series"] = np.arange(len(df))
                df["origin"] = o
                df["target_idx"] = t
                if with_target:
                    df["y"] = self.Y[:, t]
                    df["y_eval"] = self.D[:, t]
                if series_mask is not None:
                    df = df[series_mask]
                # drop rows with no target (not selling yet / gaps) when training
                if with_target:
                    df = df[df.y.notna()]
                else:
                    pass
                parts.append(df)
        out = pd.concat(parts, ignore_index=True)
        for c in out.columns:
            if out[c].dtype == np.float64:
                out[c] = out[c].astype(np.float32)
        return out


FEATURES_EXCLUDE = {"series", "origin", "target_idx", "y", "y_eval"}
