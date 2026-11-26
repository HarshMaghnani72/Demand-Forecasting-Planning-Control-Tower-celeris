"""Stage 1 - cleaning. Raw ERP extract -> one clean row per Date-SKU-Region.

Every fix is counted in a machine-readable data-quality log (outputs/clean/dq_report.json).
Errors are *fixed* here; real-but-unusual events are left untouched for the anomaly stage.
"""
from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C


# ----------------------------------------------------------------------------- DQ log
@dataclass
class DQLog:
    items: list = field(default_factory=list)

    def add(self, file, issue, column, rows_affected, action, before=None, after=None):
        self.items.append(dict(file=file, issue=issue, column=column, rows_affected=int(rows_affected),
                               action=action, before=before, after=after))

    def frame(self):
        return pd.DataFrame(self.items)


# ----------------------------------------------------------------------------- helpers
def _key(s: pd.Series) -> pd.Series:
    return s.str.lower().str.replace(r"[^a-z0-9]", "", regex=True)


def parse_sku(s):
    if pd.isna(s):
        return np.nan
    m = re.match(r"^([A-Z]{3})[\s_\-]*0*(\d{1,3})$", str(s).strip().upper())
    return f"{m.group(1)}-{int(m.group(2)):03d}" if m else np.nan


def parse_month(s):
    if pd.isna(s):
        return None
    s = str(s).strip()
    for f in C.DATE_FORMATS:
        try:
            return pd.to_datetime(s, format=f).strftime("%Y-%m")
        except ValueError:
            continue
    return None


def parse_number(s: pd.Series) -> pd.Series:
    """'4,400' -> 4400 ; '-' / '' -> NaN."""
    return pd.to_numeric(s.astype("string").str.replace(",", "", regex=False).str.strip(), errors="coerce")


def canonical_customers(names: pd.Series) -> tuple[pd.Series, int]:
    """Map case / spacing / 'Inc.' variants and typos onto the canonical customer list."""
    base = names.str.replace(r"\bInc\.?$", "", regex=True, case=False).str.strip()
    k = _key(base)
    freq = base.str.replace(r"\s+", " ", regex=True).str.title().value_counts()
    # canonical = the cleanly spelled, frequent names (>= 3000 raw rows)
    canon = {}
    for n, c in base.value_counts().items():
        if c >= 3000:
            canon[_key(pd.Series([n]))[0]] = n
    ck = list(canon)
    cache = {}

    def m(key):
        if key in canon:
            return canon[key]
        if key not in cache:
            hit = difflib.get_close_matches(key, ck, n=1, cutoff=0.8)
            cache[key] = canon[hit[0]] if hit else None
        return cache[key]

    out = k.map(lambda x: m(x) if isinstance(x, str) else None)
    return out, int((out != names).sum())


# ----------------------------------------------------------------------------- train
def clean_train(raw: pd.DataFrame, master: pd.DataFrame, test: pd.DataFrame, dq: DQLog):
    t = raw.copy()
    n0 = len(t)
    f = "train.csv"

    # --- duplicates (rule 2: latest Load_Timestamp wins)
    full = t.duplicated().sum()
    t = t.sort_values(["Load_Timestamp", "Record_ID"], kind="mergesort")
    dup_ids = t.Record_ID.duplicated(keep="last").sum()
    t = t.drop_duplicates("Record_ID", keep="last")
    dq.add(f, "Duplicate Record_ID (double load)", "Record_ID", dup_ids,
           "kept row with latest Load_Timestamp", n0, len(t))
    dq.add(f, "  of which byte-identical duplicates", "Record_ID", full, "subset of above")

    # --- SKU
    t["SKU"] = t.SKU_ID.map(parse_sku)
    bad = (t.SKU != t.SKU_ID.str.strip()).sum()
    dq.add(f, "Malformed SKU_ID (case/space/underscore/missing dash/short number)", "SKU_ID", bad,
           "re-normalised to AAA-NNN")
    assert t.SKU.isin(master.SKU_ID).all(), "unmapped SKU"

    # --- dates (rule 1)
    t["Month_Key"] = t.Date.map(parse_month)
    nonstd = (~t.Date.str.match(r"^\d{4}-\d{2}$", na=False)).sum()
    dq.add(f, "Non-standard date format (YYYY-MM-DD, YYYY/MM, 'Apr 2024', MM-YYYY, ...)", "Date", nonstd,
           "parsed to YYYY-MM")
    impossible = t.Month_Key > C.HIST_END
    t.loc[impossible, "Month_Key"] = t.Year.astype(str) + "-" + t.Month.astype(str).str.zfill(2)
    dq.add(f, "Impossible future date (year typo 2062, loaded in 2026)", "Date", impossible.sum(),
           "Date invalid -> fell back to Year/Month columns (whose value agrees with Load_Timestamp)")
    dis = ((t.Month_Key.str[:4] != t.Year.astype(str)) | (t.Month_Key.str[5:].astype(int) != t.Month.astype(int)))
    dis &= ~impossible
    dq.add(f, "Year/Month disagree with Date", "Year,Month", dis.sum(), "trusted Date (rule 1)")

    # --- labels
    t["Region_C"] = t.Region.str.upper().str.replace(r"[^A-Z]", "", regex=True).map(C.REGION_MAP)
    dq.add(f, "Inconsistent Region labels (EU, LATAM, MEA, case, hyphens)", "Region",
           ((t.Region_C != t.Region) & t.Region_C.notna()).sum(), "mapped to 6 canonical regions")
    t["Channel_C"] = _key(t.Sales_Channel).map(C.CHANNEL_MAP)
    dq.add(f, "Inconsistent Sales_Channel labels", "Sales_Channel", (t.Channel_C != t.Sales_Channel).sum(),
           "mapped to 4 canonical channels")
    t["Customer_C"], nfix = canonical_customers(t.Customer_Name)
    dq.add(f, "Customer_Name variants (case, 'Inc.', double space, typos)", "Customer_Name", nfix,
           "fuzzy-matched to 12 canonical customers")
    assert t.Customer_C.notna().all()
    m = master.set_index("SKU_ID")
    dq.add(f, "Missing Product_Family", "Product_Family", t.Product_Family.isna().sum(), "filled from sku_master")
    dq.add(f, "Missing SKU_Description", "SKU_Description", t.SKU_Description.isna().sum(), "filled from sku_master")
    t["Family"] = t.SKU.map(m.Product_Family)
    t["BU"] = t.SKU.map(m.Business_Unit)
    t["SKU_Desc"] = t.SKU.map(m.SKU_Description)

    # --- missing Region: infer from the "hole" it leaves in an otherwise dense SKU-Region series
    t["Region_Inferred"] = False
    miss = t.Region_C.isna()
    series = set(zip(test.SKU_ID, test.Region)) | set(zip(t.SKU[~miss], t.Region_C[~miss]))
    have = set(zip(t.Month_Key[~miss], t.SKU[~miss], t.Region_C[~miss]))
    first = t[~miss].groupby(["SKU", "Region_C"]).Month_Key.min().to_dict()
    sku_regions = {}
    for s, r in series:
        sku_regions.setdefault(s, []).append(r)
    cust_reg = t[~miss].groupby(["SKU", "Customer_C"]).Region_C.agg(lambda x: x.mode().iloc[0]).to_dict()
    resolved = 0
    for i in t.index[miss]:
        s, d, cu = t.at[i, "SKU"], t.at[i, "Month_Key"], t.at[i, "Customer_C"]
        cand = [r for r in sku_regions.get(s, []) if (d, s, r) not in have and first.get((s, r), "9999") <= d]
        if len(cand) > 1 and (s, cu) in cust_reg and cust_reg[(s, cu)] in cand:
            cand = [cust_reg[(s, cu)]]
        if len(cand) == 1:
            t.at[i, "Region_C"] = cand[0]
            t.at[i, "Region_Inferred"] = True
            have.add((d, s, cand[0]))
            resolved += 1
    dq.add(f, "Missing Region", "Region", miss.sum(),
           f"inferred {resolved} from the single gap in the SKU's region grid (+customer); "
           f"{miss.sum() - resolved} unresolvable and dropped")
    t = t[t.Region_C.notna()].copy()

    # --- numeric fields
    t["U"] = parse_number(t.Units_Sold)
    t["P"] = pd.to_numeric(t.Unit_Price_USD, errors="coerce")
    t["R"] = pd.to_numeric(t.Revenue_USD, errors="coerce")
    dq.add(f, "Units_Sold stored as text with thousands separator", "Units_Sold",
           t.Units_Sold.str.contains(",", na=False).sum(), "parsed")
    dq.add(f, "Units_Sold missing or '-'", "Units_Sold", t.U.isna().sum(),
           "recovered from Revenue/price where possible, else kept missing (NOT zero)")
    t["Flag_Units_Missing_Raw"] = t.U.isna()

    # --- duplicate business key after Record_ID dedup
    k = ["Month_Key", "SKU", "Region_C"]
    kd = t.duplicated(k, keep="last").sum()
    t = t.sort_values(k + ["Load_Timestamp"]).drop_duplicates(k, keep="last")
    dq.add(f, "Duplicate Date-SKU-Region with different Record_ID", "key", kd, "kept latest load")

    # --- reference price per SKU-year (+ 2022 H2 surcharge). Same in every region (rule 4)
    t["Yr"] = t.Month_Key.str[:4]
    t["Sur"] = t.Month_Key.isin(C.SURCHARGE_MONTHS)
    pos = t[t.P > 0]
    # Modal price per SKU-year-surcharge is robust: error rows are <1% of ~50 rows per group
    ref = pos.groupby(["SKU", "Yr", "Sur"]).P.agg(lambda x: x.round(2).mode().iloc[0]).rename("RefP")
    t = t.join(ref, on=["SKU", "Yr", "Sur"])
    # fall back to adjacent year price scaled? (only needed for brand-new SKU months with all-zero rows)
    t["RefP"] = t.groupby("SKU").RefP.transform(lambda x: x.ffill().bfill())
    ratio = (t.P / t.RefP).round(2)
    pm100, pm10, peur = ratio.between(99, 101), ratio.between(9.9, 10.1), ratio.between(0.88, 0.90)
    pzero = (t.P == 0) | t.P.isna()
    dq.add(f, "Unit price x100 (cents keyed as dollars)", "Unit_Price_USD", pm100.sum(), "price := reference price")
    dq.add(f, "Unit price x10 (decimal shift)", "Unit_Price_USD", pm10.sum(), "price := reference price")
    dq.add(f, "Unit price in EUR instead of USD (ratio 0.89)", "Unit_Price_USD", peur.sum(),
           f"price converted at {C.EUR_TO_USD:.4f} -> reference price")
    dq.add(f, "Zero price on zero-order or non-zero rows", "Unit_Price_USD", (pzero & (t.U != 0)).sum() + (pzero & (t.U == 0)).sum(),
           "price := reference price (zero-order rows carry no price)")
    other = ~(pm100 | pm10 | peur | pzero) & ((t.P / t.RefP - 1).abs() > 0.02)
    dq.add(f, "Price deviates from SKU-year reference for unexplained reason", "Unit_Price_USD", other.sum(),
           "price := reference price")
    t["Price_Was_Fixed"] = pm100 | pm10 | peur | other
    t["P_clean"] = t.RefP

    # --- units / revenue reconciliation (units x price = revenue)
    exp = t.U * t.P_clean
    ok = ((t.R - exp).abs() <= 0.02 * exp.abs() + 1) & t.U.notna() & t.R.notna()
    t["Units_Fix"] = ""
    U2, R2 = t.U.copy(), t.R.copy()
    # (a) missing units but revenue present -> back out
    rec = t.U.isna() & t.R.notna() & (t.P_clean > 0)
    U2[rec] = (t.R[rec] / t.P_clean[rec]).round()
    t.loc[rec, "Units_Fix"] = "recovered_from_revenue"
    # (b) units x100 / x10 errors, confirmed by revenue
    chk = ~ok & t.U.notna() & t.R.notna()
    for div, name in [(100, "units_x100"), (10, "units_x10")]:
        cand = (t.U / div).round()
        hit = chk & ((t.R - cand * t.P_clean).abs() <= 0.02 * (cand * t.P_clean).abs() + 1) & (t.Units_Fix == "")
        U2[hit] = cand[hit]
        t.loc[hit, "Units_Fix"] = name
    # (c) negative units: sign error if revenue agrees with |units|
    neg = (t.U < 0) & (t.Units_Fix == "")
    U2[neg] = t.U[neg].abs()
    t.loc[neg, "Units_Fix"] = "sign_error"
    # (d) revenue wrong but units plausible -> recompute revenue
    t["U_clean"] = U2
    t["R_clean"] = (t.U_clean * t.P_clean).round(2)
    for name in ["recovered_from_revenue", "units_x100", "units_x10", "sign_error"]:
        dq.add(f, {"recovered_from_revenue": "Missing units recoverable from revenue",
                   "units_x100": "Units x100 (revenue agrees with Units/100)",
                   "units_x10": "Units x10 (revenue agrees with Units/10)",
                   "sign_error": "Negative units"}[name], "Units_Sold", (t.Units_Fix == name).sum(),
               {"recovered_from_revenue": "units := Revenue / price", "units_x100": "units := units / 100",
                "units_x10": "units := units / 10", "sign_error": "units := |units|"}[name])
    revbad = t.R.notna() & ~((t.R - t.R_clean).abs() <= 0.02 * t.R_clean.abs() + 1) & t.U_clean.notna()
    dq.add(f, "Revenue != Units x Price (after unit/price repair)", "Revenue_USD", revbad.sum(),
           "revenue recomputed as units x reference price")
    dq.add(f, "Revenue missing", "Revenue_USD", t.R.isna().sum(), "recomputed")
    dq.add(f, "Units still missing after recovery (kept missing, imputed later for modelling only)", "Units_Sold",
           t.U_clean.isna().sum(), "flagged Flag_Units_Imputed")

    # --- lifecycle contradictions (rule 5)
    lc = master.set_index("SKU_ID")
    t["Launch"] = t.SKU.map(lc.Launch_Date)
    t["EOL"] = t.SKU.map(lc.EOL_Date)
    after_eol = t.EOL.notna() & (t.Month_Key > t.EOL) & (t.U_clean > 0)
    before_launch = (t.Month_Key < t.Launch) & (t.U_clean > 0)
    dq.add(f, "Sales after SKU EOL_Date", "Units_Sold", after_eol.sum(), "kept in register; see anomaly stage")
    dq.add(f, "Sales before SKU Launch_Date", "Units_Sold", before_launch.sum(), "kept in register; see anomaly stage")
    t["Flag_Post_EOL"], t["Flag_Pre_Launch"] = after_eol, before_launch

    keep = ["Month_Key", "SKU", "Region_C", "Family", "BU", "SKU_Desc", "Customer_C", "Channel_C", "U", "U_clean",
            "P_clean", "R_clean", "Units_Fix", "Price_Was_Fixed", "Region_Inferred", "Flag_Units_Missing_Raw",
            "Flag_Post_EOL", "Flag_Pre_Launch", "Record_ID"]
    t = t[keep].rename(columns=dict(Month_Key="Date", SKU="SKU_ID", Region_C="Region", Customer_C="Customer",
                                    Channel_C="Channel", U="Units_Raw", U_clean="Units", P_clean="Price_USD",
                                    R_clean="Revenue_USD", SKU_Desc="SKU_Description"))
    dq.add(f, "ROWS: raw -> cleaned (one row per Date-SKU-Region)", "-", n0 - len(t), "see steps above", n0, len(t))
    return t.reset_index(drop=True)


# ----------------------------------------------------------------------------- panel
def build_panel(rows: pd.DataFrame, master: pd.DataFrame, dq: DQLog) -> pd.DataFrame:
    """Full monthly grid per series. Missing rows are NOT zero: they get Units=NaN + flag."""
    months = pd.period_range(C.HIST_START, C.HIST_END, freq="M").strftime("%Y-%m")
    rows = rows.sort_values("Date")
    g = rows.groupby(["SKU_ID", "Region"]).Date.agg(["min", "max"])
    meta = rows.sort_values("Date").groupby(["SKU_ID", "Region"]).agg(
        Family=("Family", "last"), BU=("BU", "last"), SKU_Description=("SKU_Description", "last")).reset_index()
    parts = []
    for (s, r), (a, b) in g.iterrows():
        eol = master.set_index("SKU_ID").EOL_Date.get(s)
        end = b if (isinstance(eol, str) and eol < C.HIST_END) else C.HIST_END
        end = max(end, b)
        idx = [m for m in months if a <= m <= end]
        parts.append(pd.DataFrame({"SKU_ID": s, "Region": r, "Date": idx}))
    grid = pd.concat(parts, ignore_index=True)
    p = grid.merge(rows.drop(columns=["Family", "BU", "SKU_Description"]), on=["SKU_ID", "Region", "Date"], how="left")
    p = p.merge(meta, on=["SKU_ID", "Region"], how="left")
    p["Row_Missing"] = p.Record_ID.isna()
    for c in ["Customer", "Channel"]:
        p[c] = p.groupby(["SKU_ID", "Region"])[c].transform(lambda x: x.ffill().bfill())
    # price for gap rows from SKU-year reference
    pr = rows.groupby(["SKU_ID", "Date"]).Price_USD.first()
    p["Price_USD"] = p.Price_USD.fillna(p.set_index(["SKU_ID", "Date"]).index.map(pr).to_series(index=p.index))
    p["Price_USD"] = p.groupby("SKU_ID").Price_USD.transform(lambda x: x.ffill().bfill())
    dq.add("train.csv", "Missing rows inside a live series (gap in Date-SKU-Region grid)", "row",
           p.Row_Missing.sum(), "added to grid with Units=NaN (a missing row is not a zero); imputed for modelling")
    return p.sort_values(["SKU_ID", "Region", "Date"]).reset_index(drop=True)


# ----------------------------------------------------------------------------- reference files
def clean_macro(m: pd.DataFrame, dq: DQLog) -> pd.DataFrame:
    f = "macro_indicators.csv"
    m = m.copy()
    ind = [c for c in m.columns if c not in ("Date", "Year", "Month")]
    for c in ind:
        m[c] = pd.to_numeric(m[c], errors="coerce")
    d = m.Date.duplicated(keep=False)
    if d.any():
        # keep the duplicate closer to its neighbours (mean abs z-distance on the indicators)
        dd = m[d]
        dates = dd.Date.unique()
        for dt in dates:
            rows = m[m.Date == dt]
            ctx = m[(m.Date != dt)].set_index("Date")[ind]
            pos = pd.Period(dt, "M")
            nb = ctx.loc[[str(pos - 1), str(pos + 1)]].mean()
            keep = ((rows[ind] - nb).abs() / ctx.std()).sum(axis=1).idxmin()
            m = m.drop(index=[i for i in rows.index if i != keep])
        dq.add(f, "Duplicate month with conflicting values", "Date", int(d.sum() - len(dates)),
               "kept the row consistent with neighbouring months")
    m = m.reset_index(drop=True)
    pmi = m.ISM_Manufacturing_PMI < 20
    m.loc[pmi, "ISM_Manufacturing_PMI"] *= 10
    dq.add(f, "PMI decimal-shift outlier (4.79 vs ~48)", "ISM_Manufacturing_PMI", pmi.sum(), "x10")
    early = m.Date < "2020-01"
    assert m.loc[early, "Auto_Production_YoY_Pct"].abs().max() < 0.5
    m.loc[early, "Auto_Production_YoY_Pct"] *= 100
    dq.add(f, "Auto_Production_YoY_Pct stored as fraction in 2019 (others in percent)", "Auto_Production_YoY_Pct",
           early.sum(), "x100 to align units")
    nulls = int(m[ind].isna().sum().sum())
    m[ind] = m[ind].interpolate(limit_direction="both")
    dq.add(f, "Missing indicator values", ",".join(ind), nulls, "linear interpolation")
    m["Year"] = m.Date.str[:4].astype(int)
    m["Month"] = m.Date.str[5:].astype(int)
    return m


def clean_master(m: pd.DataFrame, dq: DQLog) -> pd.DataFrame:
    m = m.copy()
    m["EOL_Date"] = m.EOL_Date.where(m.EOL_Date.notna(), None)
    return m


def clean_stockouts(s: pd.DataFrame, dq: DQLog) -> pd.DataFrame:
    f = "inventory_stockouts.csv"
    s = s.copy()
    calc = s.Requested_Units + s.Carried_In_Units - s.Shipped_Units - s.Backordered_Units
    bad = (calc - s.Lost_Units).abs() > 1
    dq.add(f, "Lost_Units != Requested + Carried_In - Shipped - Backordered", "Lost_Units", bad.sum(), "recomputed")
    s.loc[bad, "Lost_Units"] = calc[bad]
    return s


def run(raw_dir=C.RAW, out_dir=C.CLEAN, verbose=True):
    out_dir.mkdir(parents=True, exist_ok=True)
    dq = DQLog()
    rd = lambda n, **k: pd.read_csv(raw_dir / n, **k)
    master = clean_master(rd("sku_master.csv"), dq)
    test = rd("test.csv")
    raw = rd("train.csv", dtype=str)
    dq.add("train.csv", "RAW rows", "-", len(raw), "-")
    rows = clean_train(raw, master, test, dq)
    panel = build_panel(rows, master, dq)
    macro = clean_macro(rd("macro_indicators.csv"), dq)
    stock = clean_stockouts(rd("inventory_stockouts.csv"), dq)
    events = rd("events_calendar.csv")
    rows.to_parquet(out_dir / "train_rows_clean.parquet", index=False)
    panel.to_parquet(out_dir / "panel.parquet", index=False)
    macro.to_parquet(out_dir / "macro_clean.parquet", index=False)
    stock.to_parquet(out_dir / "stockouts_clean.parquet", index=False)
    master.to_parquet(out_dir / "sku_master.parquet", index=False)
    events.to_parquet(out_dir / "events.parquet", index=False)
    test.to_parquet(out_dir / "test.parquet", index=False)
    rep = dq.frame()
    rep.to_csv(out_dir / "dq_report.csv", index=False)
    (out_dir / "dq_report.json").write_text(json.dumps(dq.items, indent=2, default=str))
    if verbose:
        print(rep[["file", "issue", "rows_affected"]].to_string())
    return rows, panel


if __name__ == "__main__":
    run()
