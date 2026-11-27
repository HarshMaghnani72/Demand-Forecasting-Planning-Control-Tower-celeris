"""Celeris Planning Control Tower - Streamlit dashboard. Reads only outputs/dashboard/*.parquet and outputs/ csv files."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "src"))
from celeris.bands import agg_bands  # noqa: E402  (pandas/numpy only)
D, FC, DR = ROOT / "outputs" / "dashboard", ROOT / "outputs" / "forecast", ROOT / "outputs" / "drivers"
st.set_page_config(page_title="Celeris Planning Control Tower", page_icon="🏭", layout="wide")


@st.cache_data
def load():
    r = lambda n: pd.read_parquet(D / n)
    return dict(hist=r("hist.parquet"), fc=r("forecast.parquet"), bt=r("backtest.parquet"), an=r("anomalies.parquet"),
                dq=r("dq.parquet"), so=r("stockouts.parquet"), ex=r("exceptions.parquet"), m=r("sku_master.parquet"),
                bm=pd.read_csv(FC / "backtest_metrics.csv"), bh=pd.read_csv(FC / "backtest_hierarchy.csv"),
                ll=pd.read_csv(DR / "lead_lag_summary.csv"),
                lc=pd.read_csv(DR / "lag_corr_full.csv"), mix=pd.read_csv(DR / "powertrain_mix.csv", index_col=0),
                fi=pd.read_csv(FC / "feature_importance.csv", index_col=0),
                hier=pd.read_csv(FC / "forecast_hierarchy.csv"), cal=json.loads((FC / "hierarchy_calibration.json").read_text()))


X = load()
H, F = X["hist"], X["fc"]

# ------------------------------------------------------------------ shared filters
sb = st.sidebar
sb.title("Filters")
def pick(label, col, df_a, df_b, dep=None):
    opts = sorted(set(df_a[col].dropna()) | set(df_b[col].dropna()))
    return sb.multiselect(label, opts)
fam = pick("Product family", "Family", H, F)
reg = pick("Region", "Region", H, F)
chn = pick("Sales channel", "Channel", H, F)
cus = pick("Customer", "Customer", H, F)
sku_opts = sorted(set(H.SKU_ID) | set(F.SKU_ID))
sku = sb.multiselect("SKU", sku_opts)
sb.caption("Filters apply to every tab. Forecast = Nov 2026 - May 2028.")
sb.markdown("---")
orion = sb.radio("Orion NA planned shutdown (Jul-Aug 2027)", ["Base (partial)", "Full impact", "No impact"],
                 help="EV-062 is a planned retooling stop. Base = midpoint between no effect and a strike-sized effect (the only observed analogue).")

def flt(df):
    for col, v in [("Family", fam), ("Region", reg), ("Channel", chn), ("Customer", cus), ("SKU_ID", sku)]:
        if v and col in df.columns:
            df = df[df[col].isin(v)]
    return df

h, f = flt(H), flt(F).copy()
_mk = f.Method.str.contains("orion", na=False)
if orion != "Base (partial)" and _mk.any():
    _tgt = f.P50_Orion_Full if orion == "Full impact" else f.P50_Orion_None
    _r = np.where(f.P50 > 0, _tgt / f.P50.where(f.P50 > 0, 1), 1.0)
    for _c in ("P10", "P50", "P90"):
        f.loc[_mk, _c] = (f[_c] * _r)[_mk]
for _c in ("P10", "P50", "P90"):
    f[_c + "_Rev"] = f[_c] * f.Price_USD
def timeline(metric="Units", demand=False, title=""):
    hm = h.groupby("Date")[("Demand" if demand else "Units")].sum() if metric == "Units" else \
        h.groupby("Date")[("Demand_Revenue" if demand else "Revenue")].sum()
    fm = agg_bands(f, ["Date"], X["cal"]["rho1"], X["cal"]["rho0"]) if len(f) else f.iloc[:0]
    if len(fm):
        fm = fm.merge(f.groupby("Date").P50_Rev.sum().rename("Rev").reset_index(), on="Date")
    fig = go.Figure()
    fig.add_scatter(x=hm.index, y=hm.values, mode="lines", name="History" + (" (unconstrained)" if demand else " (shipped)"), line=dict(color="#1f77b4"))
    if len(fm):
        lo, hi = fm.P10.values, fm.P90.values
        lvl = "joint hierarchy model"
        if metric == "Units":
            fig.add_scatter(x=fm.Date, y=hi, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
            fig.add_scatter(x=fm.Date, y=lo, mode="lines", fill="tonexty", fillcolor="rgba(255,127,14,.2)", line=dict(width=0), name=f"P10-P90 ({lvl})")
            y = fm.P50
        else:
            y = fm.Rev
        fig.add_scatter(x=fm.Date, y=y, mode="lines", name="Forecast P50", line=dict(color="#ff7f0e", dash="dash"))
        fig.add_vrect(x0="2026-10", x1=fm.Date.max(), fillcolor="orange", opacity=.07, line_width=0,
                      annotation_text="FORECAST", annotation_position="top left")
    fig.update_layout(title=title, height=380, margin=dict(t=40, b=10), legend=dict(orientation="h"))
    return fig


# ------------------------------------------------------------------ header + auto insights
MS = json.loads((FC / "model_summary.json").read_text())
st.title("🏭 Celeris Planning Control Tower")
st.caption(f"Clean history Jan 2019 - Oct 2026 | forecast Nov 2026 - May 2028 | {H.SKU_ID.nunique()} SKUs, {H.Region.nunique()} regions, "
           f"{H.Family.nunique()} families | all numbers are computed from the pipeline outputs")

def insights():
    out = []
    if not len(f) or not len(h):
        return ["No data for the current filter selection."]
    l12, n12 = h[h.Date >= "2025-11"].Demand.sum(), f[f.Date <= "2027-10"].P50.sum()
    if l12:
        out.append(f"**Demand outlook:** next 12 months forecast at **{n12:,.0f} units**, {(n12 / l12 - 1) * 100:+.1f}% vs the last 12 months of unconstrained demand.")
    fam_chg = (f[f.Date <= "2027-10"].groupby("Family").P50.sum() / h[h.Date >= "2025-11"].groupby("Family").Demand.sum() - 1).dropna() * 100
    if len(fam_chg) > 1:
        lo_word = "weakest" if fam_chg.min() >= 0 else "largest decline"
        out.append(f"**Family outlook (next 12m vs last 12m):** strongest {fam_chg.idxmax()} ({fam_chg.max():+.1f}%); {lo_word} {fam_chg.idxmin()} ({fam_chg.min():+.1f}%).")
    rv = f.P50_Rev.sum()
    out.append(f"**Revenue:** about **${rv / 1e6:,.0f}M** over the 19-month forecast at planned list prices.")
    gap = h.Stockout_Gap.sum()
    out.append(f"**Supply lens:** {gap:,.0f} units of historical demand were not shipped as requested (stockouts, back-orders and missing-data corrections). The forecast is unconstrained demand, so plan capacity for it.")
    ex = flt(X["ex"])
    if len(ex):
        short = ex.Reason.str.replace(r" \[.*\]$", "", regex=True).str.replace(r" \(backtest.*$", "", regex=True)
        c = short.value_counts()
        out.append("**Planner attention:** " + "; ".join(f"{v} x {k[0].lower() + k[1:]}" for k, v in c.head(4).items()) + " (see *Planner exceptions*).")
    wk = X["bm"]
    wk = wk[(wk.dim == "overall") & (wk.target == "event-neutral demand")].set_index("model").wape
    out.append(f"**Reliability:** backtest SKU-region WAPE {wk['lgb']:.3f} vs {wk['snaive']:.3f} for seasonal naive; "
               f"P10-P90 range covered {MS['p10_p90_coverage_holdout_fold'] * 100:.0f}% of actuals on a hold-out period.")
    return out

with st.expander("Key insights for the current selection", expanded=True):
    for line in insights():
        st.markdown("- " + line)

tabs = st.tabs(["Executive overview", "Data health", "Demand explorer", "Anomaly monitor", "Forecast & accuracy",
                "Drivers (lead/lag)", "What-if", "Procurement plan", "Lifecycle", "Stockouts & lost sales",
                "Planner exceptions", "Data download", "Hierarchy", "About & method"])

# ------------------------------------------------------------------ 1 executive
with tabs[0]:
    st.header("Executive overview")
    c = st.columns(4)
    last12 = h[h.Date >= "2025-11"].Demand.sum()
    f12 = f[f.Date <= "2027-10"].P50.sum()
    c[0].metric("Forecast 19 months (units)", f"{f.P50.sum():,.0f}")
    c[1].metric("Forecast revenue 19m (USD)", f"{f.P50_Rev.sum()/1e6:,.1f}M")
    c[2].metric("Next 12m vs last 12m demand", f"{(f12/last12-1)*100:+.1f}%" if last12 else "n/a")
    c[3].metric("SKU-region series", f"{f[['SKU_ID','Region']].drop_duplicates().shape[0]:,}")
    st.plotly_chart(timeline("Units", demand=True, title="Units: unconstrained demand history -> forecast"), width="stretch")
    st.plotly_chart(timeline("Revenue", demand=False, title="Revenue (USD): shipped history -> forecast (price rises of 4.5% Jan-27, 4.0% Jan-28 assumed)"),
                    width="stretch")
    gr = (f[f.Date <= "2027-10"].groupby("Family").P50.sum() / h[h.Date >= "2025-11"].groupby("Family").Demand.sum() - 1).dropna() * 100
    if len(gr):
        st.plotly_chart(px.bar(gr.sort_values().reset_index(name="pct"), x="pct", y="Family", orientation="h", color="pct",
                               color_continuous_scale="RdYlGn", color_continuous_midpoint=0,
                               title="Forecast next 12m vs last 12m demand (%) by family", labels=dict(pct="%")).update_layout(height=300, coloraxis_showscale=False),
                        width="stretch")
    a, b, c3 = st.columns(3)
    for col, dim in zip((a, b, c3), ("Family", "Region", "Channel")):
        m = pd.concat([h[h.Date >= "2025-11"].groupby(dim).Demand.sum().rename("Last 12m (actual)"),
                       f[f.Date <= "2027-10"].groupby(dim).P50.sum().rename("Next 12m (forecast)")], axis=1).reset_index()
        col.plotly_chart(px.bar(m.melt(dim), x=dim, y="value", color="variable", barmode="group", title=f"Mix by {dim.lower()}",
                                labels=dict(value="Units")).update_layout(height=320, legend=dict(orientation="h", y=-0.4, title="")),
                         width="stretch")

# ------------------------------------------------------------------ 2 data health
with tabs[1]:
    st.header("Data health")
    dq = X["dq"]
    iss = dq[~dq.issue.str.startswith(("RAW", "ROWS", "  of"))].sort_values("rows_affected", ascending=False)
    raw_rows = int(dq[dq.issue == "RAW rows"].rows_affected.iloc[0])
    st.metric("Raw train rows", f"{raw_rows:,}", f"{int(iss[iss.file=='train.csv'].rows_affected.sum()):,} row-level issues repaired/flagged")
    st.plotly_chart(px.bar(iss.groupby("file").rows_affected.sum().reset_index(), x="file", y="rows_affected", title="Rows affected by file"),
                    width="stretch")
    st.dataframe(iss[["file", "issue", "column", "rows_affected", "action"]], width="stretch", hide_index=True)
    r = dq[dq.issue.str.startswith("ROWS")]
    st.caption(f"Before vs after cleaning (train.csv): {int(r.before.iloc[0]):,} rows -> {int(r.after.iloc[0]):,} rows, one per Date-SKU-Region. "
               "Fixed errors never reach the models; real events are listed in the Anomaly monitor.")

# ------------------------------------------------------------------ 3 explorer
with tabs[2]:
    st.header("Demand explorer")
    st.caption("Click through the hierarchy: Family -> SKU -> Region -> Customer. Each step narrows the view below.")
    d = h
    cols = st.columns(4)
    crumb = []
    for col, (label, field) in zip(cols, [("1 Family", "Family"), ("2 SKU", "SKU_ID"), ("3 Region", "Region"), ("4 Customer", "Customer")]):
        choice = col.selectbox(label, ["All"] + sorted(d[field].dropna().unique().tolist()), key="dr_" + field)
        if choice != "All":
            d = d[d[field] == choice]
            crumb.append(choice)
    st.markdown("**Selection:** " + (" > ".join(crumb) if crumb else "All families"))
    nxt = next((fld for fld in ["Family", "SKU_ID", "Region", "Customer"] if d[fld].nunique() > 1), None)
    if nxt:
        child = d[d.Date >= "2025-11"].groupby(nxt).Demand.sum().nlargest(12).reset_index()
        st.plotly_chart(px.bar(child, x="Demand", y=nxt, orientation="h", title=f"Next level down: {nxt} (last 12 months demand, top 12)"
                               ).update_layout(height=320, yaxis=dict(autorange="reversed")), width="stretch")
    g = d.groupby("Date")[["Units", "Demand"]].sum().reset_index()
    fig = go.Figure()
    fig.add_scatter(x=g.Date, y=g.Demand, name="Unconstrained demand")
    fig.add_scatter(x=g.Date, y=g.Units, name="Shipped", line=dict(dash="dot"))
    fig.update_layout(title="Selected node: history", height=320, margin=dict(t=40))
    st.plotly_chart(fig, width="stretch")
    h = d     # the seasonality / zero-month / series views below follow the drill-down node
    a, b = st.columns(2)
    sea = h.assign(Month=h.Date.str[5:].astype(int), Year=h.Date.str[:4]).groupby(["Year", "Month"]).Demand.sum().reset_index()
    sea["Index"] = sea.Demand / sea.groupby("Year").Demand.transform("mean")
    a.plotly_chart(px.line(sea[sea.Year.between("2022", "2025")], x="Month", y="Index", color="Year", title="Seasonality (index vs year mean)"),
                   width="stretch")
    z = h.assign(Zero=(h.Units == 0)).groupby(["Date"]).Zero.mean().reset_index()
    b.plotly_chart(px.area(z, x="Date", y="Zero", title="Share of zero-order months (ordering cycles)"), width="stretch")
    ser = h.groupby(["SKU_ID", "Region"]).agg(First=("Date", "min"), Last=("Date", "max"), Zero_share=("Units", lambda s: (s == 0).mean()),
                                              Mean_demand=("Demand", "mean"), Customer=("Customer", "last")).reset_index()
    st.dataframe(ser.merge(X["m"][["SKU_ID", "Lifecycle_Status", "Launch_Date", "EOL_Date"]], on="SKU_ID").round(2), hide_index=True,
                 width="stretch", height=300)

h = flt(H)   # restore the sidebar-filtered history after the explorer drill-down

# ------------------------------------------------------------------ 4 anomalies
with tabs[3]:
    st.header("Anomaly monitor")
    A = flt(X["an"])
    types = sorted(A.Anom_Type.unique())
    tsel = st.multiselect("Anomaly types", types, default=[t for t in types if not t.startswith("data_error") and t != "region_inferred"])
    A = A[A.Anom_Type.isin(tsel)]
    ts = h.groupby("Date")[["Units", "Demand"]].sum().reset_index()
    fig = go.Figure()
    fig.add_scatter(x=ts.Date, y=ts.Units, name="Shipped units", line=dict(color="#7f7f7f"))
    fig.add_scatter(x=ts.Date, y=ts.Demand, name="Unconstrained demand", line=dict(color="#1f77b4"))
    cnt = A.groupby(["Date", "Anom_Type"]).size().reset_index(name="n")
    fig.add_scatter(x=cnt.Date, y=ts.set_index("Date").Units.reindex(cnt.Date).values, mode="markers", name="Flag",
                    marker=dict(size=np.clip(cnt.n ** .5 * 3, 4, 20), color="red", opacity=.5),
                    text=cnt.Anom_Type + " x" + cnt.n.astype(str), hoverinfo="text+x")
    fig.update_layout(height=380, margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")
    s = A.groupby(["Anom_Class", "Anom_Type"]).agg(Points=("Date", "size"), Reason=("Anom_Reason", "first"), Action=("Anom_Action", "first")).reset_index()
    st.dataframe(s, hide_index=True, width="stretch")
    st.subheader("Register (largest deviations first)")
    st.dataframe(A.assign(Dev=(A.Units - A.Baseline).abs()).sort_values("Dev", ascending=False).head(500)
                 [["Date", "SKU_ID", "Region", "Customer", "Units_Raw", "Units", "Baseline", "Demand", "Anom_Type", "Anom_Class", "Anom_Reason", "Anom_Action"]]
                 .round(1), hide_index=True, width="stretch")

# ------------------------------------------------------------------ 5 forecast & accuracy
with tabs[4]:
    st.header("Forecast & accuracy")
    B = flt(X["bt"])
    fold = st.selectbox("Backtest origin", sorted(B.fold.unique()), index=len(B.fold.unique()) - 1)
    bb = B[B.fold == fold].groupby("Date")[["Actual", "Forecast", "SeasonalNaive"]].sum().reset_index()
    _g = B.groupby("fold")[["Actual", "Forecast", "SeasonalNaive"]].sum()
    _bias = (_g.Forecast / _g.Actual - 1) * 100
    _bn = (_g.SeasonalNaive / _g.Actual - 1) * 100
    _tw = (1 - (bb.Forecast - bb.Actual).abs().sum() / bb.Actual.sum()) * 100
    k1, k2, k3 = st.columns(3)
    k1.metric("Monthly-total accuracy (this origin)", f"{_tw:.1f}%", help="100% minus WAPE of the monthly total across the selected filter")
    k2.metric("Total bias, this origin", f"{_bias[fold]:+.1f}%", f"seasonal naive {_bn[fold]:+.1f}%", delta_color="off")
    k3.metric("Bias range across retrain origins", f"{_bias.min():+.1f}% to {_bias.max():+.1f}%",
              help="The model follows seasonality well but its level lags turning points in the market, so total bias changes sign over time.")
    fig = go.Figure()
    fig.add_scatter(x=bb.Date, y=bb.Actual, name="Actual demand")
    fig.add_scatter(x=bb.Date, y=bb.Forecast, name="Model (made at origin)", line=dict(dash="dash"))
    fig.add_scatter(x=bb.Date, y=bb.SeasonalNaive, name="Seasonal naive", line=dict(dash="dot"))
    fig.update_layout(title=f"Backtest: forecast made in {fold} vs what happened", height=350, margin=dict(t=40))
    st.plotly_chart(fig, width="stretch")
    st.plotly_chart(timeline("Units", demand=True, title="History -> forecast with P10-P90"), width="stretch")
    bm = X["bm"]
    bm = bm[(bm.target == "event-neutral demand") & bm.model.isin(["snaive", "seasonal_level", "croston_sba", "lgb"])]
    a, b = st.columns(2)
    for col, dim in zip((a, b), ("Family_n", "Region_n")):
        col.plotly_chart(px.bar(bm[bm.dim == dim], x="key", y="wape", color="model", barmode="group", title=f"WAPE by {dim[:-2].lower()}"),
                         width="stretch")
    a, b = st.columns(2)
    a.plotly_chart(px.line(bm[bm.dim == "hb"], x="key", y="wape", color="model", markers=True, title="WAPE by horizon (months)"), width="stretch")
    b.plotly_chart(px.bar(bm[bm.dim == "hb"], x="key", y="bias", color="model", barmode="group", title="Bias by horizon (+ = over-forecast)"),
                   width="stretch")
    bh = X["bh"]
    st.subheader("Accuracy by hierarchy level (aggregation reduces error)")
    st.dataframe(bh[bh.model.isin(["snaive", "seasonal_level", "croston_sba", "lgb"])].pivot(index="model", columns="level", values="wape").round(3))
    st.caption("Evaluation target = event-neutral unconstrained demand; pooled over 25 monthly origins (model retrained every 6 months), 19-month horizon. "
               "Level bias moves with the market cycle (under-forecast in the 2023-24 upswing, over-forecast in the 2025-26 softening); seasonal naive shows the same pattern.")

# ------------------------------------------------------------------ optional views
with tabs[5]:
    st.header("Macro lead/lag heatmap")
    ll = X["ll"]
    pv = ll.pivot(index="Group", columns="Indicator", values="Best_Lag")
    cr = ll.pivot(index="Group", columns="Indicator", values="Corr_at_Best")
    st.plotly_chart(px.imshow(cr, text_auto=".2f", color_continuous_scale="RdBu", zmin=-1, zmax=1,
                              title="Correlation at best lag (indicator YoY change vs demand YoY growth)"), width="stretch")
    st.plotly_chart(px.imshow(pv, text_auto=True, color_continuous_scale="Viridis", title="Best lag (months, indicator leads)"), width="stretch")
    st.subheader("Is the lag stable? (2019-22 vs 2023-26)")
    st.dataframe(ll[ll.Group.isin(["ALL"] + [g for g in ll.Group.unique() if g.startswith("PT:")])]
                 [["Group", "Indicator", "Best_Lag_2019_22", "Best_Lag_2023_26", "Corr_2019_22", "Corr_2023_26", "Stable"]].round(2),
                 hide_index=True, width="stretch")
    st.plotly_chart(px.area(X["mix"].reset_index(names="Date"), x="Date", y=["PT:ICE", "PT:EV", "PT:Universal"], title="Demand by powertrain (EV shift)"),
                    width="stretch")

with tabs[6]:
    st.header("What-if: ISM PMI -3 points from Nov 2026")
    w = f.groupby("Date")[["P50", "P50_PMIm3"]].sum().reset_index()
    st.plotly_chart(px.line(w.melt("Date"), x="Date", y="value", color="variable", title="Base vs PMI -3 scenario (units)"), width="stretch")
    d = f.P50_PMIm3.sum() - f.P50.sum()
    st.metric("19-month impact (units)", f"{d:,.0f}", f"{d / max(f.P50.sum(), 1) * 100:+.2f}%")
    byf = f.groupby("Family")[["P50", "P50_PMIm3"]].sum().assign(Delta_pct=lambda x: (x.P50_PMIm3 / x.P50 - 1) * 100).round(2)
    st.dataframe(byf)
    st.caption("Scenario re-scores the trained LightGBM with PMI shifted in the forecast window; response is learned from history, not a structural model.")

with tabs[7]:
    st.header("Procurement plan (P90 service-level view)")
    pl = f.groupby(["Family", "Date"]).agg(P50=("P50", "sum"), P90=("P90", "sum")).reset_index()
    z = st.slider("Safety buffer: share of the P50->P90 gap to cover", 0.0, 1.0, 0.5)
    pl["Plan"] = pl.P50 + z * (pl.P90 - pl.P50)
    st.plotly_chart(px.bar(pl, x="Date", y="Plan", color="Family", title="Planned procurement (units)"), width="stretch")
    sk = f.groupby(["SKU_ID", "Family"]).agg(P50=("P50", "sum"), P90=("P90", "sum")).reset_index()
    sk["Plan_units"] = (sk.P50 + z * (sk.P90 - sk.P50)).round()
    st.dataframe(sk.sort_values("Plan_units", ascending=False).round(0), hide_index=True, width="stretch", height=300)
    st.caption("Per-SKU P90s are not additive; the family chart sums SKU-level plans, so it is deliberately conservative.")

with tabs[8]:
    st.header("Lifecycle: launches and EOL")
    m = X["m"]
    ev = m[(m.Launch_Date >= "2026-11") | m.EOL_Date.notna() | m.Replaces_SKU.notna()]
    st.dataframe(ev[["SKU_ID", "Product_Family", "Lifecycle_Status", "Launch_Date", "EOL_Date", "Replaces_SKU"]], hide_index=True, width="stretch")
    pick_s = st.selectbox("Launch / EOL SKU", ev.SKU_ID.tolist())
    a = H[H.SKU_ID == pick_s].groupby("Date").Demand.sum()
    b = F[F.SKU_ID == pick_s].groupby("Date").P50.sum()
    rep = m.set_index("SKU_ID").Replaces_SKU.get(pick_s)
    fig = go.Figure()
    fig.add_scatter(x=a.index, y=a.values, name=pick_s + " history")
    fig.add_scatter(x=b.index, y=b.values, name=pick_s + " forecast", line=dict(dash="dash"))
    if isinstance(rep, str):
        r1 = H[H.SKU_ID == rep].groupby("Date").Demand.sum()
        r2 = F[F.SKU_ID == rep].groupby("Date").P50.sum()
        fig.add_scatter(x=r1.index, y=r1.values, name=rep + " (predecessor)")
        fig.add_scatter(x=r2.index, y=r2.values, name=rep + " forecast", line=dict(dash="dash"))
    st.plotly_chart(fig, width="stretch")

with tabs[9]:
    st.header("Stockouts & lost sales")
    so = X["so"].copy()
    so = so[so.SKU_ID.isin(h.SKU_ID.unique()) & so.Region.isin(h.Region.unique())]
    g = so.groupby("Date")[["Requested_Units", "Shipped_Units", "Lost_Units", "Backordered_Units"]].sum().reset_index()
    st.plotly_chart(px.bar(g, x="Date", y=["Shipped_Units", "Backordered_Units", "Lost_Units"], title="Requested demand split: shipped / back-ordered / lost"),
                    width="stretch")
    st.plotly_chart(px.bar(so.groupby("Reason").Lost_Units.sum().reset_index(), x="Reason", y="Lost_Units", title="Lost units by reason"), width="stretch")
    gap = h.groupby("Date").Stockout_Gap.sum().reset_index()
    st.plotly_chart(px.area(gap, x="Date", y="Stockout_Gap", title="Total unconstrained-minus-shipped gap (incl. inferred stockouts not in file)"),
                    width="stretch")
    st.caption("The stockout file is incomplete; extra gap comes from inferred stockouts in the semiconductor-allocation window.")

with tabs[10]:
    st.header("Planner exception list")
    ex = flt(X["ex"])
    EV = json.loads((D / "exception_validation.json").read_text())
    st.info(f"**How reliable are these flags?** Tested on the backtest (series level, 12 months ahead). When the model predicted an increase >35%, it predicted "
            f"{EV['up']['predicted_median_pct']:+.0f}% and {EV['up']['realised_median_pct']:+.0f}% happened (n={EV['up']['n']:,}; correlation {EV['up']['corr']:.2f}; WAPE {EV['up']['wape_model']:.2f} "
            f"vs {EV['up']['wape_trailing_level']:.2f} for the trailing level) - act on these. When it predicted a decline >35% it predicted {EV['down']['predicted_median_pct']:+.0f}% but only "
            f"{EV['down']['realised_median_pct']:+.0f}% happened (n={EV['down']['n']:,}) - treat declines as 'review', not 'cut'. Shrinking such declines toward history was tested and did not help consistently, so the forecast was left unchanged.")
    st.dataframe(ex[["SKU_ID", "Region", "Family", "Customer", "Reason", "Hist12", "Fc12", "Change_pct", "Range_Width"]].round(1), hide_index=True,
                 width="stretch")

with tabs[11]:
    st.header("Data download")
    st.download_button("Forecast (filtered) CSV", f.drop(columns=[c for c in f.columns if c.endswith("PMIm3")]).to_csv(index=False), "forecast_filtered.csv")
    st.download_button("Cleaned history (filtered) CSV", h.to_csv(index=False), "history_filtered.csv")
    sub = (ROOT / "outputs" / "forecast" / "submission.csv")
    st.download_button("Submission file", sub.read_bytes(), "submission.csv")

with tabs[12]:
    st.header("Hierarchy: forecasts that add up")
    HR, cal = X["hier"], X["cal"]
    st.markdown("Point forecasts are built **bottom-up**, so every parent equals the sum of its children exactly. "
                "Uncertainty cannot be summed, so aggregate P10/P90 come from one joint model (shared Family-Region and global monthly shocks), "
                "calibrated on the backtest. Check below (whole forecast, not the sidebar filter):")
    tot = HR[HR.Level == "Total"].P50.sum()
    chk = HR.groupby("Level").agg(Nodes=("Node", "nunique"), Sum_P50=("P50", "sum")).reset_index()
    chk["Gap_vs_Total"] = (chk.Sum_P50 - tot).round(6)
    chk["Coherent"] = chk.Gap_vs_Total.abs() < 1e-3
    st.dataframe(chk.round(1), hide_index=True, width="stretch")
    lvl = st.selectbox("Level", ["Total", "Family", "Region", "Family-Region", "SKU", "SKU-Region"])
    nodes = sorted(HR[HR.Level == lvl].Node.unique())
    node = st.selectbox("Node", nodes)
    n = HR[(HR.Level == lvl) & (HR.Node == node)]
    fig = go.Figure()
    fig.add_scatter(x=n.Date, y=n.P90, line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=n.Date, y=n.P10, fill="tonexty", fillcolor="rgba(255,127,14,.25)", line=dict(width=0), name="P10-P90")
    fig.add_scatter(x=n.Date, y=n.P50, name="P50", line=dict(color="#ff7f0e"))
    fig.update_layout(title=f"{lvl}: {node}", height=340, margin=dict(t=40))
    st.plotly_chart(fig, width="stretch")
    tm = f.groupby(["Family", "Region", "SKU_ID"]).P50.sum().reset_index()
    if len(tm):
        st.plotly_chart(px.treemap(tm, path=["Family", "Region", "SKU_ID"], values="P50", title="19-month forecast volume (selection) by Family > Region > SKU"
                                   ).update_layout(height=480, margin=dict(t=40)), width="stretch")
    st.subheader("Band calibration (share of backtest actuals inside P10-P90; target 80%)")
    cc = pd.DataFrame({"Calibrated joint model": cal["coverage_calibrated"], "If errors were independent": cal["coverage_if_independent"]})
    cc.loc["SKU-Region"] = [cal["coverage_SKU-Region"], cal["coverage_SKU-Region"]]
    st.dataframe((cc * 100).round(1).rename_axis("Level"), width="stretch")
    cv = pd.DataFrame(cal["cv_heldout_coverage"]).T
    st.subheader("Out-of-sample check: weights chosen on other retrain blocks, coverage measured on the held-out block")
    st.dataframe((cv * 100).round(1).rename_axis("Level"), width="stretch")
    st.caption(f"Shared-shock weights fitted on the backtest: Family-Region-month {cal['rho1']:.2f}, global month {cal['rho0']:.2f}. "
               "Ignoring correlation would make aggregate ranges far too narrow.")

with tabs[13]:
    st.header("About & method")
    st.markdown("""
**Pipeline:** raw ERP extract -> cleaning -> anomaly classification -> unconstrained demand -> features -> global LightGBM forecast -> rules -> P10/P50/P90 -> this app.

**1. Cleaning.** ~20 issue types repaired and counted (see *Data health*): duplicate loads (latest load wins), malformed SKUs/dates/labels, price errors (x100, x10, EUR keyed as USD), units that disagree with revenue, negative units, missing rows (kept as missing, never zero).

**2. Anomalies.** Every flagged point is classed as a fixed *data error* or a *real event* (stockouts, COVID, strike, Red Sea logistics, price pull-forward, one-off orders). Non-recurring events are excluded from training; price pull-forward is modelled.

**3. Unconstrained demand.** Stockout months use `Requested_Units`; the month after a back-order has carried-in units removed; unlisted stockouts in the chip-shortage window are inferred from a seasonal baseline.

**4. Forecast.** One global LightGBM model (direct 19-month horizon) with lags, order-cycle phase, seasonality, lagged macro indicators, holidays, price-rise timing and lifecycle. Rules: zero after EOL, launches ramped from their predecessor via `Replaces_SKU`, lost accounts forecast zero, planned Orion shutdown. Ranges come from backtest error quantiles.

**5. Honest limits.** Monthly SKU-level noise is large, so SKU-region accuracy is bounded; aggregates are far more accurate (see *Forecast & accuracy*). Unlisted-stockout demand is an estimate. The Orion shutdown factor and launch ramps rest on few analogues.
""")
    SV = json.loads((ROOT / "outputs" / "anomalies" / "stockout_validation.json").read_text())
    sens = MS["sensitivity_unlisted_stockout_correction"]
    ori = MS["orion_shutdown"]
    cvh = X["cal"]["cv_heldout_coverage"]
    st.subheader("Known limits and how each was addressed")
    st.markdown(f"""
- **Unlisted stockouts.** Unlisted rows in the chip-shortage window ship at {SV['unlisted_median_ratio']:.2f}x baseline, like listed rows ({SV['listed_median_ratio']:.2f}x) and unlike normal months, so they are constrained too.
  A model trained on the listed rows (true `Requested_Units`) predicts requested demand with **{SV['estimator_cv_wape']:.3f} WAPE and {SV['estimator_cv_bias'] * 100:+.1f}% bias in 5-fold CV**, versus {SV['baseline_only_wape']:.3f} / {SV['baseline_only_bias'] * 100:+.1f}% for the plain baseline.
  Sensitivity: training *without* these corrections would change the 19-month forecast by **{sens['total_pct_change_if_not_corrected']:+.1f}%** overall (largest family move {max(sens['by_family_pct'].values(), key=abs):+.1f}%).
- **Noise floor.** Monthly SKU demand is noisy; accuracy is therefore reported at every aggregation level. An ensemble of three model variants trained on different recency weights lowered backtest WAPE by {MS['ensemble_gain_wape']:.4f}.
- **Band weights.** Fitted on **{X['cal']['n_origins']} monthly backtest origins** (retrained every 6 months) and checked out-of-sample: held-out coverage of the 80% bands is {min(v['mean'] for v in cvh.values()) * 100:.0f}-{max(v['mean'] for v in cvh.values()) * 100:.0f}% across levels.
- **Orion planned shutdown.** The only observed stoppage analogue is the Nexon strike (orders at {ori['full_impact']:.2f}x). Because a *planned* retooling is usually partly absorbed, the base case uses {ori['base']:.2f}x and the P10-P90 range spans both ends; switch scenarios in the sidebar.
- **Launch ramps.** Built from the six historical replacement pairs; the P10/P90 range is the observed spread across pairs and regions at the same age, not a fixed guess.
""")
    bh = X["bh"][X["bh"].model.isin(["snaive", "seasonal_level", "croston_sba", "lgb"])]
    st.subheader("Backtest scorecard (WAPE, lower is better)")
    st.dataframe(bh.pivot(index="model", columns="level", values="wape").round(3), width="stretch")
    st.json({k: v for k, v in MS.items() if k in ("backtest_origins", "horizon", "p10_p90_coverage_holdout_fold", "nominal_coverage")})
