import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from celeris import config as C
from celeris.clean import parse_month, parse_number, parse_sku

needs_out = pytest.mark.skipif(not (C.CLEAN / "panel.parquet").exists(), reason="run run_pipeline.py first")


def test_parsers():
    assert parse_sku(" bss_7 ") == "BSS-007" and parse_sku("PTC 012") == "PTC-012"
    assert parse_month("Apr 2024") == "2024-04" and parse_month("2024/04") == "2024-04" and parse_month("2024-04-15") == "2024-04"
    assert parse_number(pd.Series(["4,400", "-", "12"])).tolist()[0] == 4400 and pd.isna(parse_number(pd.Series(["-"]))[0])


@needs_out
def test_clean_panel_invariants():
    p = pd.read_parquet(C.CLEAN / "panel.parquet")
    assert not p.duplicated(["Date", "SKU_ID", "Region"]).any()
    assert p.Date.max() <= C.HIST_END and p.Region.nunique() == 6 and p.Channel.nunique() == 4
    assert (p.Units.dropna() >= 0).all()
    price = p.groupby(["SKU_ID", "Date"]).Price_USD.nunique()
    assert (price == 1).all()          # rule 4: one price per SKU-month across regions


@needs_out
def test_revenue_reconciles():
    r = pd.read_parquet(C.CLEAN / "train_rows_clean.parquet").dropna(subset=["Units"])
    assert ((r.Units * r.Price_USD).round(2) - r.Revenue_USD).abs().max() < 0.05


@pytest.mark.skipif(not (C.RAW / "test.csv").exists() or not (C.FCST / "submission.csv").exists(),
                    reason="needs raw data in data_raw/student_data and pipeline outputs")
def test_submission_format():
    s = pd.read_csv(C.FCST / "submission.csv")
    t = pd.read_csv(C.RAW / "test.csv")
    assert len(s) == len(t) and (s[["Date", "SKU_ID", "Region"]].values == t[["Date", "SKU_ID", "Region"]].values).all()
    assert s.Units_Sold_Forecast.dtype.kind == "i" and (s.Units_Sold_Forecast >= 0).all() and not s.isna().any().any()


@needs_out
def test_rules_and_intervals():
    f = pd.read_parquet(C.FCST / "forecast.parquet")
    m = pd.read_parquet(C.CLEAN / "sku_master.parquet").set_index("SKU_ID")
    eol = f.SKU_ID.map(m.EOL_Date)
    assert (f[eol.notna() & (f.Date > eol)].P50 == 0).all()                # no sales after EOL
    launch = f.SKU_ID.map(m.Launch_Date)
    assert (f[f.Date < launch].P50 == 0).all()                              # none before launch
    assert ((f.P10 <= f.P50 + 1e-6) & (f.P50 <= f.P90 + 1e-6)).all()


@needs_out
def test_hierarchy_is_coherent():
    H = pd.read_csv(C.FCST / "forecast_hierarchy.csv")
    tot = H[H.Level == "Total"].P50.sum()
    for lv, g in H.groupby("Level"):
        assert abs(g.P50.sum() - tot) < 1e-3, lv                       # every level sums to the same total
    sr = H[H.Level == "SKU-Region"]
    sku = sr.assign(SKU=sr.Node.str.split("|").str[0]).groupby(["SKU", "Date"]).P50.sum()
    s = H[H.Level == "SKU"].set_index(["Node", "Date"]).P50
    assert (sku.sort_index().values - s.sort_index().values).__abs__().max() < 1e-3   # children sum to parent
    assert ((H.P10 <= H.P50 + 1e-6) & (H.P50 <= H.P90 + 1e-6)).all()


@needs_out
def test_band_calibration():
    import json
    cal = json.loads((C.FCST / "hierarchy_calibration.json").read_text())
    for lv, v in cal["coverage_calibrated"].items():
        assert 0.70 <= v <= 0.90, (lv, v)                              # 80% bands should cover roughly 80%
    for lv, v in cal["cv_heldout_coverage"].items():
        assert 0.65 <= v["mean"] <= 0.92, (lv, v)                      # also out-of-sample on held-out retrain blocks
    assert 0.70 <= cal["coverage_SKU-Region"] <= 0.90


@needs_out
def test_stockout_estimator_beats_baseline():
    import json
    v = json.loads((C.ANOM / "stockout_validation.json").read_text())
    assert v["estimator_cv_wape"] < 0.6 * v["baseline_only_wape"]
    assert abs(v["estimator_cv_bias"]) < 0.05


@needs_out
def test_orion_scenarios_and_launch_bands():
    f = pd.read_parquet(C.FCST / "forecast.parquet")
    o = f[f.Method.str.contains("orion")]
    assert len(o) > 0 and (o.P50_Orion_Full <= o.P50 + 1e-9).all() and (o.P50 <= o.P50_Orion_None + 1e-9).all()
    assert (o.P50_Orion_Full < o.P50_Orion_None).any()
    la = f[f.Method.str.startswith("launch") & (f.P50 > 0)]
    assert len(la) > 0 and (la.P10 < la.P50).all() and (la.P50 < la.P90).all()
