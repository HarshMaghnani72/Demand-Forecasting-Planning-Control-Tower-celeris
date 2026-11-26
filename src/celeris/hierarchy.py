"""Stage 4c - coherent hierarchy: Total > Family > Family-Region > SKU > SKU-Region (+ Region view).

* Point forecasts: bottom-up from SKU-Region, so every parent equals the sum of its children *exactly*.
  (Top-down / ETS reconciliation was tested in the backtest and was less accurate - see backtest_hierarchy.csv.)
* Uncertainty: quantiles do not add, so aggregate P10/P90 come from ONE joint model instead of per-level fudge factors.
  Each row has sd_i = (P90_i - P10_i) / (2 z). Errors share a Family x Region x month shock (rho1) and a
  global monthly shock (rho0):
      Var(sum) = (1 - rho1 - rho0) * sum sd_i^2  +  rho1 * sum_g (sum_{i in g} sd_i)^2  +  rho0 * (sum sd_i)^2
  rho1, rho0 are calibrated on the rolling-origin backtest so 80% bands cover ~80% at every level.
  The same formula is used by the dashboard for ANY filter selection, so bands are consistent everywhere.
"""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd

from . import config as C
from .forecast import apply_intervals, interval_table
from .run_forecast import load_dataset

from .bands import Z, agg_bands, row_sd  # noqa: E402,F401  (shared with the dashboard)


LEVELS = {"SKU-Region": ["series"], "SKU": ["SKU_ID"], "Family-Region": ["Family", "Region"], "Family": ["Family"],
          "Region": ["Region"], "Total": []}


def calibrate(log=print):
    """Fit the two shared-shock weights on walk-forward backtest errors and CHECK them out-of-sample:
    for each retrain block, weights are chosen on the other blocks and coverage is measured on the held-out block."""
    from .bands import agg_moments, combine
    ds = load_dataset()
    st = ds.static
    P = pd.read_parquet(C.FCST / "backtest_predictions.parquet")
    P["pred"] = P.lgb
    blocks = sorted(P.cutoff.unique())
    lo, hi = np.zeros(len(P)), np.zeros(len(P))
    for cb in blocks:                               # out-of-fold row bands
        m = (P.cutoff == cb).values
        q = interval_table(P[~m], "pred")
        lo[m], hi[m] = apply_intervals(P[m], "pred", q)
    B = pd.DataFrame({"series": P.series.values, "t": P.target_idx.values, "fold": P.fold.values, "cutoff": P.cutoff.values,
                      "y": P.y_eval.values, "P50": P.lgb.values, "P10": lo, "P90": hi,
                      "Family": st.Family.values[P.series], "Region": st.Region.values[P.series], "SKU_ID": st.SKU_ID.values[P.series]})
    keyset = {k: v for k, v in LEVELS.items() if k != "SKU-Region"}
    mom = {}
    for lv, keys in keyset.items():
        by = keys + ["t", "fold", "cutoff"]
        mom[lv] = agg_moments(B, by).merge(B.groupby(by).y.sum().reset_index(), on=by)
    grid = [(r1, r0) for r1, r0 in itertools.product([0, .02, .05, .08, .12, .2, .3], [0, .01, .02, .04, .08, .15]) if r1 + r0 < 0.95]
    ind = {}                                        # coverage indicator per (rho, level)
    for r1, r0 in grid:
        for lv, a in mom.items():
            c = combine(a, r1, r0)
            ind[(r1, r0, lv)] = ((a.y >= c.P10) & (a.y <= c.P90)).astype(float).values
    cutoff_of = {lv: a.cutoff.values for lv, a in mom.items()}

    def loss(rho, mask_fn):
        return float(np.mean([abs(ind[(*rho, lv)][mask_fn(lv)].mean() - 0.8) for lv in keyset]))

    best = min(grid, key=lambda g: loss(g, lambda lv: np.ones(len(mom[lv]), bool)))
    held = {lv: [] for lv in keyset}
    for cb in blocks:
        pick = min(grid, key=lambda g: loss(g, lambda lv: cutoff_of[lv] != cb))
        for lv in keyset:
            held[lv].append(float(ind[(*pick, lv)][cutoff_of[lv] == cb].mean()))
    indep = (0, 0)
    cov_all = {lv: float(ind[(*best, lv)].mean()) for lv in keyset}
    cov_ind = {lv: float(ind[(*indep, lv)].mean()) for lv in keyset}
    cov_row = float(((B.y >= B.P10) & (B.y <= B.P90))[B.P50 > 0.5].mean())
    out = {"rho1": float(best[0]), "rho0": float(best[1]), "nominal": 0.8, "n_origins": int(P.fold.nunique()),
           "coverage_calibrated": cov_all, "coverage_if_independent": cov_ind, "coverage_SKU-Region": cov_row,
           "cv_heldout_coverage": {lv: {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))} for lv, v in held.items()}}
    pd.DataFrame([{"rho1": g[0], "rho0": g[1], "loss": loss(g, lambda lv: np.ones(len(mom[lv]), bool))} for g in grid]
                 ).sort_values("loss").to_csv(C.FCST / "hierarchy_calibration_grid.csv", index=False)
    (C.FCST / "hierarchy_calibration.json").write_text(json.dumps(out, indent=2))
    log(json.dumps(out, indent=1))
    return out


def build(cal: dict | None = None):
    """Write forecast_hierarchy.csv: every node of every level, coherent P50 and joint-model P10/P90."""
    cal = cal or json.loads((C.FCST / "hierarchy_calibration.json").read_text())
    F = pd.read_parquet(C.FCST / "forecast.parquet")
    F["series"] = F.SKU_ID + "|" + F.Region
    parts = []
    for lv, keys in LEVELS.items():
        a = agg_bands(F, keys + ["Date"], cal["rho1"], cal["rho0"])
        if lv == "SKU-Region":
            a["Node"] = a.series
        elif keys:
            a["Node"] = a[keys].astype(str).agg(" | ".join, axis=1)
        else:
            a["Node"] = "Total"
        a["Level"] = lv
        parts.append(a[["Level", "Node", "Date", "P10", "P50", "P90"]])
    H = pd.concat(parts, ignore_index=True)
    H.to_csv(C.FCST / "forecast_hierarchy.csv", index=False)
    return H


def run(log=print):
    cal = calibrate(log)
    H = build(cal)
    log(f"hierarchy rows {len(H):,}")
    return cal


if __name__ == "__main__":
    run()
