"""Dependency-light uncertainty aggregation (pandas/numpy only) so the dashboard can use it on any host.

Joint model: row sd_i = (P90_i - P10_i) / (2 z); errors share a Family x Region x month shock (rho1) and a
global monthly shock (rho0):  Var(sum) = (1-rho1-rho0) sum sd^2 + rho1 sum_g (sum_g sd)^2 + rho0 (sum sd)^2.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

Z = 1.2815515655446004


def row_sd(p10, p90):
    return np.maximum(np.asarray(p90) - np.asarray(p10), 0) / (2 * Z)


def agg_moments(df: pd.DataFrame, by, mean="P50", p10="P10", p90="P90") -> pd.DataFrame:
    """Sufficient statistics of the joint model for each group in `by` (independent of rho)."""
    d = df.copy()
    d["_sd"] = row_sd(d[p10], d[p90])
    d["_v"] = d._sd ** 2
    by = list(by)
    gcols = by + [c for c in ("Family", "Region") if c not in by]
    g1 = d.groupby(gcols).agg(_s=("_sd", "sum")).reset_index()
    g1["_s2"] = g1._s ** 2
    s1 = g1.groupby(by)._s2.sum().rename("S1")
    a = d.groupby(by).agg(m=(mean, "sum"), S0=("_v", "sum"), S2=("_sd", "sum"))
    a["S2"] = a.S2 ** 2
    return a.join(s1).reset_index()


def combine(a: pd.DataFrame, rho1: float, rho0: float) -> pd.DataFrame:
    var = (1 - rho1 - rho0) * a.S0 + rho1 * a.S1 + rho0 * a.S2
    sd = np.sqrt(np.maximum(var, 0))
    out = a.copy()
    out["P50"] = a.m
    out["P10"] = np.maximum(a.m - Z * sd, 0)
    out["P90"] = a.m + Z * sd
    return out.drop(columns=["m", "S0", "S1", "S2"])


def agg_bands(df: pd.DataFrame, by, rho1: float, rho0: float, mean="P50", p10="P10", p90="P90") -> pd.DataFrame:
    return combine(agg_moments(df, by, mean, p10, p90), rho1, rho0)
