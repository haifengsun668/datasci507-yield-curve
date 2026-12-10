"""Shared configuration, data loading and evaluation utilities."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as tdist

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "yields_monthly.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

# FRED H.15 constant-maturity series -> maturity in months
MATS = {"DGS3MO": 3, "DGS6MO": 6, "DGS1": 12, "DGS2": 24, "DGS3": 36,
        "DGS5": 60, "DGS7": 84, "DGS10": 120, "DGS30": 360}
LABELS = {"DGS3MO": "3M", "DGS6MO": "6M", "DGS1": "1Y", "DGS2": "2Y", "DGS3": "3Y",
          "DGS5": "5Y", "DGS7": "7Y", "DGS10": "10Y", "DGS30": "30Y"}
MACRO = ["BAA10Y", "VIXCLS", "DFF"]
HORIZONS = [1, 3, 6, 12]
MAX_H = 12
FIRST_ORIGIN = pd.Period("2004-12", "M")   # first forecast origin -> first target 2005-01
LAST_TARGET = pd.Period("2026-10", "M")
# The 30Y bond was not issued Feb-2002..Jan-2006; exclude those targets from evaluation.
DGS30_GAP = (pd.Period("2002-02", "M"), pd.Period("2006-01", "M"))

SUBPERIODS = {
    "Pre-GFC 2005-07": ("2005-01", "2007-11"),
    "GFC 2007-09": ("2007-12", "2009-06"),
    "ZLB 2009-15": ("2009-07", "2015-11"),
    "Normalisation 2015-19": ("2015-12", "2020-01"),
    "COVID 2020-21": ("2020-02", "2021-12"),
    "Hiking 2022-23": ("2022-01", "2023-07"),
    "Post-hike 2023-26": ("2023-08", "2026-10"),
}


def load_data(path=DATA):
    df = pd.read_csv(path, index_col="month")
    df.index = pd.PeriodIndex(df.index, freq="M")
    return df


def origins(index):
    """Forecast origins t (information set up to and including month t)."""
    return [t for t in index if FIRST_ORIGIN <= t < LAST_TARGET]


def dm_test(e_model, e_bench, h):
    """Diebold-Mariano test with Harvey-Leybourne-Newbold small-sample correction.

    Loss = squared error. d_t = e_model^2 - e_bench^2. Negative statistic => model
    more accurate than benchmark. Long-run variance uses a rectangular (h-1)-lag
    kernel; falls back to Bartlett weights if the estimate is non-positive.
    Returns (stat, two-sided p, one-sided p for H1: model better).
    """
    d = np.asarray(e_model) ** 2 - np.asarray(e_bench) ** 2
    d = d[~np.isnan(d)]
    T = len(d)
    dbar = d.mean()
    g = [np.mean((d[k:] - dbar) * (d[:T - k] - dbar)) for k in range(h)]
    lrv = g[0] + 2 * sum(g[1:])
    if lrv <= 0:
        lrv = g[0] + 2 * sum((1 - k / h) * g[k] for k in range(1, h))
    stat = dbar / np.sqrt(lrv / T)
    stat *= np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    p2 = 2 * (1 - tdist.cdf(abs(stat), T - 1))
    p1 = tdist.cdf(stat, T - 1)
    return float(stat), float(p2), float(p1)


def nelson_siegel_loadings(tau, lam=0.0609):
    tau = np.asarray(tau, float)
    L2 = (1 - np.exp(-lam * tau)) / (lam * tau)
    return np.column_stack([np.ones_like(tau), L2, L2 - np.exp(-lam * tau)])
