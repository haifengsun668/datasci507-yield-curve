"""Econometric benchmarks: random walk, AR(1), VAR(1), Diebold-Li (AR(1) / VAR(1) factors).

All models are re-estimated at every forecast origin on an expanding window that ends
at the origin (pseudo out-of-sample, no look-ahead). Multi-step forecasts are iterated.

Output: results/forecasts_baselines.csv (model, origin, h, series, q50).
"""
import argparse

import numpy as np
import pandas as pd

from common import MATS, MAX_H, RESULTS, load_data, nelson_siegel_loadings, origins

SERIES = list(MATS)


def fit_var1(Z):
    """OLS VAR(1) with intercept. Z: (T, k). Returns c (k,), A (k, k)."""
    X = np.column_stack([np.ones(len(Z) - 1), Z[:-1]])
    B = np.linalg.lstsq(X, Z[1:], rcond=None)[0]
    return B[0], B[1:].T


def iterate(c, A, z, H):
    path = []
    for _ in range(H):
        z = c + A @ z
        path.append(z)
    return np.array(path)  # (H, k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=0, help="rolling window in months (0 = expanding)")
    args = ap.parse_args()
    df = load_data()
    Y = df[SERIES]
    Xns = nelson_siegel_loadings(list(MATS.values()))
    F = pd.DataFrame(np.linalg.lstsq(Xns, Y.values.T, rcond=None)[0].T, index=df.index,
                     columns=["level", "slope", "curv"])
    rows = []
    for t in origins(df.index):
        y = Y.loc[:t].values[-args.window:] if args.window else Y.loc[:t].values
        f = F.loc[:t].values[-args.window:] if args.window else F.loc[:t].values
        out = {"RW": np.repeat(y[-1][None], MAX_H, 0)}
        # univariate AR(1) per maturity
        ar = np.zeros((MAX_H, len(SERIES)))
        for i in range(len(SERIES)):
            c, a = fit_var1(y[:, [i]])
            ar[:, i] = iterate(c, a, y[-1, [i]], MAX_H)[:, 0]
        out["AR(1)"] = ar
        c, A = fit_var1(y)
        out["VAR(1)"] = iterate(c, A, y[-1], MAX_H)
        # Diebold-Li (2006): AR(1) on each NS factor, and VAR(1) on the three factors
        fa = np.zeros((MAX_H, 3))
        for j in range(3):
            c, a = fit_var1(f[:, [j]])
            fa[:, j] = iterate(c, a, f[-1, [j]], MAX_H)[:, 0]
        out["DL-AR(1)"] = fa @ Xns.T
        c, A = fit_var1(f)
        out["DL-VAR(1)"] = iterate(c, A, f[-1], MAX_H) @ Xns.T
        for m, P in out.items():
            for h in range(1, MAX_H + 1):
                for i, s in enumerate(SERIES):
                    rows.append((m, str(t), h, s, P[h - 1, i]))
    res = pd.DataFrame(rows, columns=["model", "origin", "h", "series", "q50"])
    RESULTS.mkdir(exist_ok=True, parents=True)
    name = f"forecasts_baselines_roll{args.window}.csv" if args.window else "forecasts_baselines.csv"
    res.to_csv(RESULTS / name, index=False, float_format="%.5f")
    print(res.groupby("model").size())


if __name__ == "__main__":
    main()
