"""Robustness checks for the main results (curve-level, relative to RW).

1. Later evaluation window: targets 2010-01 .. 2026-10 only.
2. Absolute-error loss (MAE) instead of squared error.
3. Rolling 15-year (180-month) estimation window for the econometric benchmarks.
4. Clark-West (2007) test for the benchmarks that nest the RW (AR(1), VAR(1)).

Writes results/robustness.csv and results/table_robust.tex.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from common import HORIZONS, RESULTS, dm_test, load_data
from evaluate import attach_truth, load_forecasts

ORDER = ["AR(1)", "VAR(1)", "DL-AR(1)", "DL-VAR(1)", "LSTM",
         "Bolt-ZS", "C2-ZS", "C2-ZS-MV", "C2-FT-MV", "ML-Avg"]
SHOW_H = [1, 12]


def lrv(d, h):
    d = d - d.mean()
    T = len(d)
    g = [np.sum(d[k:] * d[:T - k]) / T for k in range(h)]
    v = g[0] + 2 * sum(g[1:])
    return v if v > 0 else g[0] + 2 * sum((1 - k / h) * g[k] for k in range(1, h))


def main():
    df = load_data()
    f = attach_truth(load_forecasts(), df)
    roll = pd.read_csv(RESULTS / "forecasts_baselines_roll180.csv")
    roll["origin"] = pd.PeriodIndex(roll["origin"], freq="M")
    roll = attach_truth(roll, df)
    roll = roll[roll.model != "RW"].assign(model=lambda x: x.model + " roll")
    f = pd.concat([f, roll], ignore_index=True)
    E = f.pivot_table(index=["h", "series", "target"], columns="model", values="e").dropna()
    Fc = f.pivot_table(index=["h", "series", "target"], columns="model", values="q50").loc[E.index]
    rows = []
    later = pd.Period("2010-01", "M")
    for h in HORIZONS:
        Eh = E.loc[h]
        for m in [c for c in E.columns if c != "RW"]:
            out = dict(model=m, h=h)
            for tag, loss, start in [("main", np.square, None), ("post2010", np.square, later), ("mae", np.abs, None)]:
                L = loss(Eh).groupby(level="target").mean()
                if start is not None:
                    L = L[L.index >= start]
                ratio = L[m].mean() / L["RW"].mean()
                out[tag] = ratio if tag == "mae" else np.sqrt(ratio)
                # dm_test works on errors whose square is the loss -> pass sqrt(loss)
                out[tag + "_p"] = dm_test(np.sqrt(L[m]), np.sqrt(L["RW"]), h)[2]
            if m in ("AR(1)", "VAR(1)", "AR(1) roll", "VAR(1) roll"):
                # CW on the curve: average the adjusted loss across maturities
                adj = (Eh["RW"] ** 2 - (Eh[m] ** 2 - (Fc.loc[h]["RW"] - Fc.loc[h][m]) ** 2)).groupby(level="target").mean().values
                st = adj.mean() / np.sqrt(lrv(adj, h) / len(adj))
                out["cw_stat"], out["cw_p"] = float(st), float(1 - norm.cdf(st))
            rows.append(out)
    R = pd.DataFrame(rows)
    R.to_csv(RESULTS / "robustness.csv", index=False, float_format="%.4f")

    def cell(r, p):
        s = f"{r:.3f}"
        st = "^{***}" if p < 0.01 else "^{**}" if p < 0.05 else "^{*}" if p < 0.10 else ""
        return f"$\\mathbf{{{s}}}{st}$" if p < 0.10 and r < 1 else f"${s}$"

    lines = []
    for m in ORDER + ["AR(1) roll", "VAR(1) roll", "DL-AR(1) roll", "DL-VAR(1) roll"]:
        if m == "AR(1) roll":
            lines.append(r"\midrule \multicolumn{7}{l}{\textit{Rolling 15-year estimation window}} \\")
        cells = []
        for h in SHOW_H:
            r = R.query("model==@m and h==@h").iloc[0]
            cells += [cell(r.main, r.main_p), cell(r.post2010, r.post2010_p), cell(r.mae, r.mae_p)]
        lines.append(f"{m.replace(' roll', '')} & " + " & ".join(cells) + r" \\")
    head = (r"\begin{tabular}{lrrrrrr}" + "\n\\toprule\n"
            + r" & \multicolumn{3}{c}{$h=1$} & \multicolumn{3}{c}{$h=12$} \\" + "\n"
            + r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}" + "\n"
            + r"Model & Main & 2010+ & MAE & Main & 2010+ & MAE \\ \midrule" + "\n")
    (RESULTS / "table_robust.tex").write_text(head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
