"""Evaluate all forecasts against the random walk.

Produces (in results/):
  metrics_full.csv        RMSE, RMSE ratio vs RW, DM stat & p-values: model x maturity x horizon
  metrics_curve.csv       same, pooled across the 9 maturities (loss = mean squared error over the curve)
  metrics_subperiod.csv   curve RMSE ratio vs RW by sub-period
  coverage.csv            empirical coverage of Chronos 80% intervals
  table_*.tex             LaTeX tables for the report
and figures (in figures/):
  fig_heatmap.pdf/png     RMSE ratio vs RW, model x maturity, one panel per horizon (DM stars)
  fig_cssed.pdf/png       cumulative squared-error difference vs RW over time
  fig_subperiod.pdf/png   curve RMSE ratio by sub-period (h=1 and h=6)
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd

from common import (DGS30_GAP, FIGURES, HORIZONS, LABELS, LAST_TARGET, MATS, RESULTS,
                    SUBPERIODS, dm_test, load_data)

ORDER = ["AR(1)", "VAR(1)", "DL-AR(1)", "DL-VAR(1)", "LSTM",
         "Bolt-ZS", "C2-ZS", "C2-ZS-MV", "C2-FT-MV", "ML-Avg"]
# Equal-weight forecast combination of all learned models (fixed ex ante, no estimated weights)
COMBO = ["LSTM", "Bolt-ZS", "C2-ZS", "C2-ZS-MV", "C2-FT-MV"]
SERIES = list(MATS)
GRID = "#e5e5e5"
TXT2 = "#666666"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": "#999999",
                     "axes.linewidth": 0.6, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.labelcolor": "#191919", "savefig.dpi": 300})
CMAP = LinearSegmentedColormap.from_list("div", ["#1757ac", "#6aabf1", "#efefef", "#f39a9b", "#b8282a"])


def load_forecasts():
    fs = []
    for name in ["baselines", "lstm", "chronos"]:
        p = RESULTS / f"forecasts_{name}.csv"
        if p.exists():
            fs.append(pd.read_csv(p))
    f = pd.concat(fs, ignore_index=True)
    f["origin"] = pd.PeriodIndex(f["origin"], freq="M")
    if set(COMBO) <= set(f["model"]):
        c = (f[f["model"].isin(COMBO)].groupby(["origin", "h", "series"], as_index=False)["q50"]
             .mean().assign(model="ML-Avg"))
        f = pd.concat([f, c], ignore_index=True)
    return f


def attach_truth(f, df):
    f = f[f["h"].isin(HORIZONS)].copy()
    f["target"] = f["origin"] + f["h"].values
    f = f[f["target"] <= LAST_TARGET]
    long = df[SERIES].stack().rename("y").reset_index()
    long.columns = ["target", "series", "y"]
    f = f.merge(long, on=["target", "series"], how="left")
    gap = (f["series"] == "DGS30") & (f["target"] >= DGS30_GAP[0]) & (f["target"] <= DGS30_GAP[1])
    f = f[~gap]
    f["e"] = f["y"] - f["q50"]
    return f


def wide_errors(f):
    """errors indexed by (h, series, target) with one column per model."""
    return f.pivot_table(index=["h", "series", "target"], columns="model", values="e")


def main():
    df = load_data()
    f = attach_truth(load_forecasts(), df)
    models = [m for m in ORDER if m in f["model"].unique()]
    E = wide_errors(f).dropna(subset=["RW"] + models)  # common evaluation sample
    out = {"models": models, "n_targets": {}}

    # ---- per maturity ----
    rows = []
    for h in HORIZONS:
        for s in SERIES:
            e = E.loc[(h, s)]
            rmse_rw = np.sqrt((e["RW"] ** 2).mean())
            rows.append(dict(model="RW", h=h, series=s, rmse=rmse_rw, ratio=1.0, n=len(e)))
            for m in models:
                st, p2, p1 = dm_test(e[m], e["RW"], h)
                rows.append(dict(model=m, h=h, series=s, rmse=np.sqrt((e[m] ** 2).mean()),
                                 ratio=np.sqrt((e[m] ** 2).mean()) / rmse_rw,
                                 dm=st, p_two=p2, p_better=p1, n=len(e)))
    full = pd.DataFrame(rows)
    full.to_csv(RESULTS / "metrics_full.csv", index=False, float_format="%.4f")

    # ---- pooled over the curve (per-target mean squared error across maturities) ----
    def curve_loss(Ei):
        return (Ei ** 2).groupby(level="target").mean()

    rows = []
    for h in HORIZONS:
        L = curve_loss(E.loc[h])
        out["n_targets"][h] = len(L)
        for m in ["RW"] + models:
            d = L[m] - L["RW"]
            if m == "RW":
                rows.append(dict(model=m, h=h, rmse=np.sqrt(L[m].mean()), ratio=1.0))
                continue
            # DM on curve loss: pass sqrt-loss so that e^2 = loss
            st, p2, p1 = dm_test(np.sqrt(L[m]), np.sqrt(L["RW"]), h)
            nwin = int(((full.query("model==@m and h==@h")["p_better"] < 0.05)).sum())
            nlose = int(((full.query("model==@m and h==@h")["p_better"] > 0.95)).sum())
            rows.append(dict(model=m, h=h, rmse=np.sqrt(L[m].mean()), ratio=np.sqrt(L[m].mean() / L["RW"].mean()),
                             dm=st, p_two=p2, p_better=p1, n_sig_better=nwin, n_sig_worse=nlose))
    curve = pd.DataFrame(rows)
    curve.to_csv(RESULTS / "metrics_curve.csv", index=False, float_format="%.4f")

    # ---- sub-periods ----
    rows = []
    for h in HORIZONS:
        L = curve_loss(E.loc[h])
        for name, (a, b) in SUBPERIODS.items():
            Ls = L.loc[(L.index >= pd.Period(a, "M")) & (L.index <= pd.Period(b, "M"))]
            for m in models:
                st, p2, p1 = dm_test(np.sqrt(Ls[m]), np.sqrt(Ls["RW"]), h) if len(Ls) > 2 * h + 5 else (np.nan,) * 3
                rows.append(dict(model=m, h=h, period=name, n=len(Ls),
                                 ratio=np.sqrt(Ls[m].mean() / Ls["RW"].mean()), p_better=p1))
    sub = pd.DataFrame(rows)
    sub.to_csv(RESULTS / "metrics_subperiod.csv", index=False, float_format="%.4f")

    # ---- interval coverage (Chronos) ----
    if "q10" in f and f["q10"].notna().any():
        c = f.dropna(subset=["q10"]).copy()
        # a few rows have crossing quantiles (median gap 0.04pp): sort row-wise
        c[["q10", "q50", "q90"]] = np.sort(c[["q10", "q50", "q90"]].values, axis=1)
        c = c[c.set_index(["h", "series", "target"]).index.isin(E.index)]
        c["in"] = (c["y"] >= c["q10"]) & (c["y"] <= c["q90"])
        c["width"] = c["q90"] - c["q10"]
        cov = c.groupby(["model", "h"]).agg(coverage=("in", "mean"), width=("width", "mean")).reset_index()
        cov.to_csv(RESULTS / "coverage.csv", index=False, float_format="%.3f")

    # ---- LaTeX tables ----
    write_tables(full, curve, sub, models)
    # ---- figures ----
    FIGURES.mkdir(exist_ok=True, parents=True)
    fig_data(df)
    fig_heatmap(full, models)
    fig_cssed(E, models)
    fig_subperiod(sub, models)
    (RESULTS / "summary.json").write_text(json.dumps(out, indent=1, default=str))
    print(curve.round(3).to_string(index=False))


def stars(p):
    return "^{***}" if p < 0.01 else "^{**}" if p < 0.05 else "^{*}" if p < 0.10 else ""


def fmt(r, p_better):
    s = f"{r:.3f}"
    if p_better < 0.10:
        return f"$\\mathbf{{{s}}}{stars(p_better)}$"
    return f"${s}$"


def write_tables(full, curve, sub, models):
    # Table 1: curve-level ratio vs RW, DM one-sided p, #maturities significantly better / worse
    lines = []
    for m in models:
        cells = []
        for h in HORIZONS:
            r = curve.query("model==@m and h==@h").iloc[0]
            cells.append(f"{fmt(r.ratio, r.p_better)} & {int(r.n_sig_better)}/{int(r.n_sig_worse)}")
        lines.append(f"{m} & " + " & ".join(cells) + r" \\")
    rw = [curve.query("model=='RW' and h==@h").iloc[0].rmse for h in HORIZONS]
    head = " & ".join(f"\\multicolumn{{2}}{{c}}{{$h={h}$}}" for h in HORIZONS)
    body = ("RW RMSE (pp) & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{x:.3f}}}" for x in rw) + r" \\ \midrule" + "\n"
            + "\n".join(lines))
    sub_head = " & ".join(["ratio & W/L"] * len(HORIZONS))
    (RESULTS / "table_curve.tex").write_text(
        "\\begin{tabular}{l" + "rc" * len(HORIZONS) + "}\n\\toprule\n Model & " + head + r" \\" + "\n"
        + " & " + sub_head + r" \\ \midrule" + "\n" + body + "\n\\bottomrule\n\\end{tabular}\n")

    # Table 2: per-maturity ratios for selected maturities at h = 1, 6, 12 (wide)
    sel = ["DGS3MO", "DGS2", "DGS5", "DGS10", "DGS30"]
    for h in HORIZONS:
        lines = []
        for m in models:
            cells = [fmt(*full.query("model==@m and h==@h and series==@s")[["ratio", "p_better"]].iloc[0])
                     for s in SERIES]
            lines.append(f"{m} & " + " & ".join(cells) + r" \\")
        (RESULTS / f"table_full_h{h}.tex").write_text(
            "\\begin{tabular}{l" + "r" * len(SERIES) + "}\n\\toprule\nModel & "
            + " & ".join(LABELS[s] for s in SERIES) + r" \\ \midrule" + "\n" + "\n".join(lines)
            + "\n\\bottomrule\n\\end{tabular}\n")


def fig_heatmap(full, models):
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.8), sharey=True, gridspec_kw={"hspace": 0.38})
    axes = axes.flat
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-0.25, vmax=0.25)
    for ax, h in zip(axes, HORIZONS):
        sub = full[(full.h == h) & (full.model != "RW")]
        R = sub.pivot(index="model", columns="series", values="ratio").loc[models, SERIES]
        P = sub.pivot(index="model", columns="series", values="p_better").loc[models, SERIES]
        im = ax.imshow(np.log(R.values), cmap=CMAP, norm=norm, aspect="auto")
        for i in range(len(models)):
            for j in range(len(SERIES)):
                r, p = R.values[i, j], P.values[i, j]
                txt = f"{r:.2f}".lstrip("0") if r < 1 else f"{r:.2f}"
                star = "**" if p < 0.05 else "*" if p < 0.10 else ""
                ax.text(j, i, txt + star, ha="center", va="center", fontsize=6,
                        color="white" if abs(np.log(r)) > 0.15 else "#191919",
                        fontweight="bold" if star else "normal")
        ax.set_xticks(range(len(SERIES)), [LABELS[s] for s in SERIES], fontsize=6.5)
        ax.set_title(f"h = {h} month{'s' if h > 1 else ''}", fontsize=8)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes = list(fig.axes)
    for ax in axes:
        ax.set_yticks(range(len(models)), models, fontsize=6.5)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.01,
                      ticks=np.log([0.8, 0.9, 1.0, 1.1, 1.25]))
    cb.ax.set_yticklabels(["0.8", "0.9", "1.0", "1.1", "1.25"], fontsize=6)
    cb.set_label("RMSE / RMSE(RW)  (blue = beats RW)", fontsize=6.5)
    cb.outline.set_visible(False)
    fig.savefig(FIGURES / "fig_heatmap.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "fig_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def fig_data(df):
    fig, ax = plt.subplots(figsize=(3.5, 1.9))
    cols = [("DGS3MO", "#257de0"), ("DGS2", "#00b894"), ("DGS10", "#f47230"), ("DGS30", "#6a4ce2")]
    t = df.index.to_timestamp()
    ax.axvspan(pd.Timestamp("2005-01-01"), t[-1], color="#f5f5f5", lw=0)
    ax.text(pd.Timestamp("2005-06-01"), 8.6, "evaluation sample", fontsize=6, color=TXT2)
    for c, col in cols:
        ax.plot(t, df[c], lw=0.9, color=col, label=LABELS[c])
    ax.set_ylabel("Yield (%)", fontsize=7)
    ax.grid(axis="y", color=GRID, lw=0.5)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=6, length=2)
    ax.legend(fontsize=6, frameon=False, ncol=4, loc="upper right", bbox_to_anchor=(1, 1.13))
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_data.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "fig_data.png", bbox_inches="tight")
    plt.close(fig)


PAL = {"LSTM": "#257de0", "C2-FT-MV": "#f47230", "C2-ZS-MV": "#00b894", "Bolt-ZS": "#6a4ce2", "ML-Avg": "#ec4647",
       "DL-VAR(1)": "#191919", "C2-ZS": "#ee7fac", "AR(1)": "#999999"}


def fig_cssed(E, models):
    show = [m for m in ["LSTM", "Bolt-ZS", "C2-FT-MV", "ML-Avg", "DL-VAR(1)"] if m in models]
    panels = [(1, "DGS3MO"), (1, "DGS10"), (6, "DGS3MO"), (6, "DGS10")]
    fig, axes = plt.subplots(2, 2, figsize=(3.5, 2.9), sharex=True)
    for ax, (h, s) in zip(axes.flat, panels):
        e = E.loc[(h, s)]
        t = e.index.to_timestamp()
        for name, (a, b) in [("GFC", ("2007-12", "2009-06")), ("COVID", ("2020-02", "2020-04")),
                             ("Hikes", ("2022-03", "2023-07"))]:
            ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color="#f0f0f0", lw=0)
        ax.axhline(0, color="#999999", lw=0.6)
        for m in show:
            ax.plot(t, (e["RW"] ** 2 - e[m] ** 2).cumsum(), lw=1.1, color=PAL[m], label=m)
        ax.set_title(f"{LABELS[s]} yield, h = {h}", fontsize=7.5)
        ax.grid(axis="y", color=GRID, lw=0.5)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=6, length=2)
        ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in (2005, 2010, 2015, 2020, 2025)],
                      ["2005", "2010", "2015", "2020", "2025"])
    for ax in axes[:, 0]:
        ax.set_ylabel("CSSED vs RW (pp$^2$)", fontsize=6.5)
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=3, fontsize=6, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIGURES / "fig_cssed.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "fig_cssed.png", bbox_inches="tight")
    plt.close(fig)


def fig_subperiod(sub, models):
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.25), sharey=True)
    periods = list(SUBPERIODS)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-0.3, vmax=0.3)
    for ax, h in zip(axes, [1, 12]):
        S = sub[sub.h == h]
        R = S.pivot(index="model", columns="period", values="ratio").loc[models, periods]
        P = S.pivot(index="model", columns="period", values="p_better").loc[models, periods]
        ax.imshow(np.log(R.values), cmap=CMAP, norm=norm, aspect="auto")
        for i in range(len(models)):
            for j in range(len(periods)):
                r, p = R.values[i, j], P.values[i, j]
                star = "*" if (p == p and p < 0.10) else ""
                ax.text(j, i, f"{r:.2f}{star}", ha="center", va="center", fontsize=4.3,
                        color="white" if abs(np.log(r)) > 0.18 else "#191919")
        ax.set_xticks(range(len(periods)), [p.split(" ")[0] for p in periods], rotation=90, fontsize=5.5)
        ax.set_title(f"h = {h}", fontsize=7.5)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_yticks(range(len(models)), models, fontsize=6)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_subperiod.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "fig_subperiod.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
