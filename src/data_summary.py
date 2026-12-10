"""Descriptive statistics quoted in Section II of the report.

ADF unit-root tests, PCA variance shares of the 9 yields, months with an inverted
10Y-3M spread, and the in-sample Nelson-Siegel fit error (lambda = 0.0609).
Writes results/data_summary.json.
"""
import json

import numpy as np
from statsmodels.tsa.stattools import adfuller

from common import MATS, RESULTS, load_data, nelson_siegel_loadings

df = load_data()
Y = df[list(MATS)].values
out = {"n_months": len(df), "start": str(df.index[0]), "end": str(df.index[-1]),
       "n_missing": int(df.isna().sum().sum())}
out["adf_p_level"] = {c: round(float(adfuller(df[c])[1]), 3) for c in ["DGS3MO", "DGS10", "DGS30"]}
out["adf_p_diff"] = {c: round(float(adfuller(df[c].diff().dropna())[1]), 4) for c in ["DGS3MO", "DGS10", "DGS30"]}
s = np.linalg.svd(Y - Y.mean(0), compute_uv=False)
out["pca_var_share"] = (s**2 / (s**2).sum())[:3].round(4).tolist()
out["months_inverted_10y3m"] = int((df["DGS10"] < df["DGS3MO"]).sum())
X = nelson_siegel_loadings(list(MATS.values()))
beta = np.linalg.lstsq(X, Y.T, rcond=None)[0]
out["ns_fit_rmse_bp"] = round(float(np.sqrt(((X @ beta - Y.T) ** 2).mean())) * 100, 1)
out["summary"] = df.describe().T[["mean", "std", "min", "max"]].round(2).to_dict("index")
RESULTS.mkdir(exist_ok=True, parents=True)
(RESULTS / "data_summary.json").write_text(json.dumps(out, indent=1))
print({k: v for k, v in out.items() if k != "summary"})
