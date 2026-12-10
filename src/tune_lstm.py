"""Select LSTM hyper-parameters on a pre-test validation window.

Validation origins 1999-12 .. 2004-11, keeping only forecasts whose target is <= 2004-12,
i.e. strictly before the evaluation sample (first target 2005-01). Criterion: curve RMSE
relative to the random walk, averaged over horizons 1, 3, 6, 12.
Writes results/lstm_tuning.json.
"""
import itertools
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from common import HORIZONS, MATS, RESULTS, load_data
from run_lstm import run_horizon

SERIES = list(MATS)
VAL_END = pd.Period("2004-12", "M")
GRID = [dict(W=w, hidden=k, lr=lr) for w, k, lr in itertools.product([12, 24], [16, 32, 64], [1e-3, 3e-4])]


def main():
    df = load_data()
    orig = [t for t in df.index if pd.Period("1999-12", "M") <= t < VAL_END]
    jobs = [(h, 3, cfg, orig) for cfg in GRID for h in HORIZONS]
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(run_horizon, jobs))
    Y = df[SERIES]
    scores = []
    for (h, _, cfg, _), (rows, _) in zip(jobs, res):
        se, se_rw = [], []
        for _, t, hh, s, f in rows:
            t = pd.Period(t, "M")
            if t + hh > VAL_END:
                continue
            y = Y.loc[t + hh, s]
            se.append((y - f) ** 2)
            se_rw.append((y - Y.loc[t, s]) ** 2)
        scores.append(dict(**cfg, h=h, ratio=float(np.sqrt(np.mean(se) / np.mean(se_rw)))))
    S = pd.DataFrame(scores)
    agg = S.groupby(["W", "hidden", "lr"])["ratio"].mean().reset_index().sort_values("ratio")
    print(agg.to_string(index=False))
    best = agg.iloc[0]
    out = {"best": {"W": int(best.W), "hidden": int(best.hidden), "lr": float(best.lr)},
           "grid": S.to_dict("records"), "criterion": "mean over h of validation curve RMSE / RW"}
    (RESULTS / "lstm_tuning.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
