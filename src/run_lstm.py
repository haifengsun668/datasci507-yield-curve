"""LSTM forecasts of the whole yield curve.

For each horizon h a separate network maps a W-month window of features
(monthly changes of the 9 yields and of BAA10Y, VIX, fed funds, plus the yield levels)
to the h-month-ahead *change* of all 9 yields. Forecast = y_t + predicted change.

Training is pseudo out-of-sample: at each annual refit date (December) the network is
re-trained on all windows whose target is observed by that date, then used for the next
12 origins. Features/targets are standardised with training-sample moments only.
The last 15% of training windows (chronologically) are used for early stopping.
Each forecast is the average of an ensemble of N_SEEDS networks.

Output: results/forecasts_lstm.csv (model, origin, h, series, q50) and results/lstm_log.csv.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from common import HORIZONS, MACRO, MATS, RESULTS, load_data, origins

SERIES = list(MATS)
# Default hyper-parameters; overwritten by results/lstm_tuning.json (see tune_lstm.py),
# which selects them on a pre-test validation window (origins 2000-01..2004-11).
CFG = {"W": 24, "hidden": 32, "lr": 1e-3}


def load_cfg():
    p = RESULTS / "lstm_tuning.json"
    if p.exists():
        CFG.update(json.loads(p.read_text())["best"])
    return CFG


class Net(torch.nn.Module):
    def __init__(self, k_in, k_out, hidden=None):
        super().__init__()
        hidden = hidden or CFG["hidden"]
        self.lstm = torch.nn.LSTM(k_in, hidden, batch_first=True)
        self.drop = torch.nn.Dropout(0.2)
        self.head = torch.nn.Linear(hidden, k_out)

    def forward(self, x):
        o, _ = self.lstm(x)
        return self.head(self.drop(o[:, -1]))


def build_features(df):
    d = df[SERIES + MACRO].diff()
    d.columns = [f"d_{c}" for c in d.columns]
    lv = df[SERIES].add_prefix("lvl_")
    return pd.concat([d, lv], axis=1).dropna()


def train_one(Xtr, Ytr, seed, max_epochs=300, patience=25):
    torch.manual_seed(seed)
    n = len(Xtr)
    nv = max(int(0.15 * n), 12)
    Xa, Ya = torch.tensor(Xtr[:-nv]), torch.tensor(Ytr[:-nv])
    Xv, Yv = torch.tensor(Xtr[-nv:]), torch.tensor(Ytr[-nv:])
    net = Net(Xtr.shape[2], Ytr.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=CFG["lr"], weight_decay=1e-4)
    best, best_state, bad = np.inf, None, 0
    g = torch.Generator().manual_seed(seed)
    for ep in range(max_epochs):
        net.train()
        perm = torch.randperm(len(Xa), generator=g)
        for b in range(0, len(Xa), 32):
            idx = perm[b:b + 32]
            opt.zero_grad()
            loss = torch.mean((net(Xa[idx]) - Ya[idx]) ** 2)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = torch.mean((net(Xv) - Yv) ** 2).item()
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: x.clone() for k, x in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, ep + 1, best


def run_horizon(args):
    h, n_seeds = args[:2]
    if len(args) > 2:
        CFG.update(args[2])
    W = CFG["W"]
    torch.set_num_threads(1)
    df = load_data()
    feat = build_features(df)
    Y = df[SERIES]
    fi = feat.index
    orig = args[3] if len(args) > 3 else origins(df.index)
    rows, log = [], []
    nets = mu = sd = ymu = ysd = None
    for t in orig:
        if nets is None or t.month == 12:
            # windows ending at s with target s+h <= t
            ends = [s for s in fi[W - 1:] if s + h <= t]
            Xr = feat.loc[:t].values
            mu, sd = Xr.mean(0), Xr.std(0) + 1e-8
            Xs = (feat.values - mu) / sd
            pos = {p: i for i, p in enumerate(fi)}
            X = np.stack([Xs[pos[s] - W + 1:pos[s] + 1] for s in ends]).astype(np.float32)
            T = np.stack([Y.loc[s + h].values - Y.loc[s].values for s in ends])
            ymu, ysd = T.mean(0), T.std(0) + 1e-8
            Ts = ((T - ymu) / ysd).astype(np.float32)
            nets = []
            for k in range(n_seeds):
                net, ep, vl = train_one(X, Ts, seed=1000 * h + k)
                nets.append(net)
                log.append(dict(h=h, refit=str(t), seed=k, n_train=len(X), epochs=ep, val_mse=vl))
        j = pos[t]
        x = torch.tensor(Xs[j - W + 1:j + 1][None].astype(np.float32))
        with torch.no_grad():
            pred = np.mean([n(x).numpy()[0] for n in nets], 0) * ysd + ymu
        f = Y.loc[t].values + pred
        for i, s in enumerate(SERIES):
            rows.append(("LSTM", str(t), h, s, f[i]))
    return rows, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        cfg = load_cfg()
        print("config:", cfg)
        res = list(ex.map(run_horizon, [(h, a.seeds, cfg) for h in HORIZONS]))
    rows = [r for rr, _ in res for r in rr]
    log = [l for _, ll in res for l in ll]
    RESULTS.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows, columns=["model", "origin", "h", "series", "q50"]).to_csv(
        RESULTS / "forecasts_lstm.csv", index=False, float_format="%.5f")
    pd.DataFrame(log).to_csv(RESULTS / "lstm_log.csv", index=False)
    n_params = sum(p.numel() for p in Net(len(SERIES) * 2 + len(MACRO), len(SERIES)).parameters())
    print(f"done in {time.time() - t0:.0f}s; params per net = {n_params}")


if __name__ == "__main__":
    main()
