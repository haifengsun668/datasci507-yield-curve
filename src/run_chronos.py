"""Chronos foundation-model forecasts (Hugging Face: amazon/chronos-bolt-small, amazon/chronos-2).

Variants (all use only information up to the forecast origin):
  Bolt-ZS      chronos-bolt-small, zero-shot, univariate per maturity
  C2-ZS        chronos-2, zero-shot, univariate per maturity
  C2-ZS-MV     chronos-2, zero-shot, joint (9 maturities) + past covariates BAA10Y, VIXCLS, DFF
  C2-FT-MV     C2-ZS-MV after LoRA fine-tuning on data up to the latest refit date
               (refit every REFIT_YEARS years, expanding window, no look-ahead)

Output: results/forecasts_chronos.csv with columns model, origin, h, series, q10, q50, q90.

Usage:
    python src/run_chronos.py                 # all variants
    python src/run_chronos.py --skip-ft       # zero-shot only (fast)
    python src/run_chronos.py --device cpu
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from common import MATS, MACRO, MAX_H, RESULTS, load_data, origins

Q = [0.1, 0.5, 0.9]
SERIES = list(MATS)


def pick_device(arg):
    if arg != "auto":
        return arg
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def rows_from(model, t, series, q):
    """q: array (n_series, MAX_H, 3)."""
    out = []
    for i, s in enumerate(series):
        for h in range(1, MAX_H + 1):
            out.append((model, str(t), h, s, *q[i, h - 1].tolist()))
    return out


def mv_input(df, t):
    hist = df.loc[:t]
    return {"target": hist[SERIES].values.T.astype(np.float32),
            "past_covariates": {c: hist[c].values.astype(np.float32) for c in MACRO}}


def run_bolt(df, orig, device):
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-small", device_map=device,
                                               torch_dtype=torch.float32)
    rows = []
    for t in orig:
        hist = df.loc[:t, SERIES].values
        ctx = [torch.tensor(hist[:, i], dtype=torch.float32) for i in range(len(SERIES))]
        q, _ = pipe.predict_quantiles(ctx, prediction_length=MAX_H, quantile_levels=Q)
        rows += rows_from("Bolt-ZS", t, SERIES, q.cpu().numpy())
    return rows


def c2_predict(pipe, inputs):
    q, _ = pipe.predict_quantiles(inputs, prediction_length=MAX_H, quantile_levels=Q)
    return [x.cpu().numpy() for x in q]  # each (n_variates, H, 3)


def run_c2(df, orig, device, do_ft, refit_years, ft_steps, ft_lr):
    from chronos import BaseChronosPipeline
    base = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map=device)
    rows = []
    # univariate zero-shot: batch all origins x maturities
    for t in orig:
        hist = df.loc[:t, SERIES].values
        q = c2_predict(base, [hist[:, i].astype(np.float32) for i in range(len(SERIES))])
        rows += rows_from("C2-ZS", t, SERIES, np.stack([x[0] for x in q]))
        q = c2_predict(base, [mv_input(df, t)])[0]
        rows += rows_from("C2-ZS-MV", t, SERIES, q)
    print(f"  C2 zero-shot done ({len(orig)} origins)", flush=True)
    if not do_ft:
        return rows

    # fine-tuning with periodic refits (expanding window, data up to refit date only)
    refit_dates = [o for o in orig if (o.month == 12 and (o.year - orig[0].year) % refit_years == 0)]
    ft_pipe, ft_meta = None, []
    for t in orig:
        if t in refit_dates:
            t0 = time.time()
            train = df.loc[:t]
            ft_pipe = base.fit(
                inputs=[mv_input(train, t)],
                prediction_length=MAX_H,
                finetune_mode="lora",
                learning_rate=ft_lr,
                num_steps=ft_steps,
                batch_size=32,
                output_dir=str(RESULTS / "chronos2_ft" / str(t)),
                remove_printer_callback=True,
            )
            ft_meta.append({"refit": str(t), "n_train_months": len(train),
                            "seconds": round(time.time() - t0, 1)})
            print(f"  fine-tuned at {t} in {time.time() - t0:.0f}s", flush=True)
        q = c2_predict(ft_pipe, [mv_input(df, t)])[0]
        rows += rows_from("C2-FT-MV", t, SERIES, q)
    pd.DataFrame(ft_meta).to_csv(RESULTS / "chronos_ft_log.csv", index=False)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--skip-ft", action="store_true")
    ap.add_argument("--refit-years", type=int, default=5)
    ap.add_argument("--ft-steps", type=int, default=300)
    ap.add_argument("--ft-lr", type=float, default=1e-5)
    a = ap.parse_args()
    device = pick_device(a.device)
    print("device:", device, flush=True)
    torch.manual_seed(0)
    RESULTS.mkdir(exist_ok=True, parents=True)
    df = load_data()
    orig = origins(df.index)
    t0 = time.time()
    rows = run_bolt(df, orig, device)
    print(f"  Bolt done in {time.time() - t0:.0f}s", flush=True)
    rows += run_c2(df, orig, device, not a.skip_ft, a.refit_years, a.ft_steps, a.ft_lr)
    out = pd.DataFrame(rows, columns=["model", "origin", "h", "series", "q10", "q50", "q90"])
    out.to_csv(RESULTS / "forecasts_chronos.csv", index=False, float_format="%.5f")
    print(out.groupby("model").size(), f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
