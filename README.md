# Where do LSTMs and time-series foundation models beat the random walk?
### U.S. Treasury yield-curve forecasting — DATASCI 507 final project (University of Michigan, Fall 2026)

**Author:** Haifeng Sun

This repository compares nine forecasting models for the monthly U.S. Treasury yield curve
(9 maturities, 3M–30Y, 1990–2026) against the **random walk (RW)**, using Diebold–Mariano tests,
regime breakdowns and cumulative squared-error plots to show *where* each model beats the RW.

| Family | Models |
|---|---|
| Benchmarks | Random walk, AR(1), VAR(1), Diebold–Li with AR(1) / VAR(1) factors |
| Deep learning | Multi-output LSTM on yield and macro features (BAA10Y, VIX, fed funds) |
| Hugging Face foundation models | `amazon/chronos-bolt-small` (zero-shot), `amazon/chronos-2` (zero-shot univariate, zero-shot multivariate + covariates, LoRA fine-tuned) |

The report is [`report/report.pdf`](report/report.pdf) (IEEE conference format).

## Headline results (curve-level RMSE relative to RW, targets 2005-01 … 2026-10)

| Model | h=1 | h=3 | h=6 | h=12 |
|---|---|---|---|---|
| AR(1) | 1.005 | 1.007 | 1.005 | 0.996 |
| Diebold–Li VAR(1) | 1.093 | 1.004 | 0.974 | 0.948 |
| **LSTM** | **0.962\*\*\*** | 0.971 | 1.005 | 1.087 |
| **Chronos-Bolt zero-shot** | 1.065 | **0.929\*** | **0.893\*** | **0.869\*\*** |
| Chronos-2 multivariate, LoRA fine-tuned | 1.092 | 0.949 | 0.914 | **0.898\*** |
| **Equal-weight ML combination** | **0.941\*\*** | **0.917\*\*** | **0.907\*** | **0.914\*** |

Stars: Diebold–Mariano (HLN) one-sided test that the model beats RW, \* p<0.10, \*\* p<0.05, \*\*\* p<0.01.
Full results: `results/metrics_*.csv`, `figures/`.

**Where they win:** the LSTM beats the RW one month ahead, Chronos at 3–12 months; both gain mostly at the
short end (3M–1Y, up to 27% lower RMSE) and during fast monetary-policy moves (2008, 2022–23).
Long yields (5Y–30Y) stay close to a random walk.

![RMSE ratio heatmap](figures/fig_heatmap.png)

## Repository layout
```
data/yields_monthly.csv        FRED monthly averages 1990-01..2026-10 (9 yields + BAA10Y, VIXCLS, DFF)
src/common.py                  configuration, data loading, Diebold-Mariano (HLN) test, Nelson-Siegel loadings
src/data_summary.py            descriptive statistics quoted in the report (ADF, PCA, Nelson-Siegel fit)
src/run_baselines.py           RW, AR(1), VAR(1), Diebold-Li (expanding window, iterated forecasts)
src/tune_lstm.py               LSTM hyper-parameter search on a pre-test validation window (2000-2004)
src/run_lstm.py                LSTM: annual re-training, 5-seed ensemble, multi-output
src/run_chronos.py             Chronos-Bolt / Chronos-2 zero-shot and LoRA fine-tuned forecasts
src/robustness.py              robustness: post-2010 sample, MAE loss, rolling 15-year window, Clark-West test
src/evaluate.py                RMSE ratios, DM tests, sub-period analysis, interval coverage, tables, figures
results/                       forecasts_*.csv, metrics_*.csv, coverage.csv, LaTeX tables
figures/                       all figures used in the report (PDF + PNG)
report/                        LaTeX source (IEEEtran) and compiled PDF
```

## Reproduce
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd src
python data_summary.py           # ~2 s
python run_baselines.py          # ~5 s
python tune_lstm.py              # ~1-2 min on 4 CPU cores (writes results/lstm_tuning.json)
python run_lstm.py               # ~3 min on 4 CPU cores
python run_chronos.py            # downloads weights from Hugging Face; zero-shot ~minutes,
                                 # LoRA fine-tuning adds more (use --skip-ft to skip, --device cpu|mps|cuda)
python evaluate.py               # metrics, tables and figures
python run_baselines.py --window 180 && python robustness.py   # robustness table
cd ../report && pdflatex main && bibtex main && pdflatex main && pdflatex main
```
All forecasts are produced at origins 2004-12 … 2026-09 using only data available at the origin
(expanding window). Seeds are fixed; Chronos fine-tuning on Apple-silicon / GPU may differ in the
last decimal.

## Data
Source: FRED (Federal Reserve Bank of St. Louis), series DGS3MO, DGS6MO, DGS1, DGS2, DGS3, DGS5,
DGS7, DGS10, DGS30 (H.15), BAA10Y, VIXCLS, DFF; daily values averaged within each month.
The 30-year bond was not issued from 2002-02 to 2006-01; those 30Y targets are excluded from evaluation.

## Use of generative AI
Claude (Anthropic) was used as a coding and writing assistant (code scaffolding, debugging, drafting
text). All modelling choices, results and references were checked by the author.
