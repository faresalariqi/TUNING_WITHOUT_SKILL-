# Tuning Without Skill? — code, data and results (release v2.0)

Replication package for *“Tuning Without Skill? Leakage-Free Walk-Forward Evidence on Hyperparameter
Optimization for Daily Directional Forecasting across 19 Assets”* (BEU Fen Bilimleri Dergisi, second revision).

Every table, figure and number in the paper was produced from the files in this package, in **one frozen software
environment** (Python 3.13, scikit-learn 1.9.1, XGBoost 3.4.1, pandas 3.0.5, NumPy 2.5.3, SciPy 1.18.1,
statsmodels 0.15.0, matplotlib 3.11.2). `requirements-lock.txt` lists every installed package version.

## Contents

| Path | What it is |
|---|---|
| `study.py` | Pipeline: features, models, nested walk-forward evaluation, robustness runs (`run`, `leaky`, `overlap`, `stationarity`); options `--drop-features`, `--window`, `--no-tune`, `--with-default`, `--models LR,DT` |
| `stats_rev.py` | Statistics: metrics, bootstrap intervals, paired tests against always-up, Pesaran–Timmermann, HAC and circular-shift tests, Diebold–Mariano, TOST, MDE, selection-optimism decomposition, regime breakdown |
| `round2_analyses.py` | Next-open execution backtest, calibration and decision-threshold analysis, out-of-sample permutation importance |
| `make_sec46.py` | Table 6 (seeds, search budget, reduced feature set) |
| `figures_main.py`, `figures_rev.py` | Figures 2–8 |
| `dashboard.html` | Interactive dashboard: honest vs leaky protocols by asset, model and metric (open in any browser, no installation) |
| `download_data.py` | Downloads the price data from Yahoo Finance |
| `data/raw/*.csv` | Price-data snapshot used in the paper (daily OHLCV, adjusted, 2015-01-01 to 2026-10-12) |
| `results/repro_s42/` | **Main run** of the paper (seed 42) |
| `results/*/` | Predictions and selected hyperparameters of every robustness run |
| `results/original_colab_run/` | Main run of the original submission (Google Colab, different library versions), kept for comparison |
| `stats/` | Output of the statistics scripts for each run |
| `wf_pipeline.ipynb` | Original notebook |

## Reproducing the results

```bash
pip install -r requirements-lock.txt
# the US-listed assets of the original download end on 2026-10-09; data/repro = data/raw truncated at the original end dates
python study.py run --data-dir data/repro --out results/repro_s42 --seed 42 --end 2026-10-12           # main run
python stats_rev.py main results/repro_s42 stats/main_s42
python study.py run --data-dir data/repro --out results/baselines_s42 --models LR,DT --end 2026-10-12   # white-box baselines
python study.py run --data-dir data/repro --out results/novol_s42 --end 2026-10-12 \
    --drop-features vol_20,vol_10,vol_5,atr14_pct,hl_range,upper_shadow,lower_shadow                    # reduced feature set
for s in 1 2 3 4; do python study.py run --data-dir data/repro --out results/seed_$s --seed $s --end 2026-10-12; done
python study.py run --data-dir data/repro --out results/budget48_def --n-iter 48 --with-default --end 2026-10-12
python study.py run --data-dir data/raw --out results/extended --start 2015-01-01 --end 2026-10-12 --test-len 252
python study.py run --data-dir data/raw --out results/ext_rolling_def --start 2015-01-01 --end 2026-10-12 \
    --test-len 252 --window 756 --no-tune                                                                # rolling window
python study.py leaky --data-dir data/raw --out results/leaky --end 2026-10-12
python study.py overlap --data-dir data/raw --out results/overlap --end 2026-10-12
python study.py stationarity --data-dir data/raw --out results/stationarity --end 2026-10-12
python round2_analyses.py exec    results/repro_s42 data/repro stats/round2
python round2_analyses.py calib   results/repro_s42 data/repro stats/round2
python round2_analyses.py permimp results/repro_s42 data/repro stats/round2
python make_sec46.py
```

To create `data/repro`, copy `data/raw` and drop rows after 2026-10-09 for the US-listed assets (AAPL, MSFT, NVDA,
AMZN, JPM, XOM, JNJ, TSLA, SPY, QQQ, IWM, EEM, TLT, GLD, USO).

On a 2-core machine the main run takes about 25 minutes; all runs together take about 8 hours.
