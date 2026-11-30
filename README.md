# META Stock Forecasting: Can Neural Networks Beat a Random Walk?

An audit and leakage-free rebuild of a daily stock-price forecasting project for **Meta Platforms (META)**. An earlier version tuned its neural network on the test set and reported a low RMSE. Measured properly, that model was **no better than tomorrow's price = today's price**. This repository rebuilds the experiment so that every number can be trusted, and reports what holds up.

> **Status:** methodology stage complete. A follow-up with additional features (novelty stage) is in progress.

## Key results

Test period: **2 Jan 2024 – 28 Nov 2025 (480 trading days)**, never used for tuning. Ensembles average 5 random seeds.

| Model | Theil U2 vs random walk ↓ | Diebold–Mariano p (better than RW) | Directional accuracy |
|---|---|---|---|
| **GRU (ensemble)** | **0.9945** | 0.140 | 51.3% |
| MLP (ensemble) | 0.9953 | 0.068 | 53.3% |
| LSTM (ensemble) | 0.9956 | 0.180 | 49.8% |
| Historical mean | 0.9988 | 0.241 | 52.7% |
| ARIMA(3,0,3) | 1.0013 | 0.648 | 51.3% |
| XGBoost (ensemble) | 1.0018 | 0.678 | 52.5% |
| Random walk (baseline) | 1.0000 | – | – |

- **No model beats the random walk significantly.** The best model (GRU) is about 0.5% more accurate, and the Diebold–Mariano test is not significant at 5%. All seven models sit inside the 90% **Model Confidence Set**. This is consistent with weak-form market efficiency for daily returns.
- **Uncertainty is where the gain is.** Adaptive conformal intervals (ACI) hit **94.8% coverage** against a 95% target and are **37% narrower** than the naive ±1.96·RMSE band (average width 8.44% vs 13.45% of return).
- **Audit of the original model:** on its own 80/20 split, the earlier MLP scored RMSE 15.96 vs **15.98 for a random walk**. The headline accuracy was a near-copy of the previous day's price.

<p align="center"><img src="reports/figures/fig3_cssed.png" width="85%"><br><em>Cumulative squared-error gain over the random walk. Gains come in a few jumps, not steadily.</em></p>

<p align="center"><img src="reports/figures/fig5_intervals.png" width="85%"><br><em>Adaptive conformal intervals widen in volatile periods; the naive band stays constant and too wide.</em></p>

## What was fixed

| Problem in the original | Fix in this version |
|---|---|
| Hyperparameters chosen on **test** RMSE (data leakage) | Chronological **train / validation / test** split; tuning on validation only, test touched once |
| No naive baseline | Random walk, historical mean, ARIMA, XGBoost, MLP, LSTM, GRU |
| Target was price (non-stationary) | Target is **log-return**; price rebuilt as P̂ₜ = Pₜ₋₁·exp(r̂ₜ); directional accuracy added |
| One seed, one run | **5 seeds** (mean ± std) plus seed ensembles |
| No significance testing | **Diebold–Mariano (HLN)**, Pesaran–Timmermann, binomial test, **Model Confidence Set** |
| Static split, constant-width interval | **Walk-forward** expanding window with refit every 126 days; **split and adaptive conformal** intervals with coverage checks |

## Method

1. **Data:** daily close for META, 18 May 2012 – 28 Nov 2025 (3,403 days), downloaded with `yfinance`.
2. **Split:** train to 31 Dec 2021, validation 2022–2023, test 2024 – Nov 2025.
3. **Tuning:** random search on validation RMSE, each configuration averaged over 2 seeds (MLP 20 trials, LSTM/GRU 8, XGBoost 10). ARIMA order chosen by AIC on train.
4. **Evaluation:** walk-forward from the start of validation, refitting every 126 trading days on an expanding window; scalers fit on past data only.
5. **Diagnostics:** Ljung–Box and ARCH-LM on test residuals (no remaining autocorrelation, p > 0.9).
6. **Forecast:** 5-day recursive forecast with horizon-specific conformal intervals.

## Repository structure

```
├── notebooks/
│   └── meta_stock_forecasting.ipynb   # full pipeline with outputs (Indonesian comments)
├── src/
│   └── fin_utils.py                   # models, walk-forward, tests, conformal intervals
├── reports/figures/                   # charts used in this README
├── data/README.md                     # how the data is obtained
└── requirements.txt
```

## How to run

The notebook is built for **Google Colab** and downloads the data itself.

1. Open `notebooks/meta_stock_forecasting.ipynb` in Colab and choose **Runtime → Run all**.
2. The first cell installs `yfinance` and `arch`; the second writes `fin_utils.py` next to the notebook.
3. Intermediate results are checkpointed to Google Drive, so a disconnected session resumes where it stopped. Delete the checkpoint folder after changing any setting.

To run locally: `pip install -r requirements.txt`, then run the notebook from the `notebooks/` folder (outside Colab, checkpoints go to a local folder instead).

## Tech stack

Python · pandas · NumPy · TensorFlow/Keras · XGBoost · statsmodels · arch · SciPy · scikit-learn · matplotlib · yfinance

## Author

**Adin Wahyu Rizki** · Statistics, Universitas Sebelas Maret
[Portfolio](https://adinrizkii.github.io) · [LinkedIn](https://www.linkedin.com/in/adinrizki) · [GitHub](https://github.com/adinrizkii)

*For research and learning only. Not investment advice.*
