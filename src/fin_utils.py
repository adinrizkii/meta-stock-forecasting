"""
fin_utils.py - Utilitas penelitian peramalan saham (META & pembanding)
=====================================================================
Prinsip desain (menjawab kritik reviewer):
  1. Tanpa data leakage  : scaler & model hanya dilatih pada data masa lalu;
                           hyperparameter dipilih pada VALIDATION, bukan test.
  2. Target = log-return : stasioner; harga direkonstruksi P_t = P_{t-1}*exp(r_t).
  3. Walk-forward        : model di-refit berkala dengan expanding window.
  4. Pembanding naive    : Random Walk, Historical Mean, ARIMA, XGBoost, MLP, LSTM, GRU.
  5. Multi-seed          : NN dijalankan dengan beberapa seed -> mean +- std.
  6. Uji statistik       : Diebold-Mariano (HLN), Pesaran-Timmermann, binomial, MCS.
  7. Interval prediksi   : split / adaptive conformal (ACI) dengan cek coverage.
"""
from __future__ import annotations

import os
import random
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


# ---------------------------------------------------------------------------
# 0. Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(seed)
        tf.get_logger().setLevel("ERROR")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# 1. Data
# ---------------------------------------------------------------------------
def download_yf(tickers, start, end):
    """Unduh harga penutupan (adjusted) & volume dari Yahoo Finance.
    `end` bersifat inklusif (yfinance memakai end eksklusif, jadi +1 hari)."""
    import yfinance as yf
    end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    raw = yf.download(list(tickers), start=start, end=end_excl, auto_adjust=True,
                      progress=False, group_by="column")
    if isinstance(raw.columns, pd.MultiIndex):
        close, vol = raw["Close"].copy(), raw["Volume"].copy()
    else:  # satu ticker
        close = raw[["Close"]].rename(columns={"Close": tickers[0]})
        vol = raw[["Volume"]].rename(columns={"Volume": tickers[0]})
    close.index = pd.to_datetime(close.index).tz_localize(None)
    vol.index = close.index
    return close.sort_index(), vol.sort_index()


def get_earnings_days(ticker, trading_index, limit=80):
    """Tanggal 'hari reaksi' earnings: jika rilis setelah jam 16:00 ET -> hari bursa berikutnya.
    Jadwal earnings diumumkan jauh hari, sehingga dummy ini bukan look-ahead."""
    import yfinance as yf
    try:
        ed = yf.Ticker(ticker).get_earnings_dates(limit=limit)
    except Exception as e:  # pragma: no cover
        print(f"[peringatan] earnings dates {ticker} gagal diunduh: {e}")
        return pd.DatetimeIndex([])
    if ed is None or len(ed) == 0:
        return pd.DatetimeIndex([])
    idx = pd.DatetimeIndex(ed.index)
    if idx.tz is not None:
        idx = idx.tz_convert("America/New_York")
    out = []
    for ts in idx:
        day = pd.Timestamp(ts.date())
        after_close = ts.hour >= 16 if hasattr(ts, "hour") else True
        pos = trading_index.searchsorted(day, side="right" if after_close else "left")
        if pos < len(trading_index):
            out.append(trading_index[pos])
    return pd.DatetimeIndex(sorted(set(out)))


def log_returns(price: pd.Series) -> pd.Series:
    return np.log(price).diff()


def stationarity_table(series_dict):
    from statsmodels.tsa.stattools import adfuller, kpss
    rows = []
    for name, s in series_dict.items():
        s = s.dropna()
        adf = adfuller(s, autolag="AIC")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                kp = kpss(s, regression="c", nlags="auto")
            kp_stat, kp_p = kp[0], kp[1]
        except Exception:
            kp_stat, kp_p = np.nan, np.nan
        rows.append({"Seri": name, "ADF stat": adf[0], "ADF p-value": adf[1],
                     "KPSS stat": kp_stat, "KPSS p-value": kp_p,
                     "Kesimpulan": "Stasioner" if (adf[1] < 0.05 and (np.isnan(kp_p) or kp_p > 0.05))
                     else "Tidak stasioner"})
    return pd.DataFrame(rows)


def build_features(ret: pd.Series, lookback: int, exog: pd.DataFrame | None = None,
                   exog_lags: int = 1):
    """Baris t: fitur = r_{t-1..t-L} (+ exog_{t-1..t-k}), target = r_t.
    Semua fitur hanya memakai informasi sampai t-1 -> tidak ada look-ahead."""
    cols = {f"r_lag{k}": ret.shift(k) for k in range(1, lookback + 1)}
    X = pd.DataFrame(cols)
    if exog is not None and exog.shape[1] > 0:
        for c in exog.columns:
            if c.startswith("evt_"):  # dummy kalender: dikenal di muka -> pakai nilai hari t
                X[c] = exog[c]
            else:
                for k in range(1, exog_lags + 1):
                    X[f"{c}_lag{k}"] = exog[c].shift(k)
    df = X.copy()
    df["y"] = ret
    df = df.dropna()
    return df.drop(columns="y"), df["y"]


# ---------------------------------------------------------------------------
# 2. Model wrappers (semua bekerja pada return dalam %, scaler di dalam fit)
# ---------------------------------------------------------------------------
class RandomWalk:
    name = "Random Walk"
    def fit(self, X, y): return self
    def predict(self, X): return np.zeros(len(X))


class HistMean:
    name = "Historical Mean"
    def fit(self, X, y):
        self.mu = float(np.mean(y)); return self
    def predict(self, X): return np.full(len(X), self.mu)


class XGBModel:
    name = "XGBoost"
    def __init__(self, n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8,
                 colsample_bytree=0.8, min_child_weight=5, seed=42):
        self.kw = dict(n_estimators=n_estimators, max_depth=max_depth,
                       learning_rate=learning_rate, subsample=subsample,
                       colsample_bytree=colsample_bytree, min_child_weight=min_child_weight,
                       random_state=seed, n_jobs=-1, verbosity=0)
    def fit(self, X, y):
        from xgboost import XGBRegressor
        n_val = max(int(0.15 * len(X)), 10)
        self.m = XGBRegressor(**self.kw, early_stopping_rounds=30, eval_metric="rmse")
        self.m.fit(X[:-n_val], y[:-n_val], eval_set=[(X[-n_val:], y[-n_val:])], verbose=False)
        return self
    def predict(self, X): return self.m.predict(X)


class KerasModel:
    """MLP / LSTM / GRU. Early stopping memakai 15% data TERAKHIR dari window training
    (kronologis, tanpa shuffle antar-waktu)."""
    def __init__(self, kind="MLP", lookback=10, n_exog=0, units=32, layers=1, dropout=0.0,
                 activation="relu", lr=1e-3, optimizer="adam", epochs=150, batch_size=128,
                 patience=10, seed=42):
        self.kind, self.lookback, self.n_exog = kind, lookback, n_exog
        self.units, self.layers, self.dropout = units, layers, dropout
        self.activation, self.lr, self.optimizer = activation, lr, optimizer
        self.epochs, self.batch_size, self.patience, self.seed = epochs, batch_size, patience, seed
        self.name = kind

    def _reshape(self, X):
        if self.kind == "MLP":
            return X
        # lag return -> sekuens (t-L ... t-1), fitur exog ditempel di setiap langkah waktu
        L = self.lookback
        seq = X[:, :L][:, ::-1].reshape(len(X), L, 1)
        if X.shape[1] > L:
            ex = np.repeat(X[:, L:][:, None, :], L, axis=1)
            seq = np.concatenate([seq, ex], axis=2)
        return seq

    def _build(self, input_shape):
        import tensorflow as tf
        from tensorflow import keras
        set_seed(self.seed)
        m = keras.Sequential([keras.Input(shape=input_shape)])
        if self.kind == "MLP":
            for _ in range(self.layers):
                m.add(keras.layers.Dense(self.units, activation=self.activation))
                if self.dropout > 0: m.add(keras.layers.Dropout(self.dropout))
        else:
            Cell = keras.layers.LSTM if self.kind == "LSTM" else keras.layers.GRU
            for i in range(self.layers):
                m.add(Cell(self.units, return_sequences=(i < self.layers - 1)))
                if self.dropout > 0: m.add(keras.layers.Dropout(self.dropout))
        m.add(keras.layers.Dense(1, activation="linear"))
        opt = keras.optimizers.Adam(self.lr) if self.optimizer == "adam" else \
            keras.optimizers.SGD(self.lr, momentum=0.9)
        m.compile(optimizer=opt, loss="mse")
        return m

    def fit(self, X, y):
        from sklearn.preprocessing import StandardScaler
        from tensorflow import keras
        self.sx = StandardScaler().fit(X)
        self.my, self.sy = float(np.mean(y)), float(np.std(y) + 1e-12)
        Xs, ys = self.sx.transform(X), (y - self.my) / self.sy
        Xs = self._reshape(Xs)
        n_val = max(int(0.15 * len(Xs)), 10)
        self.m = self._build(Xs.shape[1:])
        es = keras.callbacks.EarlyStopping(patience=self.patience, restore_best_weights=True)
        self.m.fit(Xs[:-n_val], ys[:-n_val], validation_data=(Xs[-n_val:], ys[-n_val:]),
                   epochs=self.epochs, batch_size=self.batch_size, shuffle=True,
                   verbose=0, callbacks=[es])
        return self

    def predict(self, X):
        Xs = self._reshape(self.sx.transform(X))
        return self.m.predict(Xs, verbose=0, batch_size=1024).ravel() * self.sy + self.my


class ARIMAModel:
    """ARIMA(p,0,q) pada return. Orde dipilih via AIC pada data training saja.
    Dalam walk-forward: refit berkala, di antara refit state diperbarui (append, refit=False)."""
    name = "ARIMA"
    def __init__(self, order=None, max_p=3, max_q=3):
        self.order, self.max_p, self.max_q = order, max_p, max_q

    @staticmethod
    def select_order(y, max_p=3, max_q=3):
        from statsmodels.tsa.arima.model import ARIMA
        warnings.simplefilter("ignore")
        best, best_aic = (0, 0, 0), np.inf
        for p in range(max_p + 1):
            for q in range(max_q + 1):
                try:
                    aic = ARIMA(y, order=(p, 0, q), trend="c").fit().aic
                    if aic < best_aic:
                        best, best_aic = (p, 0, q), aic
                except Exception:
                    pass
        return best


# ---------------------------------------------------------------------------
# 3. Walk-forward evaluation
# ---------------------------------------------------------------------------
def walk_forward(factory, X: pd.DataFrame, y: pd.Series, start_date, refit_every=21,
                 min_train=200, verbose=False):
    """Prediksi 1-langkah untuk setiap t >= start_date.
    Model di-refit setiap `refit_every` hari pada SEMUA data sebelum t (expanding window)."""
    Xv, yv = X.values.astype("float32"), y.values.astype("float32")
    start = int(np.searchsorted(y.index, pd.Timestamp(start_date)))
    preds = np.full(len(y) - start, np.nan)
    for b, s in enumerate(range(start, len(y), refit_every)):
        e = min(s + refit_every, len(y))
        if s < min_train:
            raise ValueError("Data training terlalu sedikit untuk walk-forward.")
        model = factory().fit(Xv[:s], yv[:s])
        preds[s - start:e - start] = model.predict(Xv[s:e])
        if verbose:
            print(f"  blok {b+1}: train s/d {y.index[s-1].date()}, prediksi {y.index[s].date()}–{y.index[e-1].date()}")
    return pd.Series(preds, index=y.index[start:], name="pred")


def walk_forward_arima(y: pd.Series, start_date, order, refit_every=21):
    from statsmodels.tsa.arima.model import ARIMA
    warnings.simplefilter("ignore")
    start = int(np.searchsorted(y.index, pd.Timestamp(start_date)))
    yv = y.values.astype(float)
    preds = []
    for s in range(start, len(y), refit_every):
        e = min(s + refit_every, len(y))
        res = ARIMA(yv[:s], order=order, trend="c").fit()
        for t in range(s, e):
            preds.append(float(res.forecast(1)[0]))
            res = res.append([yv[t]], refit=False)
    return pd.Series(preds, index=y.index[start:], name="pred")


def multi_seed(factory_with_seed, X, y, start_date, seeds, refit_every=21, verbose=True, min_train=200):
    """Jalankan walk-forward untuk beberapa seed. Return DataFrame (kolom = seed)."""
    out = {}
    for i, sd in enumerate(seeds):
        if verbose:
            print(f"    seed {sd} ({i+1}/{len(seeds)})", end="\r")
        out[sd] = walk_forward(lambda: factory_with_seed(sd), X, y, start_date, refit_every, min_train)
    if verbose:
        print()
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# 4. Metrik & uji statistik
# ---------------------------------------------------------------------------
def price_from_returns(pred_ret_pct: pd.Series, price: pd.Series):
    """P_hat_t = P_{t-1} * exp(r_hat_t/100)."""
    prev = price.shift(1).reindex(pred_ret_pct.index)
    return prev * np.exp(pred_ret_pct / 100.0)


def mape(a, f):
    a, f = np.asarray(a), np.asarray(f)
    return float(np.mean(np.abs((a - f) / a)) * 100)


def directional_accuracy(actual, pred):
    a, p = np.sign(actual), np.sign(pred)
    mask = p != 0
    if mask.sum() == 0:
        return np.nan, np.nan
    hits = (a[mask] == p[mask]).sum()
    n = mask.sum()
    pval = stats.binomtest(int(hits), int(n), 0.5, alternative="greater").pvalue
    return hits / n, pval


def pesaran_timmermann(actual, pred):
    """Uji Pesaran-Timmermann (1992): H0 = arah prediksi independen dari arah aktual."""
    a, p = (np.asarray(actual) > 0).astype(float), (np.asarray(pred) > 0).astype(float)
    n = len(a)
    if p.std() == 0:
        return np.nan, np.nan
    pa, pp = a.mean(), p.mean()
    p_hat = (a == p).mean()
    p_star = pa * pp + (1 - pa) * (1 - pp)
    v_hat = p_star * (1 - p_star) / n
    v_star = ((2 * pa - 1) ** 2 * pp * (1 - pp) / n + (2 * pp - 1) ** 2 * pa * (1 - pa) / n
              + 4 * pa * pp * (1 - pa) * (1 - pp) / n ** 2)
    stat = (p_hat - p_star) / np.sqrt(max(v_hat - v_star, 1e-12))
    return stat, 1 - stats.norm.cdf(stat)


def diebold_mariano(e1, e2, h=1, power=2, alternative="less"):
    """DM test dengan koreksi Harvey-Leybourne-Newbold (1997).
    d = |e1|^p - |e2|^p.  alternative='less' -> H1: model 1 lebih akurat dari model 2."""
    e1, e2 = np.asarray(e1), np.asarray(e2)
    d = np.abs(e1) ** power - np.abs(e2) ** power
    n, dbar = len(d), d.mean()
    gamma = [np.mean((d[k:] - dbar) * (d[:n - k] - dbar)) for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        return np.nan, np.nan
    dm = dbar / np.sqrt(var)
    hln = dm * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    if alternative == "less":
        p = stats.t.cdf(hln, df=n - 1)
    elif alternative == "greater":
        p = 1 - stats.t.cdf(hln, df=n - 1)
    else:
        p = 2 * (1 - stats.t.cdf(abs(hln), df=n - 1))
    return hln, p


def evaluate(preds: dict, ret_pct: pd.Series, price: pd.Series, idx, benchmark="Random Walk"):
    """preds: {nama: Series prediksi return %}. Return tabel metrik pada indeks `idx`."""
    rows = []
    a = ret_pct.loc[idx].values
    pa = price.loc[idx].values
    e_bench = a - preds[benchmark].loc[idx].values
    for name, p in preds.items():
        pv = p.loc[idx].values
        e = a - pv
        ph = price_from_returns(p.loc[idx], price).values
        da, da_p = directional_accuracy(a, pv)
        pt, pt_p = pesaran_timmermann(a, pv)
        dm, dm_p = (np.nan, np.nan) if name == benchmark else diebold_mariano(e, e_bench)
        rows.append({
            "Model": name,
            "RMSE harga": np.sqrt(np.mean((pa - ph) ** 2)),
            "MAE harga": np.mean(np.abs(pa - ph)),
            "MAPE harga (%)": mape(pa, ph),
            "RMSE return (%)": np.sqrt(np.mean(e ** 2)),
            "Theil U2 (vs RW)": np.sqrt(np.mean(e ** 2)) / np.sqrt(np.mean(e_bench ** 2)),
            "Dir. Acc.": da, "Binom p": da_p, "PT p": pt_p,
            "DM stat (vs RW)": dm, "DM p (H1: lebih baik)": dm_p,
        })
    return pd.DataFrame(rows).set_index("Model")


def model_confidence_set(losses: pd.DataFrame, size=0.10, reps=2000, block=10, seed=42):
    """Hansen-Lunde-Nason (2011) MCS via paket `arch`. losses: kolom = model."""
    from arch.bootstrap import MCS
    mcs = MCS(losses, size=size, reps=reps, block_size=block, method="R", seed=seed)
    mcs.compute()
    pv = mcs.pvalues.rename(columns={"Pvalue": "MCS p-value"})
    pv["Dalam MCS (90%)"] = pv.index.isin(mcs.included)
    return pv.sort_values("MCS p-value", ascending=False)


# ---------------------------------------------------------------------------
# 5. Hyperparameter search (pada VALIDATION saja)
# ---------------------------------------------------------------------------
def random_search(build_fn, space: dict, ret_pct, exog, train_end, val_end, n_iter=20,
                  seeds=(0, 1), rng_seed=42, verbose=True):
    """Train <= train_end, evaluasi RMSE return pada (train_end, val_end]. Test TIDAK disentuh."""
    rng = np.random.default_rng(rng_seed)
    keys = list(space)
    combos, seen = [], set()
    while len(combos) < n_iter and len(seen) < np.prod([len(v) for v in space.values()]):
        c = tuple(space[k][rng.integers(len(space[k]))] for k in keys)
        if c not in seen:
            seen.add(c); combos.append(dict(zip(keys, c)))
    results = []
    for i, cfg in enumerate(combos):
        X, y = build_features(ret_pct, cfg["lookback"], exog)
        tr = y.index <= pd.Timestamp(train_end)
        va = (y.index > pd.Timestamp(train_end)) & (y.index <= pd.Timestamp(val_end))
        scores = []
        for sd in seeds:
            m = build_fn(cfg, X.shape[1], sd).fit(X.values[tr].astype("float32"), y.values[tr])
            p = m.predict(X.values[va].astype("float32"))
            scores.append(np.sqrt(np.mean((y.values[va] - p) ** 2)))
        results.append({**cfg, "val_RMSE": float(np.mean(scores)), "val_RMSE_std": float(np.std(scores))})
        if verbose:
            print(f"  [{i+1}/{len(combos)}] {cfg} -> val RMSE {np.mean(scores):.4f}")
    return pd.DataFrame(results).sort_values("val_RMSE").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 6. Conformal prediction intervals
# ---------------------------------------------------------------------------
def split_conformal(resid_calib, alpha=0.05):
    r = np.abs(np.asarray(resid_calib))
    n = len(r)
    q = np.quantile(r, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n))
    return q


def adaptive_conformal(pred: pd.Series, actual: pd.Series, n_calib: int, alpha=0.05,
                       gamma=0.005, window=250):
    """Adaptive Conformal Inference (Gibbs & Candes, 2021).
    n_calib observasi pertama hanya untuk kalibrasi awal; interval dievaluasi setelahnya."""
    e = (actual - pred).values
    a_t = alpha
    lo, hi, cover = [], [], []
    for t in range(n_calib, len(e)):
        past = np.abs(e[max(0, t - window):t])
        level = np.clip(1 - a_t, 0, 1)
        q = np.quantile(past, level) if level < 1 else past.max() * 1.5
        l, u = pred.iloc[t] - q, pred.iloc[t] + q
        err = int(not (l <= actual.iloc[t] <= u))
        a_t = a_t + gamma * (alpha - err)
        lo.append(l); hi.append(u); cover.append(1 - err)
    idx = pred.index[n_calib:]
    return pd.DataFrame({"lower": lo, "upper": hi, "covered": cover}, index=idx)


def naive_interval(pred: pd.Series, rmse, z=1.96):
    return pd.DataFrame({"lower": pred - z * rmse, "upper": pred + z * rmse}, index=pred.index)


def interval_report(name, iv: pd.DataFrame, actual: pd.Series, price: pd.Series | None = None):
    act = actual.reindex(iv.index)
    cov = ((act >= iv["lower"]) & (act <= iv["upper"])).mean()
    width = (iv["upper"] - iv["lower"]).mean()
    row = {"Metode": name, "Coverage": cov, "Lebar rata-rata (return %)": width}
    if price is not None:
        prev = price.shift(1).reindex(iv.index)
        row["Lebar rata-rata (USD)"] = (prev * (np.exp(iv["upper"] / 100) - np.exp(iv["lower"] / 100))).mean()
    return row


# ---------------------------------------------------------------------------
# 7. Backtest nilai ekonomi
# ---------------------------------------------------------------------------
def backtest(pred_ret_pct: pd.Series, actual_ret_pct: pd.Series, cost_bps=10, mode="long_flat"):
    """Posisi ditentukan dari prediksi r_hat_t (dibuat dengan info s/d t-1), dieksekusi di close t-1.
    Biaya transaksi `cost_bps` per perubahan posisi (satu arah)."""
    p = pred_ret_pct.values
    pos = (p > 0).astype(float) if mode == "long_flat" else np.sign(p)
    simple = np.expm1(actual_ret_pct.reindex(pred_ret_pct.index).values / 100)
    turnover = np.abs(np.diff(np.r_[0.0, pos]))
    strat = pos * simple - turnover * cost_bps / 1e4
    return pd.Series(strat, index=pred_ret_pct.index)


def perf_stats(r: pd.Series, name=""):
    r = r.dropna()
    ann = 252
    cum = (1 + r).cumprod()
    dd = cum / cum.cummax() - 1
    mu, sd = r.mean() * ann, r.std() * np.sqrt(ann)
    return {"Strategi": name,
            "Return tahunan (%)": ((cum.iloc[-1]) ** (ann / len(r)) - 1) * 100,
            "Volatilitas tahunan (%)": sd * 100,
            "Sharpe": mu / sd if sd > 0 else np.nan,
            "Max drawdown (%)": dd.min() * 100,
            "Total return (%)": (cum.iloc[-1] - 1) * 100}


def sharpe_diff_bootstrap(r1, r2, reps=2000, block=10, seed=42):
    """p-value (satu sisi) H1: Sharpe(r1) > Sharpe(r2), stationary bootstrap."""
    from arch.bootstrap import StationaryBootstrap
    x = pd.concat([r1, r2], axis=1).dropna().values
    def sr(a): return a.mean() / a.std() * np.sqrt(252) if a.std() > 0 else 0.0
    obs = sr(x[:, 0]) - sr(x[:, 1])
    bs = StationaryBootstrap(block, x, seed=seed)
    diffs = np.array([sr(d[0][0][:, 0]) - sr(d[0][0][:, 1]) for d in bs.bootstrap(reps)])
    return obs, float(np.mean(diffs - obs >= obs))


# ---------------------------------------------------------------------------
# 8. Peramalan multi-langkah + interval conformal per horizon
# ---------------------------------------------------------------------------
def recursive_forecast(model, last_returns: np.ndarray, lookback: int, horizon: int):
    """Hanya untuk model berfitur lag return saja."""
    hist = list(last_returns[-lookback:])
    out = []
    for _ in range(horizon):
        x = np.array(hist[-lookback:][::-1], dtype="float32").reshape(1, -1)  # r_lag1..r_lagL
        r = float(model.predict(x)[0])
        out.append(r); hist.append(r)
    return np.array(out)


def horizon_errors(model, ret_pct: pd.Series, lookback: int, horizon: int, origins):
    """Galat kumulatif log-return h-langkah (h=1..H) dari model tetap, pada titik asal `origins`.
    Divektorkan: semua origin diprediksi sekaligus per langkah."""
    vals = ret_pct.values.astype("float32")
    pos = np.array([p for p in ret_pct.index.get_indexer(origins)
                    if p - lookback >= 0 and p + horizon <= len(vals)])
    hist = np.stack([vals[p - lookback:p] for p in pos])          # kolom: terlama -> terbaru
    fc = np.zeros((len(pos), horizon), dtype="float32")
    for h in range(horizon):
        x = hist[:, -lookback:][:, ::-1].copy()                   # r_lag1..r_lagL
        fc[:, h] = model.predict(x)
        hist = np.concatenate([hist, fc[:, h:h + 1]], axis=1)
    actual = np.stack([vals[p:p + horizon] for p in pos])
    return np.cumsum(actual, axis=1) - np.cumsum(fc, axis=1)


# ---------------------------------------------------------------------------
# 9. Agregasi multi-seed & gaya grafik
# ---------------------------------------------------------------------------
def evaluate_multi(preds: dict, ret_pct, price, idx, benchmark="Random Walk"):
    """preds: nama -> Series (deterministik) atau DataFrame (kolom = seed).
    Return (mean, std) metrik antar seed."""
    n = max([p.shape[1] if isinstance(p, pd.DataFrame) else 1 for p in preds.values()])
    tabs = []
    for k in range(n):
        d = {nm: (p.iloc[:, k % p.shape[1]] if isinstance(p, pd.DataFrame) else p)
             for nm, p in preds.items()}
        tabs.append(evaluate(d, ret_pct, price, idx, benchmark))
    cat = pd.concat(tabs, keys=range(n))
    g = cat.groupby(level=1, sort=False)
    return g.mean(), g.std().fillna(0.0)


def fmt_mean_std(mean: pd.DataFrame, std: pd.DataFrame, cols=None, digits=4):
    cols = cols or list(mean.columns)
    out = pd.DataFrame(index=mean.index)
    for c in cols:
        out[c] = [f"{m:.{digits}f}" if (s == 0 or np.isnan(s)) else f"{m:.{digits}f} ± {s:.{digits}f}"
                  for m, s in zip(mean[c], std[c])]
    return out


PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GRAY = "#8a8985"


def set_plot_style():
    import matplotlib.pyplot as plt
    from cycler import cycler
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "figure.facecolor": "#fcfcfb",
        "axes.facecolor": "#fcfcfb", "axes.edgecolor": "#c9c8c3", "axes.linewidth": 0.8,
        "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.prop_cycle": cycler(color=PALETTE), "lines.linewidth": 1.6,
        "axes.titleweight": "bold", "axes.titlesize": 12, "axes.labelcolor": "#52514e",
        "xtick.color": "#52514e", "ytick.color": "#52514e", "legend.frameon": False,
        "font.size": 10,
    })