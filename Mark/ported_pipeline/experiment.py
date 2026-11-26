# Original version ported from Mihika's work (branch: origin/claude/clever-carson-l95hmf)
"""Volatility-forecasting experiment runner.

One pipeline for every horizon: load bars (memory-safe), build/cache features,
split with a purged expanding-window walk-forward CV, fit every registered
model on identical folds, and save tidy results that ``reporting.py`` turns
into tables and figures.

Why purged: the target at time t is realized volatility over (t, t + h], so a
training row whose label window reaches into the test block has seen test-period
returns. Any training row with ``target_end >= first test time`` is dropped.

Run from the shell (keeps heavy work out of a notebook kernel):

    python experiment.py --horizons 5m 1h --output results/main
    python experiment.py --quick --horizons 1d
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from anomaly_flag import episodes, fit_flag, to_ns
from forecast_data import (
    FX_SPECS,
    SPECS,
    ForecastDataset,
    ForecastSpec,
    build_dataset,
    duration_steps,
    fetch_binance_bars,
    fetch_binance_klines_hourly,
    fetch_dukascopy_hourly,
    future_drawdown_targets,
    fx_daily_from_hourly,
    fx_hourly_channels,
    levy_feature_names,
    load_or_download_yahoo,
    pair_cross_term_metadata,
)
from models_and_metrics import (
    EPS,
    evaluate_garch,
    evaluate_garch_rolling,
    evaluate_har_log,
    fit_har_log,
    fit_lstm_tuned,
    fit_mlp,
    fit_mlp_tuned,
    fit_signature_lstm,
    fit_xgb,
    fit_xgb_tuned,
    inner_holdout,
    predict_har_log,
)

LOGGER = logging.getLogger(__name__)

FEATURE_VERSION = 2  # bump to invalidate cached feature files
HORIZON_LABELS = {
    "5m": "5 min", "1h": "1 hour", "1d": "1 day", "7d": "7 day", "30d": "30 day",
    # same rows, target and baselines as the daily horizons, signature built from hourly paths
    "1d_i": "1 day (intraday paths)", "7d_i": "7 day (intraday paths)", "30d_i": "30 day (intraday paths)",
    # FX (asset="fx"): windows and horizons in trading days
    "5d": "5 day", "22d": "22 day", "5d_i": "5 day (intraday paths)", "22d_i": "22 day (intraday paths)",
}
BINANCE_HORIZONS = ("5m", "1h")
INTRADAY_PATH_HORIZONS = ("1d_i", "7d_i", "30d_i", "5d_i", "22d_i")
DAILY_HORIZONS = ("1d", "7d", "30d", "5d", "22d") + INTRADAY_PATH_HORIZONS
MAIN_HORIZONS = ("5m", "1h", "1d", "7d", "30d")
FX_MAIN_HORIZONS = ("1d", "5d", "22d")  # no tick-data horizons for FX in this pipeline
ASSETS = ("crypto", "fx")


def base_key(horizon: str) -> str:
    return horizon[:-2] if horizon.endswith("_i") else horizon


def per_horizon(table: dict, horizon: str):
    """Look up a per-horizon setting; the intraday-path variants share their daily horizon's."""
    return table[horizon] if horizon in table else table[base_key(horizon)]


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------


@dataclass
class ExperimentConfig:
    # "crypto": BTC (Binance + Yahoo, the original study). "fx": an FX pair from Dukascopy hourly
    # bars (daily bars built from them), with 1 / 5 / 22 trading-day windows and horizons.
    asset: str = "crypto"
    fx_symbol: str = "EURUSD"
    fx_start: str = "2012-01-01"
    # FX only: also load the bid-ask spread and add the time-of-day-adjusted channels
    # (forecast_data.fx_hourly_channels), which the path dims price_sa / range_sa / spread need.
    fx_channels: bool = False
    horizons: tuple = MAIN_HORIZONS
    n_folds: int = 3
    min_train_rows: int = 50

    # data
    symbol: str = "BTCUSDT"
    binance_start: str = "2026-07-01"
    binance_end: str = "2026-09-15"
    ticker: str = "BTC-USD"
    yahoo_start: str = "2015-01-01"
    yahoo_end: str | None = None  # None -> today
    # Hourly bars (Binance 1-minute klines) for the *_i horizons: signatures from intraday paths
    intraday_start: str = "2017-08-01"
    intraday_end: str | None = None  # None -> same as yahoo_end / today
    # Second asset (e.g. "ETHUSDT") for cross-asset signature/Levy/HAR-X features on the *_i horizons
    pair_symbol: str | None = None
    # Target number of forecast rows per horizon; the sampling stride is chosen
    # to hit it (None = every bar). Purging handles the label overlap.
    target_rows: dict = field(
        default_factory=lambda: {"5m": 4000, "1h": 4000, "1d": None, "7d": None, "30d": None}
    )

    # What is forecast: "vol" (realized volatility, the default), "drawdown" (max drawdown of the log
    # price over the horizon, from hourly closes) or "drawdown_ratio" (that drawdown / the realized
    # volatility of the same window: the shape of the path with its scale removed). The drawdown
    # targets need the hourly bars, so they run on the *_i horizons only.
    target: str = "vol"

    # models
    models: tuple | None = None  # None -> every registered model valid for the horizon
    torch_epochs: int = 200
    weight_decay: dict = field(
        default_factory=lambda: {"5m": 1e-4, "1h": 1e-4, "1d": 1e-4, "7d": 5e-4, "30d": 1e-3, "5d": 5e-4, "22d": 1e-3}
    )
    lstm_sub_window: dict = field(
        default_factory=lambda: {"5m": "30min", "1h": "6h", "1d": "5D", "7d": "5D", "30d": "5D", "5d": "5D", "22d": "5D"}
    )
    xgb_estimators: int = 500  # max trees (early stopping picks the number when tuning)
    seed: int = 42
    # Tune XGBoost / MLP / LSTM with a small grid + early stopping on a purged inner
    # holdout (the same effort Ridge gets from its inner CV). False = fixed settings.
    tune_nonlinear: bool = True
    nn_patience: int = 20
    # GARCH(1,1) is refit every `garch_refit_every` rows on the trailing `garch_window` returns
    garch_window: int = 1000
    garch_refit_every: int = 30

    # Per-horizon overrides of the main signature spec, e.g. {"1d": {"depth": 2, "lead_lag": False}}.
    # Any ForecastSpec field except sample_stride (use target_rows) can be set; the default
    # spec is depth 3, lead-lag + time augmentation, and the horizon's full path dimensions.
    spec_overrides: dict = field(default_factory=dict)

    # ablations (signature level / augmentation / dimensions), same folds
    run_ablations: bool = True
    ablation_models: tuple = ("Ridge | signature",)
    # Ablations on the intraday (*_i) horizons: {setting name: intraday path dims}. Empty = none.
    # They use "Ridge | intraday signature" and also run the signature-level and augmentation checks.
    intraday_ablation_dims: dict = field(default_factory=dict)

    # HMM anomaly flag (see anomaly_flag.py), added as an input to the forecasts
    use_flag: bool = True
    # Anomaly scores selected by the anomaly/ study, used on the *_i horizons (same post-2017 rows)
    use_anomaly: bool = False
    anomaly_selection: str | None = None  # path to anomaly/results/anomaly/best_configs.json
    anomaly_flag_rate: float = 0.05  # flag = score above the training rows' 95th percentile
    flag_states: int = 3  # the flag marks the highest-volatility state
    flag_features: tuple = ("ret", "log_range", "rel_volume", "flow_imbalance", "trailing_vol")
    flag_threshold: float = 0.5  # flag = filtered P(stress state) >= threshold
    flag_restarts: int = 3
    flag_freq: dict = field(  # cadence of the HMM's observations
        default_factory=lambda: {"5m": "15min", "1h": "1h", "1d": "1D", "7d": "1D", "30d": "1D", "5d": "1D", "22d": "1D"}
    )

    # io
    data_dir: str = "data"
    cache_dir: str = "cache"
    output_dir: str = "results/main"
    force_download: bool = False
    resume: bool = True

    def quick(self) -> "ExperimentConfig":
        """Small, fast variant for checking that everything runs."""
        end = pd.Timestamp(self.binance_end)
        return replace(
            self,
            binance_start=str((end - pd.Timedelta(days=9)).date()),
            yahoo_start="2021-01-01",
            target_rows={h: 800 for h in MAIN_HORIZONS},
            intraday_start="2022-01-01",
            torch_epochs=25,
            xgb_estimators=100,
            output_dir=self.output_dir + "_quick",
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "ExperimentConfig":
        d = json.loads(Path(path).read_text())
        for k in ("horizons", "models", "ablation_models", "flag_features"):
            if d.get(k) is not None:
                d[k] = tuple(d[k])
        return cls(**d)

    def to_json(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2))


# --------------------------------------------------------------------------
# Purged expanding-window walk-forward CV
# --------------------------------------------------------------------------


@dataclass
class Fold:
    number: int
    train: np.ndarray
    test: np.ndarray


def purged_walk_forward(
    times,
    target_end,
    n_folds: int,
    min_train_rows: int = 50,
    strict: bool = True,
) -> list[Fold]:
    """Expanding-window folds over n_folds + 1 consecutive blocks (block 0 is
    train-only). For each fold the train set is everything before the test block
    minus rows whose label window (``target_end``) reaches the first test time."""
    n = len(times)
    edges = np.linspace(0, n, n_folds + 2).astype(int)
    folds = []
    for k in range(n_folds):
        test = np.arange(edges[k + 1], edges[k + 2])
        if len(test) == 0:
            continue
        before = np.arange(0, edges[k + 1])
        train = before[np.asarray(target_end[before] < times[test[0]])]
        if len(train) < min_train_rows:
            if strict:
                raise ValueError(
                    f"Fold {k + 1} has only {len(train)} training rows after purging "
                    f"(need {min_train_rows}); use fewer folds or more data."
                )
            continue
        folds.append(Fold(k + 1, train, test))
    return folds


def fit_ridge(X, y, times, target_end, alphas=None, inner_splits: int = 5) -> Pipeline:
    """Ridge with alpha chosen by an inner purged walk-forward CV on the
    training rows only (the inner CV has the same label overlap as the outer)."""
    alphas = np.logspace(-4, 4, 9) if alphas is None else alphas
    pipe = Pipeline([("scale", StandardScaler()), ("ridge", Ridge())])
    inner = purged_walk_forward(times, target_end, inner_splits, min_train_rows=10, strict=False)
    if not inner:
        return pipe.set_params(ridge__alpha=1.0).fit(X, y)
    search = GridSearchCV(
        pipe,
        {"ridge__alpha": alphas},
        scoring="neg_mean_squared_error",
        cv=[(f.train, f.test) for f in inner],
        n_jobs=1,
    )
    return search.fit(X, y).best_estimator_


# --------------------------------------------------------------------------
# Model registry: adding a model is adding one ModelSpec
# --------------------------------------------------------------------------


@dataclass
class FoldContext:
    ds: ForecastDataset
    fold: Fold
    horizon_key: str
    horizon_steps: int
    cfg: ExperimentConfig
    returns: pd.Series | None = None
    bars: pd.DataFrame | None = None  # needed by the flag models
    spec: ForecastSpec | None = None
    flag_cache: dict = field(default_factory=dict)  # shared across the models of a fold

    # ---- HMM flag, fit once per fold on data before the test block
    def flag_fit(self):
        key = ("fit", self.fold.number)
        if key not in self.flag_cache:
            c = self.cfg
            self.flag_cache[key] = fit_flag(
                self.bars, per_horizon(c.flag_freq, self.horizon_key), self.ds.times[self.fold.test[0]],
                n_states=c.flag_states, features=c.flag_features, threshold=c.flag_threshold,
                restarts=c.flag_restarts, seed=c.seed,
            )
        return self.flag_cache[key]

    def flag_probs(self) -> np.ndarray:
        """Stress probability for every row, from state bars complete at its known time."""
        return self.flag_fit().at(self.ds.times + pd.Timedelta(self.spec.bar_freq))

    def flag_cols(self) -> np.ndarray:
        """[flag, p_stress] for every row; columns constant in the training rows are dropped."""
        p = self.flag_probs()
        cols = np.column_stack([self.flag_fit().flag(p), p])
        keep = cols[self.fold.train].std(axis=0) > 1e-9
        return cols[:, keep]

    # ---- anomaly score from the anomaly/ study, refit per fold on rows before the test block
    def anomaly_cols(self, which: str) -> np.ndarray:
        """[score percentile, flag] for every row; ``which`` is "sig" (best signature detector) or
        "free" (best signature-free detector) from best_configs.json.

        Raw detector scores (distances, reconstruction errors) are unbounded with heavy tails, so
        they are mapped to their percentile among this fold's training-row scores (0..1, test rows
        beyond the training range clip to 0 or 1) before entering any model. The flag is
        percentile >= 1 - anomaly_flag_rate."""
        key = ("anomaly", which, self.fold.number)
        if key not in self.flag_cache:
            self.flag_cache[key] = _anomaly_scores(self, which)
        score = self.flag_cache[key]
        ref = np.sort(score[self.fold.train])
        pct = np.searchsorted(ref, score, side="right") / len(ref)
        return np.column_stack([pct, (pct >= 1 - self.cfg.anomaly_flag_rate).astype(float)])

    def stress_dataset(self) -> ForecastDataset:
        """Signature features with the stress probability added as a path dimension."""
        key = ("stress", self.fold.number)
        if key not in self.flag_cache:
            c, fit = self.cfg, self.flag_fit()
            bars = self.bars.assign(stress_prob=fit.at(self.bars.index + pd.Timedelta(self.spec.bar_freq)))
            spec = replace(self.spec, dims=tuple(self.spec.dims) + ("stress",))
            extra = "|".join(map(str, [
                self.ds.times[self.fold.test[0]], c.flag_states, c.flag_features, per_horizon(c.flag_freq, self.horizon_key),
                c.flag_restarts, c.seed,
            ]))
            ds = get_dataset(bars, spec, c, include_seq=False,
                             sub_window=per_horizon(c.lstm_sub_window, self.horizon_key), extra=extra)
            if not (ds.times == self.ds.times).all():
                raise RuntimeError("Stress-dimension rows differ from the base dataset.")
            self.flag_cache[key] = ds
        return self.flag_cache[key]

    @property
    def y_train(self):
        return self.ds.y[self.fold.train]

    @property
    def y_test(self):
        return self.ds.y[self.fold.test]

    def features(self, kind: str) -> np.ndarray:
        d = self.ds
        return {
            "stats": d.X_stats,
            "sig": d.X_sig,
            "stats+sig": np.hstack([d.X_stats, d.X_sig]),
            "har": d.X_har,
            "seq": d.X_seq,
            "lag": d.X_lag,
            "multi": d.X_multi,
            "isig": d.X_isig,
            "ilag": d.X_ilag,
            "imulti": d.X_imulti,
            "harrv": d.X_harrv,
            "isig+harrv": None if d.X_isig is None else np.hstack([d.X_isig, d.X_harrv]),
            "pair_sig": d.X_pair_sig,
            "sep_sig": d.X_sep_sig,
            "pair_lag": d.X_pair_lag,
            "levy": d.X_levy,
            "isig+levy": None if (d.X_isig is None or d.X_levy is None) else np.hstack([d.X_isig, d.X_levy]),
            "harx": d.X_harx,
        }[kind]

    def xy(self, kind: str):
        X = self.features(kind)
        return X[self.fold.train], X[self.fold.test]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    fit_predict: Callable[[FoldContext], np.ndarray]
    horizons: tuple | None = None  # None -> every horizon
    needs_seq: bool = False
    needs_flag: bool = False  # uses the HMM anomaly flag
    needs_intraday: bool = False  # uses intraday-path features (only the *_i horizons have them)
    needs_pair: bool = False  # uses second-asset pair features (only when pair_symbol is set on *_i horizons)
    needs_anomaly: bool = False  # uses the anomaly score (use_anomaly, *_i horizons in best_configs.json)
    vol_only: bool = False  # forecasts volatility by construction (GARCH), so skipped for other targets
    default: bool = True  # included when cfg.models is None


def _mean(c):
    return np.full(len(c.fold.test), c.y_train.mean())


def _har(c):
    d, tr, te = c.ds, c.fold.train, c.fold.test
    return evaluate_har_log(
        d.X_har[tr], d.y_har_log[tr], d.X_har[te], c.y_test, c.horizon_steps
    ).predictions


def _garch_rolling(c):
    anchors = pd.DatetimeIndex(c.ds.times[c.fold.test])
    return evaluate_garch_rolling(
        c.returns, anchors, c.y_test, c.horizon_steps, c.cfg.garch_window, c.cfg.garch_refit_every
    ).predictions


def _garch(c):
    times = c.ds.times
    returns_train = c.returns.loc[: times[c.fold.train[-1]]]
    anchors = pd.DatetimeIndex(times[c.fold.test])
    return evaluate_garch(
        returns_train, c.returns, anchors, c.y_test, c.horizon_steps, vol="GARCH"
    ).predictions


def _ridge(kind):
    def run(c):
        Xtr, Xte = c.xy(kind)
        tr = c.fold.train
        model = fit_ridge(Xtr, c.y_train, c.ds.times[tr], c.ds.target_end[tr])
        if kind in ("pair_sig", "levy", "isig+levy"):
            c.flag_cache[("ridge_coef", kind, c.fold.number)] = model.named_steps["ridge"].coef_.copy()
        return model.predict(Xte)

    return run


def _fit_xgb(c, X):
    tr = c.fold.train
    if c.cfg.tune_nonlinear:
        fit, val = inner_holdout(c.ds.times[tr], c.ds.target_end[tr])
        return fit_xgb_tuned(X[tr], c.y_train, fit, val, max_estimators=c.cfg.xgb_estimators,
                             random_state=c.cfg.seed)
    return fit_xgb(X[tr], c.y_train, random_state=c.cfg.seed, n_estimators=c.cfg.xgb_estimators)


def _xgb(kind):
    def run(c):
        X = c.features(kind)
        return _fit_xgb(c, X).predict(X[c.fold.test])

    return run


def _mlp(kind):
    def run(c):
        Xtr, Xte = c.xy(kind)
        tr, seed = c.fold.train, c.cfg.seed + c.fold.number
        if c.cfg.tune_nonlinear:
            fit, val = inner_holdout(c.ds.times[tr], c.ds.target_end[tr])
            model = fit_mlp_tuned(Xtr, c.y_train, fit, val, max_epochs=c.cfg.torch_epochs,
                                  patience=c.cfg.nn_patience, random_state=seed)
        else:
            model = fit_mlp(Xtr, c.y_train, weight_decay=per_horizon(c.cfg.weight_decay, c.horizon_key),
                            epochs=c.cfg.torch_epochs, random_state=seed)
        return model.predict(Xte)

    return run


def _lstm(c):
    Xtr, Xte = c.xy("seq")
    tr, seed = c.fold.train, c.cfg.seed + c.fold.number
    if c.cfg.tune_nonlinear:
        fit, val = inner_holdout(c.ds.times[tr], c.ds.target_end[tr])
        model = fit_lstm_tuned(Xtr, c.y_train, fit, val, max_epochs=c.cfg.torch_epochs,
                               patience=c.cfg.nn_patience, random_state=seed)
    else:
        model = fit_signature_lstm(Xtr, c.y_train, weight_decay=per_horizon(c.cfg.weight_decay, c.horizon_key),
                                   epochs=c.cfg.torch_epochs, random_state=seed)
    return model.predict(Xte)


def _har_intraday(c):
    d, tr, te = c.ds, c.fold.train, c.fold.test
    return evaluate_har_log(
        d.X_harrv[tr], d.y_har_log[tr], d.X_harrv[te], c.y_test, c.horizon_steps
    ).predictions


def _harx(c):
    d, tr, te = c.ds, c.fold.train, c.fold.test
    return evaluate_har_log(
        d.X_harx[tr], d.y_har_log[tr], d.X_harx[te], c.y_test, c.horizon_steps
    ).predictions


# ---- anomaly score in the forecasts: as a feature, as a residual correction, as a regime gate


def _anomaly_settings(cfg):
    """(selection dict, anomaly config) from the anomaly study's output folder."""
    root = Path(__file__).resolve().parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from anomaly.config import AnomalyConfig

    sel_path = Path(cfg.anomaly_selection)
    selection = json.loads(sel_path.read_text())
    conf = sel_path.parent / "config.json"
    return selection, (AnomalyConfig.from_json(conf) if conf.exists() else AnomalyConfig())


def anomaly_available(cfg, horizon_key: str) -> bool:
    if not cfg.use_anomaly or not cfg.anomaly_selection or horizon_key not in INTRADAY_PATH_HORIZONS:
        return False
    if not Path(cfg.anomaly_selection).exists():
        raise FileNotFoundError(f"anomaly_selection not found: {cfg.anomaly_selection}")
    return base_key(horizon_key) in _anomaly_settings(cfg)[0]


def _anomaly_scores(ctx, which: str) -> np.ndarray:
    """Score every vol row with the selected anomaly detector, fit on this fold's training rows.

    Each vol row (day D, known at the end of D) gets the anomaly window that ends with the last
    bar completed by then, exactly as in the anomaly study; nothing later is used."""
    from anomaly import config as AC
    from anomaly import detectors as AD
    from anomaly import features as AF
    from anomaly.run import _rep_of_key

    cfg, ds, fold = ctx.cfg, ctx.ds, ctx.fold
    selection, acfg = _anomaly_settings(cfg)
    hk = base_key(ctx.horizon_key)
    choice = selection[hk]["best_signature" if which == "sig" else "best_signature_free"]
    if acfg.asset != cfg.asset:
        raise ValueError(f"anomaly_selection is from an asset={acfg.asset!r} study but this run is asset={cfg.asset!r}")
    spec = AC.horizon_specs(acfg.asset)[hk]

    cache_key = ("anomaly_rows", which)
    if cache_key not in ctx.flag_cache:
        end = acfg.end or cfg.intraday_end or cfg.yahoo_end or str(pd.Timestamp.now(tz="UTC").date())
        if acfg.asset == "fx":
            channels = getattr(acfg, "fx_channels", False)
            bars = fetch_dukascopy_hourly(acfg.start, end, symbol=acfg.symbol, data_dir=Path(acfg.data_dir) / "dukascopy",
                                          spread=channels)
            bars = fx_hourly_channels(bars) if channels else bars
        else:
            bars = fetch_binance_klines_hourly(acfg.start, end, symbol=cfg.symbol,
                                               data_dir=Path(acfg.data_dir) / "klines", freq=spec.bar_freq)
        known = ds.times + pd.Timedelta(ctx.spec.bar_freq)
        freq = pd.Timedelta(spec.bar_freq)
        pos = np.searchsorted(to_ns(bars.index), to_ns(known - freq), side="right") - 1  # last complete bar
        X, valid = None, pos >= 0
        if choice["Kind"] == "baseline":
            r = AF.bar_returns(bars)
            csum = np.concatenate([[0.0], np.cumsum(r**2)])
            har = [duration_steps(w, spec.bar_freq) for w in spec.har_windows]
            h = duration_steps(spec.horizon, spec.bar_freq)
            valid &= pos + 1 >= max(har)
            p = np.where(valid, pos, max(har))
            X = np.column_stack([np.log((csum[p + 1] - csum[p + 1 - w]) / w + EPS) for w in har])
            fut = np.minimum(p + 1 + h, len(csum) - 1)
            ctx.flag_cache[("anomaly_y", which)] = 0.5 * np.log(csum[fut] - csum[p + 1] + EPS)
        else:
            rep = _rep_of_key(choice["Config"], acfg)
            W = int(round(spec.window * rep.window_mult))
            valid &= pos >= 2 * W - 1  # the trailing-vol normalization needs W earlier bars
            win = AF.extract_windows(bars, pos[valid], W, rep.normalize)
            X = AF.representations(win, rep, spec, acfg.depths, acfg.max_sig_features)[choice["Config"].split(" | ")[0]]
        ctx.flag_cache[cache_key] = (X, valid)
    X, valid = ctx.flag_cache[cache_key]

    score = np.full(len(ds.y), np.nan)
    train_valid = valid[fold.train]
    if choice["Kind"] == "baseline":
        if choice["Config"] == "vol level":
            score[valid] = X[valid, 0]
        else:  # "HAR forecast": the anomaly study's HAR, fit on this fold's training rows
            y = ctx.flag_cache[("anomaly_y", which)]
            A = np.column_stack([np.ones(len(X)), X])
            tr = fold.train[train_valid]
            beta, *_ = np.linalg.lstsq(A[tr], y[tr], rcond=None)
            score[valid] = (A @ beta)[valid]
    else:
        idx = np.cumsum(valid) - 1  # row -> position among valid rows
        model = AD.make(choice["Detector"], acfg).fit(X[idx[fold.train[train_valid]]])
        score[valid] = model.score(X)  # all valid rows, in time order (the HMM needs that)
    fill = np.nanmedian(score[fold.train]) if np.isfinite(score[fold.train]).any() else 0.0
    return np.where(np.isfinite(score), score, fill)


def _har_anomaly(which):
    def run(c):
        d, tr, te = c.ds, c.fold.train, c.fold.test
        X = np.hstack([d.X_har, c.anomaly_cols(which)])
        return evaluate_har_log(X[tr], d.y_har_log[tr], X[te], c.y_test, c.horizon_steps).predictions

    return run


def _ridge_sig_anomaly(which):
    def run(c):
        d, tr, te = c.ds, c.fold.train, c.fold.test
        X = np.hstack([d.X_sig, c.anomaly_cols(which)])
        return fit_ridge(X[tr], c.y_train, d.times[tr], d.target_end[tr]).predict(X[te])

    return run


def _har_anomaly_residual(which):
    """HAR-RV-L, then a Ridge model of its log error from the anomaly score, the flag and
    score x log(HAR forecast); prediction = HAR x exp(predicted error), smearing-corrected."""
    def run(c):
        d, tr, te = c.ds, c.fold.train, c.fold.test
        har = fit_har_log(d.X_har[tr], d.y_har_log[tr])
        base = predict_har_log(har, d.X_har, har.resid, c.horizon_steps)
        cols = c.anomaly_cols(which)
        Z = np.column_stack([cols, cols[:, 0] * np.log(base)])
        # a window that only rises has drawdown 0; log(0) would be an extreme outlier (vol is never 0)
        y = np.where(d.y > 0, d.y, d.y[tr][d.y[tr] > 0].min())
        resid = np.log(y) - np.log(base)
        model = fit_ridge(Z[tr], resid[tr], d.times[tr], d.target_end[tr])
        smear = float(np.mean(np.exp(resid[tr] - model.predict(Z[tr]))))
        return base[te] * np.exp(model.predict(Z[te])) * smear

    return run


def _har_calibrated(c):
    """HAR-RV-L rescaled by its average error on the training rows: the anomaly-residual model with
    no anomaly inputs. If an anomaly-residual model only matches this, its gain was calibration
    (HAR-RV-L overshoots realized volatility), not information from the anomaly score."""
    d, tr, te = c.ds, c.fold.train, c.fold.test
    har = fit_har_log(d.X_har[tr], d.y_har_log[tr])
    base = predict_har_log(har, d.X_har, har.resid, c.horizon_steps)
    return base[te] * float(np.mean(np.maximum(d.y[tr], EPS) / base[tr]))


def _har_anomaly_gated(which):
    """HAR-RV-L whose coefficients may differ when the anomaly flag is on (flag x HAR terms);
    plain HAR-RV-L if fewer than 30 training rows are flagged."""
    def run(c):
        d, tr, te = c.ds, c.fold.train, c.fold.test
        flag = c.anomaly_cols(which)[:, 1:2]
        X = d.X_har if flag[tr].sum() < 30 else np.hstack([d.X_har, flag, d.X_har * flag])
        return evaluate_har_log(X[tr], d.y_har_log[tr], X[te], c.y_test, c.horizon_steps).predictions

    return run


ANOMALY_VARIANTS = {"sig": "signature detector", "free": "signature-free detector"}


def anomaly_model_names() -> list[str]:
    return [n for n, m in MODELS.items() if m.needs_anomaly]


def _har_flag(c):
    d, tr, te = c.ds, c.fold.train, c.fold.test
    X = np.hstack([d.X_har, c.flag_cols()])
    return evaluate_har_log(X[tr], d.y_har_log[tr], X[te], c.y_test, c.horizon_steps).predictions


def _ridge_flag(c):
    d, tr, te = c.ds, c.fold.train, c.fold.test
    X = np.hstack([d.X_sig, c.flag_cols()])
    return fit_ridge(X[tr], c.y_train, d.times[tr], d.target_end[tr]).predict(X[te])


def _xgb_flag(c):
    X = np.hstack([c.ds.X_sig, c.flag_cols()])
    return _fit_xgb(c, X).predict(X[c.fold.test])


def _ridge_stress_dim(c):
    d2, tr, te = c.stress_dataset(), c.fold.train, c.fold.test
    return fit_ridge(d2.X_sig[tr], c.y_train, d2.times[tr], d2.target_end[tr]).predict(d2.X_sig[te])


MODELS: dict[str, ModelSpec] = {
    m.name: m
    for m in [
        ModelSpec("Mean", _mean),
        ModelSpec("HAR-RV-L", _har),
        ModelSpec("GARCH(1,1) | fixed", _garch, horizons=DAILY_HORIZONS, vol_only=True),
        ModelSpec("GARCH(1,1) | rolling refit", _garch_rolling, horizons=DAILY_HORIZONS, vol_only=True),
        ModelSpec("Ridge | stats", _ridge("stats")),
        ModelSpec("Ridge | signature", _ridge("sig")),
        # controls: same Ridge, signature-free features (see forecast_data.lag_bank_features)
        ModelSpec("Ridge | lag bank (matched)", _ridge("lag")),
        ModelSpec("Ridge | multiscale stats", _ridge("multi")),
        ModelSpec("Ridge | stats+signature", _ridge("stats+sig")),
        ModelSpec("XGBoost | stats", _xgb("stats")),
        ModelSpec("XGBoost | signature", _xgb("sig")),
        ModelSpec("MLP | stats", _mlp("stats")),
        ModelSpec("MLP | stats+signature", _mlp("stats+sig")),
        ModelSpec("Signature LSTM", _lstm, needs_seq=True),
        # intraday paths -> daily/weekly forecasts (only on the *_i horizons)
        ModelSpec("HAR-RV-L (intraday RV)", _har_intraday, needs_intraday=True),
        ModelSpec("Ridge | intraday signature", _ridge("isig"), needs_intraday=True),
        ModelSpec("Ridge | intraday lag bank (matched)", _ridge("ilag"), needs_intraday=True),
        ModelSpec("Ridge | intraday multiscale stats", _ridge("imulti"), needs_intraday=True),
        ModelSpec("Ridge | intraday signature + HAR-RV", _ridge("isig+harrv"), needs_intraday=True),
        ModelSpec("HAR-RV-L calibrated", _har_calibrated),
        # nonlinear learners on signatures vs on the matched lag bank (used by the drawdown runs;
        # not part of the default vol model list)
        *[ModelSpec(f"{label} | {name}", fn(kind), needs_intraday=kind.startswith("i"), default=False)
          for label, fn in (("XGBoost", _xgb), ("MLP", _mlp))
          for kind, name in (("sig", "signature"), ("lag", "lag bank (matched)"),
                             ("isig", "intraday signature"), ("ilag", "intraday lag bank (matched)"))
          if (label, kind) != ("XGBoost", "sig")],  # that one is already in the default list
        # anomaly score from the anomaly/ study (signature vs signature-free detector)
        *[ModelSpec(f"{label} [{w}]", fn(w), needs_anomaly=True)
          for w in ANOMALY_VARIANTS
          for label, fn in (("HAR-RV-L + anomaly", _har_anomaly), ("Ridge | signature + anomaly", _ridge_sig_anomaly),
                            ("HAR-RV-L + anomaly residual", _har_anomaly_residual),
                            ("HAR-RV-L | anomaly-gated", _har_anomaly_gated))],
        # with the HMM anomaly flag: as columns, or as an extra signature path dimension
        ModelSpec("HAR-RV-L + flag", _har_flag, needs_flag=True),
        ModelSpec("Ridge | signature + flag", _ridge_flag, needs_flag=True),
        ModelSpec("XGBoost | signature + flag", _xgb_flag, needs_flag=True),
        ModelSpec("Ridge | signature + stress dim", _ridge_stress_dim, needs_flag=True),
        # second-asset (pair_symbol) cross-asset models on the *_i horizons (opt-in: default=False)
        ModelSpec("HAR-X", _harx, needs_intraday=True, needs_pair=True, default=False),
        ModelSpec("Ridge | pair signature", _ridge("pair_sig"), needs_intraday=True, needs_pair=True, default=False),
        ModelSpec("Ridge | separate signatures", _ridge("sep_sig"), needs_intraday=True, needs_pair=True, default=False),
        ModelSpec("Ridge | pair lag bank (matched)", _ridge("pair_lag"), needs_intraday=True, needs_pair=True, default=False),
        ModelSpec("Ridge | Levy", _ridge("levy"), needs_intraday=True, needs_pair=True, default=False),
        ModelSpec("Ridge | intraday signature + Levy", _ridge("isig+levy"), needs_intraday=True, needs_pair=True, default=False),
        ModelSpec("Ridge | HAR-X", _ridge("harx"), needs_intraday=True, needs_pair=True, default=False),
    ]
}


def pair_model_names() -> list[str]:
    return [n for n, m in MODELS.items() if m.needs_pair]


PAIR_MODELS = (
    "Mean", "HAR-RV-L", "HAR-RV-L calibrated", "HAR-RV-L (intraday RV)", "HAR-X",
    "Ridge | signature", "Ridge | intraday signature", "Ridge | intraday lag bank (matched)",
    "Ridge | pair signature", "Ridge | separate signatures", "Ridge | pair lag bank (matched)",
    "Ridge | Levy", "Ridge | intraday signature + Levy", "Ridge | HAR-X",
)


# The drawdown runs: baselines, signature vs signature-free features under three learners, and the
# anomaly score used as in the vol forecasts (see experiment notebook, "Drawdown").
DRAWDOWN_MODELS = (
    "Mean", "HAR-RV-L", "HAR-RV-L calibrated", "HAR-RV-L (intraday RV)",
    "Ridge | stats", "Ridge | signature", "Ridge | lag bank (matched)",
    "Ridge | intraday signature", "Ridge | intraday lag bank (matched)", "Ridge | intraday multiscale stats",
    "XGBoost | signature", "XGBoost | lag bank (matched)", "MLP | signature", "MLP | lag bank (matched)",
    "XGBoost | intraday signature", "XGBoost | intraday lag bank (matched)",
    "MLP | intraday signature", "MLP | intraday lag bank (matched)",
)
TARGETS = ("vol", "drawdown", "drawdown_ratio")


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


def evaluate_models(
    ds: ForecastDataset,
    folds: list[Fold],
    horizon_key: str,
    horizon_steps: int,
    cfg: ExperimentConfig,
    model_names,
    *,
    returns: pd.Series | None = None,
    experiment: str = "Main",
    setting: str = "Main spec",
    keep_predictions: bool = True,
    bars: pd.DataFrame | None = None,
    spec: ForecastSpec | None = None,
    flag_cache: dict | None = None,
):
    rows, preds = [], []
    flag_cache = {} if flag_cache is None else flag_cache
    anomaly_ok = spec is not None and any(MODELS[n].needs_anomaly for n in model_names) and \
        anomaly_available(cfg, horizon_key)
    for fold in folds:
        ctx = FoldContext(ds, fold, horizon_key, horizon_steps, cfg, returns, bars, spec, flag_cache)
        for name in model_names:
            model = MODELS[name]
            if model.horizons is not None and horizon_key not in model.horizons:
                continue
            if model.needs_flag and (not cfg.use_flag or bars is None):
                continue
            if model.needs_intraday and ds.X_isig is None:
                continue  # intraday models need intraday features (only the *_i horizons have them)
            if model.needs_pair and ds.X_pair_sig is None:
                continue
            if model.needs_anomaly and not anomaly_ok:
                continue
            if model.vol_only and cfg.target != "vol":
                continue
            t0 = time.time()
            pred = np.maximum(np.asarray(model.fit_predict(ctx), dtype=float), EPS)
            rows.append(
                {
                    "HorizonKey": horizon_key, "Horizon": HORIZON_LABELS[horizon_key],
                    "Experiment": experiment, "Setting": setting, "Model": name,
                    "Fold": fold.number, "RMSE": rmse(ctx.y_test, pred),
                    "N_train": len(fold.train), "N_test": len(fold.test),
                    "Seconds": round(time.time() - t0, 2),
                }
            )
            if keep_predictions:
                preds.append(
                    pd.DataFrame(
                        {
                            "HorizonKey": horizon_key, "Horizon": HORIZON_LABELS[horizon_key],
                            "Fold": fold.number, "Time": ds.times[fold.test], "Model": name,
                            "Actual": ctx.y_test, "Prediction": pred,
                        }
                    )
                )
        LOGGER.info("[%s] fold %d/%d done", horizon_key, fold.number, len(folds))
    return pd.DataFrame(rows), (pd.concat(preds, ignore_index=True) if preds else pd.DataFrame())


# --------------------------------------------------------------------------
# Data and cached feature datasets
# --------------------------------------------------------------------------

_BINANCE_MEMO: dict = {}


def load_bars(horizon: str, cfg: ExperimentConfig) -> pd.DataFrame:
    if cfg.asset == "fx":  # daily FX bars are built from the same hourly bars as the paths
        if horizon in BINANCE_HORIZONS:
            raise ValueError("The 5 min / 1 hour horizons need tick data and are crypto-only here.")
        return fx_daily_from_hourly(load_intraday(cfg))
    if horizon in BINANCE_HORIZONS:
        freqs = tuple(sorted({SPECS[h].bar_freq for h in BINANCE_HORIZONS}))
        key = (cfg.symbol, cfg.binance_start, cfg.binance_end, freqs)
        if key not in _BINANCE_MEMO:
            _BINANCE_MEMO.clear()
            _BINANCE_MEMO[key] = fetch_binance_bars(
                cfg.binance_start, cfg.binance_end, freqs=freqs, symbol=cfg.symbol,
                data_dir=Path(cfg.data_dir) / "bars", force_download=cfg.force_download,
            )
        return _BINANCE_MEMO[key][SPECS[horizon].bar_freq]
    end = cfg.yahoo_end or str(pd.Timestamp.now(tz="UTC").date())
    return load_or_download_yahoo(
        cfg.yahoo_start, end, ticker=cfg.ticker, data_dir=Path(cfg.data_dir) / "yahoo",
        force_download=cfg.force_download,
    )


_INTRADAY_MEMO: dict = {}


def load_intraday(cfg: ExperimentConfig) -> pd.DataFrame:
    """Hourly bars for the *_i horizons (cached per month on disk): Binance klines for crypto,
    Dukascopy for FX (where they are also the source of the daily bars)."""
    end = cfg.intraday_end or cfg.yahoo_end or str(pd.Timestamp.now(tz="UTC").date())
    if cfg.asset == "fx":
        key = ("fx", cfg.fx_symbol, cfg.fx_start, end, cfg.fx_channels)
        if key not in _INTRADAY_MEMO:
            _INTRADAY_MEMO.clear()
            bars = fetch_dukascopy_hourly(
                cfg.fx_start, end, symbol=cfg.fx_symbol, data_dir=Path(cfg.data_dir) / "dukascopy",
                force_download=cfg.force_download, spread=cfg.fx_channels,
            )
            _INTRADAY_MEMO[key] = fx_hourly_channels(bars) if cfg.fx_channels else bars
        return _INTRADAY_MEMO[key]
    key = (cfg.symbol, cfg.intraday_start, end)
    if key not in _INTRADAY_MEMO:
        _INTRADAY_MEMO.clear()
        _INTRADAY_MEMO[key] = fetch_binance_klines_hourly(
            cfg.intraday_start, end, symbol=cfg.symbol, data_dir=Path(cfg.data_dir) / "klines",
            force_download=cfg.force_download,
        )
    return _INTRADAY_MEMO[key]


_PAIR_MEMO: dict = {}


def load_pair_intraday(cfg: ExperimentConfig) -> pd.DataFrame | None:
    """Hourly bars for the second asset (``cfg.pair_symbol``) on the *_i horizons."""
    if not cfg.pair_symbol:
        return None
    end = cfg.intraday_end or cfg.yahoo_end or str(pd.Timestamp.now(tz="UTC").date())
    key = (cfg.pair_symbol, cfg.intraday_start, end)
    if key not in _PAIR_MEMO:
        _PAIR_MEMO.clear()
        _PAIR_MEMO[key] = fetch_binance_klines_hourly(
            cfg.intraday_start, end, symbol=cfg.pair_symbol, data_dir=Path(cfg.data_dir) / "klines",
            force_download=cfg.force_download, fill_gaps=False,
        )
    return _PAIR_MEMO[key]


def choose_stride(n_bars: int, spec: ForecastSpec, target_rows: int | None) -> int:
    if not target_rows:
        return 1
    h = duration_steps(spec.horizon, spec.bar_freq)
    warm = max(
        duration_steps(spec.lookback, spec.bar_freq),
        max(duration_steps(w, spec.bar_freq) for w in spec.har_windows),
    )
    candidates = max(1, n_bars - h - (warm - 1))
    return max(1, math.ceil(candidates / target_rows))


def specs_for(cfg: ExperimentConfig) -> dict:
    if cfg.asset not in ASSETS:
        raise ValueError(f"asset must be one of {ASSETS}, got {cfg.asset!r}")
    return FX_SPECS if cfg.asset == "fx" else SPECS


def base_spec_for(horizon: str, bars: pd.DataFrame, cfg: ExperimentConfig) -> ForecastSpec:
    table = specs_for(cfg)
    if horizon not in table:
        raise ValueError(f"Horizon {horizon!r} is not available for asset={cfg.asset!r}; choose from {sorted(table)}")
    spec = replace(table[horizon], depth=3, lead_lag=True, time_aug=True)
    overrides = dict(cfg.spec_overrides.get(horizon, {}))
    unknown = set(overrides) - {f for f in ForecastSpec.__dataclass_fields__ if f not in ("name", "sample_stride")}
    if unknown:
        raise ValueError(f"Unknown or unsupported spec override(s) for {horizon}: {sorted(unknown)}")
    for k in ("dims", "har_windows", "intraday_dims"):  # JSON round trips turn tuples into lists
        if k in overrides:
            overrides[k] = tuple(overrides[k])
    if "stress" in overrides.get("dims", ()):
        raise ValueError(
            "'stress' cannot be set in spec_overrides: the stress probability comes from an HMM refit "
            "in every fold, so it is only added by the 'Ridge | signature + stress dim' model."
        )
    spec = replace(spec, **overrides)
    return replace(spec, sample_stride=choose_stride(len(bars), spec, cfg.target_rows.get(horizon, cfg.target_rows.get(base_key(horizon)))))


def _utc_index(values) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(values, utc=True))


def get_dataset(
    bars: pd.DataFrame, spec: ForecastSpec, cfg: ExperimentConfig, *, include_seq: bool, sub_window: str,
    extra: str = "",
    intraday: pd.DataFrame | None = None,
    pair: pd.DataFrame | None = None,
) -> ForecastDataset:
    """Build features once and cache to disk, keyed by spec + data fingerprint."""
    fingerprint = {
        "v": FEATURE_VERSION, "spec": asdict(spec), "seq": include_seq, "sub": sub_window,
        "n": len(bars), "first": str(bars.index[0]), "last": str(bars.index[-1]),
        "close_sum": round(float(bars["close"].sum()), 6), "extra": extra,
        "intraday": None if intraday is None else [
            len(intraday), str(intraday.index[0]), str(intraday.index[-1]), round(float(intraday["close"].sum()), 6)],
    }
    if pair is not None:
        fingerprint["pair"] = [
            cfg.pair_symbol, len(pair), str(pair.index[0]), str(pair.index[-1]), round(float(pair["close"].sum()), 6)
        ]
    key = hashlib.md5(json.dumps(fingerprint, sort_keys=True, default=str).encode()).hexdigest()[:16]
    path = Path(cfg.cache_dir) / f"{spec.name}_{key}.npz"

    opt_keys = (
        "X_isig", "X_ilag", "X_imulti", "X_harrv",
        "X_pair_sig", "X_sep_sig", "X_pair_lag", "X_levy", "X_harx",
    )
    if path.exists():
        z = np.load(path, allow_pickle=False)
        return ForecastDataset(
            times=_utc_index(z["times"]), target_end=_utc_index(z["target_end"]), y=z["y"],
            X_har=z["X_har"], X_stats=z["X_stats"], X_sig=z["X_sig"],
            har_names=z["har_names"].tolist(), stat_names=z["stat_names"].tolist(),
            y_har_log=z["y_har_log"], X_seq=z["X_seq"] if "X_seq" in z.files else None,
            X_lag=z["X_lag"] if "X_lag" in z.files else None,
            X_multi=z["X_multi"] if "X_multi" in z.files else None,
            **{k: z[k] for k in opt_keys if k in z.files},
        )

    ds = build_dataset(bars, spec, include_lstm_seq=include_seq, sub_window=sub_window, intraday=intraday, pair=pair)
    ds.times, ds.target_end = _utc_index(ds.times), _utc_index(ds.target_end)
    path.parent.mkdir(parents=True, exist_ok=True)
    extra_arrays = {k: getattr(ds, k) for k in ("X_seq", "X_lag", "X_multi", *opt_keys) if getattr(ds, k) is not None}
    np.savez_compressed(
        path, times=to_ns(ds.times), target_end=to_ns(ds.target_end), y=ds.y, X_har=ds.X_har,
        X_stats=ds.X_stats, X_sig=ds.X_sig, y_har_log=ds.y_har_log,
        har_names=np.asarray(ds.har_names, dtype=str), stat_names=np.asarray(ds.stat_names, dtype=str),
        **extra_arrays,
    )
    return ds


def subset_dataset(ds: ForecastDataset, keep: np.ndarray) -> ForecastDataset:
    """The same dataset restricted to the rows in ``keep`` (a boolean mask)."""
    n = len(ds.y)
    changes = {
        k: (v[keep] if isinstance(v, (np.ndarray, pd.Index)) and len(v) == n else v)
        for k, v in vars(ds).items() if k not in ("har_names", "stat_names")
    }
    return replace(ds, **changes)


def with_target(ds: ForecastDataset, target: str, intraday: pd.DataFrame, spec: ForecastSpec,
                horizon_steps: int) -> ForecastDataset:
    """Swap the forecast target. Every model fits either ``y`` (Ridge, XGBoost, MLP) or ``y_har_log``
    (the HAR family, which back-transforms with sqrt(exp(.) * h)), so setting
    ``y_har_log = log(y^2 / h)`` makes the HAR family forecast the new target on its own scale with
    no model changes. Rows and ``target_end`` are unchanged (minus rows whose future window has
    missing hourly bars), so the purge is unchanged too."""
    if target == "vol":
        return ds
    if target not in TARGETS:
        raise ValueError(f"Unknown target {target!r}; choose from {TARGETS}")
    if intraday is None:
        raise ValueError(f"The {target} target needs hourly bars; run it on the *_i horizons.")
    known = ds.times + pd.Timedelta(spec.bar_freq)
    ends = ds.target_end + pd.Timedelta(spec.bar_freq)  # = known + horizon for 24/7 crypto
    dd, ratio = future_drawdown_targets(intraday, known, spec.horizon, spec.intraday_freq or "1h", ends=ends)
    y = dd if target == "drawdown" else ratio
    keep = np.isfinite(y)
    if (~keep).any():
        LOGGER.info("[%s] dropping %d rows without a complete future window", target, int((~keep).sum()))
    ds, y = subset_dataset(ds, keep), y[keep]
    floor = float(np.quantile(y[y > 0], 0.01))  # a flat or monotone window has drawdown 0; keep log finite
    return replace(ds, y=y, y_har_log=np.log(np.maximum(y, floor) ** 2 / horizon_steps))


# --------------------------------------------------------------------------
# Ablations: which signature construction choices matter (same folds)
# --------------------------------------------------------------------------


def signature_level_slices(spec: ForecastSpec) -> dict[str, slice]:
    dim = len(spec.dims) * (2 if spec.lead_lag else 1) + int(spec.time_aug)
    ends = np.cumsum([dim**k for k in range(1, spec.depth + 1)])
    return {f"L1-{k}": slice(0, int(end)) for k, end in enumerate(ends, 1)}


def dimension_variants(horizon: str) -> dict[str, tuple]:
    third = "flow" if horizon in BINANCE_HORIZONS else "range"
    return {
        "Price only": ("price",),
        "Price + activity": ("price", "activity"),
        "Full path": ("price", "activity", third),
    }


def run_ablations(bars, base_spec, base_ds, folds, horizon_key, horizon_steps, cfg, returns):
    frames = []

    def run(ds, experiment, setting):
        m, _ = evaluate_models(
            ds, folds, horizon_key, horizon_steps, cfg, cfg.ablation_models,
            returns=returns, experiment=experiment, setting=setting, keep_predictions=False,
        )
        frames.append(m)

    for setting, sl in signature_level_slices(base_spec).items():
        run(replace(base_ds, X_sig=base_ds.X_sig[:, sl]), "Signature level", setting)

    variants = {
        "Augmentation": {
            "Raw path": dict(lead_lag=False, time_aug=False),
            "Time": dict(lead_lag=False, time_aug=True),
            "Lead-lag + time": {},
        },
        "Dimensions": {
            name: ({} if name == "Full path" else dict(dims=dims))
            for name, dims in dimension_variants(horizon_key).items()
        },
    }
    for experiment, settings in variants.items():
        for setting, changes in settings.items():
            if not changes:
                run(base_ds, experiment, setting)
                continue
            ds = get_dataset(
                bars, replace(base_spec, **changes), cfg, include_seq=False,
                sub_window=per_horizon(cfg.lstm_sub_window, horizon_key),
            )
            if not (ds.times == base_ds.times).all():
                raise RuntimeError("Ablation rows differ from the base dataset; folds would not match.")
            run(ds, experiment, setting)
            del ds
            gc.collect()
    return pd.concat(frames, ignore_index=True)


INTRADAY_ABLATION_MODEL = "Ridge | intraday signature"


def run_intraday_ablations(bars, intraday, base_spec, base_ds, folds, horizon_key, horizon_steps, cfg):
    """The ablations for the *_i horizons, on the intraday signature (same rows and folds): signature
    levels, augmentation, and each path-dims setting in ``cfg.intraday_ablation_dims``."""
    frames = []
    ispec = replace(base_spec, dims=tuple(base_spec.intraday_dims or base_spec.dims))

    def run(ds, experiment, setting):
        m, _ = evaluate_models(ds, folds, horizon_key, horizon_steps, cfg, (INTRADAY_ABLATION_MODEL,),
                               experiment=experiment, setting=setting, keep_predictions=False)
        frames.append(m)

    for setting, sl in signature_level_slices(ispec).items():
        run(replace(base_ds, X_isig=base_ds.X_isig[:, sl]), "Signature level", setting)
    settings = [("Augmentation", "Raw path", dict(lead_lag=False, time_aug=False)),
                ("Augmentation", "Time", dict(lead_lag=False, time_aug=True)),
                ("Augmentation", "Lead-lag + time", {})]
    settings += [("Channels", name, dict(intraday_dims=tuple(dims))) for name, dims in cfg.intraday_ablation_dims.items()]
    for experiment, setting, changes in settings:
        if not changes or changes.get("intraday_dims") == tuple(ispec.dims):
            run(base_ds, experiment, setting)
            continue
        ds = get_dataset(bars, replace(base_spec, **changes), cfg, include_seq=False,
                         sub_window=per_horizon(cfg.lstm_sub_window, horizon_key), intraday=intraday)
        if len(ds.times) != len(base_ds.times) or not (ds.times == base_ds.times).all():
            raise RuntimeError("Ablation rows differ from the base dataset; folds would not match.")
        run(ds, experiment, setting)
        del ds
        gc.collect()
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------


def flag_outputs(ds, folds, horizon_key, horizon_steps, cfg, bars, spec, flag_cache):
    """Out-of-sample flag per test row, plus per-fold diagnostics of the flag itself."""
    rows, diag = [], []
    for fold in folds:
        ctx = FoldContext(ds, fold, horizon_key, horizon_steps, cfg, None, bars, spec, flag_cache)
        fit, p = ctx.flag_fit(), ctx.flag_probs()
        flag = fit.flag(p)
        te, tr = fold.test, fold.train
        n_ep, mean_len = episodes(flag[te])
        rows.append(pd.DataFrame({
            "HorizonKey": horizon_key, "Horizon": HORIZON_LABELS[horizon_key], "Fold": fold.number,
            "Time": ds.times[te], "p_stress": p[te], "flag": flag[te],
        }))
        y = ds.y[te]
        diag.append({
            "HorizonKey": horizon_key, "Horizon": HORIZON_LABELS[horizon_key], "Fold": fold.number,
            "HMM_train_obs": fit.n_train_obs, "Share_flagged_train": float(flag[tr].mean()),
            "Share_flagged_test": float(flag[te].mean()), "Episodes_test": n_ep,
            "Mean_episode_rows": mean_len,
            "Mean_vol_flagged": float(y[flag[te] == 1].mean()) if flag[te].sum() else np.nan,
            "Mean_vol_unflagged": float(y[flag[te] == 0].mean()) if (flag[te] == 0).any() else np.nan,
        })
    return pd.concat(rows, ignore_index=True), pd.DataFrame(diag)


def anomaly_outputs(ds, folds, horizon_key, horizon_steps, cfg, spec, flag_cache) -> pd.DataFrame:
    """Out-of-sample anomaly score and flag per test row, for both detectors."""
    rows = []
    for fold in folds:
        ctx = FoldContext(ds, fold, horizon_key, horizon_steps, cfg, None, None, spec, flag_cache)
        for which in ANOMALY_VARIANTS:
            cols = ctx.anomaly_cols(which)
            rows.append(pd.DataFrame({
                "HorizonKey": horizon_key, "Horizon": HORIZON_LABELS[horizon_key], "Fold": fold.number,
                "Which": which, "Time": ds.times[fold.test], "score": cols[fold.test, 0], "flag": cols[fold.test, 1],
            }))
    return pd.concat(rows, ignore_index=True)


def pair_coef_outputs(ds, folds, horizon_key, cfg, spec, flag_cache) -> pd.DataFrame:
    """Standardized Ridge coefficients on cross-asset signature and Levy terms per fold."""
    ispec = replace(spec, dims=tuple(spec.intraday_dims or spec.dims), path_points=spec.intraday_path_points)
    pair_label = cfg.pair_symbol or "ETH"
    p_short = pair_label.upper().replace("USDT", "").replace("USD", "") or "ETH"
    cross_meta = pair_cross_term_metadata(ispec, pair_label=pair_label)
    levy_names = levy_feature_names(spec.har_windows)
    rows = []
    for fold in folds:
        psig_coef = flag_cache.get(("ridge_coef", "pair_sig", fold.number))
        if psig_coef is not None:
            for item in cross_meta:
                rows.append({
                    "HorizonKey": horizon_key,
                    "Horizon": HORIZON_LABELS[horizon_key],
                    "Model": "Ridge | pair signature",
                    "Fold": fold.number,
                    "Term": item["term"],
                    "Level": item["level"],
                    "Leads": item["leads"],
                    "Coef": float(psig_coef[item["index"]]),
                })
        for kind, mname in (("isig+levy", "Ridge | intraday signature + Levy"), ("levy", "Ridge | Levy")):
            c = flag_cache.get(("ridge_coef", kind, fold.number))
            if c is None:
                continue
            l_coefs = c[-len(levy_names):]
            for tname, val in zip(levy_names, l_coefs):
                val_f = float(val)
                leads = f"BTC leads {p_short}" if val_f >= 0 else f"{p_short} leads BTC"
                rows.append({
                    "HorizonKey": horizon_key,
                    "Horizon": HORIZON_LABELS[horizon_key],
                    "Model": mname,
                    "Fold": fold.number,
                    "Term": tname,
                    "Level": 2,
                    "Leads": leads,
                    "Coef": val_f,
                })
    return pd.DataFrame(rows)


def run_horizon(horizon: str, cfg: ExperimentConfig) -> Path:
    out = Path(cfg.output_dir) / horizon
    if cfg.resume and (out / "meta.json").exists():
        LOGGER.info("[%s] already complete, skipping (resume=True)", horizon)
        return out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    bars = load_bars(horizon, cfg)
    spec = base_spec_for(horizon, bars, cfg)
    horizon_steps = duration_steps(spec.horizon, spec.bar_freq)
    intraday = load_intraday(cfg) if horizon in INTRADAY_PATH_HORIZONS else None
    pair = load_pair_intraday(cfg) if (horizon in INTRADAY_PATH_HORIZONS and cfg.pair_symbol) else None
    use_flag = cfg.use_flag and intraday is None  # the flag study is on the main horizons
    use_anomaly = anomaly_available(cfg, horizon)
    if cfg.target != "vol":
        use_flag = False  # the HMM flag marks the high-volatility state; not studied for drawdown
    names = list(cfg.models) if cfg.models else [
        n for n, m in MODELS.items()
        if (m.default or (m.needs_pair and pair is not None))
        and (use_flag or not m.needs_flag) and (intraday is not None or not m.needs_intraday)
        and (pair is not None or not m.needs_pair)
        and (use_anomaly or not m.needs_anomaly) and (cfg.target == "vol" or not m.vol_only)
    ]
    need_seq = any(MODELS[n].needs_seq for n in names)

    ds = get_dataset(bars, spec, cfg, include_seq=need_seq, sub_window=per_horizon(cfg.lstm_sub_window, horizon),
                     intraday=intraday, pair=pair)
    ds = with_target(ds, cfg.target, intraday, spec, horizon_steps)
    folds = purged_walk_forward(ds.times, ds.target_end, cfg.n_folds, cfg.min_train_rows)
    returns = np.log(bars["close"]).diff().dropna() if horizon in DAILY_HORIZONS else None
    LOGGER.info(
        "[%s] rows=%d stride=%d folds=%s", horizon, len(ds.y), spec.sample_stride,
        [(len(f.train), len(f.test)) for f in folds],
    )

    flag_cache: dict = {}
    metrics, preds = evaluate_models(
        ds, folds, horizon, horizon_steps, cfg, names, returns=returns,
        bars=bars if use_flag else None, spec=spec, flag_cache=flag_cache,
        experiment="Main" if cfg.target == "vol" else cfg.target,
    )
    metrics.to_csv(out / "metrics.csv", index=False)
    preds.to_parquet(out / "predictions.parquet", index=False)
    if pair is not None:
        pcoefs = pair_coef_outputs(ds, folds, horizon, cfg, spec, flag_cache)
        if not pcoefs.empty:
            pcoefs.to_csv(out / "pair_coefficients.csv", index=False)
    if use_anomaly and any(MODELS[n].needs_anomaly for n in names):
        anomaly_outputs(ds, folds, horizon, horizon_steps, cfg, spec, flag_cache).to_parquet(
            out / "anomaly_flags.parquet", index=False)
    if use_flag:
        flags, flag_diag = flag_outputs(ds, folds, horizon, horizon_steps, cfg, bars, spec, flag_cache)
        flags.to_parquet(out / "flags.parquet", index=False)
        flag_diag.to_csv(out / "flag_diagnostics.csv", index=False)

    if cfg.run_ablations and intraday is None and cfg.target == "vol":
        ablations = run_ablations(bars, spec, ds, folds, horizon, horizon_steps, cfg, returns)
        ablations.to_csv(out / "ablations.csv", index=False)
    if cfg.run_ablations and intraday is not None and cfg.intraday_ablation_dims and cfg.target == "vol":
        ablations = run_intraday_ablations(bars, intraday, spec, ds, folds, horizon, horizon_steps, cfg)
        ablations.to_csv(out / "ablations.csv", index=False)

    meta = {
        "horizon": horizon, "horizon_steps": horizon_steps, "stride": spec.sample_stride,
        # horizon length measured in *forecast rows*, the lag unit the DM test needs
        "horizon_rows": max(1, math.ceil(horizon_steps / spec.sample_stride)),
        "n_rows": int(len(ds.y)), "n_folds": len(folds),
        "fold_sizes": [[len(f.train), len(f.test)] for f in folds],
        "first_time": str(ds.times[0]), "last_time": str(ds.times[-1]),
        "intraday_paths": intraday is not None,
        "target": cfg.target,
        "seconds": round(time.time() - t0, 1),
    }
    if cfg.pair_symbol:
        meta["pair_symbol"] = cfg.pair_symbol
    (out / "meta.json").write_text(json.dumps(meta, indent=2))  # written last = "complete"
    del ds, bars, metrics, preds
    gc.collect()
    return out


def run_all(cfg: ExperimentConfig, *, subprocess_per_horizon: bool = False) -> Path:
    """Run every horizon. With ``subprocess_per_horizon`` each horizon runs in a
    fresh Python process, so memory is released between horizons and a crash
    cannot take down a notebook kernel; finished horizons are skipped on re-run."""
    root = Path(cfg.output_dir)
    cfg.to_json(root / "config.json")
    # PyTorch and XGBoost each ship an OpenMP runtime; on macOS two copies in one process can
    # segfault (exit code -11). One OpenMP thread per process avoids the clash (the models already
    # run single-threaded), and faulthandler prints the Python line if a native crash still happens.
    env = {**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "1"),
           "KMP_DUPLICATE_LIB_OK": "TRUE"}
    failed = {}
    for horizon in cfg.horizons:
        if not subprocess_per_horizon:
            run_horizon(horizon, cfg)
            continue
        cmd = [sys.executable, "-X", "faulthandler", str(Path(__file__).resolve()),
               "--config", str(root / "config.json"), "--horizons", horizon]
        code = subprocess.run(cmd, env=env).returncode
        if code != 0:
            LOGGER.error("[%s] subprocess exited with code %s; re-run to resume", horizon, code)
            failed[horizon] = code
    if failed:
        crash = " (negative = killed by a signal; -11 is a segfault in native code, -9 usually out of memory)"
        raise RuntimeError(
            f"Horizon(s) failed: {failed}{crash}. The error is in the output above; finished horizons "
            "are kept and skipped on re-run."
        )
    return root


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="JSON config written by ExperimentConfig.to_json")
    p.add_argument("--horizons", nargs="+", choices=list(HORIZON_LABELS))
    p.add_argument("--output")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    cfg = ExperimentConfig.from_json(args.config) if args.config else ExperimentConfig()
    if args.quick:
        cfg = cfg.quick()
    if args.horizons:
        cfg = replace(cfg, horizons=tuple(args.horizons))
    if args.output:
        cfg = replace(cfg, output_dir=args.output)
    if args.no_resume:
        cfg = replace(cfg, resume=False)
    if args.config:  # invoked per horizon by run_all(subprocess_per_horizon=True)
        for horizon in cfg.horizons:
            run_horizon(horizon, cfg)
    else:
        run_all(cfg)


if __name__ == "__main__":
    main()
