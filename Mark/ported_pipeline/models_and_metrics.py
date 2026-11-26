# Original version ported from Mihika's work (branch: origin/claude/clever-carson-l95hmf)
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize as sp_opt
from scipy import stats as sp_stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import statsmodels.api as sm
except ImportError:
    class _OLSResult:
        def __init__(self, params: np.ndarray, resid: np.ndarray):
            self.params = params
            self.resid = resid

        def predict(self, X: np.ndarray) -> np.ndarray:
            return np.asarray(X, dtype=float) @ self.params

    class _OLS:
        def __init__(self, y: np.ndarray, X: np.ndarray):
            self.y = np.asarray(y, dtype=float)
            self.X = np.asarray(X, dtype=float)

        def fit(self, **_: Any) -> _OLSResult:
            params, *_ = np.linalg.lstsq(self.X, self.y, rcond=None)
            resid = self.y - self.X @ params
            return _OLSResult(params, resid)

    class _SM:
        OLS = _OLS

        @staticmethod
        def add_constant(X: np.ndarray, has_constant: str = "skip") -> np.ndarray:
            X = np.asarray(X, dtype=float)
            if X.ndim == 1:
                X = X[:, None]
            return np.column_stack([np.ones(len(X)), X])

    sm = _SM()

try:
    from arch import arch_model
except ImportError:
    class _GarchForecast:
        def __init__(self, variance: pd.DataFrame):
            self.variance = variance

    class _GarchResult:
        def __init__(self, params: tuple[float, float, float]):
            self.params = params

    class _FallbackGarch:
        def __init__(self, returns: pd.Series):
            self.returns = returns

        @staticmethod
        def _filter_var(r2: np.ndarray, omega: float, alpha: float, beta: float, init_var: float) -> np.ndarray:
            s2 = np.empty(len(r2), dtype=float)
            s2[0] = max(init_var, 1e-8)
            for t in range(1, len(r2)):
                s2[t] = max(omega + alpha * r2[t - 1] + beta * s2[t - 1], 1e-8)
            return s2

        def fit(self, disp: str = "off") -> _GarchResult:
            r = self.returns.to_numpy(dtype=float)
            r2 = r ** 2
            var0 = float(np.mean(r2)) if len(r2) else 1.0
            var0 = max(var0, 1e-6)

            def nll(theta: np.ndarray) -> float:
                omega, alpha, beta = theta
                if omega <= 1e-8 or alpha < 0 or beta < 0 or alpha + beta >= 0.999:
                    return 1e12
                s2 = self._filter_var(r2, omega, alpha, beta, var0)
                return float(0.5 * np.sum(np.log(s2) + r2 / s2))

            x0 = np.array([0.05 * var0, 0.10, 0.85])
            bounds = [(1e-8, 10.0 * var0 + 1.0), (1e-6, 0.5), (1e-6, 0.998)]
            res = sp_opt.minimize(nll, x0, method="L-BFGS-B", bounds=bounds)
            if not res.success or res.x[1] + res.x[2] >= 0.999:
                return _GarchResult((0.05 * var0, 0.10, 0.85))
            return _GarchResult((float(res.x[0]), float(res.x[1]), float(res.x[2])))

        def forecast(self, params: tuple[float, float, float], start: Any, horizon: int, reindex: bool = False) -> _GarchForecast:
            omega, alpha, beta = params
            r = self.returns.to_numpy(dtype=float)
            r2 = r ** 2
            init_var = omega / max(1.0 - alpha - beta, 1e-3)
            s2 = self._filter_var(r2, omega, alpha, beta, init_var)
            s2_step1 = np.maximum(omega + alpha * r2 + beta * s2, 1e-8)
            ab = alpha + beta
            ks = np.arange(horizon, dtype=float)
            if abs(1.0 - ab) < 1e-5:
                mat = s2_step1[:, None] + ks[None, :] * omega
            else:
                uncond = omega / (1.0 - ab)
                ab_pow = ab ** ks
                mat = uncond + (s2_step1[:, None] - uncond) * ab_pow[None, :]
            df = pd.DataFrame(mat, index=self.returns.index)
            if start is not None:
                df = df.loc[start:]
            return _GarchForecast(df)

    def arch_model(returns: pd.Series, **_: Any) -> _FallbackGarch:
        return _FallbackGarch(returns)

try:
    from xgboost import XGBRegressor
except ImportError:
    class XGBRegressor:  # type: ignore[no-redef]
        def __init__(
            self,
            objective: str = "reg:squarederror",
            n_estimators: int = 100,
            max_depth: int = 3,
            learning_rate: float = 0.05,
            subsample: float = 0.8,
            colsample_bytree: float = 0.7,
            reg_alpha: float = 0.1,
            reg_lambda: float = 1.0,
            tree_method: str = "hist",
            n_jobs: int = 1,
            random_state: int = 42,
            early_stopping_rounds: int | None = None,
        ):
            self.n_estimators = n_estimators
            self.max_depth = max_depth
            self.learning_rate = learning_rate
            self.reg_lambda = reg_lambda
            self.random_state = random_state
            self.early_stopping_rounds = early_stopping_rounds
            self._model = HistGradientBoostingRegressor(
                max_iter=max(int(n_estimators), 5),
                max_depth=max_depth,
                learning_rate=learning_rate,
                l2_regularization=reg_lambda,
                early_stopping=False,
                random_state=random_state,
            )
            self.best_score: float = np.inf
            self.best_iteration: int = max(int(n_estimators) - 1, 0)

        def fit(self, X: np.ndarray, y: np.ndarray, eval_set: list[tuple[np.ndarray, np.ndarray]] | None = None, verbose: bool = False):
            self._model.fit(X, y)
            if eval_set:
                Xv, yv = eval_set[0]
                best_mse, best_i = np.inf, 0
                for i, pred in enumerate(self._model.staged_predict(Xv)):
                    mse = float(np.mean((yv - pred) ** 2))
                    if mse < best_mse:
                        best_mse, best_i = mse, i
                self.best_score = float(np.sqrt(best_mse))
                self.best_iteration = best_i
            return self

        def predict(self, X: np.ndarray) -> np.ndarray:
            return self._model.predict(X)

try:
    import torch
    from torch import nn
    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _HAS_TORCH = False

EPS = 1e-12
LOGGER = logging.getLogger(__name__)


@dataclass
class ModelResult:
    name: str
    model: Any
    predictions: np.ndarray
    metrics: dict[str, float]


# --------------------------------------------------------------------------
# Metrics -- RMSE only (MAE/QLIKE dropped; DM tests handle significance)
# --------------------------------------------------------------------------


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.maximum(np.asarray(y_pred, dtype=float), EPS)
    return {"RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred)))}


def evaluate_model(name: str, model: Any, X_test: np.ndarray, y_test: np.ndarray) -> ModelResult:
    pred = np.maximum(model.predict(X_test), EPS)
    metrics = regression_metrics(y_test, pred)
    LOGGER.info("%s | RMSE=%.6g", name, metrics["RMSE"])
    return ModelResult(name=name, model=model, predictions=pred, metrics=metrics)


def metrics_table(results: dict[str, ModelResult]) -> pd.DataFrame:
    return pd.DataFrame({name: result.metrics for name, result in results.items()}).T.sort_values("RMSE")


# --------------------------------------------------------------------------
# HAR-RV-L: log(RV) at each HAR window + leverage term, direct per-horizon fit
# --------------------------------------------------------------------------


def fit_har_log(X_har_train: np.ndarray, y_har_log_train: np.ndarray, hac_lags: int = 5) -> Any:
    """
    OLS on log(1/h * sum future RV + eps) ~ log_RV(1) + log_RV(7) + log_RV(30) + leverage.
    HAC (Newey-West) standard errors correct for the autocorrelation that
    overlapping h-day targets induce -- see model.summary() for coefficients/SEs.
    """
    bad_X = ~np.isfinite(X_har_train)
    bad_y = ~np.isfinite(y_har_log_train)
    if bad_X.any() or bad_y.any():
        bad_cols = np.where(bad_X.any(axis=0))[0].tolist()
        raise ValueError(
            f"fit_har_log: {bad_X.any(axis=1).sum()} row(s) of X_har (columns {bad_cols}) and "
            f"{bad_y.sum()} row(s) of y_har_log are non-finite (NaN/inf). validate_ohlc() should "
            "have already dropped non-positive OHLC bars -- if this still fires, inspect var_inc "
            "around the offending rows for another source of a zero/negative price ratio."
        )
    LOGGER.info("Fitting log-HAR-RV-L with HAC(%d) standard errors", hac_lags)
    X = sm.add_constant(X_har_train)
    return sm.OLS(y_har_log_train, X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})


def predict_har_log(model: Any, X_har: np.ndarray, train_resid: np.ndarray, horizon_steps: int) -> np.ndarray:
    """
    Back-transform log-space HAR forecasts to the common volatility scale
    (sqrt of summed variance over the horizon), with a Duan smearing
    correction so exp() of a log-mean forecast isn't systematically biased low.
    """
    smear = float(np.mean(np.exp(train_resid)))
    pred_log_mean_rv = model.predict(sm.add_constant(X_har, has_constant="add"))
    mean_rv_hat = smear * np.exp(pred_log_mean_rv)
    return np.sqrt(np.maximum(mean_rv_hat * horizon_steps, EPS))


def evaluate_har_log(
    X_har_train: np.ndarray,
    y_har_log_train: np.ndarray,
    X_har_test: np.ndarray,
    y_test: np.ndarray,
    horizon_steps: int,
    name: str = "HAR-RV-L",
) -> ModelResult:
    model = fit_har_log(X_har_train, y_har_log_train)
    pred = predict_har_log(model, X_har_test, model.resid, horizon_steps)
    return ModelResult(name=name, model=model, predictions=pred, metrics=regression_metrics(y_test, pred))


# --------------------------------------------------------------------------
# GARCH(1,1) / EGARCH(1,1): fixed-parameter rolling forecast of cumulative
# h-day variance, used as the long-horizon econometric baselines.
# --------------------------------------------------------------------------


def _garch_spec(returns: pd.Series, vol: str) -> Any:
    return arch_model(returns * 100, mean="Zero", vol=vol, p=1, o=1 if vol == "EGARCH" else 0, q=1, rescale=False)


def fit_garch(returns_train: pd.Series, vol: str = "GARCH") -> Any:
    LOGGER.info("Fitting %s(1,1)", vol)
    return _garch_spec(returns_train, vol).fit(disp="off")


def garch_cumulative_forecast(
    fitted_res: Any,
    returns_full: pd.Series,
    anchor_times: pd.DatetimeIndex,
    horizon_steps: int,
    vol: str = "GARCH",
) -> np.ndarray:
    """
    h-step cumulative variance forecast at each anchor time, using the params
    fitted on the training window only, but the actual realized returns up to
    each anchor to drive the variance recursion (standard fixed-parameter
    rolling backtest -- no future information is used).
    """
    forecaster = _garch_spec(returns_full, vol)
    fc = forecaster.forecast(params=fitted_res.params, start=anchor_times[0], horizon=horizon_steps, reindex=False)
    variance = fc.variance.reindex(anchor_times).to_numpy()
    cumulative_var = variance.sum(axis=1) / 100**2
    return np.sqrt(np.maximum(cumulative_var, 0))


def evaluate_garch(
    returns_train: pd.Series,
    returns_full: pd.Series,
    anchor_times: pd.DatetimeIndex,
    y_test: np.ndarray,
    horizon_steps: int,
    vol: str = "GARCH",
) -> ModelResult:
    res = fit_garch(returns_train, vol=vol)
    pred = garch_cumulative_forecast(res, returns_full, anchor_times, horizon_steps, vol=vol)
    name = "EGARCH(1,1)" if vol == "EGARCH" else "GARCH(1,1)"
    return ModelResult(name=name, model=res, predictions=pred, metrics=regression_metrics(y_test, pred))


# --------------------------------------------------------------------------
# XGBoost -- one fitter reused for both the "stats" baseline and the
# signature model, so the only thing that differs is the feature set.
# --------------------------------------------------------------------------


def fit_xgb(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    random_state: int = 42,
    n_jobs: int = 1,
    n_estimators: int = 500,
) -> XGBRegressor:
    LOGGER.info("Fitting XGBoost")
    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=n_estimators,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_alpha=0.1,
        reg_lambda=5.0,
        tree_method="hist",
        # Avoid a large temporary memory spike in notebooks.  Using every CPU
        # core can make histogram buffers and native worker memory large enough
        # for the OS to kill the kernel, especially after signature generation.
        n_jobs=n_jobs,
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    return model


def fit_signature_ridge(
    X_train: np.ndarray, y_train: np.ndarray, *, alphas: np.ndarray | None = None, n_splits: int = 5, n_jobs: int = 1
) -> Pipeline:
    """n_jobs defaults to 1 -- GridSearchCV's joblib backend pickles a full
    copy of X_train to every worker process, which multiplies memory use by
    the worker count for a large signature matrix. Raise it only if you have
    RAM to spare."""
    LOGGER.info("Fitting Signature + Ridge with time-series CV")
    alphas = np.logspace(-4, 4, 9) if alphas is None else alphas
    max_splits = max(2, min(n_splits, len(X_train) - 1))
    pipeline = Pipeline([("scale", StandardScaler()), ("ridge", Ridge())])
    search = GridSearchCV(
        pipeline,
        {"ridge__alpha": alphas},
        scoring="neg_mean_squared_error",
        cv=TimeSeriesSplit(n_splits=max_splits),
        n_jobs=n_jobs,
    )
    search.fit(X_train, y_train)
    LOGGER.info("Best Ridge alpha: %s", search.best_params_["ridge__alpha"])
    return search.best_estimator_


def fit_and_evaluate_standard_models(
    dataset: Any, train_idx: np.ndarray, test_idx: np.ndarray, horizon_steps: int
) -> dict[str, ModelResult]:
    """HAR-RV-L, XGBoost on summary stats, Ridge and XGBoost on signatures."""
    y_train, y_test = dataset.y[train_idx], dataset.y[test_idx]
    results: dict[str, ModelResult] = {
        "HAR-RV-L": evaluate_har_log(
            dataset.X_har[train_idx], dataset.y_har_log[train_idx], dataset.X_har[test_idx], y_test, horizon_steps
        ),
    }
    xgb_stats = fit_xgb(dataset.X_stats[train_idx], y_train)
    results["XGBoost (stats)"] = evaluate_model("XGBoost (stats)", xgb_stats, dataset.X_stats[test_idx], y_test)

    ridge = fit_signature_ridge(dataset.X_sig[train_idx], y_train)
    results["Signature Ridge"] = evaluate_model("Signature Ridge", ridge, dataset.X_sig[test_idx], y_test)

    xgb_sig = fit_xgb(dataset.X_sig[train_idx], y_train)
    results["XGBoost (signature)"] = evaluate_model("XGBoost (signature)", xgb_sig, dataset.X_sig[test_idx], y_test)
    return results


# --------------------------------------------------------------------------
# PyTorch models -- one small training loop reused by the MLP (plain and
# +signature variants) and the signature-LSTM; only the architecture and the
# feature shape (2-D vs 3-D sequence) differ.
# --------------------------------------------------------------------------


if _HAS_TORCH:
    class MLP(nn.Module):
        def __init__(self, in_dim: int, hidden: tuple[int, ...] = (128, 64, 16)):
            super().__init__()
            dims = [in_dim, *hidden]
            layers: list[nn.Module] = []
            for a, b in zip(dims[:-1], dims[1:]):
                layers += [nn.Linear(a, b), nn.ReLU()]
            layers.append(nn.Linear(dims[-1], 1))
            self.net = nn.Sequential(*layers)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x).squeeze(-1)

    class SignatureLSTM(nn.Module):
        """Consumes a sequence of per-sub-window signature vectors (one 'channel'
        per 5-day chunk of the lookback) and reads out the final hidden state."""

        def __init__(self, feat_dim: int, hidden: int = 32):
            super().__init__()
            self.lstm = nn.LSTM(feat_dim, hidden, batch_first=True)
            self.head = nn.Linear(hidden, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _, (h_n, _) = self.lstm(x)
            return self.head(h_n[-1]).squeeze(-1)


@dataclass
class TorchRegressor:
    """Bundles a fitted torch/sklearn model with its feature scaler so it exposes the
    same .predict(X) interface as every sklearn/xgboost model above."""

    model: Any
    scaler: StandardScaler

    def predict(self, X: np.ndarray) -> np.ndarray:
        if X.ndim == 3:
            n, t, f = X.shape
            Xs = self.scaler.transform(X.reshape(-1, f)).reshape(n, t, f)
        else:
            Xs = self.scaler.transform(X)
        if _HAS_TORCH and hasattr(self.model, "parameters"):
            with torch.no_grad():
                return self.model(torch.tensor(Xs, dtype=torch.float32)).numpy()
        flat = Xs.reshape(len(Xs), -1) if Xs.ndim == 3 else Xs
        return np.asarray(self.model.predict(flat), dtype=float)


def _fit_scaler(X: np.ndarray) -> StandardScaler:
    flat = X.reshape(-1, X.shape[-1]) if X.ndim == 3 else X
    return StandardScaler().fit(flat)


def _fit_sklearn_mlp(X_scaled: np.ndarray, y_train: np.ndarray, hidden: tuple[int, ...], weight_decay: float, epochs: int, random_state: int) -> MLPRegressor:
    flat = X_scaled.reshape(len(X_scaled), -1) if X_scaled.ndim == 3 else X_scaled
    reg = MLPRegressor(
        hidden_layer_sizes=hidden,
        alpha=float(weight_decay),
        max_iter=max(int(epochs), 5),
        random_state=random_state,
    )
    reg.fit(flat, y_train)
    return reg


def _train_torch(
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    weight_decay: float,
    lr: float = 1e-3,
    epochs: int = 200,
    batch_size: int = 64,
    random_state: int = 42,
) -> Any:
    torch.manual_seed(random_state)
    X = torch.tensor(X_train, dtype=torch.float32)
    y = torch.tensor(y_train, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X, y), batch_size=min(batch_size, len(X)), shuffle=True
    )
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
    model.eval()
    return model


def fit_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    weight_decay: float = 1e-4,
    hidden: tuple[int, ...] = (128, 64, 16),
    **kw: Any,
) -> TorchRegressor:
    """Plain MLP (e.g. on X_stats) or MLP+signature (on X_stats concatenated
    with X_sig) -- same function, only the X passed in differs."""
    LOGGER.info("Fitting MLP %s (weight_decay=%.1e)", hidden, weight_decay)
    scaler = _fit_scaler(X_train)
    X_scaled = scaler.transform(X_train)
    if not _HAS_TORCH:
        model = _fit_sklearn_mlp(X_scaled, y_train, hidden, weight_decay, kw.get("epochs", 200), kw.get("random_state", 42))
        return TorchRegressor(model, scaler)
    model = _train_torch(
        MLP(X_train.shape[1], hidden), X_scaled, y_train, weight_decay=weight_decay, **kw
    )
    return TorchRegressor(model, scaler)


def fit_signature_lstm(
    X_seq_train: np.ndarray, y_train: np.ndarray, *, weight_decay: float = 1e-4, hidden: int = 32, **kw: Any
) -> TorchRegressor:
    LOGGER.info("Fitting signature-LSTM (hidden=%d, weight_decay=%.1e)", hidden, weight_decay)
    scaler = _fit_scaler(X_seq_train)
    n, t, f = X_seq_train.shape
    X_scaled = scaler.transform(X_seq_train.reshape(-1, f)).reshape(n, t, f)
    if not _HAS_TORCH:
        model = _fit_sklearn_mlp(X_scaled, y_train, (hidden,), weight_decay, kw.get("epochs", 200), kw.get("random_state", 42))
        return TorchRegressor(model, scaler)
    model = _train_torch(SignatureLSTM(f, hidden), X_scaled, y_train, weight_decay=weight_decay, **kw)
    return TorchRegressor(model, scaler)


# --------------------------------------------------------------------------
# Walk-forward evaluation + Diebold-Mariano comparison
# --------------------------------------------------------------------------


def walk_forward_folds(n: int, n_splits: int = 4) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window folds (reuses sklearn's TimeSeriesSplit) shared by
    every model so all comparisons use the same rolling-origin backtest."""
    return list(TimeSeriesSplit(n_splits=n_splits).split(np.arange(n)))


def diebold_mariano(errors_a: np.ndarray, errors_b: np.ndarray, h: int) -> tuple[float, float]:
    """
    Diebold-Mariano test on squared-error loss, with a Newey-West long-run
    variance using h-1 lags to account for the autocorrelation that
    overlapping h-step-ahead forecasts induce. Returns (dm_stat, two-sided p).
    """
    d = errors_a**2 - errors_b**2
    n = len(d)
    var_d = np.var(d, ddof=0)
    for lag in range(1, min(h, n - 1)):
        weight = 1 - lag / h
        var_d += 2 * weight * np.cov(d[lag:], d[:-lag])[0, 1]
    var_d = max(var_d, 1e-12) / n
    dm_stat = float(d.mean() / np.sqrt(var_d))
    p_value = float(2 * (1 - sp_stats.norm.cdf(abs(dm_stat))))
    return dm_stat, p_value


@dataclass
class WalkForwardResult:
    name: str
    y_true: np.ndarray
    y_pred: np.ndarray

    @property
    def errors(self) -> np.ndarray:
        return self.y_true - self.y_pred

    @property
    def rmse(self) -> float:
        return float(np.sqrt(np.mean(self.errors**2)))


def compare_models(results: dict[str, WalkForwardResult], horizon_steps: int) -> pd.DataFrame:
    """RMSE-ranked table with a Diebold-Mariano test of every model against
    the current best -- this is the only comparison table the project needs."""
    best_name = min(results, key=lambda k: results[k].rmse)
    best_errors = results[best_name].errors
    rows = []
    for name, res in results.items():
        is_best = name == best_name
        dm_stat, p_value = (np.nan, np.nan) if is_best else diebold_mariano(res.errors, best_errors, horizon_steps)
        rows.append(
            {"Model": name, "RMSE": res.rmse, "Best": is_best, "DM stat vs best": dm_stat, "DM p-value": p_value}
        )
    return pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)


# --------------------------------------------------------------------------
# Equal tuning effort for the nonlinear models
#
# Ridge picks its alpha with an inner purged walk-forward CV. XGBoost, the MLP
# and the LSTM used to run with fixed hyperparameters, which made "linear beats
# nonlinear" partly a tuning-effort result. These helpers give them a small grid
# plus early stopping, scored on a purged *inner holdout* (the last part of the
# training rows) so nothing from the test block is ever used.
# --------------------------------------------------------------------------


def inner_holdout(times, target_end, val_frac: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Positions (within the training rows) of an inner fit set and a later
    validation set. Fit rows whose label window reaches the validation block are
    purged, exactly as in the outer CV."""
    n = len(times)
    cut = int(n * (1 - val_frac))
    val = np.arange(cut, n)
    fit = np.arange(0, cut)
    fit = fit[np.asarray(target_end[fit] < times[val[0]])]
    if len(fit) < 20 or len(val) < 10:
        raise ValueError(f"Inner holdout too small to tune on (fit={len(fit)}, val={len(val)}).")
    return fit, val


def _xgb_model(max_depth, reg_lambda, n_estimators, seed, early_stopping_rounds=None):
    return XGBRegressor(
        objective="reg:squarederror", n_estimators=n_estimators, max_depth=max_depth,
        learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1,
        reg_lambda=reg_lambda, tree_method="hist", n_jobs=1, random_state=seed,
        early_stopping_rounds=early_stopping_rounds,
    )


def fit_xgb_tuned(X, y, fit_idx, val_idx, *, max_estimators: int = 500, random_state: int = 42):
    """Grid over depth and L2 with early stopping on the inner holdout, then a
    refit on all training rows with the chosen depth/L2 and number of trees."""
    best = None
    for depth in (2, 3, 5):
        for lam in (1.0, 10.0):
            m = _xgb_model(depth, lam, max_estimators, random_state, early_stopping_rounds=30)
            m.fit(X[fit_idx], y[fit_idx], eval_set=[(X[val_idx], y[val_idx])], verbose=False)
            score, iters = float(m.best_score), int(m.best_iteration) + 1
            if best is None or score < best[0]:
                best = (score, depth, lam, iters)
    _, depth, lam, iters = best
    final = _xgb_model(depth, lam, iters, random_state)
    final.fit(X, y)
    final.tuned_ = {"max_depth": depth, "reg_lambda": lam, "n_estimators": iters}
    return final


def _train_torch_val(model, Xf, yf, Xv, yv, *, weight_decay, max_epochs, patience, lr=1e-3,
                     batch_size=64, random_state=42):
    """Train with early stopping on a validation set; returns (best_epoch, best_val_mse)."""
    torch.manual_seed(random_state)
    Xf_t, yf_t = torch.tensor(Xf, dtype=torch.float32), torch.tensor(yf, dtype=torch.float32)
    Xv_t, yv_t = torch.tensor(Xv, dtype=torch.float32), torch.tensor(yv, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(Xf_t, yf_t), batch_size=min(batch_size, len(Xf_t)), shuffle=True
    )
    best_val, best_epoch, since = np.inf, 1, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            nn.functional.mse_loss(model(xb), yb).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = float(nn.functional.mse_loss(model(Xv_t), yv_t))
        if val < best_val - 1e-12:
            best_val, best_epoch, since = val, epoch, 0
        else:
            since += 1
            if since >= patience:
                break
    return best_epoch, best_val


def _fit_torch_tuned(build, X, y, fit_idx, val_idx, grid, *, max_epochs, patience, random_state):
    """Pick (weight_decay, architecture) and epoch count on the inner holdout, then
    retrain from scratch on all training rows for that many epochs."""
    scaler_fit = _fit_scaler(X[fit_idx])
    Xf = _scale(scaler_fit, X[fit_idx])
    Xv = _scale(scaler_fit, X[val_idx])
    best = None
    for wd, arch in grid:
        torch.manual_seed(random_state)
        epoch, val = _train_torch_val(
            build(arch), Xf, y[fit_idx], Xv, y[val_idx], weight_decay=wd,
            max_epochs=max_epochs, patience=patience, random_state=random_state,
        )
        if best is None or val < best[0]:
            best = (val, wd, arch, epoch)
    _, wd, arch, epoch = best
    scaler = _fit_scaler(X)
    model = _train_torch(
        build(arch), _scale(scaler, X), y, weight_decay=wd, epochs=max(epoch, 5), random_state=random_state
    )
    reg = TorchRegressor(model, scaler)
    reg.tuned_ = {"weight_decay": wd, "arch": arch, "epochs": epoch}
    return reg


def _scale(scaler, X):
    if X.ndim == 3:
        n, t, f = X.shape
        return scaler.transform(X.reshape(-1, f)).reshape(n, t, f)
    return scaler.transform(X)


def _fit_sklearn_tuned(X, y, fit_idx, val_idx, grid, *, max_epochs, random_state):
    scaler_fit = _fit_scaler(X[fit_idx])
    Xf = _scale(scaler_fit, X[fit_idx])
    Xv = _scale(scaler_fit, X[val_idx])
    best = None
    for wd, arch in grid:
        hidden = arch if isinstance(arch, tuple) else (int(arch),)
        m = _fit_sklearn_mlp(Xf, y[fit_idx], hidden, wd, max_epochs, random_state)
        flat_v = Xv.reshape(len(Xv), -1) if Xv.ndim == 3 else Xv
        pred_v = m.predict(flat_v)
        val = float(np.mean((y[val_idx] - pred_v) ** 2))
        epoch = int(getattr(m, "n_iter_", max_epochs))
        if best is None or val < best[0]:
            best = (val, wd, arch, epoch)
    _, wd, arch, epoch = best
    scaler = _fit_scaler(X)
    hidden = arch if isinstance(arch, tuple) else (int(arch),)
    model = _fit_sklearn_mlp(_scale(scaler, X), y, hidden, wd, max(epoch, 5), random_state)
    reg = TorchRegressor(model, scaler)
    reg.tuned_ = {"weight_decay": wd, "arch": arch, "epochs": epoch}
    return reg


def fit_mlp_tuned(X, y, fit_idx, val_idx, *, max_epochs=200, patience=20, random_state=42):
    d = X.shape[1]
    grid = [(wd, h) for wd in (1e-4, 1e-3, 1e-2) for h in ((128, 64, 16), (32,))]
    if not _HAS_TORCH:
        return _fit_sklearn_tuned(X, y, fit_idx, val_idx, grid, max_epochs=max_epochs, random_state=random_state)
    return _fit_torch_tuned(lambda h: MLP(d, h), X, y, fit_idx, val_idx, grid,
                            max_epochs=max_epochs, patience=patience, random_state=random_state)


def fit_lstm_tuned(X_seq, y, fit_idx, val_idx, *, max_epochs=200, patience=20, random_state=42):
    f = X_seq.shape[-1]
    grid = [(wd, h) for wd in (1e-4, 1e-3, 1e-2) for h in (16, 32)]
    if not _HAS_TORCH:
        return _fit_sklearn_tuned(X_seq, y, fit_idx, val_idx, grid, max_epochs=max_epochs, random_state=random_state)
    return _fit_torch_tuned(lambda h: SignatureLSTM(f, h), X_seq, y, fit_idx, val_idx, grid,
                            max_epochs=max_epochs, patience=patience, random_state=random_state)


# --------------------------------------------------------------------------
# GARCH(1,1) refit on a rolling window
#
# The original GARCH was fit once on the whole training period and then held
# fixed. For a series whose volatility level drifts (BTC volatility fell over
# the years) long-horizon forecasts then revert to an out-of-date long-run
# variance. This version refits every `refit_every` rows on the trailing
# `window` returns, using only returns up to the first anchor of each segment.
# --------------------------------------------------------------------------


def evaluate_garch_rolling(
    returns: pd.Series,
    anchor_times: pd.DatetimeIndex,
    y_test: np.ndarray,
    horizon_steps: int,
    window: int = 1000,
    refit_every: int = 30,
    vol: str = "GARCH",
) -> ModelResult:
    preds = np.empty(len(anchor_times))
    for start in range(0, len(anchor_times), refit_every):
        segment = anchor_times[start : start + refit_every]
        train = returns.loc[: segment[0]].iloc[-window:]
        res = fit_garch(train, vol=vol)
        preds[start : start + len(segment)] = garch_cumulative_forecast(
            res, returns, segment, horizon_steps, vol=vol
        )
    return ModelResult(
        name="GARCH(1,1) | rolling refit", model=None, predictions=preds,
        metrics=regression_metrics(y_test, preds),
    )
