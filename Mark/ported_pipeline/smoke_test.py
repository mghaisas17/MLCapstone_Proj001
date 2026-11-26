# Original version ported from Mihika's work (branch: origin/claude/clever-carson-l95hmf)
"""Wiring check on synthetic data (no network, tiny models).

Verifies that the loader, purged CV, model registry, result files and every
report function run end to end. It does NOT say anything about forecast quality.

    python smoke_test.py
"""
import io
import itertools
import math
import sys
import tempfile
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

try:
    import iisignature  # noqa: F401
except ImportError:  # pure-NumPy stand-in so the pipeline can run where it will not compile
    import types

    def _sig(path, depth):
        path = np.asarray(path, float)
        d = path.shape[1]
        total = [np.array([1.0])] + [np.zeros(d**k) for k in range(1, depth + 1)]
        for dx in np.diff(path, axis=0):  # Chen's identity: total <- total (x) exp(dx)
            seg, term = [np.array([1.0])], np.array([1.0])
            for k in range(1, depth + 1):
                term = np.kron(term, dx) / k  # dx^(x)k / k!
                seg.append(term)
            total = [sum(np.kron(total[k], seg[n - k]) for k in range(n + 1)) for n in range(depth + 1)]
        return np.concatenate(total[1:])

    shim = types.ModuleType("iisignature")
    shim.sig = _sig
    shim.siglength = lambda d, m: sum(d**k for k in range(1, m + 1))
    sys.modules["iisignature"] = shim

import anomaly_flag as af
import experiment as ex
import forecast_data as fd
import reporting as rp

rng = np.random.default_rng(0)


def ok(msg):
    print("PASS", msg)


# ---------------------------------------------------------------- loader
def fake_zip(day, n=20_000, unit="us"):
    t0 = pd.Timestamp(day, tz="UTC")
    secs = np.sort(rng.uniform(0, 86_400, n))
    ts = (t0.value // 1000 + (secs * 1e6).astype(np.int64)) if unit == "us" else (t0.value // 10**6 + (secs * 1e3).astype(np.int64))
    price = 30_000 * np.exp(np.cumsum(rng.normal(0, 1e-4, n)))
    qty = rng.uniform(0.001, 2, n)
    df = pd.DataFrame({
        "id": np.arange(n), "price": price, "qty": qty, "quote": price * qty,
        "ts": ts, "maker": rng.random(n) < 0.5, "match": True,
    })
    df["maker"] = df["maker"].map({True: "True", False: "False"})
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("trades.csv", df.to_csv(index=False, header=False))
    return buf.getvalue(), df


def test_loader(tmp):
    content, raw = fake_zip("2025-03-01")

    class Resp:
        status_code = 200
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def iter_content(self, chunk_size):
            for i in range(0, len(content), 4096):
                yield content[i:i + 4096]

    calls = []
    def fake_get(url, **kw):
        calls.append(url)
        return Resp()

    fd.requests.get = fake_get
    got = fd.fetch_binance_bars("2025-03-01", "2025-03-01", freqs=("5s", "1min"),
                                data_dir=tmp / "bars", chunksize=1500)  # many chunk boundaries
    raw.columns = fd.BINANCE_COLUMNS
    raw["is_buyer_maker"] = raw["is_buyer_maker"] == "True"  # what read_csv yields for the real files
    expected = fd.binance_to_bars(fd.prepare_binance_trades(raw), "5s")
    g = got["5s"].loc[expected.index.intersection(got["5s"].index)]
    e = expected.loc[g.index]
    for col in e.columns:
        np.testing.assert_allclose(g[col].to_numpy(), e[col].to_numpy(), rtol=1e-9, atol=1e-9, err_msg=col)
    assert got["1min"].index.freq is not None or len(got["1min"]) > 1000
    n_calls = len(calls)
    fd.fetch_binance_bars("2025-03-01", "2025-03-01", freqs=("5s", "1min"), data_dir=tmp / "bars")
    assert len(calls) == n_calls, "cached day was downloaded again"
    ok("chunked loader matches full-day resample; cached day not re-downloaded")


# ---------------------------------------------------------------- CV
def test_purge():
    n, h = 400, 30
    times = pd.date_range("2020-01-01", periods=n, freq="D", tz="UTC")
    target_end = times + pd.Timedelta(days=h)
    for f in ex.purged_walk_forward(times, target_end, 3, 20):
        assert (target_end[f.train] < times[f.test[0]]).all()
        assert f.train.max() < f.test.min()
        assert len(set(f.train) & set(f.test)) == 0
    ok("purged folds never train on a label that reaches the test block")


# ---------------------------------------------------------------- HMM
def test_hmm():
    T = 4000
    state = np.zeros(T, int)
    for t in range(1, T):
        state[t] = state[t - 1] if rng.random() < 0.97 else 1 - state[t - 1]
    sd = np.where(state == 1, 3.0, 0.7)[:, None]
    X = rng.normal(0, 1, (T, 3)) * sd
    hmm = af.DiagGaussianHMM(2, seed=0).fit(X[:2500], restarts=3)
    stress = int(np.argmax(hmm.vars_.sum(1)))
    p = hmm.filter(X)[:, stress]
    acc = ((p[2500:] > 0.5) == (state[2500:] == 1)).mean()
    assert acc > 0.9, acc
    assert np.allclose(hmm.filter(X[:1500]), hmm.filter(X)[:1500]), "filter must be causal"
    ok(f"HMM recovers a 2-regime process out of sample (acc={acc:.2f}); filtered probs are causal")


def test_to_ns():
    i = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    a = af.to_ns(i)
    assert a.dtype == np.dtype("datetime64[ns]") and (pd.DatetimeIndex(a).tz_localize("UTC") == i).all()
    ok("datetime handling is independent of pandas resolution")


# ---------------------------------------------------------------- controls / tuning / GARCH
def test_controls_and_tuning():
    import models_and_metrics as mm
    for horizon, n_bars, freq in (("1d", 400, "1D"), ("5m", 4000, "5s")):
        bars = synth_bars(n_bars, freq, horizon == "5m")
        spec = ex.base_spec_for(horizon, bars, ex.ExperimentConfig(target_rows={horizon: 40}))
        ds = fd.build_dataset(bars, spec)
        assert ds.X_lag.shape == ds.X_sig.shape, (ds.X_lag.shape, ds.X_sig.shape)
        assert ds.X_multi.shape[0] == len(ds.y) and np.isfinite(ds.X_multi).all() and np.isfinite(ds.X_lag).all()
    ok("lag-bank control has exactly as many columns as the signature (daily and intraday specs)")

    n = 300
    times = pd.date_range("2020-01-01", periods=n, freq="D", tz="UTC")
    target_end = times + pd.Timedelta(days=10)
    fit, val = mm.inner_holdout(times, target_end)
    assert (target_end[fit] < times[val[0]]).all() and fit.max() < val.min()
    X = rng.normal(size=(n, 12))
    y = np.abs(X[:, 0]) + 0.1 * rng.normal(size=n)
    xgb = mm.fit_xgb_tuned(X, y, fit, val, max_estimators=40)
    mlp = mm.fit_mlp_tuned(X, y, fit, val, max_epochs=4, patience=2)
    lstm = mm.fit_lstm_tuned(X.reshape(n, 3, 4), y, fit, val, max_epochs=4, patience=2)
    for model, Xt in ((xgb, X), (mlp, X), (lstm, X.reshape(n, 3, 4))):
        assert np.isfinite(model.predict(Xt)).all() and model.tuned_
    ok("tuned XGBoost / MLP / LSTM fit on a purged inner holdout and predict")


def test_garch_rolling():
    import models_and_metrics as mm
    n = 1500
    sd = np.where(np.arange(n) < 600, 0.05, 0.01)  # volatility level drops: a stale long-run variance
    r = pd.Series(rng.normal(0, 1, n) * sd, index=pd.date_range("2018-01-01", periods=n, freq="D", tz="UTC"))
    anchors = r.index[1000:1300:5]
    h = 30
    y = np.array([np.sqrt((r.loc[a:].iloc[1:h + 1] ** 2).sum()) for a in anchors])
    roll = mm.evaluate_garch_rolling(r, anchors, y, h, window=400, refit_every=30).predictions
    fixed = mm.evaluate_garch(r.loc[: r.index[999]], r, anchors, y, h).predictions
    assert np.isfinite(roll).all() and np.isfinite(fixed).all()
    b_roll, b_fix = roll.mean() / y.mean(), fixed.mean() / y.mean()
    ok(f"rolling GARCH runs (mean forecast / realized: rolling {b_roll:.2f} vs fixed {b_fix:.2f} on a series with a volatility-level drop)")


def test_flag_accuracy():
    n = 600
    t = pd.date_range("2024", periods=n, freq="D", tz="UTC")
    vol = np.exp(np.cumsum(rng.normal(0, 0.1, n)) * 0.3) * rng.lognormal(0, 0.3, n)
    p = np.clip((vol - vol.min()) / np.ptp(vol), 0, 1)
    fold = np.repeat([1, 2, 3], n // 3)
    base = {"Horizon": "1 day", "HorizonKey": "1d", "Fold": fold, "Time": t}
    preds = pd.DataFrame({**base, "Model": "HAR-RV-L", "Actual": vol, "Prediction": vol * rng.lognormal(0, 0.3, n)})
    mk = lambda pp: rp.Results(pd.DataFrame(), preds, pd.DataFrame(), {"1d": {"horizon_rows": 1}},
                               pd.DataFrame({**base, "p_stress": pp, "flag": (pp > 0.6).astype(float)}), pd.DataFrame())
    good = rp.flag_accuracy_table(mk(p)).query("Fold == 'All'").iloc[0]
    bad = rp.flag_accuracy_table(mk(rng.random(n))).query("Fold == 'All'").iloc[0]
    assert good.AUC_flag > 0.8 and abs(bad.AUC_flag - 0.5) < 0.1 and good.Lift > 2
    ok(f"flag accuracy table separates an informative flag (AUC {good.AUC_flag:.2f}) from a random one ({bad.AUC_flag:.2f})")


# ---------------------------------------------------------------- intraday paths
def hourly_and_daily(n_days=400):
    h = synth_bars(24 * n_days, "1h", True)
    d = h.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last",
                              "volume": "sum", "dollar_volume": "sum"})
    return h, d


def test_klines(tmp):
    t0 = pd.Timestamp("2025-03-01", tz="UTC")
    minutes = pd.date_range(t0, periods=3 * 1440, freq="min")  # 3 days of 1-minute klines
    price = 30_000 * np.exp(np.cumsum(rng.normal(0, 3e-4, len(minutes))))
    qty, quote = rng.uniform(0.1, 3, len(minutes)), None
    quote = price * qty
    buy_q = quote * rng.uniform(0.2, 0.8, len(minutes))
    df = pd.DataFrame({
        "t": 0,
        "o": price, "h": price * 1.001, "l": price * 0.999, "c": price, "v": qty, "ct": 0,
        "q": quote, "n": 10, "tb": qty * 0.5, "tq": buy_q, "ig": 0,
    })
    df["t"] = (minutes - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(microseconds=1)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("k.csv", df.to_csv(index=False, header=False))
    content = buf.getvalue()

    class Resp:
        def __init__(self, status): self.status_code = status
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def iter_content(self, chunk_size):
            for i in range(0, len(content), 8192):
                yield content[i:i + 8192]

    calls = []
    def fake_get(url, **kw):
        calls.append(url)
        return Resp(404 if "/monthly/" in url else 200)  # no monthly archive yet -> daily fallback

    fd.requests.get = fake_get
    out = fd.fetch_binance_klines_hourly("2025-03-01", "2025-03-01", data_dir=tmp / "klines")
    assert any("/daily/" in u for u in calls) and any("/monthly/" in u for u in calls)
    first = out.iloc[:24]
    day = df.iloc[:1440]
    assert np.isclose(first["dollar_volume"].sum(), day["q"].sum())
    assert np.isclose(first["signed_dollar_flow"].sum(), (2 * day["tq"] - day["q"]).sum())
    assert np.isclose(first["close"].iloc[0], day["c"].iloc[59]) and np.isclose(first["high"].iloc[0], day["h"].iloc[:60].max())
    n = len(calls)
    fd.fetch_binance_klines_hourly("2025-03-01", "2025-03-01", data_dir=tmp / "klines")
    assert len([u for u in calls[n:] if "/daily/" in u]) == 0, "cached day downloaded again"
    ok("klines -> hourly bars: dollar volume, signed taker flow, OHLC; monthly->daily fallback; cache")


def test_intraday_no_lookahead():
    hourly, daily = hourly_and_daily(300)
    spec = ex.replace(fd.SPECS["1d_i"], intraday_path_points=24, sample_stride=7)
    base = fd.build_dataset(daily, spec, intraday=hourly)
    assert base.X_isig.shape == base.X_ilag.shape and base.X_isig.shape[0] == len(base.y)
    # rows only exist once a full intraday window is available
    assert base.times[0] >= hourly.index[0] + pd.Timedelta("30D") - pd.Timedelta("1D")
    T = hourly.index[24 * 200]
    tampered = hourly.copy()
    cols = ["open", "high", "low", "close"]
    tampered.loc[tampered.index > T, cols] = tampered.loc[tampered.index > T, cols] * 3.0  # change only the future
    alt = fd.build_dataset(daily, spec, intraday=tampered)
    known = base.times + pd.Timedelta("1D")
    past = np.asarray(known <= T)
    assert past.sum() > 5 and (~past).sum() > 5
    for name in ("X_isig", "X_ilag", "X_imulti", "X_harrv"):
        a, b = getattr(base, name), getattr(alt, name)
        assert np.allclose(a[past], b[past]), f"{name} changed when only future intraday bars changed"
    assert not np.allclose(base.X_isig[~past], alt.X_isig[~past])
    ok("intraday windows use no bars after the row's known time (tampering with the future changes nothing earlier)")


def test_intraday_pipeline(tmp):
    hourly, daily = hourly_and_daily(400)
    ex.load_or_download_yahoo = lambda *a, **k: daily
    ex.fetch_binance_klines_hourly = lambda *a, **k: hourly
    models = ("Mean", "HAR-RV-L", "Ridge | stats", "Ridge | signature", "GARCH(1,1) | rolling refit",
              "Ridge | intraday signature", "Ridge | intraday lag bank (matched)", "Ridge | intraday multiscale stats",
              "HAR-RV-L (intraday RV)", "Ridge | intraday signature + HAR-RV")
    cfg = ex.ExperimentConfig(
        horizons=("1d_i", "7d_i"), models=models, torch_epochs=2, xgb_estimators=10, target_rows={},
        spec_overrides={k: {"intraday_path_points": 24} for k in ("1d_i", "7d_i")},
        data_dir=str(tmp / "data"), cache_dir=str(tmp / "cache"), output_dir=str(tmp / "results_intraday"),
    )
    root = ex.run_all(cfg)
    res = rp.load_results(root)
    assert set(res.meta) == {"1d_i", "7d_i"} and all(m["intraday_paths"] for m in res.meta.values())
    assert set(res.metrics.Model) == set(models), set(models) ^ set(res.metrics.Model)
    assert res.flags.empty and res.ablations.empty
    assert np.isfinite(res.metrics.RMSE).all()
    # rows are the same for every model on a horizon (same target, same rows)
    for hk in ("1d_i", "7d_i"):
        p = res.predictions[res.predictions.HorizonKey == hk]
        assert p.groupby("Model").Time.apply(lambda t: tuple(t)).nunique() == 1
    tab = rp.intraday_table(res)
    assert {"Versus", "Pct_better", "DM_p"} <= set(tab.columns) and np.isfinite(tab.Pct_better).all()
    assert set(rp.summary_table(res).Horizon.astype(str)) == {"1 day (intraday paths)", "7 day (intraday paths)"}
    ok("intraday-path horizons: same rows for every model, new models + controls run, comparison table")


def test_anomaly_vol(tmp):
    """Anomaly scores from the anomaly/ study used in the vol forecasts on the *_i horizons."""
    import json
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from anomaly.config import AnomalyConfig

    hourly, daily = hourly_and_daily(400)
    ex.load_or_download_yahoo = lambda *a, **k: daily
    ex.fetch_binance_klines_hourly = lambda *a, **k: hourly
    adir = tmp / "anomaly_results"
    adir.mkdir(parents=True, exist_ok=True)
    AnomalyConfig(data_dir=str(tmp / "data")).to_json(adir / "config.json")
    sel = {  # one signature + one stats detector for 1d; the HMM + a vol baseline for 7d
        "1d": {"best_signature": {"Config": "signature d3 | price|none|w1|time", "Kind": "signature", "Detector": "mahalanobis"},
               "best_signature_free": {"Config": "stats | trailing_vol|w1", "Kind": "stats", "Detector": "iforest"}},
        "7d": {"best_signature": {"Config": "signature d2 | price|trailing_vol|w0.5|leadlag", "Kind": "signature", "Detector": "hmm"},
               "best_signature_free": {"Config": "HAR forecast", "Kind": "baseline", "Detector": "none"}},
    }
    (adir / "best_configs.json").write_text(json.dumps(sel))
    names = ex.anomaly_model_names()
    assert len(names) == 8
    cfg = ex.ExperimentConfig(
        horizons=("1d_i", "7d_i"), models=("Mean", "HAR-RV-L", "HAR-RV-L calibrated", "Ridge | signature", *names),
        use_anomaly=True, anomaly_selection=str(adir / "best_configs.json"), use_flag=False, run_ablations=False,
        torch_epochs=2, target_rows={}, spec_overrides={k: {"intraday_path_points": 24} for k in ("1d_i", "7d_i")},
        data_dir=str(tmp / "data"), cache_dir=str(tmp / "cache"), output_dir=str(tmp / "results_anomaly_vol"),
    )
    root = ex.run_all(cfg)
    res = rp.load_results(root)
    for hk in ("1d_i", "7d_i"):
        got = set(res.metrics[res.metrics.HorizonKey == hk].Model)
        assert set(names) <= got, set(names) - got
    assert np.isfinite(res.metrics.RMSE).all()
    assert set(res.anomaly_flags.Which) == {"sig", "free"} and res.anomaly_flags.flag.isin([0.0, 1.0]).all()
    assert res.anomaly_flags.score.between(0, 1).all(), "scores must be training-percentiles"
    eff = rp.anomaly_effect_table(res)
    assert len(eff) == 2 * 5 * 2, len(eff)
    assert eff.Pct_sig_vs_free.notna().sum() == 2 * 5
    assert "residual vs calibrated" in set(eff.Use)
    hk_rmse = res.metrics.groupby(["HorizonKey", "Model"]).RMSE.mean()
    for hk in ("1d_i", "7d_i"):  # with percentile scores nothing should explode relative to HAR
        worst = max(hk_rmse[(hk, n)] for n in names)
        assert worst < 3 * hk_rmse[(hk, "HAR-RV-L")], (hk, worst)
    ok("anomaly score in the forecasts: feature / residual / gating x signature / signature-free, effect table")

    # no look-ahead: changing hourly bars after T leaves earlier rows' anomaly scores unchanged
    spec = ex.base_spec_for("1d_i", daily, cfg)
    ds = ex.get_dataset(daily, spec, cfg, include_seq=False, sub_window="5D", intraday=hourly)
    folds = ex.purged_walk_forward(ds.times, ds.target_end, cfg.n_folds, cfg.min_train_rows)
    fold = folds[-1]
    T = ds.times[fold.test[len(fold.test) // 2]]
    base = ex.FoldContext(ds, fold, "1d_i", 1, cfg, None, None, spec, {}).anomaly_cols("sig")
    tampered = hourly.copy()
    cols = ["open", "high", "low", "close"]
    tampered.loc[tampered.index > T, cols] *= 3.0
    ex.fetch_binance_klines_hourly = lambda *a, **k: tampered
    alt = ex.FoldContext(ds, fold, "1d_i", 1, cfg, None, None, spec, {}).anomaly_cols("sig")
    known = ds.times + pd.Timedelta("1D")
    past = np.asarray(known <= T)
    assert np.allclose(base[past, 0], alt[past, 0]), "anomaly score uses bars after the row's known time"
    assert not np.allclose(base[~past, 0], alt[~past, 0])
    ex.fetch_binance_klines_hourly = lambda *a, **k: hourly
    ok("anomaly scores in the forecasts use no bars after each row's known time")


# ---------------------------------------------------------------- drawdown targets
def test_drawdown_math():
    from forecast_data import future_drawdown_targets

    t = pd.date_range("2025-01-01", periods=60, freq="1h", tz="UTC")
    known = [t[10]]  # path = close of bar t[9], then the bars labelled t[10] .. t[33] (one day)

    def run(rets):
        lp = np.zeros(len(t))
        lp[10:10 + len(rets)] = np.cumsum(rets)
        lp[10 + len(rets):] = lp[9 + len(rets)]
        return [v[0] for v in future_drawdown_targets(pd.DataFrame({"close": np.exp(lp)}, index=t), known, "1D")]

    alt = [0.02, -0.02] * 12  # up, down, up, down
    grouped = [0.02] * 12 + [-0.02] * 12  # same returns, re-ordered: one long slide
    dd_a, r_a = run(alt)
    dd_g, r_g = run(grouped)
    assert np.isclose(dd_a, 0.02) and np.isclose(dd_g, 0.24), (dd_a, dd_g)
    assert np.isclose(dd_a / r_a, dd_g / r_g), "same returns must give the same realized vol"
    assert r_g > 10 * r_a
    dd_up, _ = run([0.01] * 24)
    assert dd_up == 0
    dd_v, _ = run([-0.05] * 12 + [0.05] * 12)  # V shape: falls straight from the start price
    assert np.isclose(dd_v, 0.6)
    # only bars inside (known, known + 1 day] matter
    lp = np.cumsum(np.random.default_rng(0).normal(0, 0.01, len(t)))
    frame = pd.DataFrame({"close": np.exp(lp)}, index=t)
    base = future_drawdown_targets(frame, known, "1D")[0][0]
    outside = frame.copy()
    outside.iloc[:9, 0] *= 2  # before the start price
    outside.iloc[34:, 0] *= 0.5  # after the window
    assert np.isclose(future_drawdown_targets(outside, known, "1D")[0][0], base)
    inside = frame.copy()
    inside.iloc[20, 0] *= 0.5
    assert not np.isclose(future_drawdown_targets(inside, known, "1D")[0][0], base)
    gap = frame.drop(frame.index[12:20])  # missing bars inside the window -> no target
    assert np.isnan(future_drawdown_targets(gap, known, "1D")[0][0])
    ok("drawdown target: known values, order matters at equal vol, no bars outside the window used")


def test_drawdown_pipeline(tmp):
    """Both drawdown targets on the *_i horizons, with the anomaly models (needs test_anomaly_vol's files)."""
    hourly, daily = hourly_and_daily(400)
    ex.load_or_download_yahoo = lambda *a, **k: daily
    ex.fetch_binance_klines_hourly = lambda *a, **k: hourly
    names = ex.anomaly_model_names()
    models = (*ex.DRAWDOWN_MODELS, *names, "GARCH(1,1) | rolling refit")
    results = {}
    for target in ("drawdown", "drawdown_ratio"):
        cfg = ex.ExperimentConfig(
            horizons=("1d_i", "7d_i"), target=target, models=models, use_anomaly=True,
            anomaly_selection=str(tmp / "anomaly_results" / "best_configs.json"), use_flag=False,
            run_ablations=False, torch_epochs=2, xgb_estimators=10, target_rows={},
            spec_overrides={k: {"intraday_path_points": 24} for k in ("1d_i", "7d_i")},
            data_dir=str(tmp / "data"), cache_dir=str(tmp / "cache"), output_dir=str(tmp / "results_dd" / target),
        )
        res = rp.load_results(ex.run_all(cfg))
        results[target] = res
        assert all(m["target"] == target for m in res.meta.values())
        got = set(res.metrics.Model)
        assert "GARCH(1,1) | rolling refit" not in got, "GARCH forecasts vol; it must be skipped"
        assert got == set(models) - {"GARCH(1,1) | rolling refit"}, set(models) ^ got
        assert np.isfinite(res.predictions.Prediction).all() and (res.predictions.Prediction > 0).all()
        assert (res.predictions.Actual >= 0).all() and set(res.metrics.Experiment) == {target}
        hk_rmse = res.metrics.groupby(["HorizonKey", "Model"]).RMSE.mean()
        for hk in ("1d_i", "7d_i"):
            assert hk_rmse[(hk, "HAR-RV-L")] < 2 * hk_rmse[(hk, "Mean")], "HAR on the swapped target is off-scale"
        st = rp.shape_table(res)
        assert {"Ridge | signature", "XGBoost | intraday signature"} <= set(st.Model) and np.isfinite(st.Pct_better).all()
        auc = rp.anomaly_auc_table(res)
        assert set(auc.Detector) == {"signature", "signature-free"} and auc.AUC_score.between(0, 1).all()
        assert len(rp.anomaly_effect_table(res))
    # same rows and folds as the vol run of the same horizons, minus rows without a full future window
    vol = rp.load_results(tmp / "results_anomaly_vol")
    for hk in ("1d_i", "7d_i"):
        t_vol = set(vol.predictions[vol.predictions.HorizonKey == hk].Time)
        t_dd = set(results["drawdown"].predictions[results["drawdown"].predictions.HorizonKey == hk].Time)
        assert t_dd <= t_vol and len(t_dd) >= 0.95 * len(t_vol)
    ok("drawdown targets: vol-only models skipped, HAR family on the new scale, shape + anomaly AUC tables")
    return results


def test_interpretation_figures(tmp, dd_results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vol = rp.load_results(tmp / "results_anomaly_vol")
    intr = rp.load_results(tmp / "results_intraday")
    figs = [
        rp.plot_skill(intr), rp.plot_pair_skill(intr, [(m, v) for m, vs in rp.INTRADAY_COMPARISONS for v in vs]),
        rp.plot_calibration(vol), rp.plot_error_over_time(intr, ["Ridge | intraday signature"], window=40),
        rp.plot_anomaly_response(vol), rp.plot_anomaly_timeline(vol), rp.plot_learner_grid(intr),
    ]
    for res in dd_results.values():
        figs += [rp.plot_skill(res, ref="HAR-RV-L calibrated"), rp.plot_learner_grid(res),
                 rp.plot_pair_skill(res, [(m, v) for m, vs in rp.SHAPE_COMPARISONS for v in vs]),
                 rp.plot_calibration(res), rp.plot_anomaly_response(res), rp.plot_predictions(res)]
    for k, fig in enumerate(figs):
        fig.savefig(tmp / f"interp_{k}.png", dpi=30)
        plt.close(fig)
    lo, hi = rp._bootstrap_pct(np.ones(500), 2 * np.ones(500), block=20, n_boot=50)
    assert np.isclose(lo, 50) and np.isclose(hi, 50)
    ok(f"interpretation figures render ({len(figs)} figures, vol + drawdown results)")


# ---------------------------------------------------------------- FX (asset="fx")
def fx_hourly(n_weeks=60, seed=11):
    """Synthetic EUR/USD-like hourly bars on FX trading hours only (Sunday 22:00 to Friday 22:00 UTC).
    Seeded, so the FX checks see the same series whichever tests ran before them."""
    global rng
    saved, rng = rng, np.random.default_rng(seed)
    try:
        h = synth_bars(24 * 7 * n_weeks, "1h", True)
    finally:
        rng = saved
    h = h[(h.index + pd.Timedelta(hours=2)).dayofweek < 5].copy()
    for c in ("open", "high", "low", "close"):
        h[c] *= 1.1 / 30_000
    h["dollar_volume"] = h["volume"] * h["close"]
    return h


def test_fx_data(tmp):
    import lzma

    h = fx_hourly(6)
    d = fd.fx_daily_from_hourly(h)
    assert (d.index.hour == 22).all(), "FX days start at 22:00 UTC"
    assert ((d.index + pd.Timedelta(hours=2)).dayofweek < 5).all() and len(d) == 6 * 5, "Monday-Friday FX days only"
    last_hour = h["close"].reindex(d.index + pd.Timedelta(hours=23))
    assert np.allclose(last_hour.to_numpy(), d["close"].to_numpy()), "a daily bar ends with its last hourly bar"
    g = h["volume"].groupby((h.index + pd.Timedelta(hours=2)).floor("D"))
    full = g.sum()[g.size() >= 20]  # the trailing Sunday stub (2 hours) is not a trading day
    assert np.allclose(full.to_numpy(), d["volume"].to_numpy())

    # candle files: decode, sanity check, and the monthly loader with the tick fallback
    t0 = pd.Timestamp("2024-03-01", tz="UTC")
    rec = np.zeros(48, dtype=fd.DUKASCOPY_CANDLE)
    rec["sec"] = np.arange(48) * 3600
    rec["open"], rec["close"] = 108_000 + np.arange(48), 108_010 + np.arange(48)
    rec["low"], rec["high"] = rec["open"] - 20, rec["close"] + 20
    rec["vol"] = 1.5
    blob = lzma.compress(rec.tobytes())
    c = fd.decode_dukascopy_candles(blob, t0, 1e5)
    assert c.index[1] == t0 + pd.Timedelta(hours=1) and np.isclose(c["open"].iloc[0], 1.08) and fd._candles_look_valid(c)
    swapped = c.rename(columns={"low": "high", "high": "low"})
    assert not fd._candles_look_valid(swapped), "a misread field order must fail the sanity check"
    # Real records (EURUSD 2024-01-15 10:00 UTC) from the Jan 2024 BID/ASK hourly candle files;
    # the synthetic records above round-trip our own dtype, these pin it to Dukascopy's layout.
    # OHLC and volume equal those built from that hour's tick file (2024/00/15/10h_ticks.bi5).
    jan = pd.Timestamp("2024-01-01", tz="UTC")
    for raw, ohlcv in (("001301a00001ab990001ab580001ab170001ab9a465df1ec", (1.09465, 1.09466, 1.09335, 1.09400, 14204.48)),
                       ("001301a00001ab9d0001ab5a0001ab180001ab9e46462dae", (1.09469, 1.09470, 1.09336, 1.09402, 12683.42))):
        r = fd.decode_dukascopy_candles(lzma.compress(bytes.fromhex(raw)), jan, 1e5)
        assert r.index[0] == pd.Timestamp("2024-01-15 10:00", tz="UTC"), "candle seconds count from the month start"
        assert np.allclose(r[["open", "high", "low", "close", "volume"]].iloc[0].to_numpy(), ohlcv), "real candle layout"

    tick = np.zeros(3, dtype=fd.DUKASCOPY_TICK)
    tick["ask"], tick["bid"] = [108_002, 108_012, 108_007], [108_000, 108_010, 108_005]
    tick["ask_vol"] = tick["bid_vol"] = 0.5
    tick_blob = lzma.compress(tick.tobytes())
    calls = []

    def fake_get(url, **k):
        calls.append(url)
        if "candles_hour" in url:
            return blob if "/2024/02/" in url else None  # March (0-based 02) has candles, April does not
        return tick_blob if "/2024/03/01/" in url else None  # one April day of ticks
    real = fd._dukascopy_get
    fd._dukascopy_get = fake_get
    try:
        bars = fd.fetch_dukascopy_hourly("2024-03-01", "2024-04-02", data_dir=tmp / "duka")
    finally:
        fd._dukascopy_get = real
    march = bars[bars.index < pd.Timestamp("2024-04-01", tz="UTC")]
    april = bars[bars.index >= pd.Timestamp("2024-04-01", tz="UTC")]
    assert len(march) == 48 and np.isclose(march["close"].iloc[0], 1.0801), "mid of BID and ASK candles"
    assert len(april) == 24 and np.isclose(april["high"].iloc[0], (108_012 + 108_010) / 2e5), "tick fallback"
    assert {"dollar_volume", "signed_dollar_flow"} <= set(bars.columns)
    assert (tmp / "duka" / "EURUSD_1h_2024-03.parquet").exists()

    # spread=True: ASK candles 2 points above BID; ticks 2 points apart; cached under *_1h_ba_*
    ask_rec = rec.copy()
    for col in ("open", "close", "low", "high"):
        ask_rec[col] += 2
    ask_blob = lzma.compress(ask_rec.tobytes())

    def fake_get_ba(url, **k):
        if "candles_hour" in url:
            return (ask_blob if "ASK_" in url else blob) if "/2024/02/" in url else None
        return tick_blob if "/2024/03/01/" in url else None
    fd._dukascopy_get = fake_get_ba
    try:
        ba = fd.fetch_dukascopy_hourly("2024-03-01", "2024-04-02", data_dir=tmp / "duka", spread=True)
    finally:
        fd._dukascopy_get = real
    m_ba, a_ba = ba[ba.index < pd.Timestamp("2024-04-01", tz="UTC")], ba[ba.index >= pd.Timestamp("2024-04-01", tz="UTC")]
    assert np.allclose(m_ba["close"].astype(float), march["close"].astype(float) + 1e-5), "candle mid moves by 1 point"
    assert np.allclose(a_ba["close"].astype(float), april["close"].astype(float)), "tick mid unchanged"
    assert np.allclose(m_ba["spread"], 2e-5 / m_ba["close"], rtol=1e-3), "candle spread = (ask - bid) / mid"
    assert np.allclose(a_ba["spread"], 2e-5 / a_ba["close"], rtol=1e-3), "tick spread = mean (ask - bid) / mid"
    assert (tmp / "duka" / "EURUSD_1h_ba_2024-03.parquet").exists(), "spread months have their own cache files"
    ok("FX data: 22:00 UTC FX days, Dukascopy candle decoding + sanity check, tick fallback, monthly cache")


def test_dukascopy_rate_limit():
    class Resp:
        def __init__(self, code, content=b"", headers=None):
            self.status_code, self.content, self.headers = code, content, headers or {}

    class Session:
        def __init__(self, replies):
            self.replies, self.calls = list(replies), 0

        def get(self, url, timeout=None):
            self.calls += 1
            return self.replies.pop(0)

    waits = []
    real_sleep, real_state = fd._sleep, dict(fd._DUKASCOPY)
    fd._sleep = waits.append
    try:
        fd._DUKASCOPY["session"] = Session([Resp(429, headers={"Retry-After": "3"}), Resp(429), Resp(200, b"data")])
        assert fd._dukascopy_get("https://example/x.bi5") == b"data"
        assert 3.0 in waits and 30.0 in waits, waits  # Retry-After honoured, then the 15 s, 30 s schedule
        fd._DUKASCOPY["session"] = Session([Resp(404)])
        assert fd._dukascopy_get("https://example/y.bi5") is None
        fd._DUKASCOPY["session"] = Session([Resp(429)] * 3)
        try:
            fd._dukascopy_get("https://example/z.bi5", attempts=3)
            raise AssertionError("persistent 429 must raise")
        except RuntimeError as exc:
            assert "re-run" in str(exc)
    finally:
        fd._sleep = real_sleep
        fd._DUKASCOPY.update(real_state)
    ok("Dukascopy downloads wait out rate limits (Retry-After, then 15 s, 30 s, ...), 404 = missing, clear error")


def test_fx_pipeline(tmp):
    import json

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from anomaly.config import AnomalyConfig

    h = fx_hourly(70)
    ex.fetch_dukascopy_hourly = lambda *a, **k: h
    ex._INTRADAY_MEMO.clear()
    base = dict(asset="fx", torch_epochs=2, xgb_estimators=10, target_rows={}, data_dir=str(tmp / "data"),
                cache_dir=str(tmp / "cache_fx"))
    models = ("Mean", "HAR-RV-L", "HAR-RV-L calibrated", "GARCH(1,1) | rolling refit", "Ridge | stats",
              "Ridge | signature", "Ridge | lag bank (matched)", "Ridge | multiscale stats", "XGBoost | signature",
              "HAR-RV-L + flag")
    cfg = ex.ExperimentConfig(horizons=ex.FX_MAIN_HORIZONS, models=models, output_dir=str(tmp / "fx" / "main"),
                              ablation_models=("Ridge | signature",), **base)
    res = rp.load_results(ex.run_all(cfg))
    assert set(res.meta) == set(ex.FX_MAIN_HORIZONS) and set(res.metrics.Model) == set(models)
    assert set(res.metrics.Horizon) == {"1 day", "5 day", "22 day"} and np.isfinite(res.metrics.RMSE).all()
    assert not res.flags.empty and not res.ablations.empty and len(rp.control_table(res))
    t = pd.DatetimeIndex(res.predictions.Time)
    assert (t.hour == 22).all() and ((t + pd.Timedelta(hours=2)).dayofweek < 5).all(), "rows are FX days"
    try:
        ex.run_horizon("5m", ex.ExperimentConfig(asset="fx", output_dir=str(tmp / "fx" / "bad")))
        raise AssertionError("5 min must be refused for FX")
    except ValueError:
        pass
    ok("FX volatility run: 1 / 5 / 22 trading days, GARCH, flag, ablations, controls, FX-day rows")

    # anomaly selection for FX, then hourly paths + anomaly models + drawdown on the *_i horizons
    adir = tmp / "fx_anomaly"
    adir.mkdir(parents=True, exist_ok=True)
    AnomalyConfig(asset="fx", symbol="EURUSD", start="2024-01-01", data_dir=str(tmp / "data")).to_json(adir / "config.json")
    sel = {k: {"best_signature": {"Config": "signature d2 | price|none|w1|time", "Kind": "signature", "Detector": "mahalanobis"},
               "best_signature_free": {"Config": "stats | none|w1", "Kind": "stats", "Detector": "iforest"}}
           for k in ("1d", "5d")}
    (adir / "best_configs.json").write_text(json.dumps(sel))
    names = ex.anomaly_model_names()
    icfg = ex.ExperimentConfig(horizons=("1d_i", "5d_i"), output_dir=str(tmp / "fx" / "anomaly_vol"), run_ablations=False,
                               use_flag=False, use_anomaly=True, anomaly_selection=str(adir / "best_configs.json"),
                               models=("Mean", "HAR-RV-L", "HAR-RV-L calibrated", "HAR-RV-L (intraday RV)",
                                       "Ridge | signature", "Ridge | intraday signature",
                                       "Ridge | intraday lag bank (matched)", *names),
                               spec_overrides={k: {"intraday_path_points": 24} for k in ("1d_i", "5d_i")}, **base)
    ires = rp.load_results(ex.run_all(icfg))
    assert set(ires.meta) == {"1d_i", "5d_i"} and set(names) <= set(ires.metrics.Model)
    assert np.isfinite(ires.metrics.RMSE).all() and len(rp.anomaly_effect_table(ires)) and len(rp.intraday_table(ires))

    for target in ("drawdown", "drawdown_ratio"):
        dcfg = ex.ExperimentConfig(**{**vars(icfg), "target": target, "output_dir": str(tmp / "fx" / "drawdown" / target)})
        dres = rp.load_results(ex.run_all(dcfg))
        p = dres.predictions[dres.predictions.HorizonKey == "5d_i"]
        fridays = (pd.DatetimeIndex(p.Time) + pd.Timedelta(hours=2)).dayofweek == 4
        assert fridays.any(), "windows that cross the weekend must be kept"
        assert len(p.Time.unique()) > 0.9 * len(ires.predictions[ires.predictions.HorizonKey == "5d_i"].Time.unique())
        assert np.isfinite(dres.predictions.Prediction).all() and len(rp.shape_table(dres)) and len(rp.anomaly_auc_table(dres))
    ok("FX hourly paths, anomaly score in the forecasts, and both drawdown targets (weekends handled)")


def test_download_retry():
    import requests, time as _time

    calls = {"n": 0}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("k.csv", "1700000000000,1,1,1,1,1,0,1,1,1,1,0\n")
    content = buf.getvalue()

    class Resp:
        status_code = 200
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def raise_for_status(self): pass
        def iter_content(self, chunk_size): yield content

    def flaky(url, **kw):
        calls["n"] += 1
        if calls["n"] < 3:
            raise requests.exceptions.ConnectionError("Read timed out.")
        return Resp()

    sleep, get = _time.sleep, fd.requests.get
    _time.sleep = lambda s: None
    try:
        fd.requests.get = flaky
        df = fd._download_klines("https://example/k.zip")
        assert calls["n"] == 3 and len(df) == 1

        class R404(Resp):
            status_code = 404
        calls["n"] = 0
        def missing(url, **kw):
            calls["n"] += 1
            return R404()
        fd.requests.get = missing
        try:
            fd._download_klines("https://example/missing.zip")
            raise AssertionError("404 should raise")
        except FileNotFoundError:
            assert calls["n"] == 1, "a missing file must not be retried"
    finally:
        _time.sleep, fd.requests.get = sleep, get
    ok("klines download retries transient failures, does not retry a missing file")


# ---------------------------------------------------------------- synthetic bars
def synth_bars(n, freq, binance):
    idx = pd.date_range("2024-01-01", periods=n, freq=freq, tz="UTC")
    vol = 0.002 * np.exp(0.6 * np.cumsum(rng.normal(0, 0.05, n)) / np.sqrt(np.arange(1, n + 1)))
    r = rng.normal(0, 1, n) * vol
    close = 30_000 * np.exp(np.cumsum(r))
    open_ = np.r_[close[0], close[:-1]]
    spread = np.abs(rng.normal(0, 1, n)) * vol * close
    df = pd.DataFrame({
        "open": open_, "high": np.maximum(open_, close) + spread, "low": np.minimum(open_, close) - spread,
        "close": close, "volume": rng.uniform(1, 10, n),
    }, index=idx)
    df["dollar_volume"] = df["volume"] * df["close"]
    if binance:
        df["signed_dollar_flow"] = rng.normal(0, 1, n) * df["dollar_volume"] * 0.2
    df.index.name = "timestamp"
    return df


def _dump(cfg, tmp):
    p = tmp / "variant_config.json"
    cfg.to_json(p)
    return p


def test_pipeline(tmp):
    synthetic = {
        "5s": synth_bars(3 * 17_280, "5s", True),
        "1min": synth_bars(14 * 1_440, "1min", True),
    }
    ex.fetch_binance_bars = lambda *a, **k: synthetic
    ex.load_or_download_yahoo = lambda *a, **k: synth_bars(900, "1D", False)

    cfg = ex.ExperimentConfig(
        target_rows={h: 300 for h in ex.MAIN_HORIZONS},
        torch_epochs=2, xgb_estimators=10,
        data_dir=str(tmp / "data"), cache_dir=str(tmp / "cache"), output_dir=str(tmp / "results"),
    )
    root = ex.run_all(cfg)
    res = rp.load_results(root)

    assert set(res.meta) == set(ex.MAIN_HORIZONS), res.meta.keys()
    assert res.metrics.Fold.nunique() == cfg.n_folds
    # GARCH only on daily horizons; every other model on every horizon
    for g in ("GARCH(1,1) | fixed", "GARCH(1,1) | rolling refit"):
        garch = set(res.metrics[res.metrics.Model == g].HorizonKey)
        assert garch == set(ex.DAILY_HORIZONS) & set(ex.MAIN_HORIZONS), (g, garch)
    assert np.isfinite(res.metrics.RMSE).all()
    for m, spec in ex.MODELS.items():
        if spec.default and not (spec.needs_intraday or spec.needs_anomaly):  # these run only on the *_i horizons
            assert m in set(res.metrics.Model), m
        if not spec.default:
            assert m not in set(res.metrics.Model), f"{m} is opt-in and must not join the default vol list"
    assert not any(ex.MODELS[m].needs_intraday for m in set(res.metrics.Model))
    assert {"Signature level", "Augmentation", "Dimensions"} <= set(res.ablations.Experiment)
    flag_models = {n for n, m in ex.MODELS.items() if m.needs_flag}
    assert flag_models <= set(res.metrics.Model), flag_models - set(res.metrics.Model)
    assert not res.flags.empty and not res.flag_diag.empty
    assert set(res.flags.flag.unique()) <= {0.0, 1.0}
    assert res.flags.p_stress.between(0, 1).all()
    assert len(res.flags) == len(res.predictions[res.predictions.Model == "Mean"])
    ok("all horizons x folds x models ran; GARCH daily-only; ablations present")

    # cache: second build must come from disk
    n_cached = len(list(Path(cfg.cache_dir).glob("*.npz")))
    assert n_cached >= 5
    ok(f"feature cache written ({n_cached} files)")
    bars = ex.load_bars("1d", cfg)
    spec = ex.base_spec_for("1d", bars, cfg)
    again = ex.get_dataset(bars, spec, cfg, include_seq=True, sub_window=cfg.lstm_sub_window["1d"])
    again2 = ex.get_dataset(bars, spec, cfg, include_seq=True, sub_window=cfg.lstm_sub_window["1d"])
    assert (again.times == again2.times).all() and again.times.tz is not None
    assert again.times[0] >= bars.index[0] and again.times[-1] <= bars.index[-1], "cached times corrupted"
    ok("cached features reload with correct timestamps")

    # resume: nothing is recomputed
    before = (root / "1d" / "meta.json").stat().st_mtime
    ex.run_all(cfg)
    assert (root / "1d" / "meta.json").stat().st_mtime == before
    ok("resume skips completed horizons")

    summ = rp.summary_table(res)
    assert {"Mean_RMSE", "Pct_vs_HAR", "Rank"} <= set(summ.columns)
    for hk in ex.MAIN_HORIZONS:
        t = rp.dm_table(res, hk)
        assert t.Best.sum() == 1 and len(t) >= 9
    ok("summary + Diebold-Mariano tables")

    # a signature variant through the same pipeline, then compared against the main run
    from dataclasses import replace as _r
    variant = _r(
        cfg, horizons=("1d",), spec_overrides={"1d": {"depth": 2, "dims": ["price", "activity"]}},
        models=("Mean", "HAR-RV-L", "Ridge | signature"), run_ablations=False, use_flag=False,
        output_dir=str(tmp / "results_variant"),
    )
    ex.run_all(_r(variant, spec_overrides=ex.ExperimentConfig.from_json(_dump(variant, tmp)).spec_overrides))
    vres = rp.load_results(variant.output_dir)
    assert set(vres.metrics.Model) == {"Mean", "HAR-RV-L", "Ridge | signature"}
    cmp_all = rp.compare_runs({"main": root, "depth2": variant.output_dir}, folds=None)
    cmp_f12 = rp.compare_runs({"main": root, "depth2": variant.output_dir}, folds=(1, 2))
    assert "1 day" in cmp_all.columns and set(cmp_all.index) == {"main", "depth2"}
    assert np.isfinite(cmp_f12.loc["depth2", "1 day"])
    n_main = ex.get_dataset(ex.load_bars("1d", cfg), ex.base_spec_for("1d", ex.load_bars("1d", cfg), cfg), cfg,
                            include_seq=False, sub_window="5D").X_sig.shape[1]
    n_var = ex.get_dataset(ex.load_bars("1d", variant), ex.base_spec_for("1d", ex.load_bars("1d", variant), variant),
                           variant, include_seq=False, sub_window="5D").X_sig.shape[1]
    assert n_var < n_main, (n_var, n_main)
    try:
        ex.base_spec_for("1d", ex.load_bars("1d", cfg), _r(cfg, spec_overrides={"1d": {"bogus": 1}}))
        raise AssertionError("unknown override accepted")
    except ValueError:
        pass
    ok(f"spec_overrides: variant run + compare_runs ({n_main} -> {n_var} signature columns); bad keys rejected")

    ct = rp.control_table(res)
    assert set(ct.Control) == set(rp.CONTROLS) and np.isfinite(ct.RMSE_control).all()
    bt = rp.bias_table(res)
    assert {"Fold 1", "Fold 3", "Pooled"} <= set(bt.columns) and np.isfinite(bt.Pooled).all()
    ok("control table (signature vs signature-free) and bias table")

    eff = rp.flag_effect_table(res)
    assert len(eff) == 4 * len(ex.MAIN_HORIZONS) and np.isfinite(eff.RMSE_base_all).all()
    diag = rp.flag_diagnostics_table(res)
    assert (diag.Share_flagged_test.between(0, 1)).all()
    acc = rp.flag_accuracy_table(res)
    assert (acc.Fold == "All").sum() == len(ex.MAIN_HORIZONS) and acc.Share_flagged.between(0, 1).all()
    assert acc.Precision.dropna().between(0, 1).all() and acc.AUC_flag.dropna().between(0, 1).all()
    ok("flag models, out-of-sample flags, diagnostics and flag-effect table")

    import matplotlib.pyplot as plt
    for fn in (rp.plot_flag_timeline, rp.plot_relative_heatmap, rp.plot_fold_stability, rp.plot_predictions,
               rp.plot_cumulative_advantage, rp.plot_regimes, rp.plot_ablations):
        fig = fn(res)
        fig.savefig(tmp / f"{fn.__name__}.png", dpi=40)
        plt.close(fig)
    ok("all figures render")


def test_pair_pipeline(tmp):
    """Cross-asset (BTC + ETH) checks:
    1) crypto runs without pair_symbol give bit-for-bit identical single-asset features;
    2) no-look-ahead: changing future ETH bars leaves earlier features unchanged;
    3) synthetic two-asset lead-lag test where asset B leads asset A by a few hours: Levy / joint
       features beat separate signatures, and pair_table / pair_coefficients_table / plot_pair_skill run."""
    import matplotlib.pyplot as plt

    l_rng = np.random.default_rng(123)
    n_days = 240
    n_hours = 24 * n_days
    idx = pd.date_range("2023-01-01", periods=n_hours, freq="1h", tz="UTC")

    r_btc = l_rng.normal(0, 0.001, n_hours)
    r_eth = l_rng.normal(0, 0.001, n_hours)
    next_vol = np.full(n_days, 0.02)

    for d in range(n_days - 1):
        base = d * 24
        eth_leads = l_rng.random() < 0.5
        if eth_leads:
            # ETH moves during hours 4..9; BTC follows 6 hours later during hours 10..15
            r_eth[base + 4 : base + 10] += 0.015
            r_btc[base + 10 : base + 16] += 0.015
            next_vol[d + 1] = 0.055
        else:
            # BTC moves during hours 4..9; ETH follows 6 hours later during hours 10..15
            r_btc[base + 4 : base + 10] += 0.015
            r_eth[base + 10 : base + 16] += 0.015
            next_vol[d + 1] = 0.010

    def _make_hourly(rets, p0):
        close = p0 * np.exp(np.cumsum(rets))
        open_ = np.r_[p0, close[:-1]]
        spread = np.abs(rets) * close * 0.5 + close * 1e-4
        df = pd.DataFrame({
            "open": open_,
            "high": np.maximum(open_, close) + spread,
            "low": np.minimum(open_, close) - spread,
            "close": close,
            "volume": np.full(len(rets), 100.0),
            "dollar_volume": close * 100.0,
            "signed_dollar_flow": rets * close * 20.0,
        }, index=idx)
        df.index.name = "timestamp"
        return df

    btc_h = _make_hourly(r_btc, 30_000.0)
    eth_h = _make_hourly(r_eth, 2_000.0)

    d_idx = pd.date_range("2023-01-01", periods=n_days, freq="1D", tz="UTC")
    d_ret = np.array([(1 if i % 2 == 0 else -1) * next_vol[i] for i in range(n_days)])
    d_close = 30_000.0 * np.exp(np.cumsum(d_ret))
    d_open = np.r_[30_000.0, d_close[:-1]]
    daily = pd.DataFrame({
        "open": d_open,
        "high": np.maximum(d_open, d_close) * 1.002,
        "low": np.minimum(d_open, d_close) * 0.998,
        "close": d_close,
        "volume": np.full(n_days, 2400.0),
        "dollar_volume": d_close * 2400.0,
    }, index=d_idx)
    daily.index.name = "timestamp"

    spec = ex.replace(fd.SPECS["1d_i"], intraday_path_points=24, sample_stride=2)

    # 1) Crypto runs without pair_symbol give identical single-asset features
    ds_single = fd.build_dataset(daily, spec, intraday=btc_h, pair=None)
    ds_pair = fd.build_dataset(daily, spec, intraday=btc_h, pair=eth_h)
    assert ds_single.X_pair_sig is None and ds_pair.X_pair_sig is not None
    assert ds_pair.X_pair_sig.shape == ds_pair.X_pair_lag.shape
    for attr in ("y", "X_har", "X_stats", "X_sig", "X_isig", "X_ilag", "X_imulti", "X_harrv"):
        np.testing.assert_array_equal(getattr(ds_single, attr), getattr(ds_pair, attr), err_msg=attr)
    ok("crypto runs without pair_symbol give bit-for-bit identical single-asset features")

    # 2) No-look-ahead check on second asset (ETH)
    T = eth_h.index[24 * 100]
    eth_tampered = eth_h.copy()
    cols = ["open", "high", "low", "close"]
    eth_tampered.loc[eth_tampered.index > T, cols] *= 4.0
    ds_tampered = fd.build_dataset(daily, spec, intraday=btc_h, pair=eth_tampered)
    known = ds_pair.times + pd.Timedelta("1D")
    past = np.asarray(known <= T)
    assert past.sum() > 10 and (~past).sum() > 10
    for attr in ("X_pair_sig", "X_sep_sig", "X_pair_lag", "X_levy", "X_harx"):
        a, b = getattr(ds_pair, attr), getattr(ds_tampered, attr)
        assert np.allclose(a[past], b[past]), f"{attr} changed when only future ETH bars changed"
    assert not np.allclose(ds_pair.X_pair_sig[~past], ds_tampered.X_pair_sig[~past])
    ok("pair features use no ETH bars after each row's known time (no look-ahead)")

    # Inner-join alignment check: dropping ETH hours drops those hours from both aligned frames (no forward-fill)
    dropped_idx = eth_h.index[24 * 60 : 24 * 62]
    eth_gapped = eth_h.drop(dropped_idx)
    a_btc, a_eth = fd.align_pair_intraday(btc_h, eth_gapped)
    assert len(a_btc) == len(eth_gapped) and (a_btc.index == a_eth.index).all()
    assert not a_btc.index.isin(dropped_idx).any()
    ds_gapped = fd.build_dataset(daily, spec, intraday=btc_h, pair=eth_gapped)
    assert len(ds_gapped.y) < len(ds_pair.y)
    ok("inner-join pair alignment drops gapped timestamps without forward-filling")

    # 3) Synthetic two-asset lead-lag pipeline test
    ex.load_or_download_yahoo = lambda *a, **k: daily
    ex.fetch_binance_klines_hourly = lambda start, end, symbol="BTCUSDT", **k: (eth_h if symbol == "ETHUSDT" else btc_h)
    ex._INTRADAY_MEMO.clear()
    ex._PAIR_MEMO.clear()

    pcfg = ex.ExperimentConfig(
        horizons=("1d_i", "7d_i"),
        pair_symbol="ETHUSDT",
        models=ex.PAIR_MODELS,
        min_train_rows=30,
        run_ablations=False,
        use_flag=False,
        target_rows={},
        spec_overrides={k: {"intraday_path_points": 24} for k in ("1d_i", "7d_i")},
        data_dir=str(tmp / "data"),
        cache_dir=str(tmp / "cache_pair"),
        output_dir=str(tmp / "results_pair_eth"),
    )
    pres = rp.load_results(ex.run_all(pcfg))
    assert set(pres.meta) == {"1d_i", "7d_i"}
    assert all(m.get("pair_symbol") == "ETHUSDT" for m in pres.meta.values())
    assert set(pres.metrics.Model) == set(ex.PAIR_MODELS)
    assert np.isfinite(pres.metrics.RMSE).all()

    m1d = pres.metrics[pres.metrics.HorizonKey == "1d_i"].groupby("Model")["RMSE"].mean()
    best_interaction = min(m1d["Ridge | Levy"], m1d["Ridge | intraday signature + Levy"], m1d["Ridge | pair signature"])
    assert best_interaction < 0.65 * m1d["Ridge | separate signatures"], (
        best_interaction, m1d["Ridge | separate signatures"]
    )
    ptab = rp.pair_table(pres, rp.PAIR_COMPARISONS)
    assert len(ptab) >= 8 and np.isfinite(ptab.Pct_better).all()
    ctab = rp.pair_coefficients_table(pres, top_k=5)
    assert len(ctab) == 10 and {"Term", "Leads", "Mean_Coef", "Sign_Folds"} <= set(ctab.columns)
    l_tab = rp.pair_coefficients_table(pres, top_k=9, model="Ridge | intraday signature + Levy")
    assert len(l_tab) == 18 and l_tab["Term"].str.startswith("levy_").all()
    fig = rp.plot_pair_skill(pres)
    fig.savefig(tmp / "pair_skill.png", dpi=40)
    plt.close(fig)
    ok(
        f"synthetic 2-asset lead-lag test: interaction model RMSE ({best_interaction:.4f}) "
        f"beats separate signatures ({m1d['Ridge | separate signatures']:.4f}); pair tables + plot render"
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        test_purge()
        test_hmm()
        test_to_ns()
        test_garch_rolling()
        test_flag_accuracy()
        test_download_retry()
        test_loader(tmp)
        test_klines(tmp)
        test_intraday_no_lookahead()
        test_controls_and_tuning()
        test_pipeline(tmp)
        test_intraday_pipeline(tmp)
        test_anomaly_vol(tmp)
        test_drawdown_math()
        dd = test_drawdown_pipeline(tmp)
        test_interpretation_figures(tmp, dd)
        test_fx_data(tmp)
        test_dukascopy_rate_limit()
        test_fx_pipeline(tmp)
        test_pair_pipeline(tmp)
    print("\nALL SMOKE CHECKS PASSED")
