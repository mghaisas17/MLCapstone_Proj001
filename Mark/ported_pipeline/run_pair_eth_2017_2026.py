# Original version ported from Mihika's work (branch: origin/claude/clever-carson-l95hmf)
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import experiment as ex
import forecast_data as fd
import reporting as rp

DELIM = "=" * 78


def prefetch_monthly_klines(symbols: tuple[str, ...], start: str, end: str, klines_dir: Path) -> None:
    klines_dir.mkdir(parents=True, exist_ok=True)
    base = "https://data.binance.vision/data/spot/monthly/klines"
    months = [m.strftime("%Y-%m") for m in pd.period_range(start, end, freq="M")]
    tasks = []
    for sym in symbols:
        for tag in months:
            out_path = klines_dir / f"{sym}_1h_{tag}.parquet"
            if not out_path.exists():
                tasks.append((sym, tag, out_path))

    if not tasks:
        print(f"All monthly kline caches already present in {klines_dir}")
        return

    print(f"Prefetching {len(tasks)} monthly kline archives across {symbols} (8 workers)...")

    def _fetch_one(sym: str, tag: str, out_path: Path) -> tuple[str, str, str]:
        url = f"{base}/{sym}/1m/{sym}-1m-{tag}.zip"
        try:
            df = fd._download_klines(url)
            hourly = fd._klines_to_hourly(df, "1h")
            hourly.to_parquet(out_path)
            return (sym, tag, "ok")
        except FileNotFoundError:
            return (sym, tag, "404")

    done_ok = 0
    done_404 = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_fetch_one, s, t, p) for s, t, p in tasks]
        for idx, fut in enumerate(as_completed(futs), start=1):
            sym, tag, status = fut.result()
            if status == "ok":
                done_ok += 1
            else:
                done_404 += 1
            if idx % 20 == 0 or idx == len(tasks):
                print(f"  [{idx}/{len(tasks)}] downloaded={done_ok}, unpublished_404={done_404}")


def main() -> None:
    data_root = ROOT / "data"
    results_root = ROOT / "results" / "pair_eth"
    plots_dir = ROOT.parent / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    print(DELIM)
    print("STEP 1: PREFETCHING 2017-2026 BINANCE MONTHLY KLINES (BTCUSDT & ETHUSDT)")
    print(DELIM)
    prefetch_monthly_klines(
        symbols=("BTCUSDT", "ETHUSDT"),
        start="2017-08-01",
        end="2026-10-31",
        klines_dir=data_root / "klines",
    )

    yahoo_dir = data_root / "yahoo"
    yahoo_dir.mkdir(parents=True, exist_ok=True)
    yahoo_cache = yahoo_dir / "BTC_USD_1d.parquet"
    if not yahoo_cache.exists():
        hourly = fd.fetch_binance_klines_hourly(
            "2017-08-01", "2026-10-31", symbol="BTCUSDT", data_dir=data_root / "klines"
        )
        g = hourly.groupby(hourly.index.floor("1D"))
        daily = pd.DataFrame(
            {
                "open": g["open"].first(),
                "high": g["high"].max(),
                "low": g["low"].min(),
                "close": g["close"].last(),
                "volume": g["volume"].sum(),
                "dollar_volume": g["dollar_volume"].sum(),
            }
        ).dropna()
        daily.index.name = "timestamp"
        daily.to_parquet(yahoo_cache)
        print(f"Built daily BTC cache -> {yahoo_cache} ({len(daily):,} days)")

    pair_models = ex.PAIR_MODELS

    print(DELIM)
    print("STEP 2: RUNNING 2017-2026 PAIR EXPERIMENT (VOLATILITY & DRAWDOWN, 1d_i & 7d_i)")
    print(DELIM)
    pair_runs: dict[str, dict[str, ex.HorizonResult]] = {}
    for tgt in ("vol", "drawdown"):
        print(f"\n--- Running target='{tgt}' ---")
        cfg = ex.ExperimentConfig(
            horizons=("1d_i", "7d_i"),
            target=tgt,
            pair_symbol="ETHUSDT",
            models=pair_models,
            yahoo_start="2017-08-17",
            yahoo_end="2026-10-31",
            intraday_start="2017-08-01",
            intraday_end="2026-10-31",
            data_dir=str(data_root),
            cache_dir=str(ROOT / "cache"),
            output_dir=str(results_root / tgt),
        )
        pair_runs[tgt] = ex.run_all(cfg)

    for tgt_key, tgt_label in (("vol", "REALIZED VOLATILITY"), ("drawdown", "MAX DRAWDOWN")):
        res = rp.load_results(results_root / tgt_key)
        print("\n" + DELIM)
        print(f"2017-2026 SUMMARY TABLE — {tgt_label} (BTCUSDT + ETHUSDT)")
        print(DELIM)
        summary_df = rp.summary_table(res)
        print(summary_df.to_string(index=False))

        print("\n" + DELIM)
        print(f"2017-2026 PAIR INTERACTION TABLE — {tgt_label}")
        print(DELIM)
        pair_df = rp.pair_table(res)
        print(pair_df.to_string(index=False))

        print("\n" + DELIM)
        print(f"2017-2026 TOP 10 CROSS-ASSET SIGNATURE COEFFICIENTS — {tgt_label}")
        print(DELIM)
        coef_df = rp.pair_coefficients_table(res, top_k=10)
        print(coef_df.to_string(index=False))

        fig = rp.plot_pair_skill(res)
        plot_path = plots_dir / f"pair_eth_{tgt_key}_skill_comparison_1d_7d_2017_2026.png"
        fig.savefig(plot_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(f"\nSaved plot -> {plot_path}")


if __name__ == "__main__":
    main()
