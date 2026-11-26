"""
Real tick-level trades and 1-minute klines from Binance's free public
data archive (https://data.binance.vision) -- no API key required.

Adapted independently for Mark's ML pipeline.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

# Store data within Mark's directory to maintain independence
RAW_DIR = Path(__file__).resolve().parent / "data" / "raw" / "binance"
BASE_URL = "https://data.binance.vision/data/spot"

KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_asset_volume", "number_of_trades", "taker_buy_base",
    "taker_buy_quote", "ignore",
]
TRADE_COLUMNS = ["trade_id", "price", "qty", "quote_qty", "time", "is_buyer_maker", "is_best_match"]


def _end_of_day_inclusive(ts_str: str) -> pd.Timestamp:
    ts = pd.Timestamp(ts_str, tz="UTC")
    if ts.time() == pd.Timestamp("00:00:00").time() and ":" not in ts_str:
        ts += pd.Timedelta(hours=23, minutes=59, seconds=59, milliseconds=999)
    return ts


def _download_zip_csv(url: str, columns: list[str]) -> pd.DataFrame | None:
    resp = requests.get(url, timeout=30)
    if resp.status_code != 200:
        return None
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        name = zf.namelist()[0]
        with zf.open(name) as f:
            first_line = f.readline().decode()
        has_header = not first_line.strip().split(",")[0].lstrip("-").isdigit()
        with zf.open(name) as f:
            df = pd.read_csv(f, header=0 if has_header else None, names=None if has_header else columns)
    return df


def _month_range(start: pd.Timestamp, end: pd.Timestamp):
    cur = pd.Timestamp(year=start.year, month=start.month, day=1, tz="UTC")
    while cur <= end:
        yield cur.year, cur.month
        cur = (cur + pd.offsets.MonthBegin(1))


def _day_range(start: pd.Timestamp, end: pd.Timestamp):
    for d in pd.date_range(start.normalize(), end.normalize(), freq="D"):
        yield d


def _format_klines(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["open_time"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
    df = df.set_index("open_time").sort_index()
    float_cols = [
        "open", "high", "low", "close", "volume",
        "quote_asset_volume", "number_of_trades",
        "taker_buy_base", "taker_buy_quote",
    ]
    for col in float_cols:
        df[col] = df[col].astype(float)
    df = df[float_cols]
    df["taker_sell_base"] = df["volume"] - df["taker_buy_base"]
    df["imbalance"] = df["taker_buy_base"] - df["taker_sell_base"]
    return df


def _is_range_covered(df: pd.DataFrame, start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> bool:
    if df.empty:
        return False
    sub = df.loc[(df.index >= start_ts) & (df.index <= end_ts)]
    if sub.empty:
        return False
    tol = pd.Timedelta(hours=12)
    if sub.index.min() - start_ts > tol or end_ts - sub.index.max() > tol:
        return False
    diffs = sub.index.to_series().diff().dropna()
    if not diffs.empty and diffs.max() > tol:
        return False
    return True


def fetch_klines(symbol: str, interval: str, start: str, end: str, use_cache: bool = True) -> pd.DataFrame:
    start_ts, end_ts = pd.Timestamp(start, tz="UTC"), _end_of_day_inclusive(end)
    master_path = RAW_DIR / f"{symbol}_{interval}_klines_master.parquet"
    master_df = pd.read_parquet(master_path) if (use_cache and master_path.exists()) else pd.DataFrame()

    if use_cache and _is_range_covered(master_df, start_ts, end_ts):
        return master_df.loc[(master_df.index >= start_ts) & (master_df.index <= end_ts)]

    frames = []
    for year, month in _month_range(start_ts, end_ts):
        m_start = max(start_ts, pd.Timestamp(year=year, month=month, day=1, tz="UTC"))
        m_end = min(end_ts, (pd.Timestamp(year=year, month=month, day=1, tz="UTC") + pd.offsets.MonthEnd(1)).replace(hour=23, minute=59, second=59))
        if use_cache and _is_range_covered(master_df, m_start, m_end):
            continue
        url = f"{BASE_URL}/monthly/klines/{symbol}/{interval}/{symbol}-{interval}-{year:04d}-{month:02d}.zip"
        df = _download_zip_csv(url, KLINE_COLUMNS)
        if df is not None:
            frames.append(_format_klines(df))

    if frames:
        new_data = pd.concat(frames)
        master_df = pd.concat([master_df, new_data]) if not master_df.empty else new_data
        master_df = master_df[~master_df.index.duplicated(keep="first")].sort_index()
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        master_df.to_parquet(master_path)

    result = master_df.loc[(master_df.index >= start_ts) & (master_df.index <= end_ts)]
    if result.empty:
        raise RuntimeError(f"No Binance klines found for {symbol} {interval} in [{start}, {end}]")
    return result


def fetch_trades(symbol: str, start: str, end: str, use_cache: bool = True) -> pd.DataFrame:
    start_ts, end_ts = pd.Timestamp(start, tz="UTC"), _end_of_day_inclusive(end)
    cache_path = RAW_DIR / f"{symbol}_trades_{start}_{end}.parquet"
    if use_cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    frames = []
    for day in _day_range(start_ts, end_ts):
        url = f"{BASE_URL}/daily/trades/{symbol}/{symbol}-trades-{day:%Y-%m-%d}.zip"
        df = _download_zip_csv(url, TRADE_COLUMNS)
        if df is not None:
            frames.append(df)
    if not frames:
        raise RuntimeError(f"No Binance trades found for {symbol} in [{start}, {end}]")

    trades = pd.concat(frames, ignore_index=True)
    trades["time"] = pd.to_datetime(trades["time"].astype("int64"), unit="ms", utc=True)
    trades = trades.set_index("time").sort_index()
    trades = trades.loc[(trades.index >= start_ts) & (trades.index <= end_ts)]
    trades["price"] = trades["price"].astype(float)
    trades["qty"] = trades["qty"].astype(float)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    trades.to_parquet(cache_path)
    return trades


if __name__ == "__main__":
    k = fetch_klines("BTCUSDT", "1m", "2023-10-01", "2023-10-02")
    print("klines:", k.shape, k.index.min(), k.index.max())
    t = fetch_trades("BTCUSDT", "2023-10-01", "2023-10-01")
    print("trades:", t.shape, t.index.min(), t.index.max())
