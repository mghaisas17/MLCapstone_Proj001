import pandas as pd
import numpy as np
import pickle
import os
import time
import concurrent.futures

from fetch_binance import fetch_klines
from signature_ocsvm import SignatureOCSVMDetector
from anomaly_baseline import BaselineDetector

def get_random_intervals(n=1000):
    np.random.seed(42)
    intervals = []
    start_date = pd.to_datetime("2020-01-01")
    end_date = pd.to_datetime("2024-01-01")
    for _ in range(n):
        random_days = np.random.randint(0, (end_date - start_date).days - 14)
        start_ts = start_date + pd.Timedelta(days=random_days)
        end_ts = start_ts + pd.Timedelta(days=14)
        intervals.append((start_ts.strftime('%Y-%m-%d'), end_ts.strftime('%Y-%m-%d')))
    return intervals

def process_interval(args):
    i, start, end, total = args
    try:
        df = fetch_klines("BTCUSDT", "1m", start, end)
    except Exception as e:
        return None
        
    split_idx = int(len(df) * 0.5)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    
    import builtins
    _original_print = builtins.print
    builtins.print = lambda *a, **kw: None
    
    try:
        base_detector = BaselineDetector(target_col="close", window=60)
        base_detector.fit(train_df)
        base_anoms = base_detector.predict(test_df)
        
        sig_detector = SignatureOCSVMDetector(target_col="close", window=60)
        sig_detector.fit(train_df)
        sig_anoms = sig_detector.predict(test_df)
    finally:
        builtins.print = _original_print
        
    conf_anoms = list(set(base_anoms).intersection(set(sig_anoms)))
    
    print(f"[{i+1}/{total}] Finished {start} to {end}")
    
    return {
        'start': start,
        'end': end,
        'test_df': test_df[['close']],
        'base_anomalies': base_anoms,
        'sig_anomalies': sig_anoms,
        'conf_anomalies': conf_anoms
    }

def mine_anomalies(n_intervals=1000, output_file="Mark/anomaly_cache.pkl"):
    intervals = get_random_intervals(n_intervals)
    
    print(f"Mining {n_intervals} intervals in parallel. Total OOS: {n_intervals * 7} days.")
    print("-" * 65)
    
    cache = []
    args_list = [(i, start, end, n_intervals) for i, (start, end) in enumerate(intervals)]
    
    with concurrent.futures.ProcessPoolExecutor() as executor:
        results = executor.map(process_interval, args_list)
        for res in results:
            if res is not None:
                cache.append(res)
                
    with open(output_file, 'wb') as f:
        pickle.dump(cache, f)
        
    print("-" * 65)
    print(f"Finished mining. Cached {len(cache)} valid intervals to {output_file}.")

if __name__ == "__main__":
    mine_anomalies(n_intervals=1000)
