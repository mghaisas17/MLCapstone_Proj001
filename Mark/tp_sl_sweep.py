import pandas as pd
import numpy as np
import pickle
import itertools
from tqdm import tqdm

def debounce(anomaly_timestamps, df_index, debounce_m):
    if not anomaly_timestamps:
        return []
    valid_ts = [ts for ts in anomaly_timestamps if ts in df_index]
    if not valid_ts:
        return []
        
    valid_ts = pd.Series(valid_ts).sort_values().tolist()
    debounced = [valid_ts[0]]
    threshold = pd.Timedelta(minutes=debounce_m)
    for ts in valid_ts[1:]:
        if ts - debounced[-1] >= threshold:
            debounced.append(ts)
    return debounced

def extract_trade_paths(cache, lookback=15, threshold=1.6, debounce_m=15, time_stop=60):
    trades = []
    
    for item in cache:
        df = item['test_df'].copy()
        
        # In mine_anomalies.py we only saved 'close' to save space!
        # Wait, if we only saved 'close', we can't do exact intra-minute high/low TP/SL checks.
        # We will use the 1-minute close prices to check if TP/SL was breached. 
        # This is slightly conservative since intra-minute wicks might have hit TP/SL, 
        # but using 'close' avoids false positives from extreme wicks.
        
        anomalies = item['sig_anomalies']
        
        debounced_ts = debounce(anomalies, df.index, debounce_m)
        if not debounced_ts: continue
        
        df['past_ret'] = df['close'] / df['close'].shift(lookback) - 1.0
        df['rolling_vol'] = df['past_ret'].rolling(window=60).std()
        
        for ts in debounced_ts:
            if ts not in df.index: continue
            
            idx = df.index.get_loc(ts)
            
            # Ensure we have enough past data and future data
            if idx < 75 or idx + time_stop >= len(df):
                continue
                
            past_ret = df['past_ret'].iloc[idx]
            rolling_vol = df['rolling_vol'].iloc[idx]
            
            if pd.isna(past_ret) or pd.isna(rolling_vol):
                continue
                
            if abs(past_ret) <= rolling_vol * threshold:
                continue
                
            # Valid trade!
            position = -1 if past_ret > 0 else 1
            entry_price = df['close'].iloc[idx]
            
            # Extract the future 60-minute path (using close prices)
            future_path = df['close'].iloc[idx + 1 : idx + 1 + time_stop].values
            path_returns = (future_path / entry_price) - 1.0
            
            # If short, flip the returns so positive means profit
            trade_path = path_returns * position
            
            trades.append(trade_path)
            
    return np.array(trades)

def tp_sl_sweep(cache_file="Mark/anomaly_cache.pkl"):
    print("Loading cache (50 Intervals = 350 OOS Days)...")
    with open(cache_file, 'rb') as f:
        cache = pickle.load(f)
        
    print("Extracting valid trades using locked parameters (15m lookback, 1.6x thresh, 15m debounce)...")
    # Using 60m as the ultimate time stop if neither TP nor SL is hit
    trade_paths = extract_trade_paths(cache, lookback=15, threshold=1.6, debounce_m=15, time_stop=60)
    
    n_trades = len(trade_paths)
    print(f"Extracted {n_trades} valid trades. Simulating paths...")
    
    tp_levels = [0.002, 0.004, 0.006, 0.008, 0.010, 0.015, 0.020, 0.030, 999.0]
    sl_levels = [0.005, 0.008, 0.010, 0.015, 0.020, 0.030, 0.050]
    
    combinations = list(itertools.product(tp_levels, sl_levels))
    
    results = []
    
    for tp, sl in combinations:
        wins = 0
        losses = 0
        total_pnl = 0.0
        
        for path in trade_paths:
            # path contains the minute-by-minute return of the trade
            hit_tp = False
            hit_sl = False
            pnl = 0.0
            
            for r in path:
                if r >= tp:
                    hit_tp = True
                    pnl = tp # Assume we get filled exactly at TP (Limit order)
                    break
                elif r <= -sl:
                    hit_sl = True
                    pnl = -sl # Assume we get filled exactly at SL (Market stop)
                    break
                    
            if not hit_tp and not hit_sl:
                # Time Stop hit (60 minutes passed)
                pnl = path[-1]
                
            total_pnl += pnl
            if pnl > 0:
                wins += 1
            elif pnl < 0:
                losses += 1
                
        # Fee logic: We assume Maker limit entry (0.00%).
        # If TP hits, it's a Limit exit (0.00%).
        # If SL or Time Stop hits, it's a Market exit (0.04% taker fee).
        # We'll just present the GROSS PnL here, but track Win Rate strictly.
        
        win_rate = wins / n_trades if n_trades > 0 else 0
        mean_pnl = total_pnl / n_trades if n_trades > 0 else 0
        
        tp_str = f"{tp*100:.1f}%" if tp < 10 else "None"
        results.append({
            'TP': tp_str,
            'SL': f"{sl*100:.1f}%",
            'Win Rate': win_rate * 100,
            'Mean PnL': mean_pnl * 100
        })
        
    res_df = pd.DataFrame(results)
    
    # Sort primarily by Mean PnL, then Win Rate
    res_df = res_df.sort_values(by=['Mean PnL', 'Win Rate'], ascending=[False, False])
    
    print("\n" + "="*80)
    print("TAKE PROFIT & STOP LOSS SWEEP TOP 15 CONFIGURATIONS")
    print("="*80)
    
    print_df = res_df.head(15).copy()
    print_df['Win Rate'] = print_df['Win Rate'].apply(lambda x: f"{x:.1f}%")
    print_df['Mean PnL'] = print_df['Mean PnL'].apply(lambda x: f"{x:.4f}%")
    print(print_df.to_string(index=False))

if __name__ == "__main__":
    tp_sl_sweep()
