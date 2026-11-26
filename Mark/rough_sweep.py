import pandas as pd
import numpy as np
import pickle
import itertools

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

def rough_sweep(cache_file="Mark/anomaly_cache.pkl"):
    print("Loading cache...")
    with open(cache_file, 'rb') as f:
        cache = pickle.load(f)
        
    # Grid Search Parameters
    lookbacks = [5, 15, 30, 60]
    holdings = [5, 15, 30, 60]
    thresholds = [0.5, 1.0, 1.5, 2.0]
    debounces = [15, 60]
    
    combinations = list(itertools.product(lookbacks, holdings, thresholds, debounces))
    print(f"Testing {len(combinations)} parameter combinations across 210 days of OOS data...")
    
    results = []
    
    for lookback, holding, threshold, debounce_m in combinations:
        all_pnl = []
        all_wins = []
        
        for item in cache:
            df = item['test_df'].copy()
            anomalies = item['sig_anomalies'] # Focusing purely on OCSVM Path Signatures
            
            debounced_ts = debounce(anomalies, df.index, debounce_m)
            if not debounced_ts: continue
            
            # Vectorized metrics
            df['past_ret'] = df['close'] / df['close'].shift(lookback) - 1.0
            df['rolling_vol'] = df['past_ret'].rolling(window=60).std()
            df['fwd_ret'] = df['close'].shift(-holding) / df['close'] - 1.0
            
            events = df.loc[debounced_ts].copy()
            events = events.dropna()
            if len(events) == 0: continue
            
            # Apply Magnitude Filter
            events = events[events['past_ret'].abs() > (events['rolling_vol'] * threshold)]
            if len(events) == 0: continue
            
            # Mean Reversion Trading
            positions = np.where(events['past_ret'] > 0, -1, 1)
            gross_pnl = positions * events['fwd_ret']
            
            all_pnl.extend(gross_pnl.tolist())
            all_wins.extend((gross_pnl > 0).tolist())
            
        if len(all_pnl) < 10:
            continue # Ignore combinations that almost never trade
            
        results.append({
            'Lookback': f"{lookback}m",
            'Holding': f"{holding}m",
            'Threshold': f"{threshold}x",
            'Debounce': f"{debounce_m}m",
            'Trades': len(all_pnl),
            'Win Rate': np.mean(all_wins) * 100,
            'Net PnL (Maker)': np.mean(all_pnl) * 100 # Assuming 0% Maker Fee
        })
        
    res_df = pd.DataFrame(results)
    
    # Sort primarily by Net PnL, then by Win Rate
    res_df = res_df.sort_values(by=['Net PnL (Maker)', 'Win Rate'], ascending=[False, False])
    
    print("\n" + "="*80)
    print("ROUGH SWEEP TOP 15 CONFIGURATIONS (OCSVM PATH SIGNATURES)")
    print("="*80)
    
    # Format for printing
    print_df = res_df.head(15).copy()
    print_df['Win Rate'] = print_df['Win Rate'].apply(lambda x: f"{x:.1f}%")
    print_df['Net PnL (Maker)'] = print_df['Net PnL (Maker)'].apply(lambda x: f"{x:.4f}%")
    print(print_df.to_string(index=False))
    
    print("\n" + "="*80)
    print("ROUGH SWEEP WORST 5 CONFIGURATIONS (DO NOT TRADE THESE)")
    print("="*80)
    worst_df = res_df.tail(5).copy()
    worst_df['Win Rate'] = worst_df['Win Rate'].apply(lambda x: f"{x:.1f}%")
    worst_df['Net PnL (Maker)'] = worst_df['Net PnL (Maker)'].apply(lambda x: f"{x:.4f}%")
    print(worst_df.to_string(index=False))

if __name__ == "__main__":
    rough_sweep()
