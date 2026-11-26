import pandas as pd
import numpy as np
import pickle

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
        anomalies = item['sig_anomalies']
        
        debounced_ts = debounce(anomalies, df.index, debounce_m)
        if not debounced_ts: continue
        
        df['past_ret'] = df['close'] / df['close'].shift(lookback) - 1.0
        df['rolling_vol'] = df['past_ret'].rolling(window=60).std()
        
        for ts in debounced_ts:
            if ts not in df.index: continue
            idx = df.index.get_loc(ts)
            
            if idx < 75 or idx + time_stop >= len(df):
                continue
                
            past_ret = df['past_ret'].iloc[idx]
            rolling_vol = df['rolling_vol'].iloc[idx]
            
            if pd.isna(past_ret) or pd.isna(rolling_vol): continue
            if abs(past_ret) <= rolling_vol * threshold: continue
                
            position = -1 if past_ret > 0 else 1 # Mean Reversion
            entry_price = df['close'].iloc[idx]
            
            future_path = df['close'].iloc[idx + 1 : idx + 1 + time_stop].values
            path_returns = (future_path / entry_price) - 1.0
            
            trades.append({
                'timestamp': ts,
                'position': position,
                'path': path_returns * position
            })
            
    return trades

def calculate_metrics(trades, sl=None):
    pnls = []
    win_sizes = []
    loss_sizes = []
    long_pnls = []
    short_pnls = []
    
    for t in trades:
        path = t['path']
        pos = t['position']
        pnl = path[-1] # Default to time stop
        
        if sl is not None:
            for r in path:
                if r <= -sl:
                    pnl = -sl
                    break
                    
        pnls.append(pnl)
        if pos == 1:
            long_pnls.append(pnl)
        else:
            short_pnls.append(pnl)
            
        if pnl > 0:
            win_sizes.append(pnl)
        elif pnl < 0:
            loss_sizes.append(pnl)
            
    pnls = np.array(pnls)
    
    # Calculate Equity Curve for Max Drawdown
    equity = np.cumsum(pnls)
    peak = np.maximum.accumulate(equity)
    drawdowns = peak - equity
    max_dd = np.max(drawdowns) if len(drawdowns) > 0 else 0
    
    wins = len(win_sizes)
    losses = len(loss_sizes)
    total = len(pnls)
    
    win_rate = (wins / total) * 100 if total > 0 else 0
    mean_pnl = np.mean(pnls) * 100 if total > 0 else 0
    avg_win = np.mean(win_sizes) * 100 if wins > 0 else 0
    avg_loss = np.mean(loss_sizes) * 100 if losses > 0 else 0
    
    gross_profit = np.sum(win_sizes) if wins > 0 else 0
    gross_loss = abs(np.sum(loss_sizes)) if losses > 0 else 0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
    
    long_win_rate = (sum(1 for p in long_pnls if p > 0) / len(long_pnls)) * 100 if len(long_pnls) > 0 else 0
    short_win_rate = (sum(1 for p in short_pnls if p > 0) / len(short_pnls)) * 100 if len(short_pnls) > 0 else 0
    
    return {
        'Total Trades': total,
        'Win Rate': f"{win_rate:.1f}%",
        'Mean PnL/Trade': f"{mean_pnl:.4f}%",
        'Avg Winner': f"{avg_win:.3f}%",
        'Avg Loser': f"{avg_loss:.3f}%",
        'Profit Factor': f"{profit_factor:.2f}",
        'Max Drawdown': f"{max_dd*100:.2f}%",
        'Long Win Rate': f"{long_win_rate:.1f}%",
        'Short Win Rate': f"{short_win_rate:.1f}%"
    }

def print_stats(name, stats):
    print(f"\n{'='*60}")
    print(f"[{name}] DEEP STATISTICS (1000 WINDOWS)")
    print(f"{'='*60}")
    for k, v in stats.items():
        print(f"{k:<20}: {v}")

if __name__ == "__main__":
    print("Loading massive cache...")
    with open("Mark/anomaly_cache.pkl", 'rb') as f:
        cache = pickle.load(f)
        
    print(f"Extracting trades from {len(cache)} intervals...")
    trades = extract_trade_paths(cache)
    
    if len(trades) == 0:
        print("No trades found!")
    else:
        stats_no_sl = calculate_metrics(trades, sl=None)
        print_stats("WITHOUT STOP LOSS (HOLD 60M)", stats_no_sl)
        
        stats_with_sl = calculate_metrics(trades, sl=0.005)
        print_stats("WITH -0.5% STOP LOSS", stats_with_sl)
