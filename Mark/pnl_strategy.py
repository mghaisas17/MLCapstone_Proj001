import pandas as pd
import numpy as np

class PnLEvaluator:
    def __init__(self, df, fee_rate=0.0008, holding_periods=[1, 5, 15, 60], debounce_window=60):
        self.df = df.copy()
        self.fee_rate = fee_rate
        self.holding_periods = holding_periods
        self.debounce_window = debounce_window
        self._prepare_returns()
        
    def _prepare_returns(self):
        # PAST 15m return
        self.df['past_15m_ret'] = self.df['close'] / self.df['close'].shift(15) - 1.0
        
        # VOLATILITY BASELINE (Rolling standard deviation of the 15m return over the last 60 minutes)
        # This tells us how volatile the recent hour has been
        self.df['rolling_15m_vol'] = self.df['past_15m_ret'].rolling(window=60).std()
        
        # FORWARD returns
        for hp in self.holding_periods:
            self.df[f'fwd_{hp}m_ret'] = self.df['close'].shift(-hp) / self.df['close'] - 1.0

    def _debounce_anomalies(self, anomaly_timestamps):
        if not anomaly_timestamps:
            return []
        anomaly_timestamps = [ts for ts in anomaly_timestamps if ts in self.df.index]
        if not anomaly_timestamps:
            return []
            
        anomaly_timestamps = pd.Series(anomaly_timestamps).sort_values().tolist()
        debounced = [anomaly_timestamps[0]]
        threshold = pd.Timedelta(minutes=self.debounce_window)
        for ts in anomaly_timestamps[1:]:
            if ts - debounced[-1] >= threshold:
                debounced.append(ts)
        return debounced

    def evaluate(self, anomaly_timestamps):
        debounced_ts = self._debounce_anomalies(anomaly_timestamps)
        
        if len(debounced_ts) == 0:
            return None
            
        events = self.df.loc[debounced_ts].copy()
        events = events.dropna()
        if len(events) == 0:
            return None
            
        results = []
        for hp in self.holding_periods:
            # SHARPENING #1: The Magnitude Threshold
            # Only take the trade if the absolute past return is greater than 1.0 * the recent hourly volatility
            events['is_valid_trade'] = events['past_15m_ret'].abs() > (events['rolling_15m_vol'] * 1.0)
            
            valid_events = events[events['is_valid_trade']].copy()
            if len(valid_events) == 0:
                continue
                
            fwd_ret = valid_events[f'fwd_{hp}m_ret']
            past_ret = valid_events['past_15m_ret']
            
            # STRATEGY B: Mean Reversion (Bet the trend is exhausted)
            # If past_ret > 0, we Sell (-1). If past_ret < 0, we Buy (1).
            mr_positions = np.where(past_ret > 0, -1, 1)
            mr_pnl = (mr_positions * fwd_ret) - self.fee_rate
            
            mr_win_rate = (mr_positions * fwd_ret > 0).mean()
            
            results.append({
                'Hold Period': f"{hp}m",
                'Num Trades': len(valid_events),
                'Reversion WinRate': f"{mr_win_rate*100:.1f}%",
                'Reversion Net PnL': f"{mr_pnl.mean()*100:.4f}%",
            })
            
        if len(results) == 0: return None
        return pd.DataFrame(results)

def get_random_intervals(n=10):
    intervals = []
    start_date = pd.to_datetime("2023-01-01")
    end_date = pd.to_datetime("2023-12-01")
    
    for _ in range(n):
        random_days = np.random.randint(0, (end_date - start_date).days)
        start_ts = start_date + pd.Timedelta(days=random_days)
        end_ts = start_ts + pd.Timedelta(days=14)
        intervals.append((start_ts.strftime('%Y-%m-%d'), end_ts.strftime('%Y-%m-%d')))
    return intervals

if __name__ == "__main__":
    from fetch_binance import fetch_klines
    from anomaly_baseline import BaselineDetector
    from signature_ocsvm import SignatureOCSVMDetector
    import builtins
    
    _original_print = builtins.print
    def _quiet_print(*args, **kwargs):
        pass

    intervals = get_random_intervals(10)
    _original_print("Generated 10 random 14-day intervals across 2023:")
    
    models = ["BaselineDetector", "SignatureOCSVM", "Confluence"]
    
    # Store aggregated PnLs
    agg_pnl = {name: {hp: {'Num Trades': [], 'Rev_PnL': [], 'Rev_Win': []} for hp in [1, 5, 15, 60]} for name in models}
                   
    for i, (start, end) in enumerate(intervals):
        _original_print(f"\n--- RUN {i+1}/10: Fetching BTC data for {start} to {end} ---")
        try:
            df = fetch_klines("BTCUSDT", "1m", start, end)
        except Exception:
            continue
            
        builtins.print = _quiet_print
        
        split_idx = int(len(df) * 0.5)
        train_df = df.iloc[:split_idx].copy()
        test_df = df.iloc[split_idx:].copy()
        
        evaluator = PnLEvaluator(test_df, fee_rate=0.0008)
        
        # Train and Predict Baseline
        base_detector = BaselineDetector(target_col="close", window=60)
        base_detector.fit(train_df)
        base_anomalies = base_detector.predict(test_df)
        
        # Train and Predict OCSVM
        sig_detector = SignatureOCSVMDetector(target_col="close", window=60)
        sig_detector.fit(train_df)
        sig_anomalies = sig_detector.predict(test_df)
        
        # SHARPENING #3: Confluence (Intersection of Baseline and OCSVM)
        # Only keep anomalies that fired on both detectors at the exact same minute
        conf_anomalies = list(set(base_anomalies).intersection(set(sig_anomalies)))
        
        anomaly_dict = {
            "BaselineDetector": base_anomalies,
            "SignatureOCSVM": sig_anomalies,
            "Confluence": conf_anomalies
        }
        
        for name, anomalies in anomaly_dict.items():
            res = evaluator.evaluate(anomalies)
            if res is None: continue
            
            for _, row in res.iterrows():
                hp = int(row['Hold Period'].replace('m', ''))
                agg_pnl[name][hp]['Num Trades'].append(int(row['Num Trades']))
                agg_pnl[name][hp]['Rev_PnL'].append(float(row['Reversion Net PnL'].replace('%', '')))
                agg_pnl[name][hp]['Rev_Win'].append(float(row['Reversion WinRate'].replace('%', '')))
                
        builtins.print = _original_print

    print("\n" + "="*75)
    print("SHARPENED DIRECTIONAL PNL (VOLATILITY THRESHOLD + CONFLUENCE)")
    print("="*75)
    
    for name in models:
        print(f"\nMODEL: {name}")
        print("-" * 75)
        out = []
        for hp in [1, 5, 15, 60]:
            num_trades = np.nansum(agg_pnl[name][hp]['Num Trades'])
            rev_pnl = np.nanmean(agg_pnl[name][hp]['Rev_PnL'])
            rev_win = np.nanmean(agg_pnl[name][hp]['Rev_Win'])
            
            out.append({
                'Hold': f"{hp}m",
                'Total Trades': int(num_trades),
                'Rev WinRate': f"{rev_win:.1f}%" if not np.isnan(rev_win) else "N/A",
                'Rev Net PnL': f"{rev_pnl:.4f}%" if not np.isnan(rev_pnl) else "N/A"
            })
        print(pd.DataFrame(out).set_index('Hold').to_string())
