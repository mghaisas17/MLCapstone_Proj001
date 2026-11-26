import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from fetch_binance import fetch_klines
from signature_ocsvm import SignatureOCSVMDetector
from sklearn.metrics import mean_squared_error

def calculate_volatility_target(df, horizon=15):
    """Calculate future realized volatility over a horizon."""
    # Log returns
    log_ret = np.log(df['close'] / df['close'].shift(1))
    var_inc = log_ret ** 2
    # Future volatility is sqrt of sum of future var_inc
    future_var = var_inc.rolling(window=horizon).sum().shift(-horizon)
    return np.sqrt(np.maximum(future_var, 0))

def build_features_and_target(df, anomaly_scores, horizon):
    # Combine everything
    df = df.copy()
    
    df['anomaly_score'] = np.nan
    for idx, score in anomaly_scores.items():
        df.loc[idx, 'anomaly_score'] = score
        
    # We can add lagged anomaly scores as features
    df['anomaly_score_lag1'] = df['anomaly_score'].shift(1)
    df['anomaly_score_lag5'] = df['anomaly_score'].shift(5)
    df['anomaly_score_lag15'] = df['anomaly_score'].shift(15)
    
    # Calculate target
    df['target_vol'] = calculate_volatility_target(df, horizon)
    
    # Drop rows with NaNs
    df_clean = df.dropna(subset=['anomaly_score', 'anomaly_score_lag1', 'anomaly_score_lag5', 'anomaly_score_lag15', 'target_vol'])
    
    X = df_clean[['anomaly_score', 'anomaly_score_lag1', 'anomaly_score_lag5', 'anomaly_score_lag15']].values
    y = df_clean['target_vol'].values
    
    return X, y, df_clean

def evaluate_models(X, y):
    tscv = TimeSeriesSplit(n_splits=5)
    
    ridge_rmses = []
    xgb_rmses = []
    
    for train_index, test_index in tscv.split(X):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]
        
        # Scale
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Ridge
        ridge = Ridge(alpha=1.0)
        ridge.fit(X_train_scaled, y_train)
        ridge_pred = np.maximum(ridge.predict(X_test_scaled), 1e-8)
        ridge_rmses.append(np.sqrt(mean_squared_error(y_test, ridge_pred)))
        
        # RandomForest
        rf = RandomForestRegressor(n_estimators=100, max_depth=3, random_state=42)
        rf.fit(X_train_scaled, y_train)
        rf_pred = np.maximum(rf.predict(X_test_scaled), 1e-8)
        xgb_rmses.append(np.sqrt(mean_squared_error(y_test, rf_pred)))
        
    return np.mean(ridge_rmses), np.mean(xgb_rmses)


if __name__ == "__main__":
    print("=" * 65)
    print("VOLATILITY FORECASTING USING PATH-SIGNATURE ANOMALIES")
    print("=" * 65)
    
    print("Fetching data (1-minute klines for BTCUSDT)...")
    try:
        df = fetch_klines("BTCUSDT", "1m", "2023-10-01", "2023-10-15")
    except Exception as e:
        print(f"Failed to fetch data: {e}")
        exit(1)
        
    print("Extracting anomalies via OCSVM on path signatures...")
    detector = SignatureOCSVMDetector(target_col="close", window=60, sig_level=2, nu=0.05)
    
    X_sig, valid_indices = detector._extract_signatures(df)
    detector.model.fit(X_sig)
    scores = detector.model.decision_function(X_sig)
    
    anomaly_scores = dict(zip(valid_indices, scores))
    
    print("Building feature set and forecasting targets...")
    X, y, df_clean = build_features_and_target(df, anomaly_scores, horizon=15)
    
    print(f"Evaluating models on {len(X)} samples with TimeSeriesSplit...")
    ridge_rmse, xgb_rmse = evaluate_models(X, y)
    
    print("-" * 65)
    print(f"Ridge RMSE:   {ridge_rmse:.6f}")
    print(f"RandomForest RMSE: {xgb_rmse:.6f}")
    print("=" * 65)
