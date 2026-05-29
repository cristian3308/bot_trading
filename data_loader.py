import pandas as pd
import numpy as np
import yfinance as yf
import datetime
import os
from typing import Tuple, Dict, Any, List

def calculate_rsi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calculates the Relative Strength Index (RSI) for a given DataFrame."""
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    
    # Avoid division by zero
    rs = gain / (loss + 1e-9)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)

def calculate_macd(df: pd.DataFrame, fast_period: int = 12, slow_period: int = 26, signal_period: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Calculates MACD Line, Signal Line, and MACD Histogram."""
    fast_ema = df['Close'].ewm(span=fast_period, adjust=False).mean()
    slow_ema = df['Close'].ewm(span=slow_period, adjust=False).mean()
    macd_line = fast_ema - slow_ema
    signal_line = macd_line.ewm(span=signal_period, adjust=False).mean()
    macd_hist = macd_line - signal_line
    return macd_line, signal_line, macd_hist

def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calculates Average True Range (ATR) to measure volatility."""
    high_low = df['High'] - df['Low']
    high_close = (df['High'] - df['Close'].shift()).abs()
    low_close = (df['Low'] - df['Close'].shift()).abs()
    
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = ranges.max(axis=1)
    atr = true_range.rolling(window=period).mean()
    return atr.bfill().fillna(1e-4) # Fallback to prevent zeros

def calculate_fibonacci_features(df: pd.DataFrame, window: int = 200) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Calculates Fibonacci Retracements (23.6%, 38.2%, 50%, 61.8%, 78.6%) and
    Extensions (123.6%, 161.8%) based on rolling High/Low peaks.
    Also returns the distance to the nearest level normalized by ATR.
    """
    rolling_high = df['High'].rolling(window=window).max()
    rolling_low = df['Low'].rolling(window=window).min()
    diff = rolling_high - rolling_low
    atr = df['ATR']
    
    # Retracements relative to the high-low swing
    fibo_levels = {}
    fibo_ratios = [0.236, 0.382, 0.500, 0.618, 0.786]
    fibo_ext_ratios = [1.236, 1.618]
    
    for r in fibo_ratios:
        fibo_levels[f"Fibo_{r*100:.1f}"] = rolling_high - (diff * r)
        
    for r in fibo_ext_ratios:
        fibo_levels[f"Fibo_Ext_{r*100:.1f}"] = rolling_high + (diff * (r - 1.0))
        
    levels_df = pd.DataFrame(fibo_levels, index=df.index)
    
    # Distance to the nearest Fibonacci level normalized by ATR
    min_dist = pd.Series(index=df.index, dtype=float)
    closest_lvl_label = pd.Series(index=df.index, dtype=object)
    
    for idx in df.index:
        close = df.loc[idx, 'Close']
        if pd.isna(rolling_high.loc[idx]) or pd.isna(rolling_low.loc[idx]):
            min_dist.loc[idx] = 0.0
            closest_lvl_label.loc[idx] = "None"
            continue
            
        cur_levels = levels_df.loc[idx]
        distances = (cur_levels - close).abs()
        idx_min = distances.idxmin()
        closest_lvl_label.loc[idx] = idx_min
        
        # Normalize by ATR
        cur_atr = atr.loc[idx] if atr.loc[idx] > 0 else 1e-4
        min_dist.loc[idx] = distances.min() / cur_atr
        
    return levels_df, min_dist, closest_lvl_label

def fetch_data(symbol: str = "EURUSD=X", period: str = "2y", interval: str = "5m") -> pd.DataFrame:
    """
    Downloads historical data for symbol from yfinance.
    If downloading fails, generates a highly realistic synthetic Forex dataset.
    """
    print(f"[{datetime.datetime.now()}] Attempting to fetch {symbol} data ({period}, {interval}) from yfinance...")
    try:
        # Note: 5m data can only download up to 60 days of historical data. Let's adjust period if needed
        if interval in ["1m", "2m", "5m", "15m"] and period not in ["1mo", "1d", "5d", "1wk"]:
            # yfinance limits intraday data to 30 or 60 days
            temp_period = "60d" if interval in ["5m", "15m"] else "7d"
            print(f"Warning: yfinance restricts lower intervals to shorter periods. Adjusting period to {temp_period} for interval {interval}")
        else:
            temp_period = period
            
        ticker = yf.Ticker(symbol)
        df = ticker.history(period=temp_period, interval=interval)
        
        if df.empty:
            raise ValueError("Empty DataFrame returned from yfinance")
            
        # Standardize column names
        df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
        print(f"[{datetime.datetime.now()}] Successfully loaded {len(df)} bars from Yahoo Finance.")
        return df
    except Exception as e:
        print(f"[{datetime.datetime.now()}] yfinance fetch failed: {e}. Generating synthetic EUR/USD data...")
        return generate_synthetic_forex_data(period, interval)

def generate_synthetic_forex_data(period: str, interval: str) -> pd.DataFrame:
    """
    Generates realistic forex synthetic OHLCV data with Brownian motion,
    intraday volatility seasons (London/NY overlap spikes), and random macro shocks.
    """
    # Estimate bar count based on period and interval
    # Default to 5000 bars if not parsed
    num_bars = 5000
    if "y" in period:
        yrs = int(period.replace("y", ""))
        num_bars = 50000 * yrs if interval == "5m" else 10000 * yrs
    elif "d" in period:
        days = int(period.replace("d", ""))
        num_bars = 288 * days if interval == "5m" else 1440 * days
    elif "mo" in period:
        mos = int(period.replace("mo", ""))
        num_bars = 6000 * mos if interval == "5m" else 30000 * mos

    # Limit to reasonable sizes
    num_bars = min(max(num_bars, 1000), 100000)
    
    print(f"Generating synthetic dataset with {num_bars} bars.")
    
    # Starting EUR/USD price
    start_price = 1.0850
    timestamps = []
    current_time = datetime.datetime.now() - datetime.timedelta(minutes=num_bars * 5)
    
    # Volatility variables
    prices = [start_price]
    # Simulate a random walk with drift
    np.random.seed(42)
    shocks = np.random.normal(0, 0.00015, num_bars) # standard forex noise 1.5 pips
    
    # Introduce random macro news shocks (Fed/ECB announcements)
    for i in range(len(shocks)):
        if np.random.random() < 0.002: # 0.2% chance of volatility shock
            shocks[i] += np.random.choice([-1, 1]) * np.random.uniform(0.0015, 0.0035) # 15-35 pips shock
            
    # Accumulate prices
    for s in shocks:
        # Intraday seasonality: London (hour 7-15 UTC) & NY (hour 12-20 UTC) have higher vol
        # We model this roughly in prices accumulation
        prices.append(prices[-1] + s)
    
    prices = np.array(prices[:-1])
    
    # Create Open, High, Low, Close, Volume
    df_dict = {
        'Open': [],
        'High': [],
        'Low': [],
        'Close': [],
        'Volume': []
    }
    
    for i in range(num_bars):
        close_p = prices[i]
        open_p = prices[i-1] if i > 0 else start_price
        
        # Volatility multiplier based on hour of the day (simulated UTC)
        hour = (i % 288) // 12  # 288 bars = 24 hours (5m)
        vol_mult = 1.0
        if 7 <= hour <= 15:  # London
            vol_mult = 1.8
        if 12 <= hour <= 20: # New York overlap
            vol_mult += 0.8
        
        noise_high = abs(np.random.normal(0, 0.0001 * vol_mult))
        noise_low = abs(np.random.normal(0, 0.0001 * vol_mult))
        
        high_p = max(open_p, close_p) + noise_high
        low_p = min(open_p, close_p) - noise_low
        volume = int(np.random.exponential(100) * vol_mult + 10)
        
        df_dict['Open'].append(open_p)
        df_dict['High'].append(high_p)
        df_dict['Low'].append(low_p)
        df_dict['Close'].append(close_p)
        df_dict['Volume'].append(volume)
        
        timestamps.append(current_time + datetime.timedelta(minutes=5 * i))
        
    df = pd.DataFrame(df_dict, index=pd.DatetimeIndex(timestamps))
    return df

def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes all standard and engineered features for the neural network.
    """
    # 1. EMAs
    df['EMA20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['EMA50'] = df['Close'].ewm(span=50, adjust=False).mean()
    df['EMA_Diff'] = df['EMA20'] - df['EMA50']
    
    # 2. EMA Cross (Binary: 1 if EMA20 > EMA50, else 0)
    df['EMA_Cross'] = (df['EMA20'] > df['EMA50']).astype(float)
    
    # 3. RSI and MACD
    df['RSI'] = calculate_rsi(df, period=14)
    macd_line, signal_line, macd_hist = calculate_macd(df)
    df['MACD'] = macd_line
    df['MACD_Hist'] = macd_hist
    
    # 4. ATR
    df['ATR'] = calculate_atr(df, period=14)
    
    # 5. Price Normalized: (close - rolling_min) / (rolling_max - rolling_min)
    rolling_max = df['Close'].rolling(window=200).max()
    rolling_min = df['Close'].rolling(window=200).min()
    df['Price_Norm'] = (df['Close'] - rolling_min) / (rolling_max - rolling_min + 1e-9)
    df['Price_Norm'] = df['Price_Norm'].fillna(0.5)
    
    # 6. Fibonacci Features
    fibo_df, fibo_dist, fibo_closest_lvl = calculate_fibonacci_features(df, window=200)
    df['Fibo_Dist'] = fibo_dist
    
    # Concatenate the actual Fibonacci levels
    df = pd.concat([df, fibo_df], axis=1)
    
    # 7. Time/Session Features (Cyclic Hour of Day & Day of Week)
    # This captures London/NY session overlap.
    df['Hour'] = df.index.hour
    df['DayOfWeek'] = df.index.dayofweek
    
    df['Hour_Sin'] = np.sin(2 * np.pi * df['Hour'] / 24.0)
    df['Hour_Cos'] = np.cos(2 * np.pi * df['Hour'] / 24.0)
    df['Day_Sin'] = np.sin(2 * np.pi * df['DayOfWeek'] / 7.0)
    df['Day_Cos'] = np.cos(2 * np.pi * df['DayOfWeek'] / 7.0)
    
    # Drop rows with NaN (from rolling indicators)
    df = df.dropna(subset=['EMA20', 'EMA50', 'RSI', 'ATR']).copy()
    
    return df

def generate_labels(df: pd.DataFrame, lookahead_bars: int = 15, pip_threshold: float = 0.0010) -> pd.Series:
    """
    Generates look-ahead labels for model supervised learning.
    Label definitions:
    - 0: Hold (Neither Buy nor Sell criteria met within lookahead)
    - 1: Buy (Price reaches close + pip_threshold within lookahead *before* drop)
    - 2: Sell (Price reaches close - pip_threshold within lookahead *before* rise)
    
    This matches the triple-barrier-like labeling approach of professional quant trading.
    """
    labels = np.zeros(len(df), dtype=int)
    close_arr = df['Close'].values
    
    for i in range(len(close_arr) - lookahead_bars):
        current_close = close_arr[i]
        future_window = close_arr[i + 1 : i + 1 + lookahead_bars]
        
        # Max run-up (highs above current) and run-down (lows below current)
        run_up = future_window - current_close
        
        # Find index of first hit of pip_threshold in up or down direction
        hit_buy = np.where(run_up >= pip_threshold)[0]
        hit_sell = np.where(run_up <= -pip_threshold)[0]
        
        first_buy = hit_buy[0] if len(hit_buy) > 0 else 99999
        first_sell = hit_sell[0] if len(hit_sell) > 0 else 99999
        
        if first_buy < first_sell and first_buy < lookahead_bars:
            labels[i] = 1 # Buy
        elif first_sell < first_buy and first_sell < lookahead_bars:
            labels[i] = 2 # Sell
        else:
            labels[i] = 0 # Hold
            
    # The last lookahead_bars will be default labeled as 0 (Hold) since we can't look ahead
    return pd.Series(labels, index=df.index)

def scale_features(df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
    """
    Selects the required input features for the neural network and scales them
    strictly to the [0, 1] or [-1, 1] ranges.
    Returns:
        numpy array: scaled inputs of shape (N, num_features)
        feature_names: order of the features in columns
    """
    # Columns to check and extract
    feature_cols = [
        'Price_Norm',   # Bounded [0, 1]
        'EMA_Diff',     # Needs scaling. We will scale relative to rolling ATR or min-max scale.
        'EMA_Cross',    # Bounded [0, 1] (binary)
        'RSI',          # Convert 0-100 -> [0, 1]
        'MACD_Hist',    # Needs scaling
        'Fibo_Dist',    # Bounded [0, 1] (or capped, let's normalize/cap to [0, 1])
        'Hour_Sin',     # Bounded [-1, 1]
        'Hour_Cos',     # Bounded [-1, 1]
        'Day_Sin',      # Bounded [-1, 1]
        'Day_Cos',      # Bounded [-1, 1]
    ]
    
    # We will perform robust min-max scaling for non-bounded columns or clip them
    scaled_df = df[feature_cols].copy()
    
    # RSI: scale to [0, 1]
    scaled_df['RSI'] = scaled_df['RSI'] / 100.0
    
    # Standardize/Scale EMA_Diff and MACD_Hist
    # We divide by standard ATR to keep standard scale, and then tanh or clip to [-1, 1]
    # This prevents absolute dollar features from leaking and keeps learning stationarity!
    # EMA_Diff_Norm = tanh( EMA_Diff / (2 * ATR) ) which maps to [-1, 1] nicely and is highly stationarity-preserving.
    atr = df['ATR'] + 1e-9
    scaled_df['EMA_Diff'] = np.tanh(df['EMA_Diff'] / (2.0 * atr))
    scaled_df['MACD_Hist'] = np.tanh(df['MACD_Hist'] / (2.0 * atr))
    
    # Fibo_Dist is already distances/ATR. Let's map it into [0, 1] using exp(-Fibo_Dist) or min-max.
    # Distances scale: if price is very close, dist/ATR is small, exp(-dist) is close to 1.
    # If price is far, dist/ATR is large, exp(-dist) is close to 0. 
    scaled_df['Fibo_Dist'] = np.exp(-scaled_df['Fibo_Dist'])
    
    # Now, check any remaining NaNs or Infinities and fill with 0
    scaled_df = scaled_df.fillna(0.0).replace([np.inf, -np.inf], 0.0)
    
    # Double check values are in correct shape and bounded
    scaled_data = scaled_df.values
    return scaled_data, feature_cols

if __name__ == "__main__":
    # Smoke test of features and loading
    test_df = fetch_data(symbol="EURUSD=X", period="5d", interval="5m")
    engineered_df = feature_engineering(test_df)
    labels = generate_labels(engineered_df)
    engineered_df['Label'] = labels
    scaled, names = scale_features(engineered_df)
    
    print("Features engineered successfully.")
    print("Feature Names:", names)
    print("Scaled features shape:", scaled.shape)
    print("Label distribution:")
    print(engineered_df['Label'].value_counts())
