import os
from typing import List
import numpy as np
import pandas as pd
import yfinance as yf
import config

def fetch_prices(tickers: List[str], start: str, end: str) -> pd.DataFrame:
    """
    Fetches daily adjusted close prices for a list of tickers from start to end dates.
    Caches the result to a CSV file. Tickers with >5% missing data are dropped,
    then the dataframe is forward-filled and remaining NaNs are dropped.
    
    Args:
        tickers: List of ticker symbols to download.
        start: Start date in 'YYYY-MM-DD' format.
        end: End date in 'YYYY-MM-DD' format.
        
    Returns:
        A pandas DataFrame of adjusted close prices with dates as the index.
    """
    if os.path.exists(config.CACHE_FILE):
        print(f"Loading prices from cache: {config.CACHE_FILE}")
        df = pd.read_csv(config.CACHE_FILE, index_col=0, parse_dates=True)
        # Ensure we only return tickers that were requested and exist in cache
        valid_cols = [c for c in tickers if c in df.columns]
        if len(valid_cols) > 0:
            return df[valid_cols]
        print("Cache does not contain the requested tickers. Fetching from yfinance...")
        
    os.makedirs(config.DATA_DIR, exist_ok=True)
    print(f"Fetching prices from yfinance for {len(tickers)} tickers from {start} to {end}...")
    
    # Download in batches, handle errors gracefully
    try:
        data = yf.download(tickers, start=start, end=end, auto_adjust=False, progress=False)
    except Exception as e:
        print(f"Error during yfinance download: {e}")
        return pd.DataFrame()
        
    if data.empty:
        print("No data downloaded from yfinance.")
        return pd.DataFrame()
        
    # Extract 'Adj Close'
    if 'Adj Close' in data:
        adj_close = data['Adj Close']
    elif 'Close' in data:
        print("Adj Close not found, using Close prices.")
        adj_close = data['Close']
    else:
        print("No Close/Adj Close price columns found.")
        return pd.DataFrame()
        
    # Standardize format to DataFrame if single series
    if isinstance(adj_close, pd.Series):
        adj_close = adj_close.to_frame()
        if len(tickers) == 1:
            adj_close.columns = tickers
            
    # Cleaning phase
    n_rows = len(adj_close)
    if n_rows == 0:
        return pd.DataFrame()
        
    # Drop tickers with >5% missing data
    valid_cols = []
    for col in adj_close.columns:
        missing_pct = adj_close[col].isna().mean()
        if missing_pct > 0.05:
            print(f"Warning: Dropping {col} due to {missing_pct * 100:.2f}% missing data.")
        else:
            valid_cols.append(col)
            
    if not valid_cols:
        print("All tickers dropped due to excessive missing data.")
        return pd.DataFrame()
        
    cleaned_df = adj_close[valid_cols].copy()
    
    # Forward-fill then drop remaining NaNs
    cleaned_df = cleaned_df.ffill().dropna()
    
    # Cache the cleaned dataframe
    cleaned_df.to_csv(config.CACHE_FILE)
    print(f"Prices cached successfully to {config.CACHE_FILE}. Dimensions: {cleaned_df.shape}")
    
    return cleaned_df

def fetch_log_prices(tickers: List[str], start: str, end: str) -> pd.DataFrame:
    """
    Fetches daily adjusted close prices and returns their natural log values.
    
    Args:
        tickers: List of ticker symbols to download.
        start: Start date in 'YYYY-MM-DD' format.
        end: End date in 'YYYY-MM-DD' format.
        
    Returns:
        A pandas DataFrame of log prices.
    """
    prices = fetch_prices(tickers, start, end)
    if prices.empty:
        return pd.DataFrame()
    # Avoid zero or negative values for log
    prices_clipped = prices.clip(lower=1e-8)
    return np.log(prices_clipped)
