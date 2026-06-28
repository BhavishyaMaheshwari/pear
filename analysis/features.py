import pandas as pd
import numpy as np

def calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """
    Manually calculates the Relative Strength Index (RSI) for a price series.
    Uses Wilder's smoothing method (exponential moving average).
    
    Args:
        prices: Price time series.
        period: RSI period (typically 14).
        
    Returns:
        RSI series.
    """
    delta = prices.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    
    # Wilder's moving average matches ewm with alpha=1/period and adjust=False
    avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()
    
    rs = avg_gain / (avg_loss + 1e-8)
    rsi = 100 - (100 / (1 + rs))
    return rsi

def build_features(
    spread: pd.Series,
    zscore: pd.Series,
    price1: pd.Series,
    price2: pd.Series,
    is_training: bool = True
) -> tuple[pd.DataFrame, pd.Series | None]:
    """
    Generates technical features for the ML models.
    If is_training is True, it also aligns and returns the forward-looking target variable.
    
    Args:
        spread: Spread series.
        zscore: Kalman rolling z-score of spread.
        price1: Price of asset 1.
        price2: Price of asset 2.
        is_training: Whether we are generating training data (requires target generation).
        
    Returns:
        A tuple of (features_df, target_series). target_series is None if is_training=False.
    """
    features = pd.DataFrame(index=spread.index)
    
    # Core z-score features
    features['zscore'] = zscore
    features['zscore_lag1'] = zscore.shift(1)
    features['zscore_lag5'] = zscore.shift(5)
    features['zscore_lag10'] = zscore.shift(10)
    features['zscore_diff'] = zscore.diff()
    
    # Spread volatility and momentum
    features['spread_volatility'] = spread.rolling(20).std()
    
    spread_ma5 = spread.rolling(5).mean()
    spread_ma20 = spread.rolling(20).mean()
    features['spread_momentum'] = spread_ma5 / (spread_ma20 + 1e-8)
    
    # Individual asset RSIs
    features['price1_rsi_14'] = calculate_rsi(price1, 14)
    features['price2_rsi_14'] = calculate_rsi(price2, 14)
    
    # Individual asset returns
    features['price1_return_5d'] = price1.pct_change(5)
    features['price2_return_5d'] = price2.pct_change(5)
    
    # Placeholders
    features['volume_ratio'] = 1.0
    features['hour_of_week'] = 0
    
    if is_training:
        # Target variable: sign of change in z-score 5 days ahead
        # |change| < 0.3 maps to 0. Otherwise maps to sign (-1, 1).
        zscore_change_5d = zscore.shift(-5) - zscore
        
        target = pd.Series(0, index=spread.index, dtype=int)
        target[zscore_change_5d > 0.3] = 1
        target[zscore_change_5d < -0.3] = -1
        
        # Combine to drop NaN rows in both features and target simultaneously
        combined = pd.concat([features, target.rename('target')], axis=1)
        combined = combined.dropna()
        
        features_clean = combined.drop(columns=['target'])
        target_clean = combined['target'].astype(int)
        
        return features_clean, target_clean
    else:
        # Drop rows where features are NaN
        features_clean = features.dropna()
        return features_clean, None
