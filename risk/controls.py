import numpy as np
import pandas as pd

def kelly_position_size(
    win_rate: float,
    avg_win: float,
    avg_loss: float,
    kelly_fraction: float,
    portfolio_value: float,
    max_pct: float
) -> float:
    """
    Computes position size in INR based on fractional Kelly criterion.
    Formula:
        K_pct = win_rate - (1 - win_rate) / (avg_win / avg_loss)
        Size = kelly_fraction * K_pct * portfolio_value
    The size is capped at max_pct of portfolio_value.
    
    Args:
        win_rate: Percentage of winning trades (0 to 1).
        avg_win: Average gain of winning trades.
        avg_loss: Average loss of losing trades (positive value).
        kelly_fraction: Scaling factor for Kelly sizing (fractional Kelly).
        portfolio_value: Current value of the portfolio in INR.
        max_pct: Maximum allowed portfolio allocation fraction.
        
    Returns:
        The dollar/rupee value to allocate to the trade.
    """
    if avg_loss <= 0 or avg_win <= 0:
        # Fallback to a modest flat size if metrics are invalid or there were no losses
        k_pct = win_rate if win_rate > 0 else 0.1
    else:
        win_loss_ratio = avg_win / avg_loss
        k_pct = win_rate - (1.0 - win_rate) / win_loss_ratio
        
    # Apply fractional Kelly and cap between [0, max_pct]
    allocated_pct = kelly_fraction * k_pct
    allocated_pct = min(max(allocated_pct, 0.0), max_pct)
    
    return float(allocated_pct * portfolio_value)

def check_stop_loss(current_zscore: float, stop_loss_threshold: float) -> bool:
    """
    Determines if the absolute value of the current z-score has breached the stop loss threshold.
    
    Args:
        current_zscore: Current z-score of the spread.
        stop_loss_threshold: Threshold limit.
        
    Returns:
        True if breached, False otherwise.
    """
    return bool(abs(current_zscore) > stop_loss_threshold)

def compute_drawdown_series(equity_curve: pd.Series) -> pd.Series:
    """
    Calculates the drawdown series at each point in time.
    Formula: (equity - rolling_max) / rolling_max
    
    Args:
        equity_curve: Series of daily portfolio values.
        
    Returns:
        A Series of drawdown decimals (0.0 to -1.0).
    """
    rolling_max = equity_curve.cummax()
    rolling_max_clean = rolling_max.clip(lower=1e-8)  # prevent division by zero
    drawdown = (equity_curve - rolling_max_clean) / rolling_max_clean
    return drawdown
