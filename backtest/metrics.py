import numpy as np
import pandas as pd

def compute_metrics(
    equity_curve: pd.Series,
    trades_df: pd.DataFrame,
    risk_free_rate: float = 0.065
) -> dict:
    """
    Computes standard quantitative performance metrics from the equity curve and trade logs.

    Args:
        equity_curve: Series of daily portfolio values.
        trades_df: DataFrame of individual trades.
        risk_free_rate: Annual risk-free interest rate.

    Returns:
        A dictionary containing all performance metrics.
    """
    metrics = {}

    if equity_curve.empty or len(equity_curve) < 2:
        return {
            'total_return': 0.0,
            'annualized_return': 0.0,
            'sharpe_ratio': float('nan'),
            'sortino_ratio': float('nan'),
            'max_drawdown': 0.0,
            'calmar_ratio': 0.0,
            'win_rate': 0.0,
            'avg_win_loss': 0.0,
            'profit_factor': 0.0,
            'avg_holding_period': 0.0,
            'total_trades': 0
        }

    initial_val = equity_curve.iloc[0]
    final_val = equity_curve.iloc[-1]

    # 1. Total Return (%)
    total_ret = (final_val / initial_val - 1.0) * 100.0
    metrics['total_return'] = total_ret

    # 2. Annualized Return (%)
    n_days = len(equity_curve)
    ann_ret = ((final_val / initial_val) ** (252.0 / n_days) - 1.0) * 100.0
    metrics['annualized_return'] = ann_ret

    # Daily returns
    daily_returns = equity_curve.pct_change().dropna()

    # 3. Sharpe Ratio — returns NaN when std of daily returns is 0
    daily_rf = risk_free_rate / 252.0
    if len(daily_returns) > 0:
        excess_returns = daily_returns - daily_rf
        mean_excess = excess_returns.mean()
        std_excess = excess_returns.std()
        if std_excess > 0:
            sharpe = (mean_excess / std_excess) * np.sqrt(252.0)
        else:
            sharpe = float('nan')
    else:
        sharpe = float('nan')
    metrics['sharpe_ratio'] = sharpe

    # 4. Sortino Ratio — returns NaN when downside std is 0
    if len(daily_returns) > 0:
        excess_returns = daily_returns - daily_rf
        negative_excess = excess_returns[excess_returns < 0]
        if len(negative_excess) > 0:
            downside_std = np.sqrt(np.mean(negative_excess ** 2))
            if downside_std > 0:
                sortino = (excess_returns.mean() / downside_std) * np.sqrt(252.0)
            else:
                sortino = float('nan')
        else:
            # No negative days — perfect performance
            sortino = float('inf') if excess_returns.mean() > 0 else float('nan')
    else:
        sortino = float('nan')
    metrics['sortino_ratio'] = sortino

    # 5. Max Drawdown (%)
    cum_max = equity_curve.cummax()
    drawdown = (equity_curve - cum_max) / cum_max * 100.0
    max_dd = drawdown.min()
    metrics['max_drawdown'] = max_dd

    # 6. Calmar Ratio
    if abs(max_dd) > 1e-8:
        calmar = ann_ret / abs(max_dd)
    else:
        calmar = 0.0
    metrics['calmar_ratio'] = calmar

    # Trade-level statistics
    total_trades = len(trades_df)
    metrics['total_trades'] = total_trades

    if total_trades > 0:
        wins = trades_df[trades_df['pnl'] > 0]
        losses = trades_df[trades_df['pnl'] <= 0]

        win_rate = (len(wins) / total_trades) * 100.0
        metrics['win_rate'] = win_rate

        # 8. Avg Win / Avg Loss
        avg_win = wins['pnl'].mean() if len(wins) > 0 else 0.0
        avg_loss = abs(losses['pnl'].mean()) if len(losses) > 0 else 0.0

        if avg_loss > 0:
            avg_win_loss = avg_win / avg_loss
        else:
            avg_win_loss = np.inf if avg_win > 0 else 0.0
        metrics['avg_win_loss'] = avg_win_loss

        # 9. Profit Factor (gross profit / gross loss)
        gross_profit = wins['pnl'].sum() if len(wins) > 0 else 0.0
        gross_loss = abs(losses['pnl'].sum()) if len(losses) > 0 else 0.0

        if gross_loss > 0:
            profit_factor = gross_profit / gross_loss
        else:
            profit_factor = np.inf if gross_profit > 0 else 0.0
        metrics['profit_factor'] = profit_factor

        # 10. Avg Holding Period
        metrics['avg_holding_period'] = float(trades_df['holding_period'].mean())
    else:
        metrics['win_rate'] = 0.0
        metrics['avg_win_loss'] = 0.0
        metrics['profit_factor'] = 0.0
        metrics['avg_holding_period'] = 0.0

    return metrics

def compute_latency_sensitivity(
    results_by_slippage: dict,
    risk_free_rate: float = 0.065
) -> dict:
    """
    Computes performance metrics across different slippage levels.

    Args:
        results_by_slippage: A dictionary mapping slippage value (bps) to a tuple of (equity_curve, trades_df).
        risk_free_rate: Annual risk-free interest rate.

    Returns:
        A dictionary mapping slippage value (bps) to its computed performance metrics.
    """
    sensitivity = {}
    for bps, (equity, trades) in results_by_slippage.items():
        sensitivity[bps] = compute_metrics(equity, trades, risk_free_rate)
    return sensitivity
