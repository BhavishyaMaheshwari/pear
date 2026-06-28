import os
import math
from typing import Dict, Any
import numpy as np
import pandas as pd


def _fmt(val: float, fmt: str = ".4f") -> str:
    """Format a float, returning 'NaN' for NaN and 'Inf' for inf."""
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return "NaN" if (val is None or math.isnan(val)) else "Inf"
    return f"{val:{fmt}}"

def compute_monthly_returns_grid(equity_curve: pd.Series) -> pd.DataFrame:
    """
    Computes a year-by-month returns grid table from the equity curve.
    
    Args:
        equity_curve: Series of daily portfolio values.
        
    Returns:
        DataFrame structured by Year and Months with formatted percentages.
    """
    if equity_curve.empty or len(equity_curve) < 2:
        return pd.DataFrame()
        
    df = pd.DataFrame({'equity': equity_curve})
    df['year'] = df.index.year
    df['month'] = df.index.month
    
    # Get last equity of each month
    monthly_ends = df.groupby(['year', 'month'])['equity'].last()
    
    # Compute monthly returns
    initial_val = equity_curve.iloc[0]
    all_values = [initial_val] + list(monthly_ends.values)
    monthly_returns_list = []
    for i in range(1, len(all_values)):
        ret = (all_values[i] - all_values[i-1]) / all_values[i-1]
        monthly_returns_list.append(ret)
        
    monthly_returns_series = pd.Series(monthly_returns_list, index=monthly_ends.index)
    
    # Pivot
    pivot_df = monthly_returns_series.unstack(level='month')
    month_names = {1: 'Jan', 2: 'Feb', 3: 'Mar', 4: 'Apr', 5: 'May', 6: 'Jun', 
                   7: 'Jul', 8: 'Aug', 9: 'Sep', 10: 'Oct', 11: 'Nov', 12: 'Dec'}
    pivot_df = pivot_df.rename(columns=month_names)
    
    # Fill missing months with NaN
    for m in ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']:
        if m not in pivot_df.columns:
            pivot_df[m] = np.nan
            
    # Reorder columns
    cols = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    pivot_df = pivot_df[cols]
    
    # Annual returns
    annual_returns = {}
    for year in pivot_df.index:
        year_data = df[df['year'] == year]['equity']
        if len(year_data) > 0:
            # First value of the year
            start_val_idx = df[df['year'] < year]['equity'].last_valid_index()
            val_start = df.loc[start_val_idx, 'equity'] if start_val_idx is not None else year_data.iloc[0]
            val_end = year_data.iloc[-1]
            annual_returns[year] = (val_end - val_start) / val_start
        else:
            annual_returns[year] = np.nan
            
    pivot_df['Annual'] = pd.Series(annual_returns)
    
    # Formatting
    def format_pct(val):
        if pd.isna(val):
            return "-"
        return f"{val*100:+.2f}%"
        
    formatted_df = pivot_df.apply(lambda col: col.map(format_pct))
    return formatted_df

def generate_report(
    all_metrics: Dict[str, Dict[int, Dict[str, Any]]],
    all_equity_curves: Dict[str, Dict[int, pd.Series]],
    all_trades: Dict[str, Dict[int, pd.DataFrame]],
    pair_stats: Dict[str, Dict[str, Any]],
    output_filename: str = "reports/report.html"
):
    """
    Generates a dark-themed HTML report displaying quantitative performance tables,
    monthly returns, slippage sensitivity, trade log, cointegration results, and feature importances.
    
    Args:
        all_metrics: Dict of metrics by pair name and slippage value.
        all_equity_curves: Dict of equity curves by pair name and slippage value.
        all_trades: Dict of trades DataFrames by pair name and slippage value.
        pair_stats: Dict of cointegration stats and feature importances by pair name.
        output_filename: Filepath to write the HTML report to.
    """
    # Create directory if needed
    os.makedirs(os.path.dirname(output_filename), exist_ok=True)
    
    # Identify the "best pair" based on Sharpe ratio at 1 bps slippage
    best_pair = None
    best_sharpe = -np.inf
    
    # Fallback to any pair if none found
    pairs = list(all_metrics.keys())
    if not pairs:
        print("No metrics available. Unable to generate HTML report.")
        return
        
    for p in pairs:
        # Default slippage of 1 bps
        sharpe_1bps = all_metrics[p].get(1, {}).get('sharpe_ratio', float('nan'))
        if not (isinstance(sharpe_1bps, float) and math.isnan(sharpe_1bps)) and sharpe_1bps > best_sharpe:
            best_sharpe = sharpe_1bps
            best_pair = p
            
    if best_pair is None:
        best_pair = pairs[0]
        
    # Get monthly grid for the best pair at 1 bps
    best_equity = all_equity_curves[best_pair].get(1, pd.Series())
    monthly_grid_df = compute_monthly_returns_grid(best_equity)
    monthly_grid_html = monthly_grid_df.to_html(classes="styled-table monthly-grid") if not monthly_grid_df.empty else "<p>No monthly returns data available.</p>"
    
    # 1. Executive Summary Table (1 bps slippage)
    summary_data = []
    for p in pairs:
        m = all_metrics[p].get(1, {})
        summary_data.append({
            'Pair': p,
            'Total Return (%)': f"{m.get('total_return', 0.0):.2f}%",
            'Annualized Return (%)': f"{m.get('annualized_return', 0.0):.2f}%",
            'Sharpe Ratio': _fmt(m.get('sharpe_ratio', float('nan'))),
            'Sortino Ratio': _fmt(m.get('sortino_ratio', float('nan'))),
            'Max Drawdown (%)': f"{m.get('max_drawdown', 0.0):.2f}%",
            'Calmar Ratio': _fmt(m.get('calmar_ratio', 0.0)),
            'Win Rate (%)': f"{m.get('win_rate', 0.0):.1f}%",
            'Profit Factor': f"{m.get('profit_factor', 0.0):.2f}",
            'Total Trades': m.get('total_trades', 0)
        })
    summary_df = pd.DataFrame(summary_data)
    summary_html = summary_df.to_html(index=False, classes="styled-table")
    
    # 2. Slippage Sensitivity Table
    sensitivity_data = []
    for p in pairs:
        row = {'Pair': p}
        for bps in [0, 1, 2, 5]:
            row[f"Sharpe ({bps} bps)"] = _fmt(all_metrics[p].get(bps, {}).get('sharpe_ratio', float('nan')))
            row[f"Total Return ({bps} bps)"] = f"{all_metrics[p].get(bps, {}).get('total_return', 0.0):.2f}%"
        sensitivity_data.append(row)
    sensitivity_df = pd.DataFrame(sensitivity_data)
    # Order columns
    cols = ['Pair', 'Sharpe (0 bps)', 'Sharpe (1 bps)', 'Sharpe (2 bps)', 'Sharpe (5 bps)',
            'Total Return (0 bps)', 'Total Return (1 bps)', 'Total Return (2 bps)', 'Total Return (5 bps)']
    sensitivity_df = sensitivity_df[cols]
    sensitivity_html = sensitivity_df.to_html(index=False, classes="styled-table")
    
    # 3. Trade Log Table (for the best pair at 1 bps)
    best_trades = all_trades[best_pair].get(1, pd.DataFrame())
    if not best_trades.empty:
        trades_to_show = best_trades[['type', 'entry_date', 'exit_date', 'entry_zscore', 'exit_zscore', 'pnl', 'pnl_pct', 'holding_period']].copy()
        # Format PnL columns
        trades_to_show['pnl'] = trades_to_show['pnl'].map(lambda x: f"INR {x:,.2f}")
        trades_to_show['pnl_pct'] = trades_to_show['pnl_pct'].map(lambda x: f"{x:+.2f}%")
        trades_html = trades_to_show.to_html(index=False, classes="styled-table")
    else:
        trades_html = "<p>No trades executed for this pair.</p>"
        
    # 4. Cointegration Results Table
    coint_data = []
    for p, stats in pair_stats.items():
        coint_data.append({
            'Pair': p,
            'Engle-Granger p-value': f"{stats.get('pvalue', 0.0):.4f}",
            'Half-life (Days)': f"{stats.get('half_life', 0.0):.2f}"
        })
    coint_df = pd.DataFrame(coint_data)
    coint_html = coint_df.to_html(index=False, classes="styled-table")
    
    # 5. Feature Importance Table (for the best pair)
    importance_df = pair_stats[best_pair].get('feature_importance', pd.DataFrame())
    if not importance_df.empty:
        importance_html = importance_df.head(10).to_html(index=False, classes="styled-table")
    else:
        importance_html = "<p>Feature importance data not available.</p>"
        
    # HTML string
    html_content = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Pairs Trading Strategy & ML Backtest Report</title>
    <style>
        body {{
            background-color: #121212;
            color: #e0e0e0;
            font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
            margin: 0;
            padding: 20px;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
        }}
        h1 {{
            color: #ffffff;
            font-weight: 300;
            border-bottom: 1px solid #333;
            padding-bottom: 10px;
            margin-bottom: 30px;
        }}
        h2 {{
            color: #00bcd4;
            font-weight: 400;
            margin-top: 40px;
            margin-bottom: 20px;
            border-bottom: 1px solid #222;
            padding-bottom: 5px;
        }}
        p {{
            line-height: 1.6;
            color: #b0b0b0;
        }}
        .summary-cards {{
            display: flex;
            gap: 20px;
            margin-bottom: 30px;
            flex-wrap: wrap;
        }}
        .card {{
            background-color: #1e1e1e;
            border-radius: 8px;
            padding: 20px;
            flex: 1;
            min-width: 220px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.3);
            border-left: 4px solid #00bcd4;
        }}
        .card.best {{
            border-left-color: #4caf50;
        }}
        .card h3 {{
            margin: 0 0 10px 0;
            font-size: 14px;
            color: #888;
            text-transform: uppercase;
            letter-spacing: 1px;
        }}
        .card .value {{
            font-size: 28px;
            font-weight: bold;
            color: #fff;
        }}
        .card .desc {{
            font-size: 12px;
            color: #666;
            margin-top: 5px;
        }}
        .styled-table {{
            width: 100%;
            border-collapse: collapse;
            margin: 25px 0;
            font-size: 0.9em;
            min-width: 400px;
            border-radius: 5px 5px 0 0;
            overflow: hidden;
            box-shadow: 0 0 20px rgba(0, 0, 0, 0.5);
            background-color: #1e1e1e;
        }}
        .styled-table th {{
            background-color: #2c2c2c;
            color: #ffffff;
            text-align: left;
            font-weight: bold;
            padding: 12px 15px;
        }}
        .styled-table td {{
            padding: 12px 15px;
            border-bottom: 1px solid #2a2a2a;
            color: #d0d0d0;
        }}
        .styled-table tr:last-of-type td {{
            border-bottom: 2px solid #00bcd4;
        }}
        .styled-table tr:hover td {{
            background-color: #2a2a2a;
            color: #ffffff;
        }}
        .monthly-grid td {{
            text-align: center;
        }}
        .monthly-grid th {{
            text-align: center;
        }}
        .alert {{
            background-color: #2c2c2c;
            border-left: 6px solid #ff9800;
            padding: 15px;
            margin: 20px 0;
            border-radius: 4px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Pairs Trading Strategy & ML Backtest Report</h1>
        
        <div class="summary-cards">
            <div class="card best">
                <h3>Best Performing Pair</h3>
                <div class="value">{best_pair}</div>
                <div class="desc">Highest Sharpe Ratio at 1 bps slippage</div>
            </div>
            <div class="card">
                <h3>Best Pair Sharpe</h3>
                <div class="value">{best_sharpe:.4f}</div>
                <div class="desc">Annualized Daily Excess Returns Sharpe</div>
            </div>
            <div class="card">
                <h3>Total Pairs Evaluated</h3>
                <div class="value">{len(pairs)}</div>
                <div class="desc">Number of cointegrated pairs traded</div>
            </div>
        </div>

        <h2>1. Executive Summary</h2>
        <p>This table displays the key performance metrics of all cointegrated pairs simulated on the out-of-sample test split, evaluated at a standard transaction cost of <strong>1 bps slippage</strong>.</p>
        {summary_html}

        <h2>2. Monthly Returns Grid (Best Pair)</h2>
        <p>Monthly returns table for the best performing pair (<strong>{best_pair}</strong>) under 1 bps slippage:</p>
        {monthly_grid_html}

        <h2>3. Slippage Sensitivity Analysis</h2>
        <p>A comparison of performance metrics (Sharpe Ratio and Cumulative Return) across 0, 1, 2, and 5 basis points of slippage to analyze execution speed and latency sensitivity.</p>
        {sensitivity_html}

        <h2>4. Cointegration discovery statistics</h2>
        <p>Engle-Granger cointegration test values and estimated mean-reversion half-lives computed on the in-sample training split:</p>
        {coint_html}

        <h2>5. Model Feature Importance (Best Pair)</h2>
        <p>Top 10 features by information gain in the LightGBM classifier for the best performing pair:</p>
        {importance_html}

        <h2>6. Detailed Trade Log (Best Pair)</h2>
        <p>Complete historical list of trades executed on the out-of-sample test split for <strong>{best_pair}</strong> (at 1 bps slippage):</p>
        {trades_html}

    </div>
</body>
</html>
"""
    
    with open(output_filename, 'w') as f:
        f.write(html_content)
        
    print(f"HTML report successfully written to {output_filename}")
