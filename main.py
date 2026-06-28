import os
import pandas as pd
import numpy as np

import config
from data.fetcher import fetch_prices
from analysis.cointegration import find_cointegrated_pairs
from analysis.kalman import KalmanHedgeRatio
from analysis.features import build_features
from models.signal import PairSignalModel
from backtest.engine import BacktestEngine
from backtest.metrics import compute_metrics
from reports.report import generate_report


def compute_rolling_zscore(spreads: pd.Series, window: int = 60) -> pd.Series:
    """
    Computes a rolling z-score of the spread series using a lookback window.
    This avoids the expanding-window problem where early Kalman transient
    noise permanently inflates the standard deviation.

    Args:
        spreads: Series of Kalman-filter spread values.
        window: Rolling lookback window in trading days.

    Returns:
        A z-score series with NaN for the initial warm-up period.
    """
    rolling_mean = spreads.rolling(window=window, min_periods=window).mean()
    rolling_std = spreads.rolling(window=window, min_periods=window).std()
    zscore = (spreads - rolling_mean) / (rolling_std + 1e-10)
    return zscore


def main():
    """
    Main entry point for the Pairs Trading backtesting pipeline.
    Runs end-to-end:
    1. Fetches prices for the defined universe.
    2. Splits data into train and test sets.
    3. Finds cointegrated pairs on the training set.
    4. For the top 5 pairs:
       - Runs Kalman Filter on LOG prices to get percentage-based spreads.
       - Builds model features from the log-space z-scores.
       - Trains a LightGBM signal model on training features/targets.
       - Generates out-of-sample signals.
       - Runs backtests on RAW prices (with log-to-raw beta conversion).
       - Computes portfolio metrics.
    5. Saves a dark-themed HTML report.
    6. Prints final summary metrics to the console.
    """
    print("==================================================================")
    print("Pairs Trading Strategy System with ML Signal Generation")
    print("==================================================================")

    # 1. Fetch Price Data
    prices = fetch_prices(config.UNIVERSE, config.START_DATE, config.END_DATE)
    if prices.empty:
        print("Error: Pricing data could not be fetched. Exiting pipeline.")
        return

    # Compute log prices for Kalman filter (percentage-based spread)
    log_prices = np.log(prices.clip(lower=1e-8))

    # 2. Train-Test Split (Strictly partition to prevent lookahead bias)
    n_days = len(prices)
    train_size = int(n_days * config.TRAIN_RATIO)
    train_prices = prices.iloc[:train_size]
    test_prices = prices.iloc[train_size:]

    print(f"Total days: {n_days}. Train split: {len(train_prices)} days. Test split: {len(test_prices)} days.")

    # 3. Find Cointegrated Pairs (In-sample only)
    coint_pairs = find_cointegrated_pairs(train_prices, config.COINT_PVALUE_THRESHOLD)
    if not coint_pairs:
        print("Error: No cointegrated pairs found. Exiting pipeline.")
        return

    # Select top 5 pairs by pvalue
    top_pairs = coint_pairs[:5]
    print(f"Selected top {len(top_pairs)} pairs for trading and model training.")

    # Initialize report trackers
    all_metrics = {}
    all_equity_curves = {}
    all_trades = {}
    pair_stats = {}

    # 4. Loop through each pair
    for idx, (ticker1, ticker2, pvalue, half_life) in enumerate(top_pairs):
        pair_name = f"{ticker1} - {ticker2}"
        print(f"\nProcessing pair [{idx+1}/{len(top_pairs)}]: {pair_name}")

        # a. Run Kalman Filter on LOG prices for percentage-based spreads
        kf = KalmanHedgeRatio(delta=config.KALMAN_DELTA, ve=config.KALMAN_VE)
        log_betas, log_alphas, log_spreads, _ = kf.run(
            log_prices[ticker1], log_prices[ticker2]
        )

        # Convert log-space betas to raw-price hedge ratios for the engine
        # log(p2) ≈ β_log * log(p1) + α → dp2 ≈ β_log * (p2/p1) * dp1
        raw_betas = log_betas * (prices[ticker2].values / prices[ticker1].values)

        # Z-scores from log-space spreads (rolling window = 2x half-life, clamped [30, 120])
        log_spreads_series = pd.Series(log_spreads, index=prices.index)
        zscore_window = max(30, min(120, int(2 * half_life)))
        zscores_series = compute_rolling_zscore(log_spreads_series, window=zscore_window)

        # Slice into train and test splits
        train_zscores = zscores_series.iloc[:train_size]
        train_spreads = log_spreads_series.iloc[:train_size]
        train_betas = pd.Series(raw_betas[:train_size], index=train_prices.index)

        test_zscores = zscores_series.iloc[train_size:]
        test_spreads = log_spreads_series.iloc[train_size:]
        test_betas = pd.Series(raw_betas[train_size:], index=test_prices.index)

        # Print test z-score diagnostic
        valid_test_zs = test_zscores.dropna()
        if len(valid_test_zs) > 0:
            print(f"Test z-score stats: min={valid_test_zs.min():.3f}, max={valid_test_zs.max():.3f}, "
                  f"std={valid_test_zs.std():.3f}, |z|>{config.ZSCORE_ENTRY}: {(abs(valid_test_zs) > config.ZSCORE_ENTRY).sum()}")

        # b. Build Features & Target (In-sample)
        # Use log spreads and z-scores for features; raw prices for RSI/returns
        train_features, train_target = build_features(
            train_spreads, train_zscores, train_prices[ticker1], train_prices[ticker2], is_training=True
        )

        if train_features.empty or train_target is None or len(train_target) == 0:
            print(f"Skipping {pair_name}: insufficient training features after NaN drop.")
            continue

        # c. Train LightGBM signal model
        model = PairSignalModel(config.LGBM_PARAMS)
        model.train(train_features, train_target, pair_name)

        # Compute Kelly sizing metrics from the training split
        print("Generating training signals...")
        train_signals = model.get_signal(train_features)
        full_train_signals = pd.Series(0, index=train_prices.index)
        full_train_signals.loc[train_signals.index] = train_signals

        # Run in-sample backtest with standard 1 bps slippage to extract Kelly statistics
        engine_train = BacktestEngine(
            prices=train_prices[[ticker1, ticker2]],
            zscore=train_zscores,
            signal=full_train_signals,
            betas=train_betas,
            slippage_bps=1.0,
            config=config
        )
        train_trades_df, _ = engine_train.run()

        if not train_trades_df.empty and len(train_trades_df) >= 3:
            wins = train_trades_df[train_trades_df['pnl'] > 0]
            losses = train_trades_df[train_trades_df['pnl'] <= 0]
            win_rate = len(wins) / len(train_trades_df)
            avg_win = wins['pnl'].mean() if len(wins) > 0 else 0.0
            avg_loss = abs(losses['pnl'].mean()) if len(losses) > 0 else 1e-8
            print(f"Training Kelly Stats -> Win Rate: {win_rate*100:.1f}%, Avg Win: {avg_win:,.0f}, "
                  f"Avg Loss: {avg_loss:,.0f}, Trades: {len(train_trades_df)}")
        else:
            win_rate, avg_win, avg_loss = 0.5, 1.0, 1.0
            n_train_trades = len(train_trades_df) if not train_trades_df.empty else 0
            print(f"Insufficient training trades ({n_train_trades}). Using fallback Kelly metrics.")

        # d. Generate Signals on out-of-sample Test Split
        combined_features, _ = build_features(
            log_spreads_series, zscores_series, prices[ticker1], prices[ticker2], is_training=False
        )

        # Align test features to test period
        test_feature_idx = combined_features.index.intersection(test_prices.index)
        test_features = combined_features.loc[test_feature_idx]

        if test_features.empty:
            print(f"Skipping {pair_name}: no valid test features.")
            continue

        print("Generating test signals...")
        test_signals = model.get_signal(test_features)
        full_test_signals = pd.Series(0, index=test_prices.index)
        full_test_signals.loc[test_signals.index] = test_signals

        # e. Run out-of-sample backtests for each slippage value
        all_metrics[pair_name] = {}
        all_equity_curves[pair_name] = {}
        all_trades[pair_name] = {}

        for bps in config.SLIPPAGE_BPS:
            engine_test = BacktestEngine(
                prices=test_prices[[ticker1, ticker2]],
                zscore=test_zscores,
                signal=full_test_signals,
                betas=test_betas,
                slippage_bps=bps,
                config=config,
                win_rate=win_rate,
                avg_win=avg_win,
                avg_loss=avg_loss
            )
            trades_df, equity_curve = engine_test.run()
            metrics = compute_metrics(equity_curve, trades_df)

            all_metrics[pair_name][bps] = metrics
            all_equity_curves[pair_name][bps] = equity_curve
            all_trades[pair_name][bps] = trades_df

        # Print test results for this pair at 1 bps
        m1 = all_metrics[pair_name].get(1, {})
        print(f"Test results (1 bps): Trades={m1.get('total_trades', 0)}, "
              f"Return={m1.get('total_return', 0):.2f}%, "
              f"Sharpe={m1.get('sharpe_ratio', float('nan')):.4f}, "
              f"MaxDD={m1.get('max_drawdown', 0):.2f}%")

        # Save model details for report
        importance_df = model.feature_importance()
        pair_stats[pair_name] = {
            'pvalue': pvalue,
            'half_life': half_life,
            'feature_importance': importance_df
        }

    if not all_metrics:
        print("Error: No pairs were successfully backtested. Exiting.")
        return

    # 5. Generate self-contained HTML report
    print("\nGenerating HTML performance report...")
    generate_report(all_metrics, all_equity_curves, all_trades, pair_stats)

    # 6. Print final summary table to console
    print("\n" + "="*100)
    print("FINAL OUT-OF-SAMPLE BACKTEST SUMMARY (at 1 bps slippage)")
    print("="*100)
    print(f"{'Pair Name':<35} | {'Return(%)':<10} | {'Sharpe':<10} | {'MaxDD(%)':<10} | {'WinRate(%)':<12} | {'Trades':<8} | {'HalfLife':<10}")
    print("-"*100)
    for p in all_metrics.keys():
        m = all_metrics[p].get(1, {})
        hl = pair_stats[p]['half_life']
        sharpe_val = m.get('sharpe_ratio', float('nan'))
        sharpe_str = f"{sharpe_val:.4f}" if not np.isnan(sharpe_val) else "NaN"
        print(f"{p:<35} | {m.get('total_return', 0.0):<10.2f} | {sharpe_str:<10} | {m.get('max_drawdown', 0.0):<10.2f} | {m.get('win_rate', 0.0):<12.1f} | {m.get('total_trades', 0):<8} | {hl:<10.2f}")
    print("="*100 + "\n")

if __name__ == "__main__":
    main()
