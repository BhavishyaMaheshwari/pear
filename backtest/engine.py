import numpy as np
import pandas as pd
from risk.controls import kelly_position_size, check_stop_loss

class BacktestEngine:
    """
    Simulates execution of a pairs trading strategy on a given pair of assets.
    Supports Kelly position sizing with flat-size fallback, stop-loss exits,
    minimum holding period enforcement, and slippage adjustments.
    Uses vectorized operations for PnL tracking and daily equity curve generation.
    """
    def __init__(
        self,
        prices: pd.DataFrame,
        zscore: pd.Series,
        signal: pd.Series,
        betas: pd.Series,
        slippage_bps: float,
        config,
        win_rate: float = None,
        avg_win: float = None,
        avg_loss: float = None
    ):
        """
        Args:
            prices: DataFrame with two columns containing asset prices.
            zscore: Series containing the z-score of the spread.
            signal: Series containing trading signals (-1, 0, 1).
            betas: Series containing Kalman-estimated dynamic beta hedge ratios.
            slippage_bps: Slippage rate in basis points.
            config: Hyperparameters configuration module.
            win_rate: Out-of-sample scaling: win rate from training period.
            avg_win: Out-of-sample scaling: average win PnL from training period.
            avg_loss: Out-of-sample scaling: average loss PnL from training period.
        """
        self.prices = prices
        self.zscore = zscore
        self.signal = signal
        self.betas = betas
        self.slippage = slippage_bps / 10000.0
        self.config = config
        self.win_rate = win_rate
        self.avg_win = avg_win
        self.avg_loss = avg_loss

        # Asset names
        self.asset1 = prices.columns[0]
        self.asset2 = prices.columns[1]

    def _compute_position_size(self, portfolio_value: float) -> float:
        """
        Computes position size using fractional Kelly. Falls back to
        MAX_POSITION_PCT * portfolio_value when Kelly returns 0 or NaN
        (e.g. no prior trade history or negative edge). Enforces
        MIN_POSITION_PCT as a floor to avoid negligible allocations.

        Args:
            portfolio_value: Current portfolio value in INR.

        Returns:
            Position size in INR.
        """
        max_size = self.config.MAX_POSITION_PCT * portfolio_value
        min_size = getattr(self.config, 'MIN_POSITION_PCT', 0.05) * portfolio_value

        if self.win_rate is not None and self.avg_win is not None and self.avg_loss is not None:
            pos_size_inr = kelly_position_size(
                win_rate=self.win_rate,
                avg_win=self.avg_win,
                avg_loss=self.avg_loss,
                kelly_fraction=self.config.KELLY_FRACTION,
                portfolio_value=portfolio_value,
                max_pct=self.config.MAX_POSITION_PCT
            )
            # Fallback when Kelly computes to 0 or NaN
            if pos_size_inr <= 0 or np.isnan(pos_size_inr):
                pos_size_inr = max_size
        else:
            pos_size_inr = max_size

        # Enforce minimum position floor
        pos_size_inr = max(pos_size_inr, min_size)

        return pos_size_inr

    def run(self) -> tuple[pd.DataFrame, pd.Series]:
        """
        Runs the trade simulation and returns trade logs and the equity curve.

        Returns:
            A tuple of (trades_df, equity_curve).
        """
        n_days = len(self.prices)
        if n_days == 0:
            return pd.DataFrame(), pd.Series()

        min_hold = getattr(self.config, 'MIN_HOLDING_DAYS', 3)

        # 1. Sequential Scan to Identify Trade Entry & Exit Boundaries
        trades = []
        position = 0  # 0: neutral, 1: long spread, -1: short spread
        entry_idx = -1

        for i in range(n_days):
            zs = self.zscore.iloc[i]
            sig = self.signal.iloc[i]

            if pd.isna(zs) or pd.isna(sig):
                continue

            if position == 0:
                # Entry Conditions
                if sig == -1 and zs > self.config.ZSCORE_ENTRY:
                    position = -1
                    entry_idx = i
                elif sig == 1 and zs < -self.config.ZSCORE_ENTRY:
                    position = 1
                    entry_idx = i
            else:
                holding_days = i - entry_idx

                # Stop-loss always checked regardless of holding period
                is_sl = check_stop_loss(zs, self.config.STOP_LOSS_ZSCORE)

                # Mean-reversion exit only after minimum holding period
                is_exit = (abs(zs) < self.config.ZSCORE_EXIT) and (holding_days >= min_hold)

                if is_exit or is_sl:
                    trades.append({
                        'type': position,
                        'entry_idx': entry_idx,
                        'exit_idx': i,
                        'is_stop_loss': is_sl
                    })
                    position = 0
                    entry_idx = -1

        # Force close any open trade on the final day
        if position != 0:
            trades.append({
                'type': position,
                'entry_idx': entry_idx,
                'exit_idx': n_days - 1,
                'is_stop_loss': False
            })

        # 2. Vectorized PnL Valuation and Daily Equity Curve Generation
        equity_curve = pd.Series(1000000.0, index=self.prices.index)
        trade_records = []
        current_portfolio_value = 1000000.0

        p1 = self.prices[self.asset1].values
        p2 = self.prices[self.asset2].values
        dates = self.prices.index

        for trade in trades:
            t_type = trade['type']
            e_idx = trade['entry_idx']
            x_idx = trade['exit_idx']

            entry_date = dates[e_idx]
            exit_date = dates[x_idx]

            entry_p1 = p1[e_idx]
            entry_p2 = p2[e_idx]
            exit_p1 = p1[x_idx]
            exit_p2 = p2[x_idx]

            beta_entry = abs(self.betas.iloc[e_idx])

            # Position Sizing with Kelly fallback
            pos_size_inr = self._compute_position_size(current_portfolio_value)

            # Shares sizing
            # Absolute position value at entry = Q2 * price2_entry + Q1 * price1_entry = pos_size_inr
            # Since Q1 = beta_entry * Q2, we have Q2 = pos_size_inr / (price2_entry + beta_entry * price1_entry)
            denom = entry_p2 + beta_entry * entry_p1
            if denom <= 0:
                continue
            Q2 = pos_size_inr / denom
            Q1 = beta_entry * Q2

            s = self.slippage
            # Calculate Realized PnL (with slippage applied on entry and exit prices)
            if t_type == -1:
                # SHORT spread: short asset1 (sell), long asset2 (buy)
                realized_pnl = Q2 * (exit_p2 * (1 - s) - entry_p2 * (1 + s)) - Q1 * (exit_p1 * (1 + s) - entry_p1 * (1 - s))
            else:
                # LONG spread: long asset1 (buy), short asset2 (sell)
                realized_pnl = Q1 * (exit_p1 * (1 - s) - entry_p1 * (1 + s)) - Q2 * (exit_p2 * (1 + s) - entry_p2 * (1 - s))

            # Compute daily unrealized PnL for the holding period (without slippage)
            slice_p1 = p1[e_idx : x_idx + 1]
            slice_p2 = p2[e_idx : x_idx + 1]

            if t_type == -1:
                # SHORT spread: long asset2, short asset1
                pnl_series = Q2 * (slice_p2 - entry_p2) - Q1 * (slice_p1 - entry_p1)
            else:
                # LONG spread: long asset1, short asset2
                pnl_series = Q1 * (slice_p1 - entry_p1) - Q2 * (slice_p2 - entry_p2)

            # Replace final day's PnL with the actual realized PnL
            pnl_series[-1] = realized_pnl

            # Apply update to the equity curve
            equity_curve.iloc[e_idx : x_idx + 1] = current_portfolio_value + pnl_series
            # Carry forward the realized cash position for subsequent days
            if x_idx + 1 < n_days:
                equity_curve.iloc[x_idx + 1 :] = current_portfolio_value + realized_pnl

            current_portfolio_value += realized_pnl

            prev_portfolio = current_portfolio_value - realized_pnl
            trade_records.append({
                'pair': f"{self.asset1} - {self.asset2}",
                'type': 'SHORT' if t_type == -1 else 'LONG',
                'entry_date': entry_date.strftime('%Y-%m-%d') if hasattr(entry_date, 'strftime') else str(entry_date),
                'exit_date': exit_date.strftime('%Y-%m-%d') if hasattr(exit_date, 'strftime') else str(exit_date),
                'entry_zscore': float(self.zscore.iloc[e_idx]),
                'exit_zscore': float(self.zscore.iloc[x_idx]),
                'pnl': float(realized_pnl),
                'pnl_pct': float((realized_pnl / prev_portfolio) * 100) if prev_portfolio > 0 else 0.0,
                'holding_period': int(x_idx - e_idx),
                'is_stop_loss': trade['is_stop_loss']
            })

        trades_df = pd.DataFrame(trade_records)
        if trades_df.empty:
            trades_df = pd.DataFrame(columns=[
                'pair', 'type', 'entry_date', 'exit_date', 'entry_zscore',
                'exit_zscore', 'pnl', 'pnl_pct', 'holding_period', 'is_stop_loss'
            ])

        return trades_df, equity_curve
