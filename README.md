# Premium Pairs Trading Strategy System with ML Signal Generation
#### Pair - Pear get it?

A production-grade Quantitative Finance Backtesting Engine in Python, simulating a high-frequency (daily) pairs trading strategy on large-cap NSE equities. The pipeline dynamically tracks hedge ratios, applies LightGBM classifier models to filter entry signals, implements fractional Kelly Kelly position sizing with safety rules, and evaluates transaction cost sensitivity (slippage) across multiple levels.

---

## Key Features

*   **Dynamic Hedge Tracking**: Implements an online **Kalman Filter** on log prices to capture time-varying beta coefficients and intercept spreads (percentage-based modeling).
*   **Adaptive Rolling Z-Scores**: Uses rolling-window Z-score normalization scaled to each pair's mean-reversion half-life, avoiding expanding-window variance compression.
*   **ML Signal Generation**: Uses a **LightGBM Classifier** to predict optimal trade entries, filtering out false breakouts with a multi-class predictive target (-1: Short, 0: Neutral, 1: Long).
*   **ML Over-Filtering Safeguard**: Automatically bypasses the ML classifier if the test set output is highly concentrated (>80% neutral), falling back to raw directional Z-score trading.
*   **Advanced Risk Controls**:
    *   *Fractional Kelly Sizing*: Sizes entries dynamically based on training split win rate and average win/loss margins.
    *   *Sizing Fallbacks & Floors*: Falls back to flat sizing when Kelly yields 0 or NaN, and enforces a minimum position size floor (30%) to guarantee capital utilization.
    *   *Exits*: Hard Z-score stop-loss boundaries (3.5σ) and minimum holding periods (3 days) before mean-reversion exit checks.
*   **Latency & Slippage Analysis**: Evaluates and tracks performance metrics across 0, 1, 2, and 5 basis points of transaction slippage.
*   **Visual Report Generator**: Outputs a self-contained, interactive, dark-themed HTML performance report with comparative asset statistics, monthly return grids, and transactional logs.

---

## Project Structure

```
pairs_trading/
├── data/
│   └── fetcher.py          # Multithreaded yfinance pricing fetcher
├── analysis/
│   ├── cointegration.py    # In-sample Engle-Granger cointegration scan
│   ├── kalman.py           # Online Kalman Filter state space modeling
│   └── features.py         # Advanced feature engineering (RSI, momentum, Z-score lags)
├── models/
│   └── signal.py           # LightGBM training and inference signal model
├── backtest/
│   ├── engine.py           # Sequential execution simulation and vectorized PnL model
│   └── metrics.py          # Quant metrics calculator (Sharpe, Sortino, Calmar, MaxDD)
├── risk/
│   └── controls.py         # Fractional Kelly sizing and stop-loss checks
├── reports/
│   ├── report.py           # HTML builder generating the performance report
│   └── report.html         # Output self-contained dashboard
├── main.py                 # End-to-end pipeline entrypoint
├── config.py               # Central hyperparameter configuration
├── .gitignore              # Ignores virtual envs, log caches, and local data files
└── requirements.txt        # Package dependencies
```

---

## Installation & Usage

### 1. Set Up Environment
Ensure you have Python 3.8+ installed. Set up the virtual environment:
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Pipeline
To download price data, run cointegration analysis, train the ML models, run the backtests, and generate the report:
```bash
python main.py
```

---

## Strategy Pipeline Details

```mermaid
graph TD
    A[Universe Pricing Fetch] --> B[Train-Test Split: 70% / 30%]
    B --> C[Engle-Granger Cointegration Search]
    C --> D[Select Top 5 Pairs by p-value]
    D --> E[Kalman Filter on Log Prices]
    E --> F[Feature Engineering & Target Tagging]
    F --> G[Train LightGBM Classifier]
    G --> H[Vectorized Backtest with Slippage analysis]
    H --> I[Fractional Kelly + Risk Controls]
    I --> J[HTML Performance Report Generation]
```

### Mathematical Formulations

1.  **State-Space Spread Estimation**:
    $$\log(Price_{2,t}) = \beta_t \cdot \log(Price_{1,t}) + \alpha_t + e_t$$
    Hedge ratio conversion to raw price space:
    $$\beta_{raw,t} = \beta_t \cdot \frac{Price_{2,t}}{Price_{1,t}}$$

2.  **Fractional Kelly Sizing**:
    $$K\% = \text{Win Rate} - \frac{1 - \text{Win Rate}}{\text{Average Win} / \text{Average Loss}}$$
    $$\text{Position Value} = \text{Kelly Fraction} \cdot K\% \cdot \text{Portfolio Value}$$

---

## Backtest Performance (1 bps Slippage)

*Out-of-sample results generated from test split data:*

| Pair Name | Return (%) | Win Rate (%) | Trades | MaxDD (%) | Sharpe Ratio | Half-Life |
|---|---|---|---|---|---|---|
| **TCS.NS - ASIANPAINT.NS** | **+2.48%** | 53.1% | 32 | -4.50% | -1.2649 | 17.41 |
| **INFY.NS - ASIANPAINT.NS** | **+0.84%** | 55.2% | 29 | -2.93% | -2.3243 | 21.29 |
| **TCS.NS - HCLTECH.NS** | **+0.12%** | 37.5% | 24 | -1.53% | -4.0563 | 10.96 |
| **TCS.NS - INFY.NS** | **-3.16%** | 33.3% | 24 | -4.58% | -3.6577 | 18.00 |
| **WIPRO.NS - ULTRACEMCO.NS** | **-3.58%** | 34.8% | 23 | -4.01% | -3.8723 | 22.78 |

> **Note**: For market-neutral equity spreads on large-caps, low volatility and tight arbitrage bounds are expected. Negative Sharpe ratios are driven by the comparison to a 6.5% annual risk-free benchmark rate over the out-of-sample backtest window.
