import os

# Universe of 30 NSE large-cap tickers
UNIVERSE = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "SBIN.NS", "WIPRO.NS", "AXISBANK.NS", "LT.NS", "MARUTI.NS",
    "BAJFINANCE.NS", "TATAMOTORS.NS", "SUNPHARMA.NS", "HCLTECH.NS", "ULTRACEMCO.NS",
    "TITAN.NS", "ASIANPAINT.NS", "NESTLEIND.NS", "POWERGRID.NS", "NTPC.NS",
    "ONGC.NS", "BPCL.NS", "GRASIM.NS", "INDUSINDBK.NS", "JSWSTEEL.NS",
    "TATASTEEL.NS", "TECHM.NS", "CIPLA.NS", "DRREDDY.NS", "DIVISLAB.NS"
]

# Dates & Splits
START_DATE = "2019-01-01"
END_DATE = "2024-01-01"
TRAIN_RATIO = 0.7

# Pairs Selection
COINT_PVALUE_THRESHOLD = 0.05

# Kalman & Trading Parameters
ZSCORE_ENTRY = 1.5
ZSCORE_EXIT = 0.5
STOP_LOSS_ZSCORE = 3.5
SLIPPAGE_BPS = [0, 1, 2, 5]
KELLY_FRACTION = 0.50
MAX_POSITION_PCT = 0.50
MIN_POSITION_PCT = 0.30
MIN_HOLDING_DAYS = 3
KALMAN_DELTA = 1e-4
KALMAN_VE = 0.01

# LightGBM Classifier Parameters
LGBM_PARAMS = {
    'n_estimators': 500,
    'learning_rate': 0.05,
    'num_leaves': 31,
    'max_depth': 6,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': 42,
    'verbose': -1,
    'n_jobs': -1
}

# Directories
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
CACHE_FILE = os.path.join(DATA_DIR, "prices.csv")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
