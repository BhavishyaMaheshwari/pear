import numpy as np
import pandas as pd

class KalmanHedgeRatio:
    """
    Implements a Kalman Filter for dynamically tracking the hedge ratio (beta)
    and intercept (alpha) between two stock price series.
    State representation: x_t = [beta_t, alpha_t]^T
    Observation: price2_t = beta_t * price1_t + alpha_t + e_t
    """
    def __init__(self, delta: float = 1e-4, ve: float = 0.01):
        self.delta = delta
        self.ve = ve
        # State vector: [beta, alpha]^T, initialized to zeros
        self.x = np.zeros(2)
        # Covariance matrix of state, initialized to identity matrix
        self.P = np.eye(2)
        # Process covariance matrix Q
        self.Q = (delta / (1.0 - delta)) * np.eye(2)
        # Measurement covariance R (scalar)
        self.R = ve

    def update(self, price1: float, price2: float) -> tuple[float, float, float]:
        """
        Runs a single measurement update step of the Kalman Filter.
        
        Args:
            price1: Price of asset 1 (independent variable).
            price2: Price of asset 2 (dependent variable).
            
        Returns:
            A tuple of (current_beta, current_alpha, current_spread).
        """
        # H is [price1, 1.0] (1x2 matrix)
        H = np.array([price1, 1.0])
        
        # State prediction
        # x_pred = F * x = x (since F is Identity)
        # P_pred = F * P * F^T + Q = P + Q
        P_pred = self.P + self.Q
        
        # Measurement prediction
        y_pred = np.dot(H, self.x)
        e = price2 - y_pred  # Innovation
        
        # Innovation covariance
        S = np.dot(H, np.dot(P_pred, H)) + self.R
        
        # Kalman Gain
        K = np.dot(P_pred, H) / S
        
        # State update
        self.x = self.x + K * e
        self.P = (np.eye(2) - np.outer(K, H)) @ P_pred
        
        beta = self.x[0]
        alpha = self.x[1]
        spread = price2 - (beta * price1 + alpha)
        
        return float(beta), float(alpha), float(spread)

    def run(self, series1: pd.Series, series2: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Runs the Kalman Filter on the full series of two prices.
        Returns the historical betas, alphas, spreads, and expanding standard deviation.
        
        Args:
            series1: Series of asset 1 prices.
            series2: Series of asset 2 prices.
            
        Returns:
            A tuple of (betas, alphas, spreads, spread_stds).
        """
        n = len(series1)
        betas = np.zeros(n)
        alphas = np.zeros(n)
        spreads = np.zeros(n)
        
        # Reset filter states
        self.x = np.zeros(2)
        self.P = np.eye(2)
        
        for i in range(n):
            beta, alpha, spread = self.update(series1.iloc[i], series2.iloc[i])
            betas[i] = beta
            alphas[i] = alpha
            spreads[i] = spread
            
        spreads_series = pd.Series(spreads, index=series1.index)
        # Compute expanding standard deviation of spreads (min 30 periods)
        expanding_std = spreads_series.expanding(min_periods=30).std()
        
        return betas, alphas, spreads, expanding_std.values
