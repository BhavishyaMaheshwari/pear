import itertools
from typing import List, Tuple
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint

def compute_half_life(spread: pd.Series) -> float:
    """
    Computes the half-life of mean reversion of a spread series using
    an Ornstein-Uhlenbeck process formulation (regressing Δspread on spread_lag).
    Formula: half_life = -log(2) / beta.
    
    Args:
        spread: Spread time series.
        
    Returns:
        The half-life in days, or np.nan if not mean-reverting (beta >= 0).
    """
    spread_lag = spread.shift(1)
    spread_diff = spread.diff()
    df = pd.DataFrame({'diff': spread_diff, 'lag': spread_lag}).dropna()
    
    if len(df) < 10:
        return np.nan
        
    X = sm.add_constant(df['lag'])
    model = sm.OLS(df['diff'], X).fit()
    beta = model.params['lag']
    
    if beta >= 0:
        return np.nan
        
    half_life = -np.log(2) / beta
    return half_life

def find_cointegrated_pairs(
    prices_df: pd.DataFrame, 
    pvalue_threshold: float = 0.05
) -> List[Tuple[str, str, float, float]]:
    """
    Tests all unique stock combinations for Engle-Granger cointegration.
    Computes half-life of significant pairs and filters by range (5 < half_life < 60 days).
    Sorts pairs by p-value and returns at most 20 pairs.
    
    Args:
        prices_df: DataFrame of stock prices.
        pvalue_threshold: The significance level threshold for Engle-Granger test.
        
    Returns:
        A list of tuples: (ticker1, ticker2, pvalue, half_life), sorted by p-value.
    """
    tickers = prices_df.columns
    pairs = list(itertools.combinations(tickers, 2))
    results = []
    
    print(f"Testing {len(pairs)} pairs for cointegration on training data...")
    for t1, t2 in pairs:
        s1 = prices_df[t1]
        s2 = prices_df[t2]
        
        try:
            # We treat s2 as LHS and s1 as RHS in cointegration regression.
            score, pvalue, _ = coint(s2, s1, trend='c')
        except Exception as e:
            # If regression or test fails, skip this pair
            continue
            
        if pvalue < pvalue_threshold:
            # Estimate static spread to calculate half-life
            X = sm.add_constant(s1)
            model = sm.OLS(s2, X).fit()
            # spread = y - (beta * x + alpha)
            spread = s2 - model.params[t1] * s1 - model.params['const']
            
            half_life = compute_half_life(spread)
            
            # Check half life bounds: 5 < half_life < 60 days
            if not pd.isna(half_life) and 5.0 < half_life < 60.0:
                results.append((t1, t2, pvalue, half_life))
                
    # Sort by p-value ascending
    results.sort(key=lambda x: x[2])
    top_results = results[:20]
    
    # Print summary table to console
    if top_results:
        print("\n--- Cointegrated Pairs Summary ---")
        print(f"{'Pair (Asset 1 - Asset 2)':<35} | {'p-value':<10} | {'Half-life (Days)':<16}")
        print("-" * 68)
        for t1, t2, pval, hl in top_results:
            pair_name = f"{t1} - {t2}"
            print(f"{pair_name:<35} | {pval:<10.4f} | {hl:<16.2f}")
        print("-" * 68 + "\n")
    else:
        print("\nNo cointegrated pairs found matching threshold and half-life constraints.\n")
        
    return top_results
