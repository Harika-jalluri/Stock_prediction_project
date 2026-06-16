"""
src/features.py
---------------
Technical indicators + target label.
"""
 
import pandas as pd
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import SHORT_WINDOW, LONG_WINDOW, RSI_PERIOD
 
 
def add_moving_averages(df, col="Close"):
    df[f"SMA_{SHORT_WINDOW}"] = df[col].rolling(SHORT_WINDOW).mean()
    df[f"SMA_{LONG_WINDOW}"]  = df[col].rolling(LONG_WINDOW).mean()
    df[f"EMA_{SHORT_WINDOW}"] = df[col].ewm(span=SHORT_WINDOW, adjust=False).mean()
    return df
 
 
def add_rsi(df, col="Close"):
    delta = df[col].diff()
    gain  = delta.clip(lower=0).ewm(com=RSI_PERIOD-1, min_periods=RSI_PERIOD).mean()
    loss  = (-delta.clip(upper=0)).ewm(com=RSI_PERIOD-1, min_periods=RSI_PERIOD).mean()
    df[f"RSI_{RSI_PERIOD}"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    return df
 
 
def add_volatility(df, col="Close"):
    df["Daily_Return"]  = df[col].pct_change()
    df["Volatility_20"] = df["Daily_Return"].rolling(SHORT_WINDOW).std()
    return df
 
 
def add_target(df, col="Close"):
    """1 = next day price UP, 0 = DOWN/flat"""
    df["Target"] = (df[col].shift(-1) > df[col]).astype(int)
    return df
 
 
def build(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = add_moving_averages(df)
    df = add_rsi(df)
    df = add_volatility(df)
    df = add_target(df)
    df.dropna(inplace=True)
    return df
 
 
FEATURE_COLS = [
    "Close", "Volume",
    f"SMA_{SHORT_WINDOW}", f"SMA_{LONG_WINDOW}", f"EMA_{SHORT_WINDOW}",
    f"RSI_{RSI_PERIOD}", "Daily_Return", "Volatility_20",
]