"""
src/loader.py
-------------
Given a symbol string, look it up in symbols_valid_meta.csv,
decide whether it is a Stock (ETF=N) or ETF (ETF=Y),
then load the matching CSV from the correct sub-folder.
"""
 
import os
import sys
import pandas as pd
 
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import DATASET_ROOT, SYMBOLS_META, STOCKS_FOLDER, ETF_FOLDER
 
 
# ── Metadata lookup ────────────────────────────────────────────────────────
 
def get_symbol_info(symbol: str) -> dict:
    """
    Returns dict with keys: symbol, name, is_etf, folder_path
    Raises ValueError if symbol not found in metadata.
    """
    if not os.path.exists(SYMBOLS_META):
        raise FileNotFoundError(
            f"Metadata file not found:\n  {SYMBOLS_META}\n"
            "Please update SYMBOLS_META in config.py"
        )
 
    meta = pd.read_csv(SYMBOLS_META)
    meta.columns = meta.columns.str.strip()
    meta["Symbol"] = meta["Symbol"].str.strip().str.upper()
 
    row = meta[meta["Symbol"] == symbol.upper()]
    if row.empty:
        raise ValueError(
            f"Symbol '{symbol}' not found in metadata.\n"
            "Check the symbol spelling or the metadata CSV path."
        )
 
    row = row.iloc[0]
    is_etf = str(row["ETF"]).strip().upper() == "Y"
    folder = ETF_FOLDER if is_etf else STOCKS_FOLDER
    folder_path = os.path.join(DATASET_ROOT, folder)
 
    return {
        "symbol":      symbol.upper(),
        "name":        row.get("Security Name", symbol),
        "is_etf":      is_etf,
        "asset_type":  "ETF" if is_etf else "Stock",
        "folder_path": folder_path,
    }
 
 
# ── CSV discovery ──────────────────────────────────────────────────────────
 
def find_csv(symbol: str, folder_path: str) -> str:
    """
    Locate <symbol>.csv (case-insensitive) inside folder_path.
    Raises FileNotFoundError if missing.
    """
    for fname in os.listdir(folder_path):
        name, ext = os.path.splitext(fname)
        if name.upper() == symbol.upper() and ext.lower() == ".csv":
            return os.path.join(folder_path, fname)
 
    raise FileNotFoundError(
        f"CSV for '{symbol}' not found in:\n  {folder_path}\n"
        f"Expected file: {symbol}.csv"
    )
 
 
# ── Standardise columns ────────────────────────────────────────────────────
 
def _standardise(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to Title Case; handle Adj Close → Close."""
    rename = {}
    for col in df.columns:
        cl = col.strip().lower()
        for std in ["open","high","low","close","volume","adj close","date"]:
            if cl == std:
                rename[col] = col.strip().title()
    df = df.rename(columns=rename)
    if "Adj Close" in df.columns and "Close" not in df.columns:
        df["Close"] = df["Adj Close"]
    return df
 
 
# ── Public entry-point ─────────────────────────────────────────────────────
 
def load(symbol: str) -> tuple[pd.DataFrame, dict]:
    """
    Main function called by predict.py.
 
    Returns
    -------
    df   : pd.DataFrame  — sorted, standardised OHLCV data
    info : dict          — symbol metadata (name, asset_type, …)
    """
    info = get_symbol_info(symbol)
    csv_path = find_csv(symbol, info["folder_path"])
 
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    df = _standardise(df)
    df = df.sort_index()
    df.dropna(how="all", inplace=True)
 
    print(f"  Loaded  : {info['name']}  [{info['asset_type']}]")
    print(f"  File    : {csv_path}")
    print(f"  Rows    : {len(df)}  ({df.index[0].date()} → {df.index[-1].date()})")
 
    return df, info