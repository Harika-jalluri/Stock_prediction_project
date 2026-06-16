"""
config.py  —  Update the two paths below before running.
"""
import os
 
# ─────────────────────────────────────────────────────────────────
#  UPDATE THESE TWO SETTINGS
# ─────────────────────────────────────────────────────────────────
 
# Root folder that contains your  stocks/  and  etfs/  sub-folders
# Example (Windows) : r"C:\Users\Harika\Downloads\dataset"
# Example (Linux)   : "/home/harika/dataset"
DATASET_ROOT = r"C:\Users\Dell\OneDrive\Stock prediction\data\dataset"
 
# Full path to symbols_valid_meta.csv
SYMBOLS_META = r"C:\Users\Dell\OneDrive\Stock prediction\data\symbols_valid_meta.csv"
 
# ─────────────────────────────────────────────────────────────────
#  Sub-folder names inside DATASET_ROOT
# ─────────────────────────────────────────────────────────────────
STOCKS_FOLDER = "stocks"   # DATASET_ROOT/stocks/AAPL.csv  etc.
ETF_FOLDER    = "etfs"     # DATASET_ROOT/etfs/SPY.csv    etc.
 
# ─────────────────────────────────────────────────────────────────
#  Model / Feature settings  (safe to leave as-is)
# ─────────────────────────────────────────────────────────────────
SHORT_WINDOW = 20
LONG_WINDOW  = 50
RSI_PERIOD   = 14
TEST_SIZE    = 0.2
RANDOM_STATE = 42
 
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR  = os.path.join(BASE_DIR, "reports", "figures")