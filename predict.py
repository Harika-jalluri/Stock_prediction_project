"""
predict.py  —  Run price direction prediction for any symbol.
 
Usage
-----
  python predict.py AAPL
  python predict.py SPY
  python predict.py TSLA --no-plots
 
The script automatically:
  1. Looks up the symbol in symbols_valid_meta.csv
  2. Determines if it is a Stock (ETF=N) or ETF (ETF=Y)
  3. Loads the CSV from the correct folder  (stocks/ or etfs/)
  4. Engineers features (SMA, EMA, RSI, Volatility)
  5. Trains Logistic Regression + Random Forest classifiers
  6. Prints metrics and tomorrow's prediction
  7. Saves charts to  reports/figures/<SYMBOL>/
"""
 
import sys
import argparse
 
import src.loader   as loader
import src.features as features
import src.model    as model
import src.plots    as plots
 
 
# ── Pretty print ───────────────────────────────────────────────────────────
 
def print_banner(text: str):
    line = "─" * 55
    print(f"\n{line}\n  {text}\n{line}")
 
 
def print_metrics(results: dict):
    print_banner("MODEL PERFORMANCE ON TEST SET")
    for name, r in results["models"].items():
        print(f"\n  {name}")
        print(f"    Accuracy  : {r['accuracy']:.4f}")
        print(f"    Precision : {r['precision']:.4f}")
        print(f"    Recall    : {r['recall']:.4f}")
        print(f"    F1 Score  : {r['f1']:.4f}")
 
    best = results["best_model"]
    print(f"\n  ★  Best model: {best}  (highest F1)")
 
 
def print_prediction(symbol: str, info: dict, results: dict):
    direction = results["next_day_direction"]
    prob      = results["next_day_prob"]
    arrow     = "⬆ UP  " if direction == 1 else "⬇ DOWN"
    conf      = "High" if abs(prob - 0.5) > 0.2 else "Moderate" if abs(prob - 0.5) > 0.1 else "Low"
 
    print_banner(f"NEXT-DAY PREDICTION  —  {symbol}  ({info['asset_type']})")
    print(f"  Company    : {info['name']}")
    print(f"  Direction  : {arrow}")
    print(f"  Probability: {prob:.2%}  (P of price going UP)")
    print(f"  Confidence : {conf}")
    print(f"  Best model : {results['best_model']}")
    print()
 
 
# ── Main ───────────────────────────────────────────────────────────────────
 
def run(symbol: str, make_plots: bool = True):
    symbol = symbol.strip().upper()
 
    # 1. Load
    print_banner(f"LOADING  {symbol}")
    df, info = loader.load(symbol)
 
    # 2. Feature engineering
    print_banner("FEATURE ENGINEERING")
    df_feat = features.build(df)
    print(f"  Features built: {df_feat.shape[1]} columns, {len(df_feat)} rows")
 
    # 3. Train + Evaluate
    print_banner("TRAINING MODELS")
    results = model.train_and_evaluate(df_feat)
 
    # 4. Print results
    print_metrics(results)
    print_prediction(symbol, info, results)
 
    # 5. Charts
    if make_plots:
        print_banner("SAVING CHARTS")
        plots.plot_all(df_feat, results, symbol)
        print(f"\n  All charts saved to: reports/figures/{symbol}/")
 
    return results
 
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Predict next-day stock/ETF price direction"
    )
    parser.add_argument("symbol", help="Stock or ETF symbol, e.g. AAPL, SPY, TSLA")
    parser.add_argument("--no-plots", action="store_true",
                        help="Skip saving charts (faster)")
    args = parser.parse_args()
 
    run(args.symbol, make_plots=not args.no_plots)