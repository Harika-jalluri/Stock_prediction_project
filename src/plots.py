"""
src/plots.py
------------
All charts saved to reports/figures/<SYMBOL>/
"""
 
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import REPORTS_DIR
 
 
def _outdir(symbol: str) -> str:
    d = os.path.join(REPORTS_DIR, symbol.upper())
    os.makedirs(d, exist_ok=True)
    return d
 
 
def _save(fig, path: str):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Chart → {path}")
 
 
def plot_price_ma(df, symbol):
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df.index, df["Close"], label="Close", lw=1.5)
    for col, label in [("SMA_20","SMA 20"), ("SMA_50","SMA 50"), ("EMA_20","EMA 20")]:
        if col in df.columns:
            ax.plot(df.index, df[col], label=label, lw=1)
    ax.set_title(f"{symbol} — Price & Moving Averages")
    ax.set_ylabel("Price"); ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    _save(fig, os.path.join(_outdir(symbol), "01_price_ma.png"))
 
 
def plot_rsi(df, symbol):
    if "RSI_14" not in df.columns: return
    fig, ax = plt.subplots(figsize=(14, 3))
    ax.plot(df.index, df["RSI_14"], color="purple", lw=1)
    ax.axhline(70, color="red",   ls="--", lw=0.8, label="Overbought 70")
    ax.axhline(30, color="green", ls="--", lw=0.8, label="Oversold 30")
    ax.set_title(f"{symbol} — RSI (14)"); ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    _save(fig, os.path.join(_outdir(symbol), "02_rsi.png"))
 
 
def plot_volatility(df, symbol):
    if "Volatility_20" not in df.columns: return
    fig, ax = plt.subplots(figsize=(14, 3))
    ax.fill_between(df.index, df["Volatility_20"], color="orange", alpha=0.5)
    ax.set_title(f"{symbol} — 20-Day Volatility")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    _save(fig, os.path.join(_outdir(symbol), "03_volatility.png"))
 
 
def plot_predictions(results, symbol):
    dates     = results["test_dates"]
    close     = results["close_test"]
    y_test    = results["y_test"]
 
    for name, r in results["models"].items():
        safe = name.replace(" ", "_")
        y_pred = r["y_pred"]
        y_prob = r["y_prob"]
 
        # Actual vs Predicted Direction
        fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
 
        # Top: price coloured by correct/wrong prediction
        correct = y_pred == y_test
        axes[0].plot(dates, close, color="steelblue", lw=1.2, label="Close Price")
        axes[0].scatter(dates[correct],  close[correct],  color="green", s=8, label="Correct", zorder=3)
        axes[0].scatter(dates[~correct], close[~correct], color="red",   s=8, label="Wrong",   zorder=3)
        axes[0].set_title(f"{symbol} — {name}: Price with Prediction Accuracy")
        axes[0].set_ylabel("Price"); axes[0].legend(markerscale=3)
 
        # Bottom: predicted probability of UP
        axes[1].plot(dates, y_prob, color="darkorange", lw=1, label="P(UP)")
        axes[1].axhline(0.5, color="gray", ls="--", lw=0.8)
        axes[1].fill_between(dates, 0.5, y_prob, where=(y_prob > 0.5), alpha=0.3, color="green", label="Likely UP")
        axes[1].fill_between(dates, 0.5, y_prob, where=(y_prob < 0.5), alpha=0.3, color="red",   label="Likely DOWN")
        axes[1].set_ylabel("Probability"); axes[1].legend()
        axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        fig.autofmt_xdate()
        _save(fig, os.path.join(_outdir(symbol), f"04_{safe}_prediction.png"))
 
        # Confusion matrix
        cm = r["confusion"]
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        im = ax2.imshow(cm, cmap="Blues")
        fig2.colorbar(im, ax=ax2)
        for i in range(2):
            for j in range(2):
                ax2.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14, color="black")
        ax2.set_xticks([0,1]); ax2.set_xticklabels(["Pred DOWN","Pred UP"])
        ax2.set_yticks([0,1]); ax2.set_yticklabels(["Actual DOWN","Actual UP"])
        ax2.set_title(f"{symbol} — {name}: Confusion Matrix")
        _save(fig2, os.path.join(_outdir(symbol), f"05_{safe}_confusion.png"))
 
 
def plot_all(df, results, symbol):
    plot_price_ma(df, symbol)
    plot_rsi(df, symbol)
    plot_volatility(df, symbol)
    plot_predictions(results, symbol)