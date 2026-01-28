import yfinance as yf
import pandas as pd
from pathlib import Path

# Set up paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
DATA_DIR.mkdir(parents=True, exist_ok=True)

def download_and_save(ticker, filename):
    print(f"Downloading {ticker}...")
    # Fetching data from 2015 to match your TSLA data range
    df = yf.download(ticker, start="2015-01-01", end="2026-01-28")
    
    if df.empty:
        print(f"Failed to download {ticker}")
        return

    # Keep only the Close price and rename index to 'Date'
    df = df[['Close']].copy()
    
    # Save to the processed folder
    save_path = DATA_DIR / filename
    df.to_csv(save_path)
    print(f"Saved {ticker} to {save_path}")

# Download the missing benchmarks
download_and_save("SPY", "spy_clean.csv")
download_and_save("BND", "bnd_clean.csv")