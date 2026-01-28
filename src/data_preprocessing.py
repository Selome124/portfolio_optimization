import pandas as pd
import yfinance as yf

def download_data(ticker="TSLA", start="2015-01-01", end="2026-01-01"):
    df = yf.download(ticker, start=start, end=end)
    df.reset_index(inplace=True)
    df.to_csv("data/raw/tesla_raw.csv", index=False)
    return df

def preprocess_data():
    df = pd.read_csv("data/raw/tesla_raw.csv", parse_dates=["Date"])
    df.sort_values("Date", inplace=True)
    # Keep only necessary columns
    df = df[["Date", "Close"]]
    df.dropna(inplace=True)
    # Save cleaned data
    df.to_csv("data/processed/tesla_clean.csv", index=False)
    return df

def split_data(df):
    # Chronological split: train until 2024, test from 2025 onwards
    train = df[df["Date"] < "2025-01-01"]
    test = df[df["Date"] >= "2025-01-01"]
    # Save split datasets
    train.to_csv("data/processed/train.csv", index=False)
    test.to_csv("data/processed/test.csv", index=False)
    return train, test

if __name__ == "__main__":
    download_data()
    df = preprocess_data()
    split_data(df)
