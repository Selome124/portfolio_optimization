import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# -------------------------------
# 1. Setup & Data Loading
# -------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

def load_data(filename):
    print(f"--- Loading {filename} ---")
    file_path = DATA_DIR / filename
    
    df = pd.read_csv(file_path, index_col=0)
    df.index = pd.to_datetime(df.index, errors='coerce')
    df = df[df.index.notnull()]
    
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    
    df.columns = [str(col).strip() for col in df.columns]
    
    # --- NEW: FORCE NUMERIC DATA ---
    # This turns strings like "240.50" into actual numbers
    # 'coerce' turns non-numeric text into NaN so we can drop it
    df['Close'] = pd.to_numeric(df['Close'], errors='coerce')
    df = df.dropna(subset=['Close'])
    
    return df[['Close']]

# Load assets
tsla = load_data("tesla_clean.csv")
spy  = load_data("spy_clean.csv")
bnd  = load_data("bnd_clean.csv")

# Combine into a single returns dataframe
prices = pd.concat([tsla, spy, bnd], axis=1)
prices.columns = ['TSLA', 'SPY', 'BND']
returns = prices.pct_change().dropna()

# -------------------------------
# 2. Define Backtesting Period
# -------------------------------
# We will test on the year 2025
backtest_returns = returns.loc['2025-01-01':'2025-12-31']

# -------------------------------
# 3. Define Portfolios (Weights)
# -------------------------------
# Your Optimized Weights from Task 4
# Updated Weights (Summing to 1.0)
my_weights = np.array([0.1128, 0.3051, 0.5821]) 
benchmark_weights = np.array([0.00, 0.60, 0.40])

# -------------------------------
# 4. Calculate Daily Portfolio Returns
# -------------------------------
strategy_daily_ret = (backtest_returns * my_weights).sum(axis=1)
benchmark_daily_ret = (backtest_returns * benchmark_weights).sum(axis=1)

# Calculate Cumulative Returns
strategy_cum_ret = (1 + strategy_daily_ret).cumprod()
benchmark_cum_ret = (1 + benchmark_daily_ret).cumprod()

# -------------------------------
# 5. Performance Metrics Function
# -------------------------------
def calculate_metrics(daily_returns, cum_returns):
    total_return = cum_returns.iloc[-1] - 1
    ann_return = daily_returns.mean() * 252
    ann_vol = daily_returns.std() * np.sqrt(252)
    sharpe = ann_return / ann_vol
    
    # Max Drawdown
    rolling_max = cum_returns.cummax()
    drawdown = (cum_returns - rolling_max) / rolling_max
    max_drawdown = drawdown.min()
    
    return [total_return, ann_return, sharpe, max_drawdown]

# Compute results
strategy_metrics = calculate_metrics(strategy_daily_ret, strategy_cum_ret)
benchmark_metrics = calculate_metrics(benchmark_daily_ret, benchmark_cum_ret)

# Create comparison table
metrics_df = pd.DataFrame({
    "Metric": ["Total Return", "Annualized Return", "Sharpe Ratio", "Max Drawdown"],
    "Your Strategy": strategy_metrics,
    "60/40 Benchmark": benchmark_metrics
})

# -------------------------------
# 6. Output & Visualization
# -------------------------------
print("\n--- PERFORMANCE METRICS COMPARISON (2025) ---")
print(metrics_df.to_string(index=False))

plt.figure(figsize=(12, 6))
plt.plot(strategy_cum_ret, label="My Optimized Portfolio", linewidth=2)
plt.plot(benchmark_cum_ret, label="60/40 Benchmark (SPY/BND)", linestyle='--')
plt.title("Cumulative Returns: Strategy vs. Benchmark (2025)")
plt.xlabel("Date")
plt.ylabel("Growth of $1 Investment")
plt.legend()
plt.grid(True)
plt.savefig("backtest_results.png")
print("\nPlot saved as 'backtest_results.png'")