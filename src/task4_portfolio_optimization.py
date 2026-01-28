import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# -------------------------------
# Path Setup
# -------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

def load_data(filename):
    print(f"--- Loading {filename} ---")
    file_path = DATA_DIR / filename
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    # yfinance often adds extra header rows. 
    # We read the file once to find where the actual numeric data starts.
    df = pd.read_csv(file_path, header=[0, 1], index_col=0)
    
    # Flatten multi-index columns if they exist (e.g., ('Close', 'SPY') -> 'Close')
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    
    # Ensure the index is converted to datetime, ignoring errors for non-date strings
    df.index = pd.to_datetime(df.index, errors='coerce')
    
    # Drop any rows where the index failed to become a date (like the 'Ticker' row)
    df = df[df.index.notnull()]
    
    # Clean up column names
    df.columns = [str(col).strip() for col in df.columns]
    
    return df


# Force-load specific columns to ignore header mess
tsla = load_data("tesla_clean.csv")
spy  = load_data("spy_clean.csv")
bnd  = load_data("bnd_clean.csv")

# We use 'last' in the index check to skip headers
prices = pd.DataFrame({
    "TSLA": tsla["Close"],
    "SPY": spy["Close"],
    "BND": bnd["Close"]
}).dropna()

# -------------------------------
# Optimization Math
# -------------------------------
returns = prices.pct_change().dropna()
expected_returns = returns.mean() * 252
# Override TSLA with your forecast if you have a specific number
# expected_returns["TSLA"] = 0.25 

cov_matrix = returns.cov() * 252

num_portfolios = 5000
results = np.zeros((3, num_portfolios))
weights_record = []

for i in range(num_portfolios):
    weights = np.random.random(3)
    weights /= np.sum(weights)
    weights_record.append(weights)
    
    p_ret = np.dot(weights, expected_returns)
    p_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    
    results[0,i] = p_ret
    results[1,i] = p_vol
    results[2,i] = p_ret / p_vol # Sharpe

# -------------------------------
# Results & Plotting
# -------------------------------
max_sharpe_idx = np.argmax(results[2])
best_w = weights_record[max_sharpe_idx]

print(f"\nSUCCESS!")
print(f"Optimal Weights: TSLA: {best_w[0]:.2%}, SPY: {best_w[1]:.2%}, BND: {best_w[2]:.2%}")

plt.scatter(results[1,:], results[0,:], c=results[2,:], cmap='viridis')
plt.colorbar(label='Sharpe Ratio')
plt.xlabel('Volatility')
plt.ylabel('Return')
plt.title('Efficient Frontier')
# This saves the graph to a file so you can open it manually
plt.savefig("portfolio_optimization_results.png")
print("Plot saved as 'portfolio_optimization_results.png'. Open it from your file explorer!")