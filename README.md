Portfolio Optimization and Risk Analysis
This project uses time-series forecasting (ARIMA) and Modern Portfolio Theory to build and backtest an optimized investment strategy involving Tesla (TSLA), the S&P 500 (SPY), and Bonds (BND).

🚀 How to Run the Project
Install Dependencies:

Bash

pip install -r requirements.txt
Download & Clean Data:

Bash

python src/download_data.py
Run Portfolio Optimization: Generates the Efficient Frontier and determines optimal weights.

Bash

python src/task4_portfolio_optimization.py
Run Strategy Backtest: Simulates the 2025 performance against a 60/40 benchmark.

Bash

python src/task5_backtesting.py
📊 Key Findings
Optimal Weights: TSLA (11%), SPY (31%), BND (58%).

Risk vs Reward: The optimized strategy showed a lower Maximum Drawdown (-10.97%) compared to the 60/40 benchmark (-11.29%), indicating superior risk protection.

Forecast Reliability: The ARIMA model provided the growth estimates used to tilt the portfolio toward Tesla.