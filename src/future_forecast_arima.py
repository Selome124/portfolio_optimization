import pandas as pd
import pmdarima as pm
import matplotlib.pyplot as plt

# -------------------------------
# Load train and test data
# -------------------------------
train = pd.read_csv(
    "data/processed/train.csv",
    parse_dates=["Date"],
    index_col="Date"
)

test = pd.read_csv(
    "data/processed/test.csv",
    parse_dates=["Date"],
    index_col="Date"
)

# Combine into full dataset
full_data = pd.concat([train, test])
close = full_data["Close"]

print("Total data points:", len(close))
print("Last available date:", close.index[-1])

# -------------------------------
# Train ARIMA on full dataset
# -------------------------------
print("Training ARIMA on full dataset...")
model = pm.auto_arima(
    close,
    seasonal=False,
    stepwise=True,
    suppress_warnings=True
)

print("Best ARIMA order:", model.order)

# -------------------------------
# Forecast next 12 months (252 trading days)
# -------------------------------
n_future = 252
forecast, conf_int = model.predict(
    n_periods=n_future,
    return_conf_int=True
)

# Create future date index
future_dates = pd.bdate_range(
    start=close.index[-1] + pd.Timedelta(days=1),
    periods=n_future
)

forecast_df = pd.DataFrame(
    {
        "Forecast": forecast,
        "Lower CI": conf_int[:, 0],
        "Upper CI": conf_int[:, 1],
    },
    index=future_dates
)

print("Future forecast sample:")
print(forecast_df.head())

# -------------------------------
# Plot forecast with confidence intervals
# -------------------------------
plt.figure(figsize=(12, 6))

plt.plot(close, label="Historical Prices", color="black")
plt.plot(forecast_df["Forecast"], label="Future Forecast", color="blue")

plt.fill_between(
    forecast_df.index,
    forecast_df["Lower CI"],
    forecast_df["Upper CI"],
    color="blue",
    alpha=0.2,
    label="Confidence Interval"
)

plt.title("Tesla Stock Price Forecast (Next 12 Months)")
plt.xlabel("Date")
plt.ylabel("Price (USD)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
