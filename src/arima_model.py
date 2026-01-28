import pandas as pd
import pmdarima as pm
from sklearn.metrics import mean_absolute_error, mean_squared_error
from math import sqrt

def load_data():
    train = pd.read_csv("data/processed/train.csv", parse_dates=["Date"])
    test = pd.read_csv("data/processed/test.csv", parse_dates=["Date"])

    train.set_index("Date", inplace=True)
    test.set_index("Date", inplace=True)

    print(f"Train shape: {train.shape}")
    print(f"Test shape: {test.shape}")
    print(f"Test index unique? {test.index.is_unique}")
    print(f"Test index duplicated? {test.index.duplicated().sum()}")

    return train, test

def train_auto_arima(train):
    print("Training ARIMA with auto_arima to find best params...")
    model = pm.auto_arima(
        train['Close'],
        seasonal=False,  # Set True if you want to model seasonality
        stepwise=True,
        suppress_warnings=True,
        error_action='ignore',
        max_p=5, max_q=5, max_d=2
    )
    print(f"Best ARIMA order: {model.order}")
    return model

def forecast_auto_arima(model, test):
    n_periods = len(test)
    print(f"Forecasting {n_periods} periods ahead...")
    forecast = model.predict(n_periods=n_periods)

    print(f"Forecast length: {len(forecast)}")
    print(f"Test length: {len(test)}")
    print(f"First 5 forecast values:\n{forecast.head()}")
    print(f"First 5 actual test values:\n{test['Close'].head()}")

    # Convert forecast to numpy array to avoid index mismatch
    forecast_values = forecast.values if hasattr(forecast, "values") else forecast

    forecast_df = pd.DataFrame({
        "Date": test.index,
        "Close": test["Close"],
        "Forecast": forecast_values
    })

    return forecast_df



def evaluate_forecast(forecast_df):
    # Drop rows with missing values in Close or Forecast
    forecast_df = forecast_df.dropna(subset=["Close", "Forecast"])

    if forecast_df.empty:
        raise ValueError("No data available after dropping NaNs for evaluation.")

    y_true = forecast_df["Close"].values
    y_pred = forecast_df["Forecast"].values

    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = sqrt(mse)

    print(f"Evaluation Metrics:\n MAE: {mae:.4f}\n RMSE: {rmse:.4f}")

    return {"MAE": mae, "RMSE": rmse}

if __name__ == "__main__":
    train, test = load_data()
    model = train_auto_arima(train)
    forecast_df = forecast_auto_arima(model, test)
    print("Forecast sample:")
    print(forecast_df.head())
    metrics = evaluate_forecast(forecast_df)
