import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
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

def train_arima(train):
    print("Training ARIMA model. This might take a moment...")
    model = ARIMA(train['Close'], order=(0,1,0))
    fitted_model = model.fit()
    print(fitted_model.summary())
    return fitted_model

def forecast_arima(fitted_model, test):
    n_periods = len(test)
    print(f"Forecasting {n_periods} periods ahead...")
    forecast = fitted_model.forecast(steps=n_periods)
    test_reset = test.reset_index()

    forecast_df = pd.DataFrame({
        "Date": test_reset["Date"],
        "Close": test_reset["Close"],
        "Forecast": forecast.values
    })

    return forecast_df

def evaluate_forecast(forecast_df):
    # Drop rows with NaN values in Close or Forecast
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

    print(f"Train set length: {len(train)}")
    print(f"Test set length: {len(test)}")

    model = train_arima(train)

    forecast_df = forecast_arima(model, test)

    print("Forecast sample:")
    print(forecast_df.head())

    metrics = evaluate_forecast(forecast_df)
