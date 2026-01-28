import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from math import sqrt


def create_sequences(data, seq_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i + seq_length])
        y.append(data[i + seq_length])
    return np.array(X), np.array(y)


def train_lstm(train, seq_length=60, epochs=20, batch_size=32):
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_train = scaler.fit_transform(train)

    X_train, y_train = create_sequences(scaled_train, seq_length)
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))

    model = Sequential([
        Input(shape=(seq_length, 1)),
        LSTM(50, return_sequences=True),
        LSTM(50),
        Dense(1)
    ])

    model.compile(optimizer='adam', loss='mean_squared_error')
    model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=2)

    return model, scaler


def forecast_lstm(model, scaler, train, test, test_df, seq_length=60):
    combined = np.vstack((train, test))
    scaled_combined = scaler.transform(combined)

    X_test = []
    for i in range(len(train), len(combined)):
        X_test.append(scaled_combined[i - seq_length:i])

    X_test = np.array(X_test)
    X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

    predictions = model.predict(X_test)
    predictions = scaler.inverse_transform(predictions)

    forecast_df = pd.DataFrame({
        "Date": test_df.index[:len(predictions)],
        "Close": test_df["Close"].values[:len(predictions)],
        "Forecast": predictions.flatten()
    })

    return forecast_df


def evaluate_forecast(forecast_df):
    forecast_df = forecast_df.dropna()

    y_true = forecast_df["Close"].values
    y_pred = forecast_df["Forecast"].values

    mae = mean_absolute_error(y_true, y_pred)
    rmse = sqrt(mean_squared_error(y_true, y_pred))

    print(f"\nEvaluation Metrics:")
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")

    return {"MAE": mae, "RMSE": rmse}


if __name__ == "__main__":
    train_df = pd.read_csv("data/processed/train.csv", parse_dates=["Date"], index_col="Date")
    test_df = pd.read_csv("data/processed/test.csv", parse_dates=["Date"], index_col="Date")

    train = train_df["Close"].values.reshape(-1, 1)
    test = test_df["Close"].values.reshape(-1, 1)

    lstm_model, scaler = train_lstm(train)

    forecast_df = forecast_lstm(
        lstm_model,
        scaler,
        train,
        test,
        test_df
    )

    print("\nLSTM Forecast sample:")
    print(forecast_df.head())

    metrics = evaluate_forecast(forecast_df)
