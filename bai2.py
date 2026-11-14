import numpy as np
import pandas as pd
from linear_regression import LinearRegression


def organize_data(data):
    X = np.array(data.iloc[:, :-1], dtype=float)
    y = np.array(data.iloc[:, -1], dtype=float)
    return X, y


def convert_month(month):
    months = {
        "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
        "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12
    }
    return months[month]


def convert_day(day):
    days = {
        "sun": 1, "mon": 2, "tue": 3, "wed": 4,
        "thu": 5, "fri": 6, "sat": 7
    }
    return days[day]


def preprocess_data(data, standardize=False):
    data["month"] = data["month"].map(convert_month)
    data["day"] = data["day"].map(convert_day)
    if standardize:
        weather_columns = ["FFMC", "DMC", "DC", "ISI", "temp", "RH", "wind", "rain"]
        for column in weather_columns:
            data[column] = (data[column] - data[column].mean()) / data[column].std()
    return data


if __name__ == "__main__":
    data = pd.read_csv("forestfires.csv")
    original_data = preprocess_data(data.copy())
    scaled_data = preprocess_data(data.copy(), standardize=True)
    original_data = original_data.sample(frac=1, random_state=42, ignore_index=True)
    scaled_data = scaled_data.sample(frac=1, random_state=42, ignore_index=True)

    X_train, y_train = organize_data(original_data.iloc[:414])
    X_test, y_test = organize_data(original_data.iloc[414:])
    X_train_scaled, y_train_scaled = organize_data(scaled_data.iloc[:414])
    X_test_scaled, y_test_scaled = organize_data(scaled_data.iloc[414:])

    model_original = LinearRegression()
    model_original.fit(X_train, y_train)
    y_pred_original = model_original.predict(X_test)

    model_scaled = LinearRegression()
    model_scaled.fit(X_train_scaled, y_train_scaled)
    y_pred_scaled = model_scaled.predict(X_test_scaled)

    rmse_original = model_original.evaluate(y_test, y_pred_original)
    rmse_scaled = model_scaled.evaluate(y_test_scaled, y_pred_scaled)

    print(f"RMSE dữ liệu gốc (ha): {rmse_original:.4f}")
    print(f"RMSE dữ liệu chuẩn hóa (ha): {rmse_scaled:.4f}")
