import numpy as np
import pandas as pd
from linear_regression import LinearRegression
from sklearn.linear_model import LinearRegression as SklearnLinearRegression
from sklearn.metrics import mean_squared_error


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


def preprocess_data(data):
    data["month"] = data["month"].map(convert_month)
    data["day"] = data["day"].map(convert_day)
    return data


if __name__ == "__main__":
    data = pd.read_csv("forestfires.csv")
    data = preprocess_data(data)
    data = data.sample(frac=1, random_state=42, ignore_index=True)

    train_data = data.iloc[:414]
    test_data = data.iloc[414:]
    X_train, y_train = organize_data(train_data)
    X_test, y_test = organize_data(test_data)

    model_numpy = LinearRegression()
    model_numpy.fit(X_train, y_train)
    y_pred_numpy = model_numpy.predict(X_test)

    model_sklearn = SklearnLinearRegression()
    model_sklearn.fit(X_train, y_train)
    y_pred_sklearn = model_sklearn.predict(X_test)

    rmse_numpy = model_numpy.evaluate(y_test, y_pred_numpy)
    rmse_sklearn = np.sqrt(mean_squared_error(y_test, y_pred_sklearn))

    print(f"RMSE NumPy (ha): {rmse_numpy:.4f}")
    print(f"RMSE Scikit-learn (ha): {rmse_sklearn:.4f}")
    print(f"Chênh lệch RMSE (ha): {abs(rmse_numpy - rmse_sklearn):.8f}")
