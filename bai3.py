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

    feature_names = train_data.columns[:-1].tolist()

    model_original = LinearRegression()
    model_original.fit(X_train, y_train)
    y_pred_original = model_original.predict(X_test)

    correlation = np.abs(np.corrcoef(X_train.T))
    selected_columns = []
    for column in range(X_train.shape[1]):
        keep = True
        for previous in selected_columns:
            if correlation[column, previous] > 0.8:
                keep = False
                break
        if keep:
            selected_columns.append(column)

    removed_columns = [feature_names[i] for i in range(X_train.shape[1]) if i not in selected_columns]
    X_train_selected = X_train[:, selected_columns]
    X_test_selected = X_test[:, selected_columns]

    model_selected = LinearRegression()
    model_selected.fit(X_train_selected, y_train)
    y_pred_selected = model_selected.predict(X_test_selected)

    rmse_original = model_original.evaluate(y_test, y_pred_original)
    rmse_selected = model_selected.evaluate(y_test, y_pred_selected)

    print("Các cột đã loại:", removed_columns)
    print(f"RMSE trước xử lý (ha): {rmse_original:.4f}")
    print(f"RMSE sau xử lý (ha): {rmse_selected:.4f}")
