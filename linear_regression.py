import numpy as np


class LinearRegression:
    def __init__(self):
        self._W = None

    def fit(self, X, y):
        X = np.column_stack((np.ones(len(X)), X))
        self._W = np.linalg.lstsq(X, y, rcond=None)[0]
        return self

    def predict(self, X):
        X = np.column_stack((np.ones(len(X)), X))
        y_hat = X @ self._W
        return y_hat

    def evaluate(self, y, y_hat):
        rmse = np.sqrt(np.mean((y - y_hat) ** 2))
        return rmse
