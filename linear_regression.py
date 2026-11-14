import numpy as np


class LinearRegression:
    """Hồi quy OLS; X gồm cột 1 để biểu diễn hệ số chặn."""

    def __init__(self):
        self._W = None

    def fit(self, X, y):
        cov = X.T @ X

        if np.linalg.matrix_rank(X) == X.shape[1]:
            inv_cov = np.linalg.inv(cov)
            self._W = inv_cov @ X.T @ y
        else:
            self._W = np.linalg.pinv(X, rcond=1e-12) @ y

        return self

    def predict(self, X):
        return X @ self._W

    def evaluate(self, y, y_hat):
        errors = y - y_hat
        mae = np.mean(np.abs(errors))
        mse = np.mean(errors ** 2)
        rmse = np.sqrt(mse)

        ss_res = np.sum(errors ** 2)
        ss_total = np.sum((y - np.mean(y)) ** 2)
        r2 = 1 - ss_res / ss_total

        return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}

