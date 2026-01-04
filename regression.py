import numpy as np

def calculate_ols(X, Y):
    x_mean = np.mean(X)
    y_mean = np.mean(Y)
    b1 = np.sum((Y - y_mean) * (X - x_mean)) / np.sum((X - x_mean) ** 2)
    b0 = y_mean - b1 * x_mean
    y_pred = b0 + b1 * X
    return b0, b1, y_pred
