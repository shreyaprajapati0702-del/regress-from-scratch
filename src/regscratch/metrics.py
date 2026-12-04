import numpy as np


def mse(y_true, y_pred):
    """Mean squared error."""
    d = np.asarray(y_true, float) - np.asarray(y_pred, float)
    return float(np.mean(d ** 2))


def rmse(y_true, y_pred):
    """Root mean squared error (same units as y)."""
    return float(np.sqrt(mse(y_true, y_pred)))


def mae(y_true, y_pred):
    """Mean absolute error (less sensitive to outliers than RMSE)."""
    d = np.asarray(y_true, float) - np.asarray(y_pred, float)
    return float(np.mean(np.abs(d)))


def r2(y_true, y_pred):
    """Coefficient of determination."""
    y_true = np.asarray(y_true, float)
    ss_res = np.sum((y_true - np.asarray(y_pred, float)) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1.0 - ss_res / ss_tot)
