"""Metrics module.

Provides RMSE, MAE, and ME evaluation metrics."""

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error


def evaluate_interpolation(true_values, predicted_values):
    """Evaluate interpolation results.

    Computes RMSE, MAE, and ME (Mean Error).

    Args:
        true_values (array-like): Ground truth values.
        predicted_values (array-like): Predicted values.

    Returns:
        dict: Dictionary with 'RMSE', 'MAE', and 'ME'.
    """
    mask = ~(np.isnan(true_values) | np.isnan(predicted_values) |
             np.isinf(true_values) | np.isinf(predicted_values))
    y = np.asarray(true_values)[mask]
    yhat = np.asarray(predicted_values)[mask]
    if len(y) == 0:
        return {'RMSE': np.inf, 'MAE': np.inf, 'ME': np.nan}
    rmse = np.sqrt(mean_squared_error(y, yhat))
    mae = mean_absolute_error(y, yhat)
    me = float(np.mean(yhat - y))  # Positive means overestimation, negative underestimation
    return {'RMSE': rmse, 'MAE': mae, 'ME': me}
