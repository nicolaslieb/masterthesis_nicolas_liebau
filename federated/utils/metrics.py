"""Metrics utils"""

from typing import Dict
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calculate_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate regression metrics"""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    return {
        'mae': mae,
        'rmse': rmse,
        'r2': r2
    }


def aggregate_metrics(node_metrics: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """Aggregate node metrics"""
    avg_mae = np.mean([m['mae'] for m in node_metrics.values()])
    avg_rmse = np.mean([m['rmse'] for m in node_metrics.values()])
    avg_r2 = np.mean([m['r2'] for m in node_metrics.values()])
    
    return {
        'avg_mae': avg_mae,
        'avg_rmse': avg_rmse,
        'avg_r2': avg_r2
    }