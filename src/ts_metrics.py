"""
Custom Evaluation Metrics for Time Series Forecasting
Implements the weighted RMSE skill score as per competition requirements
"""
import numpy as np
import pandas as pd


def _clip01(x: float) -> float:
    """Clip value to [0, 1] range"""
    return float(np.minimum(np.maximum(x, 0.0), 1.0))


def weighted_rmse_score(y_target: np.ndarray, y_pred: np.ndarray, 
                       w: np.ndarray = None) -> float:
    """
    Calculate weighted RMSE skill score
    
    Formula:
    ratio = sum(w * (y_target - y_pred)^2) / sum(w * y_target^2)
    clipped = clip(ratio, 0, 1)
    score = sqrt(1 - clipped)
    
    Args:
        y_target: Target values
        y_pred: Predicted values
        w: Weights (default: uniform)
    
    Returns:
        Float score between 0 and 1
    """
    if w is None:
        w = np.ones_like(y_target, dtype=float)
    
    w = np.asarray(w, dtype=float)
    y_target = np.asarray(y_target, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    
    denom = np.sum(w * y_target ** 2)
    
    if denom == 0:
        return 0.0
    
    ratio = np.sum(w * (y_target - y_pred) ** 2) / denom
    clipped = _clip01(ratio)
    val = 1.0 - clipped
    
    return float(np.sqrt(val))


def rmse(y_target: np.ndarray, y_pred: np.ndarray) -> float:
    """Standard RMSE"""
    return float(np.sqrt(np.mean((y_target - y_pred) ** 2)))


def mae(y_target: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error"""
    return float(np.mean(np.abs(y_target - y_pred)))


def mape(y_target: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error"""
    mask = y_target != 0
    if mask.sum() == 0:
        return 0.0
    return float(np.mean(np.abs((y_target[mask] - y_pred[mask]) / y_target[mask])))


def evaluate_by_group(y_target: pd.Series, y_pred: pd.Series, 
                     group_df: pd.DataFrame, group_cols: list) -> dict:
    """
    Evaluate predictions by group (code, sub_code, sub_category, horizon)
    """
    if len(group_cols) == 0:
        return {
            'overall': weighted_rmse_score(y_target.values, y_pred.values)
        }
    
    results = {}
    
    for group, indices in group_df.groupby(group_cols, sort=False).groups.items():
        y_t = y_target.iloc[indices].values
        y_p = y_pred.iloc[indices].values
        score = weighted_rmse_score(y_t, y_p)
        
        if not isinstance(group, tuple):
            group = (group,)
        group_name = '__'.join(str(g) for g in group)
        
        results[group_name] = {
            'score': score,
            'n_samples': len(indices),
            'rmse': rmse(y_t, y_p),
        }
    
    # Overall score
    results['overall'] = {
        'score': weighted_rmse_score(y_target.values, y_pred.values),
        'n_samples': len(y_target),
        'rmse': rmse(y_target.values, y_pred.values),
    }
    
    return results
