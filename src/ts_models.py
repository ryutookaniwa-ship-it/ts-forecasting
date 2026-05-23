"""
Time Series Models - LightGBM and XGBoost for Regression with Sequential Validation
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit
from src.ts_metrics import weighted_rmse_score, rmse


# Model hyperparameters — tuned for large datasets (5M+ rows)
LGB_PARAMS = {
    'objective': 'regression',
    'metric': 'rmse',
    'max_depth': 6,
    'num_leaves': 63,
    'learning_rate': 0.1,
    'n_estimators': 300,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_samples': 200,   # large value → fewer leaf candidates → faster
    'random_state': 42,
    'verbose': -1,
    'n_jobs': -1,
}

XGB_PARAMS = {
    'objective': 'reg:squarederror',
    'max_depth': 6,
    'learning_rate': 0.1,
    'n_estimators': 300,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_weight': 200,    # same rationale as min_child_samples above
    'random_state': 42,
    'verbosity': 0,
    'tree_method': 'hist',      # histogram method — much faster for large data
    'n_jobs': -1,
}


def train_lightgbm(X_train: pd.DataFrame, y_train: np.ndarray,
                   X_val: pd.DataFrame = None, y_val: np.ndarray = None,
                   sample_weight: np.ndarray = None,
                   eval_weight: np.ndarray = None) -> lgb.LGBMRegressor:
    """Train LightGBM regressor with optional sample weights.

    eval_weight: if provided, early-stopping is evaluated on the same
    weight scale as training (prevents premature stopping).
    """
    model = lgb.LGBMRegressor(**LGB_PARAMS)

    if X_val is not None and y_val is not None:
        fit_kwargs = dict(
            sample_weight=sample_weight,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(period=0)],
        )
        if eval_weight is not None:
            fit_kwargs['eval_sample_weight'] = [eval_weight]
        model.fit(X_train, y_train, **fit_kwargs)
    else:
        model.fit(X_train, y_train, sample_weight=sample_weight)

    return model


def train_xgboost(X_train: pd.DataFrame, y_train: np.ndarray,
                  X_val: pd.DataFrame = None, y_val: np.ndarray = None,
                  sample_weight: np.ndarray = None) -> xgb.XGBRegressor:
    """Train XGBoost regressor with optional sample weights."""
    model = xgb.XGBRegressor(**XGB_PARAMS)

    if X_val is not None and y_val is not None:
        model.fit(
            X_train, y_train,
            sample_weight=sample_weight,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
    else:
        model.fit(X_train, y_train, sample_weight=sample_weight, verbose=False)

    return model


def cv_score(X: pd.DataFrame, y: np.ndarray, group_col: str = None,
             n_splits: int = 5, gap: int = 0,
             weights: np.ndarray = None) -> tuple:
    """
    Time Series Cross Validation with sequential split
    + Feature Importance Analysis

    Args:
        gap: Number of rows to exclude between train end and val start.
             Set to (max_horizon * avg_rows_per_ts_index) to prevent
             look-ahead bias from multi-horizon targets.
        weights: Sample weights for weighted_rmse_score evaluation.

    Returns: (mean_score, scores_per_fold, feature_importances)
    """
    tscv = TimeSeriesSplit(n_splits=n_splits, gap=gap)
    scores = []
    all_feature_importances = []

    print(f"\n=== Time Series Cross-Validation Details (gap={gap}) ===")

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        X_tr = X.iloc[train_idx]
        y_tr = y[train_idx]
        X_val = X.iloc[val_idx]
        y_val = y[val_idx]
        w_val = weights[val_idx] if weights is not None else None

        train_start, train_end = train_idx.min(), train_idx.max()
        val_start, val_end = val_idx.min(), val_idx.max()
        actual_gap = val_start - train_end - 1
        print(f"\nFold {fold+1}/{n_splits}:")
        print(f"  Train rows: {train_start} to {train_end} ({len(train_idx):,})")
        print(f"  Val rows:   {val_start} to {val_end} ({len(val_idx):,})")
        print(f"  Actual row-gap: {actual_gap}  (requested gap={gap})")

        lgbm = train_lightgbm(X_tr, y_tr, X_val, y_val)
        pred_lgbm = lgbm.predict(X_val)

        xgbm = train_xgboost(X_tr, y_tr, X_val, y_val)
        pred_xgbm = xgbm.predict(X_val)

        imp_lgbm = np.array(lgbm.feature_importances_)
        imp_xgbm = np.array(xgbm.feature_importances_)
        if imp_lgbm.sum() > 0:
            imp_lgbm = imp_lgbm / imp_lgbm.sum()
        if imp_xgbm.sum() > 0:
            imp_xgbm = imp_xgbm / imp_xgbm.sum()
        avg_importance = (imp_lgbm + imp_xgbm) / 2.0
        all_feature_importances.append(avg_importance)

        pred_ens = (pred_lgbm + pred_xgbm) / 2.0

        score = weighted_rmse_score(y_val, pred_ens, w=w_val)
        scores.append(score)

        print(f"  Score (weighted RMSE skill) = {score:.4f}"
              f"  RMSE = {np.sqrt(np.mean((y_val - pred_ens)**2)):.4f}")

        top_features_idx = np.argsort(avg_importance)[-5:][::-1]
        for rank, idx in enumerate(top_features_idx, 1):
            print(f"    #{rank} {X_tr.columns[idx]}: {avg_importance[idx]:.4f}")

    mean_score = np.mean(scores)
    avg_importances = np.mean(all_feature_importances, axis=0)

    return mean_score, scores, dict(zip(X.columns, avg_importances))


def train_and_predict(X_train: pd.DataFrame, y_train: np.ndarray,
                      X_test: pd.DataFrame,
                      sample_weight: np.ndarray = None) -> np.ndarray:
    """Train final models on full training data and predict on test."""
    lgbm = train_lightgbm(X_train, y_train, sample_weight=sample_weight)
    pred_lgbm = lgbm.predict(X_test)

    xgbm = train_xgboost(X_train, y_train, sample_weight=sample_weight)
    pred_xgbm = xgbm.predict(X_test)

    return (pred_lgbm + pred_xgbm) / 2.0
