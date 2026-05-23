"""
Sequential Feature Engineering for Time Series
All features are computed in rolling/lagged manner to prevent look-ahead bias
"""
import pandas as pd
import numpy as np
from src.ts_config import ROLLING_WINDOWS, DIFF_LAGS


def create_lag_features(df: pd.DataFrame, target_col: str = 'target',
                       group_cols: list = None, max_lag: int = 10) -> pd.DataFrame:
    """
    Create lagged features by group
    
    For each group and each timestep t:
    - lag_1: value at t-1
    - lag_2: value at t-2
    - ... up to max_lag
    """
    df = df.copy()
    
    if group_cols is None:
        group_cols = []
    
    feature_cols = []
    
    if len(group_cols) > 0:
        for lag in range(1, max_lag + 1):
            col_name = f'{target_col}_lag_{lag}'
            df[col_name] = df.groupby(group_cols, sort=False)[target_col].shift(lag)
            feature_cols.append(col_name)
    else:
        for lag in range(1, max_lag + 1):
            col_name = f'{target_col}_lag_{lag}'
            df[col_name] = df[target_col].shift(lag)
            feature_cols.append(col_name)
    
    return df, feature_cols


def create_rolling_features(df: pd.DataFrame, target_col: str = 'target',
                           group_cols: list = None, 
                           windows: list = None) -> pd.DataFrame:
    """
    Create rolling window statistics
    Prevents look-ahead bias by using shift
    """
    df = df.copy()
    
    if windows is None:
        windows = ROLLING_WINDOWS
    
    if group_cols is None:
        group_cols = []
    
    feature_cols = []
    
    for window in windows:
        for stat in ['mean', 'std', 'min', 'max']:
            col_name = f'{target_col}_roll_{window}_{stat}'
            
            if len(group_cols) > 0:
                if stat == 'mean':
                    df[col_name] = df.groupby(group_cols, sort=False)[target_col].shift(1).rolling(
                        window=window, min_periods=1).mean()
                elif stat == 'std':
                    df[col_name] = df.groupby(group_cols, sort=False)[target_col].shift(1).rolling(
                        window=window, min_periods=1).std()
                elif stat == 'min':
                    df[col_name] = df.groupby(group_cols, sort=False)[target_col].shift(1).rolling(
                        window=window, min_periods=1).min()
                elif stat == 'max':
                    df[col_name] = df.groupby(group_cols, sort=False)[target_col].shift(1).rolling(
                        window=window, min_periods=1).max()
            else:
                shifted = df[target_col].shift(1)
                if stat == 'mean':
                    df[col_name] = shifted.rolling(window=window, min_periods=1).mean()
                elif stat == 'std':
                    df[col_name] = shifted.rolling(window=window, min_periods=1).std()
                elif stat == 'min':
                    df[col_name] = shifted.rolling(window=window, min_periods=1).min()
                elif stat == 'max':
                    df[col_name] = shifted.rolling(window=window, min_periods=1).max()
            
            feature_cols.append(col_name)
    
    return df, feature_cols


def create_diff_features(df: pd.DataFrame, target_col: str = 'target',
                        group_cols: list = None,
                        lags: list = None) -> pd.DataFrame:
    """
    Create difference/momentum features.

    LEAKAGE FIX: diff(lag) = target[t] - target[t-lag] which includes the
    current target value target[t].  We must first shift by 1 so only past
    values enter: (target[t-1]) - (target[t-1-lag]).
    """
    df = df.copy()

    if lags is None:
        lags = DIFF_LAGS

    if group_cols is None:
        group_cols = []

    feature_cols = []

    for lag in lags:
        col_name = f'{target_col}_diff_{lag}'

        if len(group_cols) > 0:
            df[col_name] = (
                df.groupby(group_cols, sort=False)[target_col].shift(1)
                - df.groupby(group_cols, sort=False)[target_col].shift(1 + lag)
            )
        else:
            df[col_name] = df[target_col].shift(1) - df[target_col].shift(1 + lag)

        feature_cols.append(col_name)

    return df, feature_cols


def create_crosssectional_features(
    df: pd.DataFrame,
    feat_cols: list,
    ts_col: str = 'ts_index',
) -> tuple:
    """
    A-1: Cross-sectional z-score normalisation.

    For each ts_index snapshot, compute
        z = (x - mean_x_at_t) / std_x_at_t
    for each feature in feat_cols.

    Leakage-free: statistics are computed purely within each ts_index
    group (a single cross-section at time t), so no future information
    is used.

    Returns
    -------
    df        : DataFrame with new columns appended  (suffix ``_cs``)
    new_cols  : list of new column names
    """
    df = df.copy()
    new_cols = []

    for col in feat_cols:
        out_col = f'{col}_cs'
        grp = df.groupby(ts_col, sort=False)[col]
        mu  = grp.transform('mean')
        sig = grp.transform('std')
        # where std == 0 the whole cross-section is constant → z = 0
        df[out_col] = np.where(sig == 0, 0.0, (df[col] - mu) / sig)
        new_cols.append(out_col)

    return df, new_cols


def engineer_features(df: pd.DataFrame, target_col: str = 'target',
                     group_cols: list = None) -> tuple:
    """
    Main feature engineering pipeline
    Process all features while respecting temporal order
    """
    if group_cols is None:
        group_cols = []
    
    df = df.copy()
    all_features = []
    
    # Lag features
    df, lag_feats = create_lag_features(df, target_col, group_cols, max_lag=10)
    all_features.extend(lag_feats)
    
    # Rolling features
    df, roll_feats = create_rolling_features(df, target_col, group_cols)
    all_features.extend(roll_feats)
    
    # Difference features
    df, diff_feats = create_diff_features(df, target_col, group_cols)
    all_features.extend(diff_feats)
    
    # Fill NaN (initial rows) with 0
    df = df.fillna(0)
    
    return df, all_features
