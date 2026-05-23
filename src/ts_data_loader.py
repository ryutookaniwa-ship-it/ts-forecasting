"""
Time Series Data Loading and Sequential Preparation
Ensures no data leakage by processing in temporal order
"""
import pandas as pd
import numpy as np
from pathlib import Path
from src.ts_config import INPUT_DIR


def load_data():
    """
    Load train and test data from parquet files
    """
    train_path = INPUT_DIR / 'train.parquet'
    test_path = INPUT_DIR / 'test.parquet'
    
    if train_path.exists() and train_path.suffix == '.parquet':
        train = pd.read_parquet(train_path)
    else:
        # Fallback to CSV if available
        train = pd.read_csv(INPUT_DIR / 'train.csv')
    
    if test_path.exists() and test_path.suffix == '.parquet':
        test = pd.read_parquet(test_path)
    else:
        test = pd.read_csv(INPUT_DIR / 'test.csv')
    
    return train, test


def validate_sequential_order(df: pd.DataFrame) -> bool:
    """
    Verify that data is strictly in sequential order by ts_index
    Required to prevent data leakage
    """
    if 'ts_index' in df.columns:
        for group_cols in [['code', 'sub_code', 'sub_category', 'horizon'],
                          ['code'],
                          []]:
            if all(col in df.columns for col in group_cols) or len(group_cols) == 0:
                if len(group_cols) == 0:
                    is_sorted = df['ts_index'].is_monotonic_increasing
                else:
                    is_sorted = df.groupby(group_cols, sort=False)['ts_index'].apply(
                        lambda x: x.is_monotonic_increasing
                    ).all()
                if not is_sorted:
                    print(f"Warning: Data not in sequential order for groups {group_cols}")
                    return False
    return True


def prepare_features(train: pd.DataFrame, test: pd.DataFrame) -> tuple:
    """
    Basic feature preparation
    - Sort TRAIN by ts_index (required for TimeSeriesSplit)
    - Keep TEST in its original row order (prediction IDs must match submission)
    - Downcast float64 → float32 to halve memory usage
    """
    # Downcast ALL numeric columns to float32 so the DataFrame is homogeneous.
    # Homogeneous dtype means DataFrame.values later returns float32 (not float64),
    # which halves memory usage.  int32/int64 → float32 is lossless for small integers.
    for df in (train, test):
        num_cols = df.select_dtypes(include='number').columns
        if len(num_cols):
            df[num_cols] = df[num_cols].astype('float32')

    # Sort TRAIN only — test keeps original order so predictions align with 'id'
    if 'ts_index' in train.columns:
        train = train.sort_values('ts_index').reset_index(drop=True)

    # Identify group columns (code, sub_code, sub_category, horizon)
    group_cols = [col for col in ['code', 'sub_code', 'sub_category', 'horizon']
                  if col in train.columns]

    # Create composite ID if id column doesn't exist in test
    if 'id' not in test.columns and len(group_cols) > 0:
        test['id'] = (
            test[group_cols + ['ts_index']]
            .astype(str)
            .apply(lambda x: '__'.join(x), axis=1)
        )

    return train, test, group_cols


def get_data_info(train: pd.DataFrame) -> dict:
    """
    Get information about data structure
    """
    info = {
        'n_rows': len(train),
        'n_features': train.shape[1],
        'columns': list(train.columns),
        'target_col': next((c for c in ['y_target', 'target', 'y'] if c in train.columns), 'target'),
        'weight_col': 'weight' if 'weight' in train.columns else None,
        'has_ts_index': 'ts_index' in train.columns,
    }
    
    # Group statistics
    group_cols = [col for col in ['code', 'sub_code', 'sub_category', 'horizon'] 
                  if col in train.columns]
    if group_cols:
        info['n_groups'] = train[group_cols].drop_duplicates().shape[0]
        info['group_columns'] = group_cols
    
    return info
