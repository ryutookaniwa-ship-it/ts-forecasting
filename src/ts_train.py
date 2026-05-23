"""
Time Series Forecasting - Main Training and Prediction Pipeline
Ensures sequential processing to prevent data leakage
"""
import pandas as pd
import numpy as np
import logging
from datetime import datetime
from pathlib import Path

from src.ts_config import (
    INPUT_DIR, SUBMISSIONS_DIR, LOGS_DIR, RANDOM_STATE, 
    TARGET_SCORE, N_CV_SPLITS
)
from src.ts_data_loader import (
    load_data, validate_sequential_order, prepare_features, get_data_info
)
from src.ts_features import engineer_features
from src.ts_models import cv_score, train_and_predict, train_lightgbm, train_xgboost
from src.ts_metrics import weighted_rmse_score, evaluate_by_group


def setup_logging():
    """Setup logging to file and console"""
    log_dir = LOGS_DIR
    log_dir.mkdir(parents=True, exist_ok=True)
    
    log_file = log_dir / f"ts_train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    logger = logging.getLogger('ts_forecasting')
    logger.setLevel(logging.INFO)
    
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    
    fh = logging.FileHandler(log_file, encoding='utf-8')
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    
    return logger


def main():
    """Main pipeline"""
    logger = setup_logging()
    
    logger.info("=" * 70)
    logger.info("  Time Series Forecasting Pipeline")
    logger.info("=" * 70)
    
    # ===== 1. Load Data =====
    logger.info("\n[1] Loading data...")
    try:
        train, test = load_data()
        logger.info(f"  Train shape: {train.shape}")
        logger.info(f"  Test shape: {test.shape}")
    except Exception as e:
        logger.error(f"Failed to load data: {e}")
        return False
    
    # ===== 2. Validate Sequential Order =====
    logger.info("\n[2] Validating sequential order (no data leakage)...")
    if not validate_sequential_order(train):
        logger.warning("  Data may not be properly sorted - ensure ts_index is monotonic")
    else:
        logger.info("  ✓ Data is in proper sequential order")
    
    # ===== 3. Prepare Features =====
    logger.info("\n[3] Preparing features...")
    train, test, group_cols = prepare_features(train, test)
    info = get_data_info(train)
    
    logger.info(f"  Rows: {info['n_rows']}")
    logger.info(f"  Features: {info['n_features']}")
    logger.info(f"  Group columns: {group_cols if group_cols else 'None'}")
    if 'n_groups' in info:
        logger.info(f"  Number of groups: {info['n_groups']}")
    
    target_col = info['target_col']
    logger.info(f"  Target column: {target_col}")

    weight_col = info.get('weight_col')

    # ===== 3b. Add group-level weight feature (no leakage: derived from train only) =====
    # This is the key signal: high-weight groups have y_target ≈ 0.
    # Since weight is absent from test data, we encode it as a per-group statistic
    # derived from training data and joined via group keys.
    if weight_col and group_cols and weight_col in train.columns:
        grp_w = (
            train.groupby(group_cols)[weight_col]
            .mean()
            .apply(np.log1p)          # log-scale for numerical stability
            .rename('grp_w_log_mean')
            .reset_index()
        )
        train = train.merge(grp_w, on=group_cols, how='left')
        test  = test.merge(grp_w,  on=group_cols, how='left')
        # Fill test groups absent from training with median
        fill_val = float(train['grp_w_log_mean'].median())
        test['grp_w_log_mean'] = test['grp_w_log_mean'].fillna(fill_val)
        logger.info(f"  Added feature: grp_w_log_mean (range "
                    f"{train['grp_w_log_mean'].min():.2f} – "
                    f"{train['grp_w_log_mean'].max():.2f})")

    # ===== 4. Feature Selection =====
    logger.info("\n[4] Feature Selection (leakage-free)...")

    # Exclude: target, weight, id, ts_index (raw time index must not be a feature)
    excluded_cols = {target_col, 'id', 'ts_index'}
    if weight_col:
        excluded_cols.add(weight_col)

    available_features = [c for c in train.columns if c not in excluded_cols]

    logger.info(f"  Excluded: {sorted(excluded_cols)}")
    logger.info(f"  Available features: {len(available_features)}")

    import gc

    # train is already sorted by ts_index inside prepare_features

    # ===== 5. Prepare Data for Training =====
    logger.info("\n[5] Preparing training data...")

    feature_names = available_features  # final list (strings)
    test_features = [c for c in feature_names if c in test.columns]

    # ---- Categorical encoding ----
    # Build label maps from train, apply to both train and test.
    # Encoding produces float32 values so the final array is homogeneous.
    label_maps = {}
    cat_cols = [c for c in feature_names
                if not pd.api.types.is_numeric_dtype(train[c])]
    for col in cat_cols:
        uniq = train[col].astype(str).unique()
        label_maps[col] = {v: np.float32(i) for i, v in enumerate(sorted(uniq))}
        logger.info(f"  Encoded categorical: {col} ({len(label_maps[col])} values)")

    # ---- Compute NaN fill values (train only, to prevent leakage) ----
    fill_values = {}
    for col in feature_names:
        if col in train.columns and train[col].isnull().any():
            fill_values[col] = float(train[col].mean())

    # ---- Extract targets, weights, ts metadata BEFORE converting to numpy ----
    y_train = train[target_col].astype(np.float32).values
    weights_raw = train[weight_col].values if weight_col and weight_col in train.columns else None
    ts_vals  = train['ts_index'].values.astype(np.float32) if 'ts_index' in train.columns else None
    max_horizon = int(train['horizon'].max()) if 'horizon' in train.columns else 1

    # ---- Save test IDs BEFORE deleting test DataFrame ----
    if 'id' in test.columns:
        test_ids_saved = test['id'].values
    else:
        test_ids_saved = np.array([f"id_{i}" for i in range(len(test))])

    # ---- Convert DataFrames → numpy float32 (column-by-column to avoid float64 peak) ----
    # This is the most memory-efficient conversion: one column at a time.
    logger.info(f"  Converting {len(feature_names)} features to float32 numpy...")
    n_train = len(train)
    n_test  = len(test)
    X_train_np = np.empty((n_train, len(feature_names)), dtype=np.float32)
    X_test_np  = np.empty((n_test,  len(test_features)), dtype=np.float32)

    for i, col in enumerate(feature_names):
        # Train column
        if col in label_maps:
            col_data = train[col].astype(str).map(label_maps[col]).values.astype(np.float32)
        else:
            col_data = train[col].values.astype(np.float32)
        if col in fill_values:
            col_data = np.where(np.isnan(col_data), np.float32(fill_values[col]), col_data)
        X_train_np[:, i] = col_data

        # Test column (same index if in test_features)
        if i < len(test_features) and test_features[i] == col and col in test.columns:
            if col in label_maps:
                t_data = test[col].astype(str).map(label_maps[col]).fillna(-1).values.astype(np.float32)
            else:
                t_data = test[col].values.astype(np.float32)
            if col in fill_values:
                t_data = np.where(np.isnan(t_data), np.float32(fill_values[col]), t_data)
            X_test_np[:, i] = t_data

    # Free all DataFrames now that we have numpy arrays
    del train, test
    gc.collect()
    logger.info(f"  Training numpy: {X_train_np.shape}, Test numpy: {X_test_np.shape}")

    # ---- Remove rows where y_target is NaN ----
    valid_idx = ~np.isnan(y_train)
    if not valid_idx.all():
        logger.warning(f"  Removing {(~valid_idx).sum()} rows where y_target is NaN")
        X_train_np    = X_train_np[valid_idx]
        y_train       = y_train[valid_idx]
        if weights_raw is not None:
            weights_raw = weights_raw[valid_idx]
        if ts_vals is not None:
            ts_vals = ts_vals[valid_idx]

    # ---- No sample weights for training ----
    # Any non-uniform weight scheme biases the model's root prediction toward the
    # weighted mean of y, which can be catastrophic for the Kaggle raw-weight metric.
    # Unweighted training forces the model to predict near-zero for the majority of
    # samples (77% have |y| < 1), which is also near-zero for the high-weight samples.
    # The grp_w_log_mean feature already encodes the weight structure as a signal.
    if weights_raw is not None:
        w_raw_max = float(weights_raw.max())
        logger.info(f"  Sample weights: NOT used for training (raw max={w_raw_max:.2e})")
        logger.info("  Reason: any constant bias hurts Kaggle raw-weight metric; "
                    "grp_w_log_mean feature already encodes weight info")
    weights_train = None  # unweighted training

    logger.info(f"  Training data: {X_train_np.shape}  |  Test data: {X_test_np.shape}")

    # ===== 6. Cross-Validation =====
    logger.info("\n[6] Cross-Validation (temporal hold-out with gap)...")

    # ---- Time-series hold-out split ----
    if ts_vals is not None:
        unique_ts    = np.unique(ts_vals)
        cutoff_idx   = int(len(unique_ts) * 0.80)
        val_start_ts = unique_ts[cutoff_idx] + max_horizon
        train_mask   = ts_vals < unique_ts[cutoff_idx]
        val_mask     = ts_vals >= val_start_ts
        logger.info(f"  Train ts_index: {unique_ts[0]:.0f} – {unique_ts[cutoff_idx-1]:.0f}")
        logger.info(f"  Gap: {max_horizon} ts_index units (= max horizon)")
        logger.info(f"  Val ts_index:   {val_start_ts:.0f} – {unique_ts[-1]:.0f}")
    else:
        cutoff     = int(len(X_train_np) * 0.80)
        train_mask = np.zeros(len(X_train_np), bool); train_mask[:cutoff] = True
        val_mask   = ~train_mask
        logger.info("  No ts_index; using row-based 80/20 split")

    # Temporarily free X_test_np to make room for CV copies
    X_test_np_saved = X_test_np
    del X_test_np
    gc.collect()

    X_cv_tr = X_train_np[train_mask];  y_cv_tr = y_train[train_mask]
    X_cv_va = X_train_np[val_mask];    y_cv_va = y_train[val_mask]
    w_cv_tr = weights_train[train_mask] if weights_train is not None else None
    w_cv_va = weights_train[val_mask]   if weights_train is not None else None
    # Raw weights for Kaggle-equivalent evaluation
    w_cv_va_raw = weights_raw[val_mask].astype(np.float64) if weights_raw is not None else None
    # Keep X_train_np for final training (don't delete yet)

    logger.info(f"  CV-train rows: {len(X_cv_tr):,}  |  CV-val rows: {len(X_cv_va):,}")

    # CV: LightGBM only (saves memory vs LightGBM + XGBoost)
    # Pass eval_weight so early-stopping uses the same sqrt-weight metric as training
    lgbm_cv = train_lightgbm(X_cv_tr, y_cv_tr, X_cv_va, y_cv_va,
                              sample_weight=w_cv_tr, eval_weight=w_cv_va)
    pred_cv = lgbm_cv.predict(X_cv_va)

    cv_score_val      = weighted_rmse_score(y_cv_va, pred_cv, w=w_cv_va)
    cv_score_val_raw  = weighted_rmse_score(y_cv_va, pred_cv, w=w_cv_va_raw)

    # Compute optimal linear scaling alpha from val set (Kaggle raw weights).
    # The model is positively correlated with y under raw weights, but the
    # prediction amplitude is orders of magnitude too large.
    # alpha* = Σw*y*ŷ / Σw*ŷ²  minimises the raw-weight ratio.
    alpha_opt = 1.0
    if w_cv_va_raw is not None:
        pred_cv_f64 = pred_cv.astype(np.float64)
        y_cv_va_f64 = y_cv_va.astype(np.float64)
        corr_num = float(np.sum(w_cv_va_raw * y_cv_va_f64 * pred_cv_f64))
        pred_var = float(np.sum(w_cv_va_raw * pred_cv_f64**2))
        if pred_var > 0 and corr_num > 0:
            alpha_opt = corr_num / pred_var
            pred_scaled = alpha_opt * pred_cv_f64
            cv_score_scaled = weighted_rmse_score(y_cv_va_f64, pred_scaled, w=w_cv_va_raw)
        else:
            cv_score_scaled = 0.0

    logger.info(f"\n  Hold-out CV Score (no weight proxy):              {cv_score_val:.4f}")
    logger.info(f"  Hold-out CV Score (RAW weights = Kaggle metric  ): {cv_score_val_raw:.4f}")
    logger.info(f"  Optimal scale alpha (from val): {alpha_opt:.4e}")
    logger.info(f"  CV Score after optimal scaling (Kaggle metric)  : {cv_score_scaled:.4f}")
    logger.info(f"  Unweighted RMSE: {np.sqrt(np.mean((y_cv_va - pred_cv)**2)):.4f}")

    imp_lgbm = np.array(lgbm_cv.feature_importances_, dtype=np.float32)
    if imp_lgbm.sum() > 0:
        imp_lgbm = imp_lgbm / imp_lgbm.sum()
    feature_importances = dict(zip(feature_names, imp_lgbm))

    logger.info("  === Feature Importance Ranking (Top 20) ===")
    for rank, (feat, imp) in enumerate(
            sorted(feature_importances.items(), key=lambda x: x[1], reverse=True)[:20], 1):
        logger.info(f"  #{rank:2d} {feat}: {imp:.6f}")

    if cv_score_val_raw < TARGET_SCORE:
        logger.warning(f"  Kaggle CV score ({cv_score_val_raw:.4f}) below target ({TARGET_SCORE:.4f})")
    else:
        logger.info(f"  Kaggle CV score above target ({TARGET_SCORE:.4f})")
        if cv_score_val_raw > 0.95:
            logger.warning(f"  WARNING: Kaggle CV score {cv_score_val_raw:.4f} > 0.95 — inspect for leakage!")

    # Free CV-specific arrays; keep lgbm_cv + X_train_np for final training
    del X_cv_tr, X_cv_va, y_cv_tr, y_cv_va, w_cv_tr, w_cv_va, w_cv_va_raw
    gc.collect()
    X_test_np = X_test_np_saved   # restore test features

    # ===== 7. Train Final Model & Predict =====
    logger.info("\n[7] Training final model on full training set...")

    predictions = train_and_predict(X_train_np, y_train, X_test_np,
                                    sample_weight=weights_train)

    logger.info(f"  Predictions shape: {predictions.shape}")
    logger.info(f"  Pre-scale range  : [{predictions.min():.4f}, {predictions.max():.4f}]")
    logger.info(f"  Pre-scale mean   : {predictions.mean():.4f}")

    # Apply optimal scale calibrated on the val set.
    # This corrects the amplitude mismatch: the model predicts correct directions
    # but orders-of-magnitude too large, causing raw-weight ratio >> 1.
    predictions = predictions * alpha_opt
    logger.info(f"  Applied scale alpha={alpha_opt:.4e}")
    logger.info(f"  Post-scale range : [{predictions.min():.6f}, {predictions.max():.6f}]")
    logger.info(f"  Post-scale mean  : {predictions.mean():.6f}")

    # ===== 8. Create Submission =====
    logger.info("\n[8] Creating submission file...")

    submission = pd.DataFrame({
        'id': test_ids_saved,
        'prediction': predictions,
    })

    sub_path = SUBMISSIONS_DIR / 'submission.csv'
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    submission.to_csv(sub_path, index=False)

    logger.info(f"  Submission saved : {sub_path}")
    logger.info(f"  Rows             : {len(submission)}")
    
    logger.info("\n" + "=" * 70)
    logger.info("  Pipeline Complete")
    logger.info("=" * 70)
    
    return True


if __name__ == "__main__":
    import os
    # Change to project root for relative imports
    os.chdir(Path(__file__).resolve().parent.parent)
    
    success = main()
    exit(0 if success else 1)
