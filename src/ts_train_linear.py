"""
Time Series Forecasting - LinearRegression with raw weights.

Based on the competition's basic-example notebook:
  LinearRegression(fit_intercept=True).fit(X, y, sample_weight=w)
  uses raw weights, which directly minimises sum(w*(y-yhat)^2) —
  the exact numerator of the competition metric.
  Closed-form normal equations handle extreme weights without instability.
"""
import logging
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
from sklearn.linear_model import LinearRegression

from src.ts_config import INPUT_DIR, SUBMISSIONS_DIR, LOGS_DIR, TARGET_SCORE
from src.ts_metrics import weighted_rmse_score

FEAT_COLS = [
    'feature_a','feature_b','feature_c','feature_d','feature_e','feature_f',
    'feature_g','feature_h','feature_i','feature_j','feature_k','feature_l',
    'feature_m','feature_n','feature_o','feature_p','feature_q','feature_r',
    'feature_s','feature_t','feature_u','feature_v','feature_w','feature_x',
    'feature_y','feature_z','feature_aa','feature_ab','feature_ac','feature_ad',
    'feature_ae','feature_af','feature_ag','feature_ah','feature_ai','feature_aj',
    'feature_ak','feature_al','feature_am','feature_an','feature_ao','feature_ap',
    'feature_aq','feature_ar','feature_as','feature_at','feature_au','feature_av',
    'feature_aw','feature_ax','feature_ay','feature_az','feature_ba','feature_bb',
    'feature_bc','feature_bd','feature_be','feature_bf','feature_bg','feature_bh',
    'feature_bi','feature_bj','feature_bk','feature_bl','feature_bm','feature_bn',
    'feature_bo','feature_bp','feature_bq','feature_br','feature_bs','feature_bt',
    'feature_bu','feature_bv','feature_bw','feature_bx','feature_by','feature_bz',
    'feature_ca','feature_cb','feature_cc','feature_cd','feature_ce','feature_cf',
    'feature_cg','feature_ch',
]


def setup_logging():
    log_dir = LOGS_DIR
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"ts_linear_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    logger = logging.getLogger('ts_linear')
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    fh = logging.FileHandler(log_file, encoding='utf-8')
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    return logger


def main():
    logger = setup_logging()
    logger.info("=" * 70)
    logger.info("  LinearRegression Pipeline (raw weights)")
    logger.info("=" * 70)

    # ===== 1. Load =====
    logger.info("\n[1] Loading data...")
    train = pd.read_parquet(INPUT_DIR / 'train.parquet')
    test  = pd.read_parquet(INPUT_DIR / 'test.parquet')
    logger.info(f"  Train: {train.shape}  Test: {test.shape}")

    # ===== 2. Prepare arrays =====
    logger.info("\n[2] Preparing arrays (fill_null=0, raw weights)...")
    feat_cols = [c for c in FEAT_COLS if c in train.columns]
    logger.info(f"  Feature columns: {len(feat_cols)}")

    # Column-by-column float32 conversion to avoid 3+ GB float64 intermediate
    n_tr, n_te = len(train), len(test)
    X_all  = np.zeros((n_tr, len(feat_cols)), dtype=np.float32)
    X_test = np.zeros((n_te, len(feat_cols)), dtype=np.float32)
    for i, col in enumerate(feat_cols):
        col_tr = train[col].values
        X_all[:, i] = np.where(
            pd.isna(col_tr), 0.0,
            col_tr.astype(np.float32)
        )
        col_te = test[col].values
        X_test[:, i] = np.where(
            pd.isna(col_te), 0.0,
            col_te.astype(np.float32)
        )

    y_all       = train['y_target'].values.astype(np.float64)
    w_all       = train['weight'].values.astype(np.float64)
    ts_all      = train['ts_index'].values
    max_horizon = int(train['horizon'].max()) if 'horizon' in train.columns else 1
    test_ids    = test['id'].values

    # Free DataFrames now that arrays are built
    import gc
    del train, test
    gc.collect()

    # ===== 3. Temporal CV (80/20 split with gap=max_horizon) =====
    logger.info("\n[3] Temporal hold-out CV (raw-weight score = Kaggle metric)...")
    unique_ts  = np.unique(ts_all)
    cutoff_idx = int(len(unique_ts) * 0.80)
    val_start  = unique_ts[cutoff_idx] + max_horizon

    tr_mask = ts_all < unique_ts[cutoff_idx]
    va_mask = ts_all >= val_start

    logger.info(f"  Train ts: {unique_ts[0]:.0f} – {unique_ts[cutoff_idx-1]:.0f}"
                f"  ({tr_mask.sum():,} rows)")
    logger.info(f"  Gap: {max_horizon} units")
    logger.info(f"  Val ts : {val_start:.0f} – {unique_ts[-1]:.0f}"
                f"  ({va_mask.sum():,} rows)")

    cv_model = LinearRegression(fit_intercept=True)
    cv_model.fit(X_all[tr_mask], y_all[tr_mask], sample_weight=w_all[tr_mask])

    pred_va = cv_model.predict(X_all[va_mask])
    cv_score = weighted_rmse_score(y_all[va_mask], pred_va, w=w_all[va_mask])
    rmse_unw = float(np.sqrt(np.mean((y_all[va_mask] - pred_va) ** 2)))

    logger.info(f"\n  CV Score (RAW weights = Kaggle metric): {cv_score:.4f}")
    logger.info(f"  Unweighted RMSE                       : {rmse_unw:.4f}")

    if cv_score < TARGET_SCORE:
        logger.warning(f"  Below target ({TARGET_SCORE:.4f})")
    else:
        logger.info(f"  Above target ({TARGET_SCORE:.4f})")
        if cv_score > 0.95:
            logger.warning(f"  Score > 0.95 — check for leakage!")

    # ===== 4. Train on full data =====
    logger.info("\n[4] Training on full training set...")
    final_model = LinearRegression(fit_intercept=True)
    final_model.fit(X_all, y_all, sample_weight=w_all)

    train_score = weighted_rmse_score(y_all, final_model.predict(X_all), w=w_all)
    logger.info(f"  Train score (full data, raw weights): {train_score:.4f}")

    # ===== 5. Predict =====
    logger.info("\n[5] Predicting on test set...")
    predictions = final_model.predict(X_test)
    logger.info(f"  Shape : {predictions.shape}")
    logger.info(f"  Range : [{predictions.min():.6f}, {predictions.max():.6f}]")
    logger.info(f"  Mean  : {predictions.mean():.6f}")

    # ===== 6. Save submission =====
    logger.info("\n[6] Saving submission...")
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    sub_path = SUBMISSIONS_DIR / 'submission.csv'
    pd.DataFrame({'id': test_ids, 'prediction': predictions}).to_csv(sub_path, index=False)
    logger.info(f"  Saved: {sub_path}  ({len(predictions):,} rows)")

    logger.info("\n" + "=" * 70)
    logger.info("  Done")
    logger.info("=" * 70)
    return True


if __name__ == "__main__":
    import os
    os.chdir(Path(__file__).resolve().parent.parent)
    main()
