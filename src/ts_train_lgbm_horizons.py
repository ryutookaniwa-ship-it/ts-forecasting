"""
LightGBM - Per-Horizon Models with Context Features.

Replication of the public notebook achieving 0.2280 aggregate CV score.

Key ideas:
  - Separate LightGBM model per forecast horizon (1, 3, 10, 25)
  - Categorical mean encoding of sub_category / sub_code
    (computed only on ts_index <= VAL_THRESHOLD to avoid leakage)
  - Interaction features (difference, ratio, contrast)
  - Lag, diff, rolling-mean/std, EWM features for top 5 features
  - Temporal cyclic signal
  - 5-seed averaging
  - Raw weights passed directly as sample_weight (lambda_l2=10.0 stabilises)
"""
import gc
import logging
import warnings
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

warnings.filterwarnings('ignore')

from src.ts_config import INPUT_DIR, SUBMISSIONS_DIR, LOGS_DIR
from src.ts_metrics import weighted_rmse_score

# ── constants ────────────────────────────────────────────────────────────────
VAL_THRESHOLD   = 3500
FORECAST_WINDOWS = [1, 3, 10, 25]
SEEDS           = (42, 2024, 12345, 99, 420)

TOP_FEATURES = [
    'feature_al', 'feature_am', 'feature_cg', 'feature_by', 'feature_s',
]
GROUP_COLS = ['code', 'sub_code', 'sub_category', 'horizon']

NON_FEATURE_COLS = {
    'id', 'code', 'sub_code', 'sub_category',
    'horizon', 'ts_index', 'weight', 'y_target',
}

LGB_CFG = {
    'objective':         'regression',
    'metric':            'rmse',
    'learning_rate':     0.015,
    'n_estimators':      4200,
    'num_leaves':        80,
    'min_child_samples': 200,
    'feature_fraction':  0.6,
    'bagging_fraction':  0.7,
    'bagging_freq':      5,
    'lambda_l1':         0.1,
    'lambda_l2':         10.0,
    'verbosity':         -1,
    # Memory reduction: smaller histogram bins, single thread
    'max_bin':           127,
    'num_threads':       2,
}


# ── helpers ───────────────────────────────────────────────────────────────────
def setup_logging() -> logging.Logger:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOGS_DIR / f"ts_lgbm_hz_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    logger = logging.getLogger('ts_lgbm_hz')
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    fh = logging.FileHandler(log_file, encoding='utf-8')
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    return logger


def compute_train_stats(train_path: Path, val_threshold: int) -> dict:
    """
    Compute categorical mean-encoding statistics from training rows only
    (ts_index <= val_threshold) to avoid leakage from validation period.
    """
    df = (
        pl.scan_parquet(train_path)
        .filter(pl.col('ts_index') <= val_threshold)
        .select(['sub_category', 'sub_code', 'y_target'])
        .collect()
    )

    def _mean_dict(group_col: str) -> dict:
        return {
            row[0]: row[1]
            for row in df.group_by(group_col)
                         .agg(pl.col('y_target').mean())
                         .iter_rows()
        }

    stats = {
        'sub_category': _mean_dict('sub_category'),
        'sub_code':     _mean_dict('sub_code'),
        'global_mean':  float(df['y_target'].mean()),
    }
    del df
    gc.collect()
    return stats


def build_context_features(data: pd.DataFrame, enc_stats: dict | None = None) -> pd.DataFrame:
    """
    Build context-aware features entirely in polars (no pandas copy).

    1. Categorical mean encoding (sub_category, sub_code)
    2. Interaction features (difference, ratio, contrast)
    3. Lag (1, 3, 5, 10, 25), diff(1), rolling mean/std (5, 10), EWM(span=5)
       for TOP_FEATURES — computed within GROUP_COLS groups
    4. Temporal cyclic signal
    """
    df = pl.from_pandas(data)

    # 1. Categorical mean encoding via join
    if enc_stats is not None:
        gm = enc_stats['global_mean']
        for c in ['sub_category', 'sub_code']:
            enc_df = pl.DataFrame({
                c: list(enc_stats[c].keys()),
                f'{c}_enc': list(enc_stats[c].values()),
            })
            df = df.join(enc_df, on=c, how='left')
            df = df.with_columns(
                pl.col(f'{c}_enc').fill_null(gm).cast(pl.Float32)
            )

    # 2. Interaction features
    df = df.with_columns([
        (pl.col('feature_al') - pl.col('feature_am')).cast(pl.Float32).alias('d_al_am'),
        (pl.col('feature_al') / (pl.col('feature_am') + 1e-7)).cast(pl.Float32).alias('r_al_am'),
        (pl.col('feature_cg') - pl.col('feature_by')).cast(pl.Float32).alias('d_cg_by'),
    ])

    # 3. Temporal features (polars .over() for group-wise ops)
    grp = GROUP_COLS
    new_exprs = []
    for col in TOP_FEATURES:
        if col not in df.columns:
            continue

        for lag in [1, 3, 5, 10, 25]:
            new_exprs.append(
                pl.col(col).shift(lag).over(grp).cast(pl.Float32).alias(f'{col}_lag{lag}')
            )
        new_exprs.append(
            pl.col(col).diff(1).over(grp).cast(pl.Float32).alias(f'{col}_diff1')
        )
        for window in [5, 10]:
            new_exprs.append(
                pl.col(col).rolling_mean(window_size=window, min_periods=1)
                .over(grp).cast(pl.Float32).alias(f'{col}_roll{window}')
            )
            new_exprs.append(
                pl.col(col).rolling_std(window_size=window, min_periods=1)
                .over(grp).cast(pl.Float32).alias(f'{col}_rollstd{window}')
            )
        new_exprs.append(
            pl.col(col).ewm_mean(span=5, adjust=False)
            .over(grp).cast(pl.Float32).alias(f'{col}_ewm5')
        )

    if new_exprs:
        df = df.with_columns(new_exprs)

    # 4. Temporal cyclic signal
    df = df.with_columns(
        (2 * np.pi * pl.col('ts_index') / 100).sin().cast(pl.Float32).alias('t_cycle')
    )

    # Column-by-column conversion to avoid large pyarrow buffer allocation
    return pd.DataFrame({col: df[col].to_numpy() for col in df.columns})


# ── main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    logger = setup_logging()
    logger.info("=" * 70)
    logger.info("  LightGBM — Per-Horizon Models (5 seeds)")
    logger.info("=" * 70)

    train_path = INPUT_DIR / 'train.parquet'
    test_path  = INPUT_DIR / 'test.parquet'

    # ── Step 1: categorical encoding stats ──────────────────────────────────
    logger.info("\n[1] Computing categorical encoding stats (ts_index ≤ %d)...", VAL_THRESHOLD)
    train_stats = compute_train_stats(train_path, VAL_THRESHOLD)
    logger.info(
        "  sub_category keys: %d  sub_code keys: %d  global_mean: %.6f",
        len(train_stats['sub_category']),
        len(train_stats['sub_code']),
        train_stats['global_mean'],
    )

    # ── Step 2: horizon-wise training loop ───────────────────────────────────
    test_outputs = []
    cv_cache = {'y': [], 'pred': [], 'wt': []}

    for hz in FORECAST_WINDOWS:
        logger.info("\n>>> Horizon = %d", hz)

        # Load only current-horizon rows via polars lazy scan (push-down filter)
        # Column-by-column pandas conversion to avoid large pyarrow buffer
        _tr = pl.scan_parquet(train_path).filter(pl.col('horizon') == hz).collect()
        tr_raw = pd.DataFrame({c: _tr[c].to_numpy() for c in _tr.columns})
        del _tr

        _te = pl.scan_parquet(test_path).filter(pl.col('horizon') == hz).collect()
        te_raw = pd.DataFrame({c: _te[c].to_numpy() for c in _te.columns})
        del _te
        gc.collect()
        tr_df = build_context_features(tr_raw, train_stats)
        te_df = build_context_features(te_raw, train_stats)
        del tr_raw, te_raw
        gc.collect()

        feature_cols = [c for c in tr_df.columns if c not in NON_FEATURE_COLS]
        logger.info("  Features: %d", len(feature_cols))

        fit_mask = tr_df['ts_index'] <= VAL_THRESHOLD
        val_mask = tr_df['ts_index'] >  VAL_THRESHOLD

        # Extract arrays column-by-column to avoid large intermediate copies
        fit_idx = np.where(fit_mask.to_numpy())[0]
        val_idx = np.where(val_mask.to_numpy())[0]
        n_feat  = len(feature_cols)

        X_fit     = np.zeros((len(fit_idx), n_feat), dtype=np.float32)
        X_hold    = np.zeros((len(val_idx), n_feat), dtype=np.float32)
        X_test_hz = np.zeros((len(te_df),   n_feat), dtype=np.float32)

        for j, col in enumerate(feature_cols):
            tr_col = tr_df[col].to_numpy().astype(np.float32)
            tr_col = np.where(np.isnan(tr_col), 0.0, tr_col)
            X_fit[:, j]     = tr_col[fit_idx]
            X_hold[:, j]    = tr_col[val_idx]
            te_col = te_df[col].to_numpy().astype(np.float32)
            X_test_hz[:, j] = np.where(np.isnan(te_col), 0.0, te_col)

        y_fit  = tr_df.loc[fit_mask, 'y_target'].to_numpy(dtype=np.float64)
        w_fit  = tr_df.loc[fit_mask, 'weight'].to_numpy(dtype=np.float64)

        # y_target clipping: 1-99%ile on fit data only (val/test unchanged)
        lo, hi = np.percentile(y_fit, 1), np.percentile(y_fit, 99)
        y_fit  = np.clip(y_fit, lo, hi)
        logger.info("  y_target clip: [%.4f, %.4f]", lo, hi)

        y_hold = tr_df.loc[val_mask, 'y_target'].to_numpy(dtype=np.float64)
        w_hold = tr_df.loc[val_mask, 'weight'].to_numpy(dtype=np.float64)
        test_ids_hz = te_df['id'].values

        logger.info(
            "  Train rows: %d  Val rows: %d  Test rows: %d",
            len(y_fit), len(y_hold), len(test_ids_hz),
        )

        # Free DataFrames before the memory-intensive seed loop
        del tr_df, te_df
        gc.collect()

        val_pred = np.zeros(len(y_hold))
        tst_pred = np.zeros(len(test_ids_hz))

        for seed in SEEDS:
            mdl = lgb.LGBMRegressor(**LGB_CFG, random_state=seed)
            mdl.fit(
                X_fit, y_fit,
                sample_weight=w_fit,
                eval_set=[(X_hold, y_hold)],
                eval_sample_weight=[w_hold],
                callbacks=[lgb.early_stopping(200, verbose=False)],
            )
            val_pred += mdl.predict(X_hold) / len(SEEDS)
            tst_pred += mdl.predict(X_test_hz)  / len(SEEDS)
            logger.info("  seed %d — best iter: %d", seed, mdl.best_iteration_)
            del mdl
            gc.collect()

        hz_score = weighted_rmse_score(y_hold, val_pred, w_hold)
        logger.info("  Horizon %d Score: %.5f", hz, hz_score)

        cv_cache['y'].extend(y_hold.tolist())
        cv_cache['pred'].extend(val_pred.tolist())
        cv_cache['wt'].extend(w_hold.tolist())

        test_outputs.append(
            pd.DataFrame({'id': test_ids_hz, 'prediction': tst_pred})
        )

        del X_fit, X_hold, X_test_hz, y_fit, y_hold, w_fit, w_hold, val_pred, tst_pred
        gc.collect()

    # ── Step 3: aggregate score ───────────────────────────────────────────────
    final_score = weighted_rmse_score(
        np.array(cv_cache['y']),
        np.array(cv_cache['pred']),
        np.array(cv_cache['wt']),
    )
    logger.info("\n" + "=" * 40)
    logger.info("  FINAL AGGREGATE SCORE: %.6f", final_score)
    logger.info("=" * 40)

    # ── Step 4: save submission ────────────────────────────────────────────────
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    sub_path = SUBMISSIONS_DIR / 'submission_lgbm_hz.csv'
    pd.concat(test_outputs).to_csv(sub_path, index=False)
    logger.info("  Saved: %s  (%d rows)", sub_path, sum(len(o) for o in test_outputs))

    logger.info("\n" + "=" * 70)
    logger.info("  Done")
    logger.info("=" * 70)


if __name__ == "__main__":
    import os
    os.chdir(Path(__file__).resolve().parent.parent)
    main()
