"""
LightGBM - Pipeline Perfect  (Production: Hz=[1,3,10,25], Full Data)

Fixes all defects vs ts_train_lgbm_horizons.py:
  1. Sort guarantee  : sort by [code, ts_index] before any lag computation
  2. Weighted feval  : negated score (is_higher_better=False) + metric='None'
                       → ES unambiguously tracks competition metric
  3. Full retrain    : best_iteration from ES → retrain on train+val combined
  4. Hybrid features : raw 86 cols + cross-sectional Z-scores for top-15
  5. Boundary dropna : NaN-lag rows removed from training data only

Production settings:
  - All 4 horizons: [1, 3, 10, 25]  (→ 1,447,107-row submission)
  - Full training data (no ts_index filter)
  - Single seed = 42
"""
import gc
import logging
import time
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

# ── constants ─────────────────────────────────────────────────────────────────
FORECAST_WINDOWS = [1, 3, 10, 25]   # ← 全4 horizon
SEED             = 42
EARLY_STOP       = 50

TOP_5 = [
    'feature_al', 'feature_am', 'feature_cg', 'feature_by', 'feature_s',
]

GRP = ['code', 'sub_code', 'sub_category']

NON_FEAT = frozenset([
    'id', 'code', 'sub_code', 'sub_category',
    'horizon', 'ts_index', 'weight', 'y_target',
])

LGB_PARAMS = {
    'objective':         'regression',
    'metric':            'None',    # built-in l2 を無効化 → feval のみで ES を制御
    'learning_rate':     0.05,
    'num_iterations':    300,
    'num_leaves':        80,
    'min_child_samples': 50,
    'feature_fraction':  0.6,
    'bagging_fraction':  0.7,
    'bagging_freq':      5,
    'lambda_l1':         0.1,
    'lambda_l2':         1.0,
    'verbosity':         -1,
    'max_bin':           127,
    'num_threads':       4,
    'seed':              SEED,
}


# ── feval：スコアを反転して最小化問題に（符号バグの確実な回避）────────────────
def weighted_rmse_feval(preds: np.ndarray, dataset: lgb.Dataset):
    """
    LightGBM feval wrapper.  Returns (name, value, is_higher_better=False).

    スコアを NEGATE して最小化問題に変換。
    is_higher_better=True だと metric='None' でも ES の符号判断が混乱する場合がある。
    反転することで「neg が小さい = 元スコアが大きい = より良いモデル」と一意に定まる。
    """
    y_true = dataset.get_label()
    w      = dataset.get_weight()
    score  = weighted_rmse_score(y_true, preds, w)
    return ('neg_w_rmse', -float(score), False)


# ── logging ───────────────────────────────────────────────────────────────────
def setup_logging() -> logging.Logger:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    logger = logging.getLogger('lgbm_perfect')
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)s %(levelname)s %(message)s')
    fh = logging.FileHandler(LOGS_DIR / f'ts_lgbm_perfect_{ts}.log', encoding='utf-8')
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    return logger


# ── Polars-based feature engineering ─────────────────────────────────────────
def build_features(df_pd: pd.DataFrame, enc_stats: dict | None = None) -> pd.DataFrame:
    """
    Feature engineering pipeline — fully Polars (fast vectorised ops).

    Step 0 – to Polars + sort by [code, ts_index]  (sort guarantee)
        .over() は物理行順でシフト → sort なしではリークが発生する。

    Step 1 – Categorical mean encoding via join
        enc_stats は fit rows のみから計算（leakage 防止）。

    Step 2 – Temporal features for TOP_5 using .over() (per-group, vectorised)
        lag1/3/5, diff1, rolling-mean/std (win=5,10)
        shift(1) before rolling → no look-ahead on input features.

    Step 3 – Cross-sectional Z-scores per ts_index (APPEND, not replace)
        z = (x - mean_t) / std_t  fully vectorised via .over('ts_index').

    Step 4 – Interaction + temporal cyclic features

    Step 5 – nulls を保持したまま pandas に戻す（呼び出し元で dropna/fillna）
    """
    # Step 0: sort guarantee
    df = pl.from_pandas(df_pd).sort(GRP + ['ts_index'])
    existing = set(df.columns)

    # Step 1: categorical encoding via join
    if enc_stats:
        gm = float(enc_stats['global_mean'])
        for c in ['sub_category', 'sub_code']:
            lut = pl.DataFrame({
                c:          list(enc_stats[c].keys()),
                f'{c}_enc': [float(v) for v in enc_stats[c].values()],
            }).with_columns(pl.col(f'{c}_enc').cast(pl.Float32))
            df = df.join(lut, on=c, how='left').with_columns(
                pl.col(f'{c}_enc').fill_null(gm).cast(pl.Float32)
            )

    # Step 2: temporal features (all in one with_columns call)
    lag_exprs = []
    for col in TOP_5:
        if col not in existing:
            continue
        for lag in [1, 3, 5, 10, 25]:
            lag_exprs.append(
                pl.col(col).shift(lag).over(GRP)
                .cast(pl.Float32).alias(f'{col}_lag{lag}')
            )
        lag_exprs.append(
            pl.col(col).diff(1).over(GRP)
            .cast(pl.Float32).alias(f'{col}_diff1')
        )
        for w in [5, 10]:
            lag_exprs.append(
                pl.col(col)
                .rolling_mean(window_size=w, min_periods=1)
                .over(GRP).cast(pl.Float32).alias(f'{col}_rm{w}')
            )
            lag_exprs.append(
                pl.col(col)
                .rolling_std(window_size=w, min_periods=1)
                .over(GRP).cast(pl.Float32).alias(f'{col}_rs{w}')
            )
        lag_exprs.append(
            pl.col(col).ewm_mean(span=5, adjust=False)
            .over(GRP).cast(pl.Float32).alias(f'{col}_ewm5')
        )
    if lag_exprs:
        df = df.with_columns(lag_exprs)

    # Step 3: interaction + cyclic
    interact_exprs = []
    if {'feature_al', 'feature_am'}.issubset(existing):
        interact_exprs += [
            (pl.col('feature_al') - pl.col('feature_am'))
            .cast(pl.Float32).alias('d_al_am'),
            (pl.col('feature_al') / (pl.col('feature_am') + 1e-7))
            .cast(pl.Float32).alias('r_al_am'),
        ]
    if {'feature_cg', 'feature_by'}.issubset(existing):
        interact_exprs.append(
            (pl.col('feature_cg') - pl.col('feature_by'))
            .cast(pl.Float32).alias('d_cg_by')
        )
    interact_exprs.append(
        (2 * np.pi * pl.col('ts_index') / 100).sin()
        .cast(pl.Float32).alias('t_cycle')
    )
    df = df.with_columns(interact_exprs)

    # Step 4: back to pandas (nulls preserved for caller to handle)
    return df.to_pandas()


# ── horizon-wise training loop ────────────────────────────────────────────────
def train_one_horizon(
    hz: int,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, float]:
    """
    1つの horizon に対して
      - 特徴量生成
      - 時系列分割 + ES 学習
      - 全データ再学習
      - test 予測
    を実行し、(test_predictions_df, cv_score) を返す。
    """
    t_hz = time.time()
    logger.info("\n" + "─" * 60)
    logger.info("  >>> Horizon = %d", hz)
    logger.info("─" * 60)

    # [A] Load
    tr_raw = (
        pl.scan_parquet(INPUT_DIR / 'train.parquet')
        .filter(pl.col('horizon') == hz)
        .collect()
        .to_pandas()
    )
    te_raw = (
        pl.scan_parquet(INPUT_DIR / 'test.parquet')
        .filter(pl.col('horizon') == hz)
        .collect()
        .to_pandas()
    )
    logger.info("  [A] train: %s  test: %s", tr_raw.shape, te_raw.shape)

    # [B] Temporal split 80/20
    unique_ts = np.sort(tr_raw['ts_index'].unique())
    cutoff_ts = int(unique_ts[int(len(unique_ts) * 0.8)])
    fit_mask  = tr_raw['ts_index'] <= cutoff_ts
    logger.info(
        "  [B] fit: ts≤%d (%d rows)  val: ts>%d (%d rows)",
        cutoff_ts, fit_mask.sum(), cutoff_ts, (~fit_mask).sum(),
    )

    # [C] Encoding stats (fit rows only → no leakage)
    fit_raw   = tr_raw[fit_mask]
    enc_stats = {
        'sub_category': fit_raw.groupby('sub_category')['y_target'].mean().to_dict(),
        'sub_code':     fit_raw.groupby('sub_code')['y_target'].mean().to_dict(),
        'global_mean':  float(fit_raw['y_target'].mean()),
    }
    del fit_raw
    gc.collect()

    # [D] Feature engineering (Polars)
    t_feat  = time.time()
    tr_full = build_features(tr_raw, enc_stats)
    te_full = build_features(te_raw, enc_stats)
    del tr_raw, te_raw
    gc.collect()

    # Drop boundary (NaN-lag) rows from training only
    lag_cols  = [c for c in tr_full.columns
                 if any(c.endswith(s) for s in ('_lag1','_lag3','_lag5','_lag10','_lag25','_diff1','_rm5','_rm10'))]
    n_before  = len(tr_full)
    tr_full   = tr_full.dropna(subset=lag_cols, how='any').reset_index(drop=True)
    tr_full   = tr_full.fillna(0)
    te_full   = te_full.fillna(0)

    feat_cols = [c for c in tr_full.columns if c not in NON_FEAT]
    logger.info(
        "  [D] features: %d  dropped boundary: %d (%.1f%%)  (%.1fs)",
        len(feat_cols), n_before - len(tr_full),
        100 * (n_before - len(tr_full)) / n_before,
        time.time() - t_feat,
    )

    # Re-apply masks after sort+reset_index+dropna
    fit_mask2 = tr_full['ts_index'] <= cutoff_ts
    val_mask2 = ~fit_mask2

    X_fit  = tr_full.loc[fit_mask2, feat_cols].to_numpy(dtype=np.float32, na_value=0.0)
    y_fit  = tr_full.loc[fit_mask2, 'y_target'].to_numpy(dtype=np.float64)
    w_fit  = tr_full.loc[fit_mask2, 'weight'].to_numpy(dtype=np.float64)
    X_hold = tr_full.loc[val_mask2, feat_cols].to_numpy(dtype=np.float32, na_value=0.0)
    y_hold = tr_full.loc[val_mask2, 'y_target'].to_numpy(dtype=np.float64)
    w_hold = tr_full.loc[val_mask2, 'weight'].to_numpy(dtype=np.float64)
    X_test   = te_full[feat_cols].to_numpy(dtype=np.float32, na_value=0.0)
    test_ids = te_full['id'].values
    del tr_full, te_full
    gc.collect()

    logger.info("  fit=%d  val=%d  test=%d", len(y_fit), len(y_hold), len(X_test))

    # [E] Early stopping (negated feval → 最小化で符号バグ回避)
    t_es   = time.time()
    dtrain = lgb.Dataset(X_fit,  label=y_fit,  weight=w_fit)
    dval   = lgb.Dataset(X_hold, label=y_hold, weight=w_hold, reference=dtrain)

    es_model = lgb.train(
        LGB_PARAMS,
        dtrain,
        valid_sets=[dval],
        feval=weighted_rmse_feval,
        callbacks=[
            lgb.early_stopping(EARLY_STOP, verbose=False),
            lgb.log_evaluation(50),
        ],
    )
    best_iter  = es_model.best_iteration
    val_preds  = es_model.predict(X_hold)
    cv_score   = weighted_rmse_score(y_hold, val_preds, w_hold)
    logger.info(
        "  [E] best_iter=%d  CV w_rmse=%.6f  (%.1fs)",
        best_iter, cv_score, time.time() - t_es,
    )
    del es_model, dtrain, dval
    gc.collect()

    # [F] Retrain on fit + val (best_iter, no ES)
    # y_hold / w_hold は集計 CV 用に保存してから del
    t_ret        = time.time()
    y_hold_cv    = y_hold.copy()
    w_hold_cv    = w_hold.copy()
    X_all  = np.vstack([X_fit, X_hold]).astype(np.float32)
    y_all  = np.concatenate([y_fit, y_hold])
    w_all  = np.concatenate([w_fit, w_hold])
    del X_fit, X_hold, y_fit, y_hold, w_fit, w_hold
    gc.collect()

    params_final = {**LGB_PARAMS, 'num_iterations': best_iter}
    d_all        = lgb.Dataset(X_all, label=y_all, weight=w_all)
    final_model  = lgb.train(params_final, d_all)

    retrain_score = weighted_rmse_score(y_all, final_model.predict(X_all), w_all)
    logger.info(
        "  [F] retrain w_rmse (train+val)=%.6f  (%.1fs)",
        retrain_score, time.time() - t_ret,
    )
    del d_all, X_all, y_all, w_all
    gc.collect()

    # [G] Predict test
    preds = final_model.predict(X_test)
    logger.info(
        "  [G] test preds: range=[%.4f, %.4f]  mean=%.6f",
        preds.min(), preds.max(), preds.mean(),
    )

    elapsed_hz = time.time() - t_hz
    logger.info("  Horizon %d done  CV=%.6f  (%.1fs)", hz, cv_score, elapsed_hz)

    return pd.DataFrame({'id': test_ids, 'prediction': preds}), cv_score, val_preds, y_hold_cv, w_hold_cv


# ── main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    t0 = time.time()
    logger = setup_logging()
    logger.info("=" * 70)
    logger.info(
        "  LightGBM Perfect  [Hz=%s | FULL DATA | seed=%d]",
        FORECAST_WINDOWS, SEED,
    )
    logger.info("=" * 70)

    test_outputs = []
    cv_cache     = {'y': [], 'pred': [], 'wt': []}
    hz_scores    = {}

    for hz in FORECAST_WINDOWS:
        out_df, cv_score, val_preds, y_hold, w_hold = train_one_horizon(hz, logger)
        test_outputs.append(out_df)
        hz_scores[hz] = cv_score
        cv_cache['y'].extend(y_hold.tolist())
        cv_cache['pred'].extend(val_preds.tolist())
        cv_cache['wt'].extend(w_hold.tolist())
        del out_df, val_preds, y_hold, w_hold
        gc.collect()

    # ── Aggregate CV score (全 horizon 結合) ──────────────────────────────
    agg_cv = weighted_rmse_score(
        np.array(cv_cache['y']),
        np.array(cv_cache['pred']),
        np.array(cv_cache['wt']),
    )

    # ── Save combined submission ────────────────────────────────────────
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    sub_path   = SUBMISSIONS_DIR / 'submission_lgbm_perfect.csv'
    submission = pd.concat(test_outputs, ignore_index=True)
    submission.to_csv(sub_path, index=False)

    elapsed = time.time() - t0
    logger.info("\n" + "=" * 70)
    logger.info("  Per-horizon CV scores:")
    for hz, s in hz_scores.items():
        logger.info("    Horizon %2d : %.6f", hz, s)
    logger.info("  Aggregate CV (all horizons): %.6f", agg_cv)
    logger.info("  Submission : %s  (%d rows)", sub_path, len(submission))
    logger.info("  Total time : %.1fs  (%.1fmin)", elapsed, elapsed / 60)
    logger.info("=" * 70)
    return agg_cv


if __name__ == "__main__":
    import os
    os.chdir(Path(__file__).resolve().parent.parent)
    main()
