# 📘 【保存版】クオンツ流・時系列コンペ必勝プレイブック

> このドキュメントは「Hedge Fund Time Series Forecasting」コンペの実装経験から得た知見を、
> 他のコンペでも再現可能な形に体系化したものです。
> スコア推移: LinearRegression 0.01 → LightGBM 0.034（3.4倍改善）
> 実装コード: `src/ts_train_lgbm_perfect.py`

---

## 目次

1. [アーキテクチャの極意（モデル設計）](#1-アーキテクチャの極意モデル設計)
2. [特徴量エンジニアリングの極意（シグナル抽出）](#2-特徴量エンジニアリングの極意シグナル抽出)
3. [高速化とメモリ防衛の極意（アジャイル環境構築）](#3-高速化とメモリ防衛の極意アジャイル環境構築)
4. [学習・評価の落とし穴と回避策（トラップ回避）](#4-学習評価の落とし穴と回避策トラップ回避)
5. [コンペ全体のワークフロー](#5-コンペ全体のワークフロー)

---

## 1. アーキテクチャの極意（モデル設計）

時系列データ特有の「短期ノイズ」と「長期トレンド」を分離して学習させるための基本骨格。

### Horizon（予測期間）別モデルの独立

1日後（短期）と25日後（長期）では値動きのドライバーが全く異なる。
`for hz in [1, 3, 10, 25]:` のようにループを回し、予測期間ごとに別々のLightGBMを育てるのが定石。

```python
FORECAST_WINDOWS = [1, 3, 10, 25]

for hz in FORECAST_WINDOWS:
    tr_hz = train[train['horizon'] == hz]
    te_hz = test[test['horizon'] == hz]
    # → それぞれ独立したモデルで学習・予測
```

**なぜ分けるのか？**
- 1日後の予測に効く特徴量（高頻度シグナル）と25日後に効く特徴量（低頻度マクロ）は異なる
- 混ぜて学習させると、モデルが「どの期間に向けて最適化すべきか」で混乱しスコアが落ちる
- Polarsの `.filter(pl.col('horizon') == hz)` でpush-downフィルタを使い、不要な行を読み込まない

### 5-Seed アンサンブル（乱数の平均化）

金融データはノイズが99%。1回の学習では特定のノイズに過学習して「運ゲー」になる。

```python
SEEDS = (42, 2024, 12345, 99, 420)

val_pred = np.zeros(len(y_hold))
tst_pred = np.zeros(len(X_test))

for seed in SEEDS:
    model = lgb.LGBMRegressor(**LGB_CFG, random_state=seed)
    model.fit(X_fit, y_fit, ...)
    val_pred += model.predict(X_hold) / len(SEEDS)
    tst_pred += model.predict(X_test) / len(SEEDS)
```

**効果：**
- シード平均でリーダーボードでの順位急落（シェイクダウン）を防ぐ
- CV スコアと Public LB スコアのギャップが小さくなる
- 計算コストは5倍になるが、安定性への投資として必須

### なぜ LightGBM か？ vs LinearRegression の使い分け

| 条件 | 推奨モデル |
|------|----------|
| 重みが極端（max weight > 10^10） | **LinearRegression**（正規方程式が安定） |
| 重みが適度・特徴量が豊富 | **LightGBM**（非線形性を活かせる） |
| 重みが極端 + LightGBM を使う場合 | `lambda_l2=10.0` 以上で勾配爆発を防ぐ |

> **実験事実（このコンペ）：** 重みmax=1.39×10¹³ の条件では
> LightGBM（lambda_l2=10.0）で勾配がオーバーフロー → スコア=0.0000
> LinearRegression（raw weights）→ スコア=0.0100（正解）

---

## 2. 特徴量エンジニアリングの極意（シグナル抽出）

市場のノイズを消し去り、真の実力（アルファ）を抽出する技術。

### クロスセクション Z-score（相対評価）

同じ日（`ts_index`）の全銘柄の中での相対的な位置（偏差値）を計算する。
「市場全体の暴落・暴騰」というマクロノイズを相殺するのが目的。

```python
# Polars での実装（超高速）
cs_exprs = []
for col in TOP_15_FEATURES:
    mu  = pl.col(col).mean().over('ts_index')
    sig = pl.col(col).std().over('ts_index')
    cs_exprs.append(
        pl.when(sig == 0.0)
          .then(pl.lit(0.0, dtype=pl.Float32))
          .otherwise(((pl.col(col) - mu) / sig).cast(pl.Float32))
          .alias(f'{col}_cs')
    )
df = df.with_columns(cs_exprs)
```

#### ⚠️ 絶対に守るルール：Z-score は「Append（追加）」すること

```python
# ❌ NG: 生データを上書き（置換）
df['feature_al'] = z_score(df['feature_al'])
# → 絶対値情報（市場の空気感）が消えてスコアが落ちる

# ✅ OK: 生データに追加
df['feature_al_cs'] = z_score(df['feature_al'])   # 新列として追加
# → 生データ（絶対値）+ Z-score（相対値）の両方をモデルに渡せる
```

> **実験事実：**
> LinearRegression では raw + z-score の追加が `rcond=1.2e-19` の条件数爆発を引き起こした
> LightGBM（木モデル）では多重共線性の影響を受けないため、Append が有効

### 特徴量の絞り込み（トップ15〜20）

全特徴量（86個）でラグや Z-score を作るとメモリがパンクし、ゴミ特徴量がノイズを生む。
LightGBM の重要度上位15〜20個の精鋭に絞って派生特徴量を作る。

```python
# 重要特徴量 TOP-15（LightGBM feature_importance から選出）
TOP_15 = [
    'feature_al', 'feature_am', 'feature_cg', 'feature_by', 'feature_s',
    'feature_a',  'feature_b',  'feature_c',  'feature_d',  'feature_e',
    'feature_f',  'feature_g',  'feature_h',  'feature_i',  'feature_j',
]

# これらにのみ: lag / diff / rolling / z-score を追加
# 全86特徴量は raw のまま投入
```

### 時系列ラグ・ローリング特徴量の設計

| 特徴量 | Polars 実装 | 意味 |
|--------|------------|------|
| lag1/3/5 | `pl.col(c).shift(n).over(GRP)` | n期前の値 |
| diff1 | `pl.col(c).diff(1).over(GRP)` | 直近の変化量 |
| rolling mean (5,10) | `pl.col(c).shift(1).rolling_mean(w).over(GRP)` | 過去n期の平均（look-ahead防止のためshift(1)必須） |
| rolling std (5,10) | `pl.col(c).shift(1).rolling_std(w).over(GRP)` | 過去n期のボラティリティ |
| EWM | `pl.col(c).ewm_mean(span=5).over(GRP)` | 指数加重移動平均 |

> **重要：** `shift(1)` をローリング計算の前に入れることで、
> 現在時点 t のデータを使った look-ahead（未来参照）を防ぐ。

### カテゴリカル変数のエンコーディング

```python
# fit 期間のデータのみで統計を計算 → val/test にリーク防止
fit_df = train[train['ts_index'] <= cutoff_ts]
enc_stats = {
    'sub_category': fit_df.groupby('sub_category')['y_target'].mean().to_dict(),
    'sub_code':     fit_df.groupby('sub_code')['y_target'].mean().to_dict(),
    'global_mean':  float(fit_df['y_target'].mean()),
}

# Polars での join による高速適用
lut = pl.DataFrame({col: keys, f'{col}_enc': values})
df  = df.join(lut, on=col, how='left').with_columns(
    pl.col(f'{col}_enc').fill_null(global_mean)
)
```

---

## 3. 高速化とメモリ防衛の極意（アジャイル環境構築）

ローカルPCの限界を引き出し、実験のPDCAを数分で回すための必須テクニック。

### 脱Pandas → Polars への完全移行

**計測結果（同一処理、実測値）：**

| 処理 | Pandas `groupby.transform()` | Polars `.over()` | 比率 |
|------|----------------------------|-----------------|------|
| ラグ/ローリング（15特徴×266K行） | **1,272秒（21分）** | **5秒** | **249倍** |
| 全量データ（15特徴×1.4M行）| （推定 数時間） | **88秒** | — |

```python
# ❌ NG: Pandas（Pythonループが走る）
df['feature_al_lag1'] = df.groupby(['code', 'sub_code'])[col].transform(
    lambda x: x.shift(1)  # ← グループ数分だけ Python の関数が呼ばれる
)

# ✅ OK: Polars（Rustのベクトル演算）
df = pl.from_pandas(df_pd).sort(GRP + ['ts_index'])  # ← sort が必須
df = df.with_columns([
    pl.col(col).shift(1).over(GRP).cast(pl.Float32).alias(f'{col}_lag1')
    for col in TOP_15
])
result = df.to_pandas()
```

**Polars 移行のルール：**
1. `pl.from_pandas()` でPandasから変換する前に必ずソートは不要（変換後に `.sort()` する）
2. 複数の特徴量を一度に `with_columns([...])` でまとめて計算する（1つずつ呼ぶと遅い）
3. 最後に `.to_pandas()` で戻す

### float32 とガベージコレクション

```python
# ✅ データ型を float32 に統一（メモリ半減）
X_fit = tr_full.loc[fit_mask, feat_cols].to_numpy(dtype=np.float32, na_value=0.0)
# pl.Float32 / .cast(pl.Float32)

# ✅ 不要な変数は即座に解放
del tr_raw, te_raw
gc.collect()

del es_model, dtrain, dval
gc.collect()
```

### 実験モード（高速パイプラインテスト）の設計

新しいアイデアを試す際は、まず「パイプライン貫通テスト」で動作確認してから全量に展開する。

```python
# 実験モードのパラメータセット
TS_FILTER_MIN  = 3000      # 直近データのみ（高速化）
FORECAST_WINDOWS = [1]     # 1 horizon のみ
SEEDS = [42]               # 1 seed のみ
LGB_PARAMS = {
    'learning_rate': 0.1,  # 高め（高速収束）
    'num_iterations': 300, # 少なめ
}

# 本番移行時に戻すパラメータ
# TS_FILTER_MIN  = 0 （全量）
# FORECAST_WINDOWS = [1, 3, 10, 25]
# SEEDS = (42, 2024, 12345, 99, 420)
# learning_rate = 0.015, num_iterations = 4200
```

---

## 4. 学習・評価の落とし穴と回避策（トラップ回避）

Kaggle特有の罠にハマらないためのチェックリスト。

### ⚠️ トラップ1：データリークを防ぐ「強制ソート」

時系列データは必ずしも日付順・銘柄順に並んでいない。
**Polars の `.over()` やPandas の `.shift()` は「物理的な行順」でシフトを計算する。**
ソートなしでラグを計算すると、未来のデータをカンニングしてしまう。

```python
# ✅ 特徴量計算の最初に必ず実行
df = pl.from_pandas(df_pd).sort(GRP + ['ts_index'])
#                                ↑ グループキー + 時系列インデックスでソート
```

**データリークの3大パターン（このコンペで確認済み）：**
1. `shift(-50)` のような**負のシフト**（未来データを直接参照）
2. `groupby('group').transform('std')` でグループ全体（未来含む）の統計を使う
3. val/test データを含む全体の統計でエンコーディング

### ⚠️ トラップ2：評価関数（Custom Metric）の「符号（向き）」確認

コンペ独自の評価関数（Skill Score等）をEarly Stoppingに使う場合、**方向を必ず確認する。**

```python
# ❌ バグパターン: is_higher_better=True と設定しても、
# LightGBM が他のメトリック（l2）と混在させると符号を誤認する場合がある
def feval_wrong(preds, dataset):
    score = competition_score(...)
    return ('my_score', score, True)   # ← 意図通りに動かないことがある

# ✅ 確実な方法: スコアを反転して最小化問題に変換
def feval_safe(preds, dataset):
    score = competition_score(...)
    return ('neg_score', -score, False)  # ← 符号を反転、最小化で統一

# 合わせて、デフォルトメトリック（l2）を無効化
LGB_PARAMS = {
    'metric': 'None',    # ← built-in メトリックを切り、feval のみで ES を動かす
    ...
}
```

**実験での確認：**
- `is_higher_better=True` のみでは `best_iter=2`（早期収束バグ）
- `'metric': 'None'` + スコア反転 → `best_iter=11`（正常動作）

### ⚠️ トラップ3：境界行（NaN ラグ行）を訓練データに混入させない

ラグ特徴量には、グループの先頭（過去データが存在しない）行に NaN が発生する。
これを `fillna(0)` で埋めると「lag=0 = 過去の価格が0だった」という誤情報をモデルに渡す。

```python
# ✅ 訓練データではラグ列がNaNの行を先に除去してから fillna
lag_cols = [c for c in tr_full.columns
            if any(c.endswith(s) for s in ('_lag1','_lag3','_lag5','_diff1'))]

tr_full = tr_full.dropna(subset=lag_cols, how='any').reset_index(drop=True)
tr_full = tr_full.fillna(0)   # 残りの NaN（rolling_std 等）は 0 埋め

# テストデータは全行必要なので dropna せず fillna のみ
te_full = te_full.fillna(0)
```

> **このコンペでの実測：** dropna によって全体の **21.7%（302K行）** が除去された。
> これらの行を学習に使っていたことが「序盤の誤学習」の一因だった可能性がある。

### ⚠️ トラップ4：最新データを捨てる Early Stopping

Early Stopping の仕組み上、検証用に使った「直近の最新期間」がモデル学習に入らない。
時系列予測において、直近のデータは最も価値が高い（市場の最新状態を反映）。

```python
# ✅ best_iteration で Retrain（全データ再学習）
# Step 1: ES で最適なイテレーション数を見つける（fit 期間のみ）
es_model = lgb.train(LGB_PARAMS, dtrain, valid_sets=[dval],
                     feval=feval_safe,
                     callbacks=[lgb.early_stopping(50)])
best_iter = es_model.best_iteration

# Step 2: fit + val 全部を使って同じ回数だけ再学習（ES なし）
params_final = {**LGB_PARAMS, 'num_iterations': best_iter}
final_model  = lgb.train(params_final, lgb.Dataset(X_all, y_all, weight=w_all))
# ↑ このモデルで test を予測
```

### ⚠️ トラップ5：重みの変換禁止（Raw Weights 厳守）

コンペの評価指標が `Σw*(y-ŷ)² / Σw*y²` の形の場合、**重みは変換してはいけない。**

```python
# ❌ NG: 重みを変換するとモデルが最適化する対象が変わる
sample_weight = np.log1p(raw_weight)   # → スコア=0.0000
sample_weight = np.sqrt(raw_weight)    # → スコア=0.0000（early stopping at round 5）

# ✅ OK: 生の重みをそのまま渡す
model.fit(X, y, sample_weight=raw_weight)   # → スコア=0.0100
```

---

## 5. コンペ全体のワークフロー

### フェーズ1：ベースライン構築（Day 1-2）

```
1. 公式のサンプルノートブックを読む
   → 評価指標の数式を正確に理解する
   → 重みの分布を確認（extreme weights の有無）

2. LinearRegression + raw weights で最初の提出
   → 「パイプラインが動くこと」の確認が目的

3. スコアが異常に低い場合のチェックリスト
   □ 重みを変換していないか？
   □ y_target の正規化をしていないか？
   □ データリークがないか？
```

### フェーズ2：特徴量探索（Day 3-7）

```
1. 高 weight サンプルの特性を分析
   → weight が高い行の y_target の分布を確認
   → 各特徴量と y_target の相関（重み付き）を計算

2. 特徴量エンジニアリングの実験
   → パイプライン貫通テスト（実験モード）で素早く試す
   → Polars で特徴量を追加（5秒で完了）

3. 追加した特徴量が有効かの判断基準
   □ CV スコアが上がる
   □ test 予測の値域が正常（極端な外れ値がない）
   □ LinearReg なら rcond（条件数）が正常
```

### フェーズ3：モデルチューニング（Day 8-14）

```
1. LightGBM ハイパーパラメータの優先度
   高: num_leaves, min_child_samples（過学習防止）
   中: learning_rate + n_estimators（精度/速度トレード）
   低: lambda_l1/l2（重み極端なら大きく）

2. アーキテクチャ
   → Horizon 別モデル
   → 5-Seed アンサンブル
   → Full Retrain（best_iter で再学習）
```

---

## クイックリファレンス

### LightGBM × 重み付きコンペ の設定テンプレート

```python
import lightgbm as lgb
import numpy as np

# 1. 評価関数（スコア反転・最小化）
def feval(preds, dataset):
    y_true = dataset.get_label()
    w      = dataset.get_weight()
    score  = competition_score(y_true, preds, w)  # コンペ固有の関数
    return ('neg_score', -float(score), False)     # 反転して最小化

# 2. パラメータ（metric=None でデフォルト無効化）
params = {
    'objective':  'regression',
    'metric':     'None',      # ← 必須: feval のみ使用
    'num_leaves': 31,          # 過学習防止（デフォルト31が無難）
    'learning_rate': 0.05,
    'num_iterations': 1000,    # ES が止める上限
    'lambda_l2': 1.0,
    'verbosity': -1,
    'seed': 42,
}

# 3. Early Stopping + Custom Feval
dtrain = lgb.Dataset(X_fit,  label=y_fit,  weight=w_fit)
dval   = lgb.Dataset(X_hold, label=y_hold, weight=w_hold, reference=dtrain)

model = lgb.train(
    params, dtrain,
    valid_sets=[dval],
    feval=feval,
    callbacks=[
        lgb.early_stopping(50, verbose=False),
        lgb.log_evaluation(100),
    ],
)
best_iter = model.best_iteration

# 4. Full Retrain
X_all = np.vstack([X_fit, X_hold])
y_all = np.concatenate([y_fit, y_hold])
w_all = np.concatenate([w_fit, w_hold])

final = lgb.train(
    {**params, 'num_iterations': best_iter},
    lgb.Dataset(X_all, label=y_all, weight=w_all),
)
preds = final.predict(X_test)
```

### Polars 時系列特徴量 テンプレート

```python
import polars as pl
import numpy as np

GRP = ['instrument_id', 'category']   # グループキー（コンペに合わせて変更）

def build_ts_features(df_pd, top_features, enc_stats=None):
    # ① sort guarantee（最重要）
    df = pl.from_pandas(df_pd).sort(GRP + ['time_index'])
    existing = set(df.columns)

    # ② temporal features（ラグ・ローリング）
    exprs = []
    for col in top_features:
        if col not in existing:
            continue
        exprs += [
            pl.col(col).shift(1).over(GRP).cast(pl.Float32).alias(f'{col}_lag1'),
            pl.col(col).shift(3).over(GRP).cast(pl.Float32).alias(f'{col}_lag3'),
            pl.col(col).diff(1).over(GRP).cast(pl.Float32).alias(f'{col}_diff1'),
            pl.col(col).shift(1).rolling_mean(window_size=5, min_periods=1)
              .over(GRP).cast(pl.Float32).alias(f'{col}_rm5'),
        ]
    df = df.with_columns(exprs)

    # ③ cross-sectional Z-score（Append）
    cs_exprs = []
    for col in top_features:
        if col not in existing:
            continue
        mu  = pl.col(col).mean().over('time_index')
        sig = pl.col(col).std().over('time_index')
        cs_exprs.append(
            pl.when(sig == 0.0)
              .then(pl.lit(0.0, dtype=pl.Float32))
              .otherwise(((pl.col(col) - mu) / sig).cast(pl.Float32))
              .alias(f'{col}_cs')
        )
    df = df.with_columns(cs_exprs)

    return df.to_pandas()  # NaN を保持して返す（呼び出し元でdropna/fillna）
```

---

*最終更新: 2026-03-24*
*プロジェクト: `my_kaggle_project` / コンペ: Hedge Fund TS Forecasting*
