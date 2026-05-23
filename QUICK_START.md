# Time Series Forecasting Competition - Quick Start Guide

## 📋 プロジェクト概要

このプロジェクトは、Kaggleの時系列予測競技向けの包括的なソリューションです。以下の特徴があります：

- ✅ **データリーク防止**: TimeSeriesSplitにより、過去データのみを使用
- ✅ **シーケンシャル処理**: ts_indexで厳密に順序を保持
- ✅ **グループ別対応**: code/sub-code/sub-category/horizonごとのモデリング
- ✅ **効率性**: 6時間以内に実行可能

## 🚀 クイックスタート

### 1. 環境セットアップ

```bash
# 必要なパッケージをインストール
pip install pandas numpy lightgbm xgboost scikit-learn
```

### 2. データファイルの配置

```
input/ts-forecasting/
├── train.parquet    (またはtrain.csv)
└── test.parquet     (またはtest.csv)
```

トレーニングデータは以下の列を含む必要があります：
- `ts_index`: 時間インデックス（整数）
- `target` または `y`: 予測対象値
- `code`, `sub_code`, `sub_category`, `horizon`: グループ化列（オプション）

### 3. 訓練とモデル生成

```bash
# フル訓練パイプラインを実行（EDAとモデル訓練）
python src/ts_train.py

# Jupyter Notebookでの対話的分析
jupyter notebook notebooks/time_series_eda.ipynb
```

### 4. 提出ファイルの確認

```
output/ts-forecasting/submissions/submission.csv
```

## 📁 ファイル構造

```
src/
├── ts_config.py          # 設定・パラメータ定義
├── ts_data_loader.py     # データ読み込み・検証
├── ts_features.py        # 特徴量エンジニアリング
├── ts_metrics.py         # 評価メトリクス（加重RMSE）
├── ts_models.py          # モデル訓練（LightGBM, XGBoost）
└── ts_train.py           # 統合パイプライン

notebooks/
└── time_series_eda.ipynb # EDA用ノートブック

output/ts-forecasting/
├── submissions/
│   └── submission.csv    # 最終提出ファイル
├── models/               # 訓練済みモデル保存先
└── logs/                 # 実行ログ
```

## 🔄 パイプラインの流れ

```
DATA LOADING
    ↓ (検証: ts_indexが単調増加)
    ↓
FEATURE ENGINEERING
    ├── ラグ特徴 (target_lag_1...10)
    ├── 移動統計量 (rolling mean/std/min/max)
    └── 差分特徴 (momentum)
    ↓
TIME SERIES CROSS-VALIDATION (5-fold)
    ├── Fold 1-5: TimeSeriesSplit
    └── 評価指標: 加重RMSE Skill Score
    ↓
MODEL TRAINING
    ├── LightGBM 回帰
    ├── XGBoost 回帰
    └── アンサンブル（平均）
    ↓
PREDICTION GENERATION
    └── submission.csv (id, prediction)
```

## 📊 評価指標

**加重RMSE Skill Score**（公式メトリクス）:

```python
def weighted_rmse_score(y_target, y_pred, w=None):
    if w is None:
        w = np.ones_like(y_target)
    
    denom = np.sum(w * y_target ** 2)
    ratio = np.sum(w * (y_target - y_pred) ** 2) / denom
    clipped = np.clip(ratio, 0, 1)
    return np.sqrt(1 - clipped)
```

**目標スコア**: ≥ 0.60

## ⚠️ データリーク防止（重要）

### ✅ 正しいアプローチ
- 各タイムステップ t での予測は t 以前のデータのみ使用
- TimeSeriesSplitで順序を保持したCV
- Lag特徴でshift(1)を使用

### ❌ 禁止事項
- テストセットの統計量を訓練に使用
- 未来データの正規化パラメータ
- 全データの平均・分散で標準化

## 🔧 カスタマイズ方法

### 特徴量の追加

`src/ts_features.py` の `engineer_features()` を編集：

```python
# 例: 指数移動平均を追加
df['target_ema_10'] = df.groupby(group_cols)['target'].ewm(span=10).mean()
```

### ハイパーパラメータ調整

`src/ts_models.py` のパラメータを編集：

```python
LGB_PARAMS = {
    'max_depth': 7,          # 増加 → より複雑
    'num_leaves': 50,        # 増加 → より複雑
    'learning_rate': 0.03,   # 減少 → より遅い学習
    'n_estimators': 300,     # 増加 → より多くのサイクル
}
```

### グループ別重み付け

`src/ts_train.py` の訓練セクションで、グループ別の重みを設定：

```python
# グループ内の最近のデータに高い重みを付与
weights = np.exp((train_fe.index / len(train_fe)) * 2)  # 時間とともに増加
```

## 📈 パフォーマンス最適化

### 実行時間短縮
- `N_CV_SPLITS`: 5 → 3 に減少
- 特徴量数を削減
- LightGBMの`n_estimators`を減少

### 精度向上
- より多くの特徴量エンジニアリング
- ハイパーパラメータのチューニング（Optuna連携可能）
- グループ別モデルの実装
- スタッキング/ブレンディング

## 🐛 トラブルシューティング

| 問題 | 解決策 |
|------|------|
| `ModuleNotFoundError: No module named 'lightgbm'` | `pip install lightgbm xgboost` |
| `KeyError: 'target'` | データに`target`または`y`列がある確認 |
| メモリ不足 | CV分割数減少、特徴量削減、バッチ処理 |
| スコアが低い | 特徴量エンジニアリング強化、ハイパラ最適化 |
| 実行時間が長い | モデルパラメータ簡略化、CV分割数削減 |

## 📝 提出ファイル形式

最終的な提出ファイル (`submission.csv`) の形式：

```csv
id,prediction
W2MW3G2L__STALY73S__9ZI8OAJB__1__2991,5.764190326788755
83EG83KQ__R571RU17__PHHHVYZI__1__3353,5.764190326788755
W2MW3G2L__STALY73S__Q101PRO5__3__2991,5225125.5454
83EG83KQ__R571RU17__PZ9S1Z4V__1__3353,4545.4545
```

## 🎯 次のステップ

1. **データ探索**: `notebooks/time_series_eda.ipynb` で詳細分析
2. **ベースラインモデル**: `python src/ts_train.py` で初期スコア取得
3. **改善反復**:
   - 特徴量エンジニアリング強化
   - ハイパーパラメータチューニング
   - 異なるモデルアーキテクチャ試験
4. **アンサンブル**: 複数のアプローチを組み合わせ

## 📚 参考資料

- [LightGBM Documentation](https://lightgbm.readthedocs.io/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Scikit-learn TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html)
- [Kaggle Competition Rules](https://kaggle.com/competitions/ts-forecasting)

## 📞 サポート

ご質問やバグ報告は、以下のログファイルで詳細を確認してください：

```
output/ts-forecasting/logs/ts_train_YYYYMMDD_HHMMSS.log
```

---

**最後に**: コンペティション規則を厳密に守ってください。特にデータリークに注意！
