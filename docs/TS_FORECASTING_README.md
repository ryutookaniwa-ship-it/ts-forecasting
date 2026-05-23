# Time Series Forecasting Competition Solution

このプロジェクトは、海外の時系列予測コンペティション向けの包括的なソリューションテンプレートです。

## 重要な特徴

### 1. **データリーク防止 (Sequential Processing)**
- すべての予測は、その時点までのデータのみを使用
- `ts_index` による厳密な時間順序の維持
- TimeSeriesSplitによるクロスバリデーション（順序を保持）

### 2. **評価指標**
カスタム加重RMSE Skill Score：
```
ratio = sum(w * (y_true - y_pred)²) / sum(w * y_true²)
score = sqrt(1 - clip(ratio, 0, 1))
```

### 3. **グループ別対応**
複数レベルのグループ化に対応：
- Code, Sub-code, Sub-category, Horizon
- グループ内での順序処理

### 4. **効率的な実行**
- 6時間以内に実行可能
- LightGBM + XGBoost アンサンブル
- インクリメンタルな実装と修正が容易

## ディレクトリ構造

```
my_kaggle_project/
├── input/
│   └── ts-forecasting/          # コンペティションデータ
│       ├── train.parquet        # 訓練データ (またはCSV)
│       └── test.parquet         # テストデータ (またはCSV)
├── output/
│   └── ts-forecasting/
│       ├── submissions/         # submission.csv 出力先
│       ├── models/              # 訓練済みモデル保存先
│       └── logs/                # 実行ログ
├── notebooks/                   # EDA用Jupyterノートブック
└── src/
    ├── ts_config.py             # 設定パラメータ
    ├── ts_data_loader.py        # データ読み込み
    ├── ts_features.py           # 特徴量エンジニアリング
    ├── ts_metrics.py            # 評価メトリクス
    ├── ts_models.py             # モデル訓練
    └── ts_train.py              # メインパイプライン
```

## セットアップ

### 1. 必要なパッケージインストール

```bash
pip install pandas numpy lightgbm xgboost scikit-learn
```

### 2. データの配置

訓練・テストデータを以下に配置：
```
input/ts-forecasting/
├── train.parquet (or train.csv)
└── test.parquet (or test.csv)
```

### 3. パイプラインの実行

```bash
cd my_kaggle_project
python src/ts_train.py
```

## パイプラインの流れ

```
[1] 데이터 로드
     ↓
[2] 순차 순서 검증 (데이터 누수 없음 확인)
     ↓
[3] 특징 엔지니어링
    - 시차(Lag) 특징: target_lag_1 ~ target_lag_10
    - 이동 통계량(Rolling): mean, std, min, max
    - 차분(Difference) 특징: momentum
     ↓
[4] 크로스밸리데이션 (TimeSeriesSplit)
    - 5개 폴드별 가중 RMSE 계산
     ↓
[5] 최종 모델 훈련
    - LightGBM 회귀
    - XGBoost 회귀
    - 앙상블 평균
     ↓
[6] 제출 파일 생성
    - submission.csv 저장
```

## 주요 모듈

### ts_config.py
- 경로 설정
- 모델 하이퍼파라미터
- 특징 공학 파라미터

### ts_data_loader.py
- `load_data()`: 데이터 로드
- `validate_sequential_order()`: 시간 순서 검증
- `get_data_info()`: 데이터 정보 추출

### ts_features.py
세 가지 특징 유형 생성:
1. **Lag Features**: 과거 값 참조
2. **Rolling Features**: 이동 통계량
3. **Difference Features**: 변화율/모멘텀

특징 엔지니어링 중 look-ahead bias를 방지하기 위해 모든 이전 계산에 shift(1) 적용

### ts_metrics.py
- `weighted_rmse_score()`: 공식 메트릭
- `evaluate_by_group()`: 그룹별 성과 분석

### ts_models.py
- `train_lightgbm()`: LightGBM 훈련
- `train_xgboost()`: XGBoost 훈련  
- `cv_score()`: TimeSeries CV
- `train_and_predict()`: 최종 예측

### ts_train.py
통합 파이프라인:
1. 데이터 로드 및 검증
2. 특징 추출
3. CV 평가
4. 모델 훈련
5. 제출 파일 생성

## 출력

실행 후 다음 파일들이 생성됩니다:

```
output/ts-forecasting/
├── submissions/
│   └── submission.csv           # 최종 제출 파일
└── logs/
    └── ts_train_YYYYMMDD_HHMMSS.log  # 실행 로그
```

## 문서화 기능

### Logging
- 각 단계별 진행 상황 출력
- 특징 수, CV 점수, 예측 통계 표시
- 파일과 console 동시 출력

### 에러 처리
- 데이터 누수 확인
- Missing 값 자동 처리
- TimeSeriesSplit 강제 (과거 → 미래)

## 최적화를 위한 팁

### 1. 특징 추가
`src/ts_features.py`의 `engineer_features()` 수정:
```python
# 예: 지수이동평균(EMA) 추가
df[f'{target_col}_ema_{span}'] = df.groupby(group_cols)[target_col].ewm(span=span).mean()
```

### 2. 하이퍼파라미터 튜닝
`src/ts_models.py`의 `LGB_PARAMS`, `XGB_PARAMS` 수정

### 3. 그룹별 모델링
각 그룹별로 별도 모델 훈련 (현재: 통합 모델)

### 4. Weighted Ensemble
`cv_score()` 및 `train_and_predict()`에서 가중치 조정:
```python
predictions = (0.6 * pred_lgbm + 0.4 * pred_xgbm)  # 커스텀 가중치
```

## 주의사항

### ⚠️ 데이터 누수 방지 (반드시 준수)

❌ **하면 안 되는 것**:
- 시험 데이터를 특징 엔지니어링에 사용
- 미래 데이터로 정규화/스케일링
- 테스트 세트 정보를 모델에 제공

✓ **올바른 방법**:
- 각 타임스텝 t에서 t 이하의 데이터만 사용
- TimeSeriesSplit으로 순차적 검증
- Lag 만들 때 shift(1) 사용

### 데이터 형식 요구사항

**필수 열**:
- `ts_index` (정수): 시간 인덱스
- `target` 또는 `y`: 예측 대상값

**선택사항 열**:
- `code`, `sub_code`, `sub_category`, `horizon`: 그룹화 열
- `id`: 제출용 ID (없으면 자동 생성)

## 성능 목표

- 목표 CV Score: ≥ 0.60
- 실행 시간: < 6시간
- 메모리 사용량: < 10GB

## 문제 해결

### 1. "No module named 'lightgbm'"
```bash
pip install lightgbm xgboost
```

### 2. "KeyError: 'target'"
데이터에 `target` 또는 `y` 열이 있는지 확인

### 3. 메모리 부족
- `N_CV_SPLITS` 감소
- feature 수 감소
- 배치 크기 축소

### 4. 낮은 CV 점수
- 더 많은 특징 엔지니어링
- 하이퍼파라미터 최적화
- 모델 앙상블 가중치 조정

## 다음 단계 (고급)

1. **AutoML**: Optuna로 하이퍼파라미터 최적화
2. **Neural Networks**: LSTM/Transformer 모델 추가
3. **External Features**: 계절성, 휴일 등 외부 특징
4. **Stacking**: 메타-러너 모델 추가
5. **Uncertainty Quantification**: 신뢰도 구간 추정

## License

MIT License

## References

- LightGBM: https://lightgbm.readthedocs.io/
- XGBoost: https://xgboost.readthedocs.io/
- Scikit-learn TimeSeriesSplit: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html
- Kaggle Competition API: https://www.kaggle.com/docs/api
