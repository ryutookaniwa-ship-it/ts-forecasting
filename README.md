# Time Series Forecasting

Multi-horizon time series forecasting with data leakage prevention.
**Kaggle Competition** | Custom weighted RMSE Skill Score

## Problem

Forecast future values across multiple groups (codes, sub-codes, sub-categories) and horizons, using only data available up to each prediction point. Strict temporal ordering required.

## Approach

### Data Leakage Diagnosis

Before modeling, conducted a systematic leakage audit (see `docs/LEAKAGE_DIAGNOSIS_REPORT.md`):
- Discovered target-time correlation of **0.977** indicating strong trend components
- Verified group columns have no leakage (0% variance explained)
- Confirmed random temporal distribution of groups (no time clustering)

This audit shaped our entire CV strategy - using `TimeSeriesSplit` instead of random KFold.

### Feature Engineering

- **Lag features**: Multi-horizon lag values with strict temporal ordering
- **Rolling statistics**: Moving averages and standard deviations (window sizes: 7, 14, 28)
- **Calendar features**: Day-of-week, month, quarter effects
- **Group-level features**: Per-group trend and seasonality decomposition

### Modeling

- **LightGBM**: Horizon-specific models with group-aware training
- **Linear baseline**: Per-group linear trend for comparison
- **Evaluation**: Custom weighted RMSE Skill Score with sequential validation

## Key Techniques

| Technique | Purpose |
|-----------|---------|
| Sequential processing | Prevent future data leakage |
| TimeSeriesSplit CV | Temporally honest validation |
| Horizon-specific models | Separate model per forecast horizon |
| LightGBM + Linear ensemble | Combine tree-based and parametric approaches |

## Project Structure

```
src/
  ts_config.py        # Configuration & parameters
  ts_data_loader.py   # Data loading with temporal validation
  ts_features.py      # Feature engineering pipeline
  ts_metrics.py       # Custom evaluation metrics
  ts_models.py        # Model training & prediction
  ts_train.py         # Main pipeline orchestration
notebooks/             # EDA & analysis notebooks
docs/                  # Leakage diagnosis, playbook
```

## Tech Stack

Python, LightGBM, XGBoost, pandas, scikit-learn
