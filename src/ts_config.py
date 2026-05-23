"""
Time Series Forecasting Competition Configuration
"""
import os
from pathlib import Path

# --- Project Root ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --- Current Competition ---
COMPETITION_NAME = 'ts-forecasting'

# --- Dynamic Paths ---
INPUT_DIR = PROJECT_ROOT / 'input' / COMPETITION_NAME
OUTPUT_DIR = PROJECT_ROOT / 'output' / COMPETITION_NAME

SUBMISSIONS_DIR = OUTPUT_DIR / 'submissions'
MODELS_DIR = OUTPUT_DIR / 'models'
LOGS_DIR = OUTPUT_DIR / 'logs'

# --- Auto-create directories ---
for d in [INPUT_DIR, SUBMISSIONS_DIR, MODELS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# --- Global Constants ---
TARGET_SCORE = 0.60
MAX_COMPUTE_TIME_MINUTES = 360  # 6 hours
RANDOM_STATE = 42

# --- Model Parameters ---
LOOKBACK_WINDOW = 20  # Number of previous timesteps to use as input
N_CV_SPLITS = 3
TEST_SIZE = 0.15

# --- Feature Engineering ---
ROLLING_WINDOWS = [5, 10, 20]
DIFF_LAGS = [1, 7]
