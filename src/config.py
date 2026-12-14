"""
Configuration constants for AtmosSense AI.
Centralizes all experiment settings so RNN and LSTM use identical conditions.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
REPORT_DIR = PROJECT_ROOT / "report"

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
# Primary dataset: self-collected hourly weather data via Open-Meteo Archive API.
# See src/collect_data.py and data/README.md for collection details.
COLLECTED_CSV_NAME = "lahore_hourly_weather_2021_2024.csv"
RAW_CSV_NAME = COLLECTED_CSV_NAME  # default dataset used by training

# Legacy/public reference dataset (kept for reference/fallback)
JENA_DATA_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip"
JENA_DATA_URL_FALLBACK = "https://storage.googleapis.com/download.tensorflow.org/data/jena_climate_2009_2016.csv.zip"
JENA_CSV_NAME = "jena_climate_2009_2016.csv"

# Backward-compatible names used by older code paths
DATA_URL = JENA_DATA_URL
DATA_URL_FALLBACK = JENA_DATA_URL_FALLBACK

# Features used for modeling (must match dataset column names)
FEATURE_COLUMNS = ["T (degC)", "p (mbar)", "rh (%)", "wv (m/s)", "max. wv (m/s)"]
TARGET_COLUMN = "T (degC)"
TARGET_INDEX = FEATURE_COLUMNS.index(TARGET_COLUMN)  # index of target within feature list

# ---------------------------------------------------------------------------
# Sequence / split settings
# ---------------------------------------------------------------------------
# Data is hourly. We keep an hourly resample step as a safe no-op/normalizer.
RESAMPLE_RULE = "1h"          # hourly resampling
LOOKBACK_HOURS = 24           # use previous 24 hourly observations
HORIZON = 1                   # predict 1 hour ahead

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# ---------------------------------------------------------------------------
# Training settings (kept identical for RNN and LSTM for a fair comparison)
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
EPOCHS = 30
BATCH_SIZE = 64
LEARNING_RATE = 0.001
RNN_UNITS = 64
LSTM_UNITS = 64
DROPOUT = 0.1
PATIENCE = 5  # early stopping patience (epochs)

# ---------------------------------------------------------------------------
# App / display
# ---------------------------------------------------------------------------
APP_TITLE = "AtmosSense AI"
APP_SUBTITLE = "Intelligent Weather Forecasting Using RNN & LSTM"
