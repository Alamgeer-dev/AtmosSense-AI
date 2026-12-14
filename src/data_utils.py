"""
Data loading, cleaning, resampling, scaling, and sequence generation utilities.

Key fairness/rigor guarantees:
- Both models consume the exact same arrays produced by these functions.
- The scaler is fit on the TRAINING split only (no data leakage).
- Splits are chronological (no shuffling of time order).
- Sequences are built so that the target is strictly in the future relative to inputs.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Tuple, Dict

import numpy as np
import pandas as pd
import requests
from sklearn.preprocessing import MinMaxScaler

from . import config


def download_dataset(dest_dir: Path | None = None, url: str = config.DATA_URL) -> Path:
    """Download and extract the Jena Climate dataset. Returns path to CSV."""
    dest_dir = dest_dir or config.RAW_DATA_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    csv_path = dest_dir / config.RAW_CSV_NAME
    if csv_path.exists():
        return csv_path

    urls = [url]
    fallback = getattr(config, "DATA_URL_FALLBACK", None)
    if fallback and fallback not in urls:
        urls.append(fallback)
    # Extra known mirror
    extra = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip"
    if extra not in urls:
        urls.append(extra)

    last_err = None
    for candidate in urls:
        try:
            print(f"Downloading dataset from {candidate} ...")
            resp = requests.get(candidate, timeout=180)
            resp.raise_for_status()
            content = resp.content
            # Handle zip or raw csv
            if candidate.lower().endswith(".zip") or content[:2] == b"PK":
                with zipfile.ZipFile(io.BytesIO(content)) as zf:
                    members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
                    if not members:
                        raise FileNotFoundError("No CSV file found in the downloaded archive.")
                    member = config.RAW_CSV_NAME if config.RAW_CSV_NAME in members else members[0]
                    with zf.open(member) as src, open(csv_path, "wb") as dst:
                        dst.write(src.read())
            else:
                # Assume CSV
                with open(csv_path, "wb") as dst:
                    dst.write(content)
            print(f"Dataset saved to {csv_path}")
            return csv_path
        except Exception as e:
            last_err = e
            print(f"Download failed from {candidate}: {e}")

    raise RuntimeError(f"Could not download the Jena Climate dataset. Last error: {last_err}")


def load_raw_dataframe(csv_path: Path | str) -> pd.DataFrame:
    """Load the raw Jena Climate CSV into a DataFrame."""
    df = pd.read_csv(csv_path)
    # Normalize column names (strip whitespace)
    df.columns = [c.strip() for c in df.columns]
    return df


def clean_and_resample(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw dataframe and resample to hourly observations.

    Steps:
    - Parse the 'Date Time' column as datetime index.
    - Replace erroneous wind/velocity sentinel values (-9999) with NaN.
    - Keep only the selected feature columns.
    - Resample to hourly means (reduces 10-min noise, matches "24 hours" lookback).
    - Interpolate missing values (time-based) then drop any remaining NaNs.
    """
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    if "Date Time" not in df.columns:
        raise ValueError("Expected 'Date Time' column in the dataset.")

    # Parse datetime. The Jena dataset uses day.month.year format.
    df["Date Time"] = pd.to_datetime(df["Date Time"], format="%d.%m.%Y %H:%M:%S", errors="coerce")
    df = df.dropna(subset=["Date Time"])
    df = df.set_index("Date Time").sort_index()

    # Keep only required features
    missing = [c for c in config.FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    df = df[config.FEATURE_COLUMNS].copy()

    # Coerce to numeric and handle sentinel/error values
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Known sentinel in this dataset for wind velocity/gust
    df = df.replace(-9999.0, np.nan)

    # Resample to hourly means
    hourly = df.resample(config.RESAMPLE_RULE).mean()

    # Handle missing values: time interpolation, then forward/back fill for edges
    hourly = hourly.interpolate(method="time", limit_direction="both")
    hourly = hourly.ffill().bfill()

    # Final safety check
    if hourly.isna().any().any():
        hourly = hourly.dropna()

    hourly = hourly.astype(np.float32)
    return hourly


def chronological_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a time-indexed DataFrame chronologically into train/val/test."""
    n = len(df)
    train_end = int(n * config.TRAIN_RATIO)
    val_end = int(n * (config.TRAIN_RATIO + config.VAL_RATIO))

    train = df.iloc[:train_end].copy()
    val = df.iloc[train_end:val_end].copy()
    test = df.iloc[val_end:].copy()
    return train, val, test


def fit_scaler(train_df: pd.DataFrame) -> MinMaxScaler:
    """Fit a MinMaxScaler on training data only."""
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(train_df.values)
    return scaler


def scale_df(df: pd.DataFrame, scaler: MinMaxScaler) -> np.ndarray:
    """Transform a DataFrame using an already-fitted scaler."""
    return scaler.transform(df.values).astype(np.float32)


def make_sequences(
    data: np.ndarray,
    lookback: int = config.LOOKBACK_HOURS,
    horizon: int = config.HORIZON,
    target_index: int = config.TARGET_INDEX,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create sliding-window sequences for supervised learning.

    X shape: (samples, lookback, n_features)
    y shape: (samples,)  -- scaled target value at (i + lookback + horizon - 1)

    The target is the temperature at the next hour after the input window.
    """
    X, y = [], []
    max_i = len(data) - lookback - horizon + 1
    for i in range(max_i):
        X.append(data[i : i + lookback])
        y.append(data[i + lookback + horizon - 1, target_index])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def prepare_datasets(
    csv_path: Path | str | None = None,
) -> Dict[str, object]:
    """
    End-to-end data preparation.

    Returns a dict containing:
        - scaler: fitted MinMaxScaler
        - X_train, y_train, X_val, y_val, X_test, y_test: numpy arrays
        - train_df, val_df, test_df: hourly DataFrames (unscaled)
        - feature_columns, target_column, lookback
    """
    if csv_path is None:
        csv_path = download_dataset()

    raw = load_raw_dataframe(csv_path)
    hourly = clean_and_resample(raw)
    train_df, val_df, test_df = chronological_split(hourly)

    scaler = fit_scaler(train_df)
    train_scaled = scale_df(train_df, scaler)
    val_scaled = scale_df(val_df, scaler)
    test_scaled = scale_df(test_df, scaler)

    X_train, y_train = make_sequences(train_scaled)
    X_val, y_val = make_sequences(val_scaled)
    X_test, y_test = make_sequences(test_scaled)

    return {
        "scaler": scaler,
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "hourly_df": hourly,
        "feature_columns": list(config.FEATURE_COLUMNS),
        "target_column": config.TARGET_COLUMN,
        "lookback": config.LOOKBACK_HOURS,
    }


def inverse_transform_target(scaled_values: np.ndarray, scaler: MinMaxScaler) -> np.ndarray:
    """
    Convert scaled target (temperature) values back to Celsius.

    Builds a dummy array with the correct number of features, places the scaled
    target in the target column, inverse-transforms, and extracts the target.
    """
    scaled_values = np.array(scaled_values).reshape(-1)
    n_features = len(config.FEATURE_COLUMNS)
    dummy = np.zeros((len(scaled_values), n_features), dtype=np.float32)
    dummy[:, config.TARGET_INDEX] = scaled_values
    inversed = scaler.inverse_transform(dummy)
    return inversed[:, config.TARGET_INDEX]
