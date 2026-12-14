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
    """Load the raw CSV into a DataFrame."""
    df = pd.read_csv(csv_path)
    # Normalize column names (strip whitespace)
    df.columns = [c.strip() for c in df.columns]
    return df


def _parse_datetime_series(series: pd.Series) -> pd.Series:
    """Parse datetimes robustly (supports Jena and ISO/Open-Meteo formats)."""
    # Try common formats first, then fall back to pandas inference.
    for fmt in ("%d.%m.%Y %H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        parsed = pd.to_datetime(series, format=fmt, errors="coerce")
        if parsed.notna().mean() > 0.9:
            return parsed
    return pd.to_datetime(series, errors="coerce", utc=False)


def clean_and_resample(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw dataframe and resample to hourly observations.

    Steps:
    - Parse the 'Date Time' column as datetime index.
    - Replace erroneous wind/velocity sentinel values (-9999) with NaN.
    - Keep only the selected feature columns.
    - Resample to hourly means (safe even if data is already hourly).
    - Interpolate missing values (time-based) then drop any remaining NaNs.
    """
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    if "Date Time" not in df.columns:
        raise ValueError("Expected 'Date Time' column in the dataset.")

    # Parse datetime robustly (Jena format or ISO format from Open-Meteo).
    df["Date Time"] = _parse_datetime_series(df["Date Time"])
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

    # Ensure no NaNs remain
    remaining_nans = int(hourly.isna().sum().sum())
    if remaining_nans > 0:
        hourly = hourly.dropna()
    return hourly


def make_sequences(
    data: np.ndarray,
    target_index: int,
    lookback: int,
    horizon: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert a 2D array (timesteps, features) into supervised sequences.

    X[i] = data[i : i+lookback]            (shape: lookback x features)
    y[i] = data[i+lookback+horizon-1, target_index]
    """
    X, y = [], []
    max_start = len(data) - lookback - horizon + 1
    for i in range(max_start):
        X.append(data[i : i + lookback])
        y.append(data[i + lookback + horizon - 1, target_index])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = config.TRAIN_RATIO,
    val_ratio: float = config.VAL_RATIO,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a time-indexed DataFrame chronologically (no shuffle)."""
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()
    return train_df, val_df, test_df


def scale_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, MinMaxScaler]:
    """
    Fit MinMaxScaler on TRAIN only, then transform train/val/test.
    Returns scaled numpy arrays and the fitted scaler.
    """
    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_df.values)
    val_scaled = scaler.transform(val_df.values)
    test_scaled = scaler.transform(test_df.values)
    return train_scaled, val_scaled, test_scaled, scaler


def prepare_datasets(csv_path: Path | str | None = None) -> Dict[str, object]:
    """
    End-to-end data preparation.
    Returns a dict containing splits, scaled arrays, sequences, scaler, and metadata.
    """
    if csv_path is None:
        # Prefer the configured local dataset; fall back to download only for Jena.
        candidate = config.RAW_DATA_DIR / config.RAW_CSV_NAME
        if candidate.exists():
            csv_path = candidate
        elif config.RAW_CSV_NAME == config.JENA_CSV_NAME:
            csv_path = download_dataset()
        else:
            raise FileNotFoundError(
                f"Dataset not found at {candidate}. "
                f"Run `python -m src.collect_data` to collect it, or place the CSV at that path."
            )
    csv_path = Path(csv_path)

    raw_df = load_raw_dataframe(csv_path)
    hourly_df = clean_and_resample(raw_df)

    train_df, val_df, test_df = chronological_split(hourly_df)
    train_scaled, val_scaled, test_scaled, scaler = scale_splits(train_df, val_df, test_df)

    # Build sequences separately per split to prevent boundary leakage.
    X_train, y_train = make_sequences(train_scaled, config.TARGET_INDEX, config.LOOKBACK_HOURS, config.HORIZON)
    X_val, y_val = make_sequences(val_scaled, config.TARGET_INDEX, config.LOOKBACK_HOURS, config.HORIZON)
    X_test, y_test = make_sequences(test_scaled, config.TARGET_INDEX, config.LOOKBACK_HOURS, config.HORIZON)

    meta = {
        "csv_path": str(csv_path),
        "raw_rows": int(len(raw_df)),
        "hourly_rows": int(len(hourly_df)),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "X_train_shape": list(X_train.shape),
        "y_train_shape": list(y_train.shape),
        "X_val_shape": list(X_val.shape),
        "y_val_shape": list(y_val.shape),
        "X_test_shape": list(X_test.shape),
        "y_test_shape": list(y_test.shape),
        "feature_columns": config.FEATURE_COLUMNS,
        "target_column": config.TARGET_COLUMN,
        "lookback_hours": config.LOOKBACK_HOURS,
        "horizon": config.HORIZON,
        "train_ratio": config.TRAIN_RATIO,
        "val_ratio": config.VAL_RATIO,
        "test_ratio": config.TEST_RATIO,
        "date_start": str(hourly_df.index.min()),
        "date_end": str(hourly_df.index.max()),
    }

    return {
        "raw_df": raw_df,
        "hourly_df": hourly_df,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "train_scaled": train_scaled,
        "val_scaled": val_scaled,
        "test_scaled": test_scaled,
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "scaler": scaler,
        "meta": meta,
    }


def inverse_transform_target(values: np.ndarray, scaler: MinMaxScaler) -> np.ndarray:
    """Inverse-transform a 1D array of scaled target values back to Celsius."""
    values = np.asarray(values).reshape(-1)
    dummy = np.zeros((len(values), len(config.FEATURE_COLUMNS)), dtype=np.float32)
    dummy[:, config.TARGET_INDEX] = values
    inv = scaler.inverse_transform(dummy)
    return inv[:, config.TARGET_INDEX]
