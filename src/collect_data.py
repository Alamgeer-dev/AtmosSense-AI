"""
Collect a real hourly weather dataset yourself using the Open-Meteo Archive API.

This satisfies the assignment requirement: "Use a dataset you collected yourself
and document how you gathered and prepared it."

How collection works:
- Source API: Open-Meteo Historical Archive API (https://open-meteo.com/)
- Method: HTTP GET request for hourly weather variables for a chosen location
  and date range. No API key required.
- Output: a CSV saved to data/raw/ (or a custom path).

Usage:
    python -m src.collect_data
    python -m src.collect_data --city "Lahore" --latitude 31.5204 --longitude 74.3587 --start 2021-01-01 --end 2024-12-31
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import requests

from . import config

# Hourly variables we collect (mapped to project feature names later)
HOURLY_VARS = [
    "temperature_2m",        # -> T (degC)
    "surface_pressure",      # -> p (mbar)
    "relative_humidity_2m",  # -> rh (%)
    "wind_speed_10m",        # -> wv (m/s)
    "wind_gusts_10m",        # -> max. wv (m/s)
]

# Mapping from Open-Meteo names to the project's canonical feature names
OPEN_METEO_TO_FEATURE = {
    "time": "Date Time",
    "temperature_2m": "T (degC)",
    "surface_pressure": "p (mbar)",
    "relative_humidity_2m": "rh (%)",
    "wind_speed_10m": "wv (m/s)",
    "wind_gusts_10m": "max. wv (m/s)",
}

DEFAULT_CITY = "Lahore"
DEFAULT_LAT = 31.5204
DEFAULT_LON = 74.3587
DEFAULT_START = "2021-01-01"
DEFAULT_END = "2024-12-31"
DEFAULT_OUT = config.RAW_DATA_DIR / "lahore_hourly_weather_2021_2024.csv"


def collect_open_meteo(
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
    timezone: str = "auto",
) -> pd.DataFrame:
    """Fetch hourly historical weather from Open-Meteo and return a DataFrame."""
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(HOURLY_VARS),
        "timezone": timezone,
    }
    print(f"Requesting hourly weather data from Open-Meteo...")
    print(f"  Location: lat={latitude}, lon={longitude}")
    print(f"  Date range: {start_date} to {end_date}")
    print(f"  Variables: {HOURLY_VARS}")
    resp = requests.get(url, params=params, timeout=60)
    resp.raise_for_status()
    payload = resp.json()

    hourly = payload.get("hourly")
    if not hourly or "time" not in hourly:
        raise ValueError(f"Unexpected API response (missing 'hourly.time'): {list(payload.keys())}")

    df = pd.DataFrame(hourly)
    # Rename to canonical project column names
    df = df.rename(columns=OPEN_METEO_TO_FEATURE)

    # Ensure column order
    ordered = ["Date Time"] + config.FEATURE_COLUMNS
    missing = [c for c in ordered if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns after rename: {missing}")
    df = df[ordered]
    return df


def save_dataset(df: pd.DataFrame, out_path: Path, meta: dict) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    # Write a small metadata sidecar documenting collection
    meta_path = out_path.with_suffix(".meta.json")
    import json
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved dataset: {out_path} ({len(df):,} rows, {len(df.columns)} columns)")
    print(f"Saved metadata: {meta_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Collect hourly weather dataset from Open-Meteo.")
    parser.add_argument("--city", default=DEFAULT_CITY)
    parser.add_argument("--latitude", type=float, default=DEFAULT_LAT)
    parser.add_argument("--longitude", type=float, default=DEFAULT_LON)
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=DEFAULT_END)
    parser.add_argument("--timezone", default="auto")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    df = collect_open_meteo(args.latitude, args.longitude, args.start, args.end, args.timezone)

    meta = {
        "source": "Open-Meteo Historical Archive API",
        "source_url": "https://archive-api.open-meteo.com/v1/archive",
        "documentation": "https://open-meteo.com/en/docs/historical-weather-api",
        "collection_method": "Downloaded via HTTP GET request using src/collect_data.py (self-collected by the project author).",
        "city": args.city,
        "latitude": args.latitude,
        "longitude": args.longitude,
        "start_date": args.start,
        "end_date": args.end,
        "timezone": args.timezone,
        "hourly_variables_open_meteo": HOURLY_VARS,
        "column_mapping": OPEN_METEO_TO_FEATURE,
        "rows": int(len(df)),
        "columns": list(df.columns),
    }
    save_dataset(df, Path(args.out), meta)

    # Quick summary
    print("\nDataset summary:")
    print(df.describe().round(3).to_string())
    print(f"\nDate range: {df['Date Time'].iloc[0]} -> {df['Date Time'].iloc[-1]}")
    print(f"Missing values per column:\n{df.isna().sum().to_string()}")


if __name__ == "__main__":
    main()
