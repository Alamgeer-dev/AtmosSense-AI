# Data Directory

## Primary dataset (self-collected)

This project uses a **self-collected hourly weather dataset** for Lahore, Pakistan, gathered via the **Open-Meteo Historical Archive API**.

- **Collection script:** `python -m src.collect_data`
- **Source:** https://open-meteo.com/en/docs/historical-weather-api (Open-Meteo Historical Archive API)
- **Location:** Lahore, Pakistan (lat 31.5204, lon 74.3587)
- **Date range:** 2021-01-01 to 2024-12-31 (hourly)
- **File:** `data/raw/lahore_hourly_weather_2021_2024.csv`
- **Metadata:** `data/raw/lahore_hourly_weather_2021_2024.meta.json`
- **Rows:** 35,064
- **Columns:** `Date Time`, `T (degC)`, `p (mbar)`, `rh (%)`, `wv (m/s)`, `max. wv (m/s)`

### How it was collected
The script `src/collect_data.py` sends an HTTP GET request to the Open-Meteo archive endpoint with the chosen coordinates, date range, and hourly variables (temperature, surface pressure, relative humidity, wind speed, wind gusts). The response is converted to a CSV in the project's schema and saved with a metadata JSON documenting the collection parameters.

To collect your own version (different city/dates), run for example:
```bash
python -m src.collect_data --city "Karachi" --latitude 24.8607 --longitude 67.0011 --start 2021-01-01 --end 2024-12-31 --out data/raw/karachi_hourly_weather_2021_2024.csv
```

## How it is prepared (used by training)
The training pipeline (`src/data_utils.py`) parses timestamps, sorts chronologically, coerces numeric values, handles missing/sentinel values, resamples to hourly, scales with MinMaxScaler fit on the training split only, and builds 24-hour input sequences to predict the next-hour temperature. Splits are chronological (70/15/15).

## Legacy reference
The repository also contains earlier experiments referencing the public Jena Climate dataset; the assignment-compliant version uses the self-collected dataset above.
