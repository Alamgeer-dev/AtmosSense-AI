# AtmosSense AI - Weather Forecasting with RNN & LSTM

**AtmosSense AI** is a deep learning project that compares a **Basic RNN** and an **LSTM** for next-hour temperature forecasting. The project uses a **self-collected hourly weather dataset** (collected via the Open-Meteo Historical Archive API) and keeps the same preprocessing, chronological split, and evaluation setup for both models.

**Course:** Deep Learning 6A & 6B - Assignment 3 (RNN and LSTM)

## Problem (Sequence Task)

**Time-series forecasting:** given the previous **24 hourly weather observations**, predict the **next hour's temperature (°C)**.

This is a sequence regression problem where model quality depends on how well the network captures temporal patterns (daily cycles, recent trends, humidity/pressure/wind interactions).

## Dataset (Self-Collected)

I collected the dataset myself using the Open-Meteo Historical Archive API (free, no API key) with a small Python script (`src/collect_data.py`).

- **Collection script:** `python -m src.collect_data`
- **Source API:** https://open-meteo.com/en/docs/historical-weather-api
- **Location:** Lahore, Pakistan (latitude 31.5204, longitude 74.3587)
- **Date range collected:** 2021-01-01 to 2024-12-31 (hourly)
- **Rows collected:** 35,064 hourly observations
- **Output file:** `data/raw/lahore_hourly_weather_2021_2024.csv`
- **Collection metadata:** `data/raw/lahore_hourly_weather_2021_2024.meta.json`

### How I gathered it
1. Defined the location (Lahore) and a 4-year hourly window (2021-2024).
2. Requested hourly variables from the Open-Meteo archive endpoint using `requests`.
3. Mapped API field names to the project schema and saved a clean CSV + metadata JSON.

The script is reproducible: anyone can rerun it (or change city/coordinates/dates) to collect their own dataset.

### How I prepared it
- Parsed timestamps and sorted chronologically.
- Kept 5 weather features (same schema for both models):
  - `T (degC)` - temperature (target)
  - `p (mbar)` - surface pressure
  - `rh (%)` - relative humidity
  - `wv (m/s)` - wind speed
  - `max. wv (m/s)` - wind gust speed
- Handled missing/sentinel values (numeric coercion, `-9999` -> NaN, interpolation, ffill/bfill).
- Resampled to hourly means (safe normalization; data is already hourly).
- Scaled features with `MinMaxScaler` **fit on training split only** (no leakage).
- Built supervised sequences: **24 past hours -> next-hour temperature**.
- Split chronologically (no shuffle): **70% train / 15% validation / 15% test**.

## Models (Trained From Scratch)

Both models use the same input window, features, split, loss, optimizer, and training budget for a fair comparison.

### Basic RNN
- `Input(shape=(24, 5))`
- `SimpleRNN(64, activation='tanh')`
- `Dropout(0.1)`
- `Dense(1)` (linear output)

### LSTM
- `Input(shape=(24, 5))`
- `LSTM(64, activation='tanh')`
- `Dropout(0.1)`
- `Dense(1)` (linear output)

### Training setup (same for both)
- Optimizer: Adam (`learning_rate=0.001`)
- Loss: MSE
- Batch size: 64
- Max epochs: 30
- Early stopping: patience 5 (restore best weights)
- Random seed: 42

## Results (Actual Test Set)

Metrics are computed on the same held-out chronological test set (inverse-transformed to °C).

| Model | MAE (°C) | MSE (°C²) | RMSE (°C) | Train Time (s) | Inference (ms/sample) | Params | Epochs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Basic RNN | 0.5638 | 0.6689 | 0.8179 | 146.45 | 0.46 | 4,545 | 17 |
| LSTM | 0.5765 | 0.6836 | 0.8268 | 319.71 | 0.50 | 17,985 | 20 |

**Observation (this run):** On this collected Lahore dataset, the Basic RNN slightly outperformed LSTM on MAE/RMSE while training much faster and with far fewer parameters. LSTM remains competitive and may benefit more on longer-range dependencies or different data regimes; the key result is the fair, same-split comparison backed by saved artifacts.

## Saved Artifacts

- Models: `models/rnn_model.keras`, `models/lstm_model.keras`
- Weights (NumPy for lightweight demo): `models/rnn_model_weights.npz`, `models/lstm_model_weights.npz`
- Scaler: `models/scaler.pkl`, `models/scaler_params.json`
- Metadata/metrics: `models/model_metadata.json`
- Comparison + plots: `results/model_comparison.csv`, `results/training_loss.png`, `results/prediction_comparison.png`, `results/performance_comparison.png`, `results/error_distribution.png`

## Project Structure

```text
AtmosSense-AI/
  app.py                     # FastAPI app (Vercel entrypoint) - loads trained weights for demo
  api/index.py               # Vercel serverless entry
  streamlit_app.py           # Streamlit dashboard (optional local UI)
  src/
    collect_data.py          # Self-collect dataset from Open-Meteo API
    config.py                # Shared config (same settings for both models)
    data_utils.py            # Load/clean/resample/scale/sequence/split
    model_utils.py           # RNN/LSTM builders
    train.py                 # Train + evaluate + save artifacts
    inference_numpy.py       # Lightweight NumPy inference for demo
  data/raw/                  # Collected dataset CSV + metadata
  models/                    # Saved models, weights, scaler, metadata
  results/                   # Plots + metrics
  report/                    # Report generator and report assets
  notebooks/                 # Notebook
```

## Reproduce

### 1) Setup
```bash
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Collect the dataset (self-collected)
```bash
python -m src.collect_data
```
This saves `data/raw/lahore_hourly_weather_2021_2024.csv` and a `.meta.json` describing the collection.

### 3) Train and evaluate both models
```bash
python -m src.train
python scripts/export_weights.py
```
This regenerates models, scaler, metrics, plots, and NumPy weights used by the demo.

### 4) Run the demo locally
FastAPI (same app used for Vercel):
```bash
uvicorn app:app --reload
```
Open http://127.0.0.1:8000

Streamlit dashboard (optional):
```bash
streamlit run streamlit_app.py
```

## Demo (Vercel)

The deployed demo loads the saved model weights and shows:
- actual test metrics (RNN vs LSTM)
- example predictions table (Actual vs RNN vs LSTM)
- training loss curves + short analysis
- a CSV upload form for live next-hour prediction

Live link: https://atmosai-one.vercel.app/

## Project Links

- **Live Demo:** https://atmosai-one.vercel.app/
- **GitHub Repo:** https://github.com/your-username/AtmosSense-AI  <!-- replace with your repo URL -->
- **Report PDF:** `report/AtmosSense_AI_Report.pdf`
- **Demo Video:** <!-- add your video link -->
- **LinkedIn Post:** <!-- add your LinkedIn post link -->

## Notes for Assignment Submission

- Same chronological train/val/test split for both models (no leakage).
- Both models trained from scratch and compared on the same held-out test set.
- Training curves, prediction plots, error distribution, and example predictions included in `results/`.
- Dataset was self-collected and documented (script + metadata + README).

## Author
Ghulam Ahmed
