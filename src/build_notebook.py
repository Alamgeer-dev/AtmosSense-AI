"""
Build the AtmosSense AI Colab notebook programmatically.
Run: python -m src.build_notebook
"""
from __future__ import annotations
import json
from pathlib import Path

def md(src):
    return {"cell_type":"markdown","metadata":{},"source":src}

def code(src):
    return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":src}

def build():
    cells = []

    cells.append(md(r"""# AtmosSense AI — Intelligent Weather Forecasting Using RNN and LSTM

**Course:** Deep Learning 6A & 6B — Assignment 3  
**Project Part (B):** RNN and LSTM (5 Marks)

## Project Overview
This notebook builds and compares two Deep Learning models for short-term weather forecasting using the **Jena Climate Dataset**:

- **Model A:** Basic Recurrent Neural Network (RNN)
- **Model B:** Long Short-Term Memory (LSTM)

Both models are trained **from scratch** on the **same** dataset, features, sequence length, split, preprocessing, and evaluation metrics. The goal is to predict the **next hour's temperature (°C)** using the previous **24 hours** of weather observations.

### Features used
- Temperature (`T (degC)`)
- Pressure (`p (mbar)`)
- Relative Humidity (`rh (%)`)
- Wind Speed (`wv (m/s)`)
- Max Wind Speed (`max. wv (m/s)`)

### Fair experiment rules
- Same data and chronological train/validation/test split
- Scaler fit on training data only (no data leakage)
- Same lookback window (24 hours), horizon (1 hour)
- Comparable architecture and training settings
- Same evaluation metrics (MAE, MSE, RMSE) reported in **°C** (inverse-transformed)
- Reproducible random seeds
"""))

    cells.append(md("## 1. Setup & Library Imports"))
    cells.append(code(r"""# If running in Google Colab, TensorFlow is preinstalled.
# Uncomment the following line if you need to install dependencies:
# !pip install -q tensorflow pandas numpy scikit-learn matplotlib seaborn joblib

import os
import random
import time
import json
import zipfile
import io
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import requests
import joblib
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras import layers, models, optimizers, callbacks

print('TensorFlow version:', tf.__version__)
print('GPU available:', tf.config.list_physical_devices('GPU'))

# Reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)
os.environ['PYTHONHASHSEED'] = str(RANDOM_SEED)
"""))

    cells.append(md("## 2. Configuration (same for both models)"))
    cells.append(code(r"""# Dataset
DATA_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip"
DATA_URL_FALLBACK = "https://storage.googleapis.com/download.tensorflow.org/data/jena_climate_2009_2016.csv.zip"
RAW_CSV_NAME = "jena_climate_2009_2016.csv"

# Features
FEATURE_COLUMNS = ["T (degC)", "p (mbar)", "rh (%)", "wv (m/s)", "max. wv (m/s)"]
TARGET_COLUMN = "T (degC)"
TARGET_INDEX = FEATURE_COLUMNS.index(TARGET_COLUMN)

# Sequence / split
RESAMPLE_RULE = "1h"     # hourly resampling
LOOKBACK_HOURS = 24      # previous 24 hours
HORIZON = 1              # predict next 1 hour
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Training (identical for fair comparison)
EPOCHS = 30
BATCH_SIZE = 64
LEARNING_RATE = 0.001
RNN_UNITS = 64
LSTM_UNITS = 64
DROPOUT = 0.1
PATIENCE = 5

# Output dirs
OUTPUT_DIR = Path('atmosense_outputs')
MODELS_DIR = OUTPUT_DIR / 'models'
RESULTS_DIR = OUTPUT_DIR / 'results'
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print('Configuration loaded.')
print('Features:', FEATURE_COLUMNS)
print('Lookback:', LOOKBACK_HOURS, 'hours | Horizon:', HORIZON, 'hour')
"""))

    cells.append(md("""## 3. Dataset Download
We use the public **Jena Climate Dataset** (Max Planck Institute for Biogeochemistry).  
Source: https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip
"""))
    cells.append(code(r"""def download_jena_dataset(url=DATA_URL, dest_dir='data_raw'):
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    csv_path = dest_dir / RAW_CSV_NAME
    if csv_path.exists():
        print(f'Dataset already exists: {csv_path}')
        return csv_path
    print('Downloading dataset...')
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        members = [m for m in zf.namelist() if m.lower().endswith('.csv')]
        member = RAW_CSV_NAME if RAW_CSV_NAME in members else members[0]
        with zf.open(member) as src, open(csv_path, 'wb') as dst:
            dst.write(src.read())
    print(f'Saved to: {csv_path}')
    return csv_path

csv_path = download_jena_dataset()
print(csv_path)
"""))

    cells.append(md("## 4. Dataset Loading & Exploration"))
    cells.append(code(r"""df_raw = pd.read_csv(csv_path)
df_raw.columns = [c.strip() for c in df_raw.columns]
print('Shape:', df_raw.shape)
print('Columns:', list(df_raw.columns))
df_raw.head()
"""))

    cells.append(code(r"""# Basic info
print(df_raw.info())
print('\nMissing values per column:')
print(df_raw.isna().sum())
"""))

    cells.append(code(r"""# Quick stats for selected features (before cleaning)
available = [c for c in FEATURE_COLUMNS if c in df_raw.columns]
df_raw[available].describe().T
"""))

    cells.append(md("""## 5. Data Preprocessing
Steps:
1. Parse `Date Time` and sort chronologically.
2. Keep only the 5 required features.
3. Convert to numeric and replace known sentinel values (-9999) with NaN.
4. Resample to **hourly** means (so 24 steps = 24 hours).
5. Interpolate missing values (time-based) and fill remaining edges.
6. Confirm no missing values remain.

This keeps the forecasting task interpretable: **past 24 hours -> next hour temperature**.
"""))
    cells.append(code(r"""def clean_and_resample(df):
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    # Parse datetime
    df['Date Time'] = pd.to_datetime(df['Date Time'], format='%d.%m.%Y %H:%M:%S', errors='coerce')
    df = df.dropna(subset=['Date Time'])
    df = df.set_index('Date Time').sort_index()

    # Select features
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f'Missing required columns: {missing}')
    df = df[FEATURE_COLUMNS].copy()

    # Numeric conversion + sentinel handling
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.replace(-9999.0, np.nan)

    # Hourly resampling
    hourly = df.resample(RESAMPLE_RULE).mean()

    # Missing value handling
    hourly = hourly.interpolate(method='time', limit_direction='both')
    hourly = hourly.ffill().bfill()

    if hourly.isna().any().any():
        # As a final safeguard, drop any remaining NaN rows (rare)
        hourly = hourly.dropna()

    return hourly.astype(np.float32)

hourly_df = clean_and_resample(df_raw)
print('Hourly shape:', hourly_df.shape)
print('Date range:', hourly_df.index.min(), 'to', hourly_df.index.max())
print('Missing values after cleaning:')
print(hourly_df.isna().sum())
hourly_df.head()
"""))

    cells.append(code(r"""# Visualize the target temperature over time (downsampled for plotting)
plt.figure(figsize=(12,4))
hourly_df['T (degC)'].iloc[::24].plot(color='#2c7fb8', linewidth=0.8)
plt.title('Hourly Temperature (sampled daily for display)')
plt.xlabel('Date')
plt.ylabel('Temperature (°C)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
"""))

    cells.append(md("""## 6. Chronological Train / Validation / Test Split
We split **chronologically** (no shuffling) to avoid leaking future information into training.

- Train: 70%
- Validation: 15%
- Test: 15%
"""))
    cells.append(code(r"""n = len(hourly_df)
train_end = int(n * TRAIN_RATIO)
val_end = int(n * (TRAIN_RATIO + VAL_RATIO))

train_df = hourly_df.iloc[:train_end].copy()
val_df   = hourly_df.iloc[train_end:val_end].copy()
test_df  = hourly_df.iloc[val_end:].copy()

print(f'Total hourly rows: {n}')
print(f'Train: {len(train_df)} ({len(train_df)/n:.1%})  range: {train_df.index.min()} -> {train_df.index.max()}')
print(f'Val:   {len(val_df)} ({len(val_df)/n:.1%})  range: {val_df.index.min()} -> {val_df.index.max()}')
print(f'Test:  {len(test_df)} ({len(test_df)/n:.1%})  range: {test_df.index.min()} -> {test_df.index.max()}')
"""))

    cells.append(md("""## 7. Normalization (MinMaxScaler)
The scaler is **fit on the training set only** and then applied to validation and test sets. This prevents data leakage.
"""))
    cells.append(code(r"""scaler = MinMaxScaler(feature_range=(0, 1))
scaler.fit(train_df.values)

train_scaled = scaler.transform(train_df.values).astype(np.float32)
val_scaled   = scaler.transform(val_df.values).astype(np.float32)
test_scaled  = scaler.transform(test_df.values).astype(np.float32)

print('Train scaled shape:', train_scaled.shape)
print('Val scaled shape:  ', val_scaled.shape)
print('Test scaled shape: ', test_scaled.shape)

# Save the scaler for the web app
joblib.dump(scaler, MODELS_DIR / 'scaler.pkl')
print('Scaler saved to', MODELS_DIR / 'scaler.pkl')
"""))

    cells.append(md("""## 8. Sequence Generation (Time-Series Windowing)
We create supervised-learning sequences:

- **Input (X):** previous 24 hourly observations (all 5 features) → shape `(samples, 24, 5)`
- **Target (y):** temperature at the next hour → shape `(samples,)`

The target is always strictly after the input window.
"""))
    cells.append(code(r"""def make_sequences(data, lookback=LOOKBACK_HOURS, horizon=HORIZON, target_index=TARGET_INDEX):
    X, y = [], []
    max_i = len(data) - lookback - horizon + 1
    for i in range(max_i):
        X.append(data[i:i+lookback])
        y.append(data[i + lookback + horizon - 1, target_index])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

X_train, y_train = make_sequences(train_scaled)
X_val, y_val     = make_sequences(val_scaled)
X_test, y_test   = make_sequences(test_scaled)

print('X_train:', X_train.shape, 'y_train:', y_train.shape)
print('X_val:  ', X_val.shape,   'y_val:  ', y_val.shape)
print('X_test: ', X_test.shape,  'y_test: ', y_test.shape)

# Sanity check: target corresponds to temperature column
print('\nTarget column:', TARGET_COLUMN, '| target index in features:', TARGET_INDEX)
"""))

    cells.append(md("""## 9. Helper Functions (Evaluation & Plotting)
Metrics are computed in **degrees Celsius** by inverse-transforming predictions and actual values.
"""))
    cells.append(code(r"""def inverse_transform_target(scaled_values, scaler, target_index=TARGET_INDEX, n_features=len(FEATURE_COLUMNS)):
    scaled_values = np.array(scaled_values).reshape(-1)
    dummy = np.zeros((len(scaled_values), n_features), dtype=np.float32)
    dummy[:, target_index] = scaled_values
    inversed = scaler.inverse_transform(dummy)
    return inversed[:, target_index]

def evaluate_model(model, X_test, y_test, scaler):
    # Warm-up
    _ = model.predict(X_test[:min(32, len(X_test))], verbose=0)
    start = time.perf_counter()
    y_pred_scaled = model.predict(X_test, verbose=0).reshape(-1)
    infer_time = time.perf_counter() - start

    y_true_c = inverse_transform_target(y_test, scaler)
    y_pred_c = inverse_transform_target(y_pred_scaled, scaler)

    mae = float(mean_absolute_error(y_true_c, y_pred_c))
    mse = float(mean_squared_error(y_true_c, y_pred_c))
    rmse = float(math.sqrt(mse))
    return {
        'mae_c': mae, 'mse_c': mse, 'rmse_c': rmse,
        'inference_time_sec_total': float(infer_time),
        'inference_time_ms_per_sample': float((infer_time / len(X_test)) * 1000),
        'y_true_c': y_true_c, 'y_pred_c': y_pred_c
    }

def get_callbacks(patience=PATIENCE):
    return [callbacks.EarlyStopping(monitor='val_loss', patience=patience,
                                    restore_best_weights=True, verbose=1)]

def count_params(model):
    return int(np.sum([np.prod(v.shape) for v in model.trainable_variables]))

print('Helpers ready.')
"""))

    cells.append(md("""## 10. Model A — Basic RNN
A simple recurrent network that processes the 24-hour sequence step by step.

**Architecture**
- Input: (24, 5)
- SimpleRNN (64 units, tanh)
- Dropout (0.1)
- Dense (1, linear) — predicts next-hour temperature

**Training config (same as LSTM):** Adam(lr=0.001), MSE loss, MAE metric, batch 64, up to 30 epochs, early stopping (patience=5).
"""))
    cells.append(code(r"""def build_rnn_model(input_shape):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.SimpleRNN(RNN_UNITS, activation='tanh'),
        layers.Dropout(DROPOUT),
        layers.Dense(1)
    ], name='Basic_RNN')
    model.compile(optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
                  loss='mse', metrics=['mae'])
    return model

input_shape = (X_train.shape[1], X_train.shape[2])
set_seed = lambda: (random.seed(RANDOM_SEED), np.random.seed(RANDOM_SEED), tf.random.set_seed(RANDOM_SEED))
set_seed()
rnn_model = build_rnn_model(input_shape)
rnn_model.summary()
print('Trainable params:', count_params(rnn_model))
"""))

    cells.append(code(r"""# Train RNN
set_seed()
print('Training Basic RNN...')
rnn_start = time.perf_counter()
rnn_history = rnn_model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=get_callbacks(),
    verbose=1
)
rnn_train_time = time.perf_counter() - rnn_start
print(f'RNN training time: {rnn_train_time:.2f} seconds')
print(f'Epochs trained: {len(rnn_history.history["loss"])}')
"""))

    cells.append(md("""## 11. Model B — LSTM
LSTM (Long Short-Term Memory) uses gating mechanisms (input, forget, output gates) to better capture longer-term dependencies and mitigate vanishing gradients.

**Architecture**
- Input: (24, 5)
- LSTM (64 units, tanh)
- Dropout (0.1)
- Dense (1, linear)

Same training configuration as the RNN for a fair comparison.
"""))
    cells.append(code(r"""def build_lstm_model(input_shape):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.LSTM(LSTM_UNITS, activation='tanh'),
        layers.Dropout(DROPOUT),
        layers.Dense(1)
    ], name='LSTM_Model')
    model.compile(optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
                  loss='mse', metrics=['mae'])
    return model

set_seed()
lstm_model = build_lstm_model(input_shape)
lstm_model.summary()
print('Trainable params:', count_params(lstm_model))
"""))

    cells.append(code(r"""# Train LSTM
set_seed()
print('Training LSTM...')
lstm_start = time.perf_counter()
lstm_history = lstm_model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=get_callbacks(),
    verbose=1
)
lstm_train_time = time.perf_counter() - lstm_start
print(f'LSTM training time: {lstm_train_time:.2f} seconds')
print(f'Epochs trained: {len(lstm_history.history["loss"])}')
"""))

    cells.append(md("""## 12. Evaluation on the Same Unseen Test Set
We evaluate both models on the identical chronological test split. Predictions are inverse-transformed back to **°C** before computing metrics.
"""))
    cells.append(code(r"""rnn_eval = evaluate_model(rnn_model, X_test, y_test, scaler)
lstm_eval = evaluate_model(lstm_model, X_test, y_test, scaler)

comparison = pd.DataFrame([
    {
        'Model': 'Basic RNN',
        'MAE (°C)': rnn_eval['mae_c'],
        'MSE (°C²)': rnn_eval['mse_c'],
        'RMSE (°C)': rnn_eval['rmse_c'],
        'Training Time (s)': rnn_train_time,
        'Inference Time (ms/sample)': rnn_eval['inference_time_ms_per_sample'],
        'Trainable Params': count_params(rnn_model),
        'Epochs Trained': len(rnn_history.history['loss'])
    },
    {
        'Model': 'LSTM',
        'MAE (°C)': lstm_eval['mae_c'],
        'MSE (°C²)': lstm_eval['mse_c'],
        'RMSE (°C)': lstm_eval['rmse_c'],
        'Training Time (s)': lstm_train_time,
        'Inference Time (ms/sample)': lstm_eval['inference_time_ms_per_sample'],
        'Trainable Params': count_params(lstm_model),
        'Epochs Trained': len(lstm_history.history['loss'])
    }
])

print('=== Actual Test-Set Results (°C) ===')
display(comparison.round(6))
comparison.to_csv(RESULTS_DIR / 'model_comparison.csv', index=False)
print('Saved to', RESULTS_DIR / 'model_comparison.csv')
"""))

    cells.append(md("## 13. Visualization"))
    cells.append(code(r"""# 1) Training & validation loss
plt.figure(figsize=(10,5))
plt.plot(rnn_history.history['loss'], label='RNN Train Loss', color='#4e79a7')
plt.plot(rnn_history.history['val_loss'], label='RNN Val Loss', color='#4e79a7', linestyle='--')
plt.plot(lstm_history.history['loss'], label='LSTM Train Loss', color='#f28e2b')
plt.plot(lstm_history.history['val_loss'], label='LSTM Val Loss', color='#f28e2b', linestyle='--')
plt.title('Training and Validation Loss: RNN vs LSTM')
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE, scaled)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'training_loss.png', dpi=160)
plt.show()
"""))

    cells.append(code(r"""# 2) Actual vs Predicted (first 300 test hours)
n = min(300, len(rnn_eval['y_true_c']))
idx = np.arange(n)
plt.figure(figsize=(12,5))
plt.plot(idx, rnn_eval['y_true_c'][:n], label='Actual Temperature', color='#222222', linewidth=1.5)
plt.plot(idx, rnn_eval['y_pred_c'][:n], label='RNN Prediction', color='#4e79a7', alpha=0.85)
plt.plot(idx, lstm_eval['y_pred_c'][:n], label='LSTM Prediction', color='#f28e2b', alpha=0.85)
plt.title(f'Actual vs Predicted Temperature (First {n} Test Hours)')
plt.xlabel('Test Sample (hour)')
plt.ylabel('Temperature (°C)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'prediction_comparison.png', dpi=160)
plt.show()
"""))

    cells.append(code(r"""# 3) Performance comparison bar chart
labels = ['MAE (°C)', 'RMSE (°C)', 'MSE (°C²)']
rnn_vals = [rnn_eval['mae_c'], rnn_eval['rmse_c'], rnn_eval['mse_c']]
lstm_vals = [lstm_eval['mae_c'], lstm_eval['rmse_c'], lstm_eval['mse_c']]
x = np.arange(len(labels))
width = 0.35
plt.figure(figsize=(9,5))
bars1 = plt.bar(x - width/2, rnn_vals, width, label='RNN', color='#4e79a7')
bars2 = plt.bar(x + width/2, lstm_vals, width, label='LSTM', color='#f28e2b')
plt.title('Model Performance Comparison (Lower is Better)')
plt.xticks(x, labels)
plt.ylabel('Error')
plt.legend()
plt.grid(True, axis='y', alpha=0.3)
for bar in list(bars1) + list(bars2):
    h = bar.get_height()
    plt.annotate(f'{h:.4f}', xy=(bar.get_x() + bar.get_width()/2, h),
                 xytext=(0, 3), textcoords='offset points', ha='center', va='bottom', fontsize=8)
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'performance_comparison.png', dpi=160)
plt.show()
"""))

    cells.append(code(r"""# 4) Prediction error distribution
rnn_err = rnn_eval['y_pred_c'] - rnn_eval['y_true_c']
lstm_err = lstm_eval['y_pred_c'] - lstm_eval['y_true_c']
plt.figure(figsize=(10,5))
plt.hist(rnn_err, bins=60, alpha=0.6, label=f'RNN Error (mean={rnn_err.mean():.3f}°C)', color='#4e79a7')
plt.hist(lstm_err, bins=60, alpha=0.6, label=f'LSTM Error (mean={lstm_err.mean():.3f}°C)', color='#f28e2b')
plt.axvline(0, color='black', linewidth=1)
plt.title('Prediction Error Distribution (Predicted - Actual)')
plt.xlabel('Error (°C)')
plt.ylabel('Frequency')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'error_distribution.png', dpi=160)
plt.show()
"""))

    cells.append(md("""## 14. Results Discussion (auto-filled from actual metrics)
The cell below prints an evidence-based summary using the measured metrics from this run. Do not hardcode conclusions before running the experiment.
"""))
    cells.append(code(r"""def print_conclusion(comparison_df):
    rnn = comparison_df[comparison_df['Model'] == 'Basic RNN'].iloc[0]
    lstm = comparison_df[comparison_df['Model'] == 'LSTM'].iloc[0]
    better_mae = 'LSTM' if lstm['MAE (°C)'] < rnn['MAE (°C)'] else 'RNN'
    better_rmse = 'LSTM' if lstm['RMSE (°C)'] < rnn['RMSE (°C)'] else 'RNN'
    print('=== Evidence-based Conclusion ===')
    print(f"RNN  -> MAE: {rnn['MAE (°C)']:.4f} °C, RMSE: {rnn['RMSE (°C)']:.4f} °C, MSE: {rnn['MSE (°C²)']:.4f}, Train time: {rnn['Training Time (s)']:.2f}s")
    print(f"LSTM -> MAE: {lstm['MAE (°C)']:.4f} °C, RMSE: {lstm['RMSE (°C)']:.4f} °C, MSE: {lstm['MSE (°C²)']:.4f}, Train time: {lstm['Training Time (s)']:.2f}s")
    print()
    print(f'Lower MAE:  {better_mae}')
    print(f'Lower RMSE: {better_rmse}')
    print()
    print('Interpretation:')
    print('- Both models were trained on the same hourly Jena Climate data with the same 24-hour lookback and 1-hour horizon.')
    print('- Metrics are reported in °C after inverse-transforming the scaled predictions (no data leakage: scaler fit on train only).')
    if better_mae == 'LSTM':
        print('- In this run, LSTM achieved lower error, which is consistent with its gating mechanism helping it retain relevant temporal patterns.')
    else:
        print('- In this run, the Basic RNN achieved lower or comparable error on this setting; this can happen on a short 24-step horizon where simpler recurrence is sufficient.')
    print('- The final choice should be based on these measured test metrics, not assumptions.')

print_conclusion(comparison)
"""))

    cells.append(md("""## 15. Save Models and Metadata
We save both trained models, the fitted scaler, and the measured metrics for use in the Streamlit web application.
"""))
    cells.append(code(r"""# Save models
rnn_model.save(MODELS_DIR / 'rnn_model.keras')
lstm_model.save(MODELS_DIR / 'lstm_model.keras')
print('Saved:', MODELS_DIR / 'rnn_model.keras')
print('Saved:', MODELS_DIR / 'lstm_model.keras')

# Save metadata (actual measured results)
metadata = {
    'project': 'AtmosSense AI',
    'dataset_url': DATA_URL,
    'feature_columns': FEATURE_COLUMNS,
    'target_column': TARGET_COLUMN,
    'target_index': TARGET_INDEX,
    'lookback_hours': LOOKBACK_HOURS,
    'horizon_hours': HORIZON,
    'resample_rule': RESAMPLE_RULE,
    'train_ratio': TRAIN_RATIO,
    'val_ratio': VAL_RATIO,
    'test_ratio': TEST_RATIO,
    'random_seed': RANDOM_SEED,
    'epochs_max': EPOCHS,
    'batch_size': BATCH_SIZE,
    'learning_rate': LEARNING_RATE,
    'rnn_units': RNN_UNITS,
    'lstm_units': LSTM_UNITS,
    'dropout': DROPOUT,
    'patience': PATIENCE,
    'n_train_sequences': int(len(X_train)),
    'n_val_sequences': int(len(X_val)),
    'n_test_sequences': int(len(X_test)),
    'metrics': {
        'rnn': {
            'mae_c': float(rnn_eval['mae_c']),
            'mse_c': float(rnn_eval['mse_c']),
            'rmse_c': float(rnn_eval['rmse_c']),
            'training_time_sec': float(rnn_train_time),
            'inference_time_sec_total': float(rnn_eval['inference_time_sec_total']),
            'inference_time_ms_per_sample': float(rnn_eval['inference_time_ms_per_sample']),
            'epochs_trained': int(len(rnn_history.history['loss'])),
            'trainable_params': int(count_params(rnn_model)),
        },
        'lstm': {
            'mae_c': float(lstm_eval['mae_c']),
            'mse_c': float(lstm_eval['mse_c']),
            'rmse_c': float(lstm_eval['rmse_c']),
            'training_time_sec': float(lstm_train_time),
            'inference_time_sec_total': float(lstm_eval['inference_time_sec_total']),
            'inference_time_ms_per_sample': float(lstm_eval['inference_time_ms_per_sample']),
            'epochs_trained': int(len(lstm_history.history['loss'])),
            'trainable_params': int(count_params(lstm_model)),
        }
    }
}
with open(MODELS_DIR / 'model_metadata.json', 'w', encoding='utf-8') as f:
    json.dump(metadata, f, indent=2)
print('Saved metadata to', MODELS_DIR / 'model_metadata.json')
"""))

    cells.append(md("""## 16. Download Artifacts (Colab)
Run the cell below in Google Colab to download the trained models and results. These files are used by the Streamlit web app.
"""))
    cells.append(code(r"""# Download artifacts (works in Google Colab)
try:
    from google.colab import files as colab_files
    import shutil

    # Zip outputs for easy download
    zip_path = 'atmosense_artifacts.zip'
    shutil.make_archive('atmosense_artifacts', 'zip', OUTPUT_DIR)
    colab_files.download(zip_path)
    print('Download started:', zip_path)
except Exception as e:
    print('Not running in Colab or download unavailable:', e)
    print('Artifacts are available locally in:', OUTPUT_DIR.resolve())
"""))

    cells.append(md("""## 17. Final Notes

- **No data leakage:** the MinMaxScaler was fit on the training split only.
- **Fair comparison:** both models used the same data, features, lookback (24h), horizon (1h), split, scaler, batch size, optimizer, learning rate, epochs/early stopping, and evaluation metrics.
- **Metrics in °C:** predictions were inverse-transformed before MAE/MSE/RMSE were calculated.
- **Reproducibility:** random seeds were set for Python, NumPy, and TensorFlow.
- **Limitations:** this is a univariate-target (temperature) next-hour forecast using a small feature set and simple architectures; real-world deployment would need broader validation, weather-regime testing, and uncertainty estimates.

**End of notebook.**
"""))

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"}
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }

    out = Path(__file__).resolve().parent.parent / "notebooks" / "AtmosSense_AI_RNN_LSTM.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print(f"Wrote notebook: {out} ({len(cells)} cells)")

if __name__ == "__main__":
    build()
