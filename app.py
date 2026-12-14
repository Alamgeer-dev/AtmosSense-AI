"""
Vercel-compatible FastAPI entrypoint for AtmosSense AI.

Why this file exists:
- Vercel's Python runtime expects a top-level `app`/`application`/`handler`.
- The original project UI was built in Streamlit (`streamlit_app.py`), which is not
  directly deployable on Vercel.

This FastAPI app loads the same trained model artifacts and provides:
- A web dashboard UI (HTML)
- JSON API endpoints for prediction and metrics
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

FEATURE_COLUMNS = ["T (degC)", "p (mbar)", "rh (%)", "wv (m/s)", "max. wv (m/s)"]
TARGET_COLUMN = "T (degC)"
TARGET_INDEX = 0
LOOKBACK_HOURS = 24

app = FastAPI(title="AtmosSense AI", version="1.0.0")
# Vercel looks for one of these top-level names
application = app
handler = app


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _load_artifacts():
    meta = _load_json(MODELS_DIR / "model_metadata.json") or {}
    scaler_path = MODELS_DIR / "scaler.pkl"
    rnn_path = MODELS_DIR / "rnn_model.keras"
    lstm_path = MODELS_DIR / "lstm_model.keras"

    missing = [p.name for p in [scaler_path, rnn_path, lstm_path] if not p.exists()]
    if missing:
        return None, meta, missing

    scaler = joblib.load(scaler_path)
    rnn = tf.keras.models.load_model(rnn_path, compile=False)
    lstm = tf.keras.models.load_model(lstm_path, compile=False)
    return {"scaler": scaler, "rnn": rnn, "lstm": lstm}, meta, []


ARTIFACTS, METADATA, MISSING_ARTIFACTS = _load_artifacts()


def _inverse_target(scaled_values: np.ndarray, scaler, feature_columns: list[str], target_index: int) -> np.ndarray:
    scaled_values = np.array(scaled_values).reshape(-1)
    dummy = np.zeros((len(scaled_values), len(feature_columns)), dtype=np.float32)
    dummy[:, target_index] = scaled_values
    return scaler.inverse_transform(dummy)[:, target_index]


def _prepare_window(df: pd.DataFrame, feature_columns: list[str], lookback: int):
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    # Optional datetime sort
    dt_col = next((c for c in ["Date Time", "datetime", "date", "timestamp", "time"] if c in df.columns), None)
    if dt_col:
        parsed = pd.to_datetime(df[dt_col], errors="coerce", dayfirst=True)
        if parsed.notna().sum() == 0:
            parsed = pd.to_datetime(df[dt_col], errors="coerce", dayfirst=False)
        if parsed.notna().sum() > 0:
            df = df.assign(**{dt_col: parsed}).sort_values(dt_col)

    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Required: {feature_columns}")

    data = df[feature_columns].copy()
    for col in feature_columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.replace(-9999.0, np.nan)
    data = data.interpolate(limit_direction="both").ffill().bfill()

    if data.isna().any().any():
        raise ValueError("Input contains missing/invalid values that could not be repaired.")
    if len(data) < lookback:
        raise ValueError(f"Need at least {lookback} rows; got {len(data)}.")

    return data.tail(lookback).reset_index(drop=True).astype(np.float32)


def _predict(window_df: pd.DataFrame):
    if ARTIFACTS is None:
        raise RuntimeError(f"Model artifacts missing: {MISSING_ARTIFACTS}")

    meta = METADATA or {}
    feature_columns = meta.get("feature_columns", FEATURE_COLUMNS)
    target_index = int(meta.get("target_index", TARGET_INDEX))
    lookback = int(meta.get("lookback_hours", LOOKBACK_HOURS))
    if len(window_df) != lookback:
        # Safety: enforce exact lookback
        window_df = window_df.tail(lookback).reset_index(drop=True)

    x = window_df[feature_columns].values.astype(np.float32)
    x_scaled = ARTIFACTS["scaler"].transform(x).astype(np.float32)
    x_scaled = np.expand_dims(x_scaled, axis=0)

    rnn_scaled = float(ARTIFACTS["rnn"].predict(x_scaled, verbose=0).reshape(-1)[0])
    lstm_scaled = float(ARTIFACTS["lstm"].predict(x_scaled, verbose=0).reshape(-1)[0])

    rnn_c = float(_inverse_target(np.array([rnn_scaled]), ARTIFACTS["scaler"], feature_columns, target_index)[0])
    lstm_c = float(_inverse_target(np.array([lstm_scaled]), ARTIFACTS["scaler"], feature_columns, target_index)[0])

    return {
        "rnn_celsius": rnn_c,
        "lstm_celsius": lstm_c,
        "last_observed_celsius": float(window_df[meta.get("target_column", TARGET_COLUMN)].iloc[-1]),
        "lookback_hours": lookback,
        "features": feature_columns,
    }


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "models_loaded": ARTIFACTS is not None,
        "missing_artifacts": MISSING_ARTIFACTS,
        "project": "AtmosSense AI",
    }


@app.get("/api/metadata")
def metadata():
    return JSONResponse(
        {
            "project": "AtmosSense AI",
            "models_loaded": ARTIFACTS is not None,
            "missing_artifacts": MISSING_ARTIFACTS,
            "metadata": METADATA,
        }
    )


@app.post("/api/predict")
async def predict_csv(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file.")
    try:
        content = await file.read()
        df = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not read CSV: {e}")

    meta = METADATA or {}
    feature_columns = meta.get("feature_columns", FEATURE_COLUMNS)
    lookback = int(meta.get("lookback_hours", LOOKBACK_HOURS))

    try:
        window = _prepare_window(df, feature_columns, lookback)
        result = _predict(window)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

    return {"ok": True, "result": result}


@app.get("/", response_class=HTMLResponse)
def index():
    meta = METADATA or {}
    metrics = (meta.get("metrics") or {})
    rnn = metrics.get("rnn", {})
    lstm = metrics.get("lstm", {})
    feature_columns = meta.get("feature_columns", FEATURE_COLUMNS)

    def fmt(v, d=4):
        try:
            return f"{float(v):.{d}f}"
        except Exception:
            return "N/A"

    # Precompute display strings
    rnn_mae = fmt(rnn.get("mae_c"))
    lstm_mae = fmt(lstm.get("mae_c"))
    rnn_rmse = fmt(rnn.get("rmse_c"))
    lstm_rmse = fmt(lstm.get("rmse_c"))
    rnn_time = fmt(rnn.get("training_time_sec"), 2)
    lstm_time = fmt(lstm.get("training_time_sec"), 2)
    n_test = meta.get("n_test_sequences", "N/A")
    lookback = meta.get("lookback_hours", LOOKBACK_HOURS)
    models_status = "Loaded" if ARTIFACTS is not None else "Missing artifacts"
    status_color = "#7ef0b2" if ARTIFACTS is not None else "#ffcc80"
    missing_html = ""
    if MISSING_ARTIFACTS:
        missing_html = f"<div class='warn'>Missing: {', '.join(MISSING_ARTIFACTS)}. Run <code>python -m src.train</code> and redeploy with the generated model files.</div>"

    cols_list = "".join(f"<li><code>{c}</code></li>" for c in feature_columns)

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>AtmosSense AI</title>
  <style>
    :root {{
      --bg:#081a2b; --bg2:#102a43; --card:#10263d; --card2:#15324f; --line:rgba(140,190,255,.18);
      --text:#e9f2fb; --muted:#a9c7e6; --accent:#4ea1ff; --accent2:#f6a35a; --good:#7ef0b2;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin:0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif; color:var(--text);
      background: linear-gradient(180deg, var(--bg) 0%, var(--bg2) 50%, #0b2136 100%); }}
    .wrap {{ max-width: 1200px; margin: 0 auto; padding: 24px 16px 40px; }}
    .hero {{ background: linear-gradient(135deg, rgba(37,99,168,.45), rgba(12,39,66,.75)); border:1px solid var(--line);
      border-radius: 18px; padding: 28px; box-shadow: 0 10px 28px rgba(0,0,0,.25); }}
    h1 {{ margin:0; font-size: 2rem; }}
    .sub {{ color:#c7def5; margin-top:8px; }}
    .badges {{ margin-top:14px; display:flex; gap:8px; flex-wrap:wrap; }}
    .badge {{ padding:6px 10px; border-radius:999px; font-size:.78rem; border:1px solid var(--line); background:rgba(255,255,255,.05); color:#d8ebff; }}
    .grid {{ display:grid; gap:14px; margin-top:18px; }}
    .grid-4 {{ grid-template-columns: repeat(4, minmax(0,1fr)); }}
    .grid-2 {{ grid-template-columns: repeat(2, minmax(0,1fr)); }}
    @media (max-width: 980px) {{ .grid-4 {{ grid-template-columns: repeat(2, minmax(0,1fr)); }} .grid-2 {{ grid-template-columns: 1fr; }} }}
    @media (max-width: 560px) {{ .grid-4 {{ grid-template-columns: 1fr; }} }}
    .card {{ background: linear-gradient(180deg, rgba(255,255,255,.05), rgba(255,255,255,.03)); border:1px solid var(--line);
      border-radius: 14px; padding: 16px; }}
    .label {{ color:var(--muted); font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; }}
    .value {{ font-size:1.7rem; font-weight:700; margin-top:6px; }}
    .note {{ color:#9ec0e3; font-size:.82rem; margin-top:6px; }}
    .section-title {{ margin: 22px 0 10px; font-size: 1.15rem; }}
    .panel {{ background: rgba(255,255,255,.04); border:1px solid var(--line); border-radius: 14px; padding: 18px; }}
    .muted {{ color:var(--muted); }}
    input[type=file] {{ width:100%; padding:10px; border-radius:10px; border:1px solid var(--line); background:#0d2238; color:var(--text); }}
    button {{ margin-top:10px; background: linear-gradient(135deg, #2e7fd8, #1f66b3); color:white; border:none; padding:10px 16px;
      border-radius:10px; font-weight:600; cursor:pointer; }}
    button:hover {{ filter: brightness(1.06); }}
    .result {{ margin-top:12px; padding:12px; border-radius:10px; background:rgba(78,161,255,.1); border:1px solid rgba(78,161,255,.25); }}
    .warn {{ margin-top:12px; padding:12px; border-radius:10px; background:rgba(255,180,80,.1); border:1px solid rgba(255,180,80,.25); color:#ffd9a8; }}
    table {{ width:100%; border-collapse: collapse; margin-top:8px; }}
    th, td {{ padding:10px 8px; border-bottom:1px solid rgba(255,255,255,.08); text-align:left; }}
    th {{ color:#d7e9fb; font-size:.9rem; }}
    td {{ color:#d1e3f6; }}
    code {{ background: rgba(255,255,255,.06); padding:2px 6px; border-radius:6px; }}
    ul {{ margin: 8px 0 0 18px; color: #d2e5f8; }}
    .footer {{ margin-top:26px; color:#8fb3d9; font-size:.82rem; text-align:center; }}
    .status {{ color: {status_color}; font-weight: 700; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hero">
      <h1>🌦️ AtmosSense AI</h1>
      <div class="sub">Intelligent Weather Forecasting Using RNN &amp; LSTM (Vercel-compatible deployment)</div>
      <div class="badges">
        <span class="badge">Deep Learning</span>
        <span class="badge">RNN vs LSTM</span>
        <span class="badge">Next-Hour Temperature Forecast</span>
        <span class="badge">Status: <span class="status">{models_status}</span></span>
      </div>
      {missing_html}
    </div>

    <h2 class="section-title">Actual Test Results (from trained artifacts)</h2>
    <div class="grid grid-4">
      <div class="card"><div class="label">RNN MAE</div><div class="value">{rnn_mae} °C</div><div class="note">Lower is better</div></div>
      <div class="card"><div class="label">LSTM MAE</div><div class="value">{lstm_mae} °C</div><div class="note">Lower is better</div></div>
      <div class="card"><div class="label">RNN RMSE</div><div class="value">{rnn_rmse} °C</div><div class="note">Test set (°C)</div></div>
      <div class="card"><div class="label">LSTM RMSE</div><div class="value">{lstm_rmse} °C</div><div class="note">Test set (°C)</div></div>
    </div>
    <div class="grid grid-4" style="margin-top:14px;">
      <div class="card"><div class="label">RNN Training Time</div><div class="value">{rnn_time} s</div><div class="note">Actual measured</div></div>
      <div class="card"><div class="label">LSTM Training Time</div><div class="value">{lstm_time} s</div><div class="note">Actual measured</div></div>
      <div class="card"><div class="label">Test Sequences</div><div class="value">{n_test}</div><div class="note">Chronological holdout</div></div>
      <div class="card"><div class="label">Lookback Window</div><div class="value">{lookback} hrs</div><div class="note">Next-hour prediction</div></div>
    </div>

    <div class="grid grid-2" style="margin-top:18px;">
      <div class="panel">
        <h2 class="section-title" style="margin-top:0;">Live Prediction (Upload CSV)</h2>
        <p class="muted">Upload a CSV containing at least <strong>{lookback}</strong> hourly rows with the required columns. The app uses the last {lookback} rows and returns next-hour temperature predictions from both trained models.</p>
        <form id="predictForm">
          <input id="csvFile" type="file" name="file" accept=".csv" required />
          <button type="submit">Predict Next-Hour Temperature</button>
        </form>
        <div id="predictResult" class="result" style="display:none;"></div>
        <div id="predictError" class="warn" style="display:none;"></div>
        <p class="muted" style="margin-top:12px;">Required columns:</p>
        <ul>{cols_list}</ul>
      </div>

      <div class="panel">
        <h2 class="section-title" style="margin-top:0;">Project Summary</h2>
        <p class="muted">
          AtmosSense AI compares a <strong>Basic RNN</strong> and an <strong>LSTM</strong> for short-term weather forecasting on the Jena Climate dataset.
          Both models were trained on the same preprocessed data and evaluated on the same chronological test split.
        </p>
        <table>
          <tr><th>Item</th><th>Value</th></tr>
          <tr><td>Dataset</td><td>Jena Climate (2009–2016)</td></tr>
          <tr><td>Input</td><td>{lookback} hourly observations</td></tr>
          <tr><td>Target</td><td>Next-hour temperature (°C)</td></tr>
          <tr><td>Models</td><td>SimpleRNN vs LSTM (TensorFlow/Keras)</td></tr>
          <tr><td>Metrics</td><td>MAE, MSE, RMSE (°C)</td></tr>
        </table>
        <p class="muted" style="margin-top:12px;">API endpoints: <code>/api/health</code>, <code>/api/metadata</code>, <code>/api/predict</code></p>
      </div>
    </div>

    <div class="panel" style="margin-top:18px;">
      <h2 class="section-title" style="margin-top:0;">Model Comparison (Actual Metrics)</h2>
      <table>
        <thead>
          <tr><th>Model</th><th>MAE (°C)</th><th>MSE (°C²)</th><th>RMSE (°C)</th><th>Training Time (s)</th><th>Inference (ms/sample)</th></tr>
        </thead>
        <tbody>
          <tr><td>Basic RNN</td><td>{rnn_mae}</td><td>{fmt(rnn.get('mse_c'))}</td><td>{rnn_rmse}</td><td>{rnn_time}</td><td>{fmt(rnn.get('inference_time_ms_per_sample'))}</td></tr>
          <tr><td>LSTM</td><td>{lstm_mae}</td><td>{fmt(lstm.get('mse_c'))}</td><td>{lstm_rmse}</td><td>{lstm_time}</td><td>{fmt(lstm.get('inference_time_ms_per_sample'))}</td></tr>
        </tbody>
      </table>
    </div>

    <div class="footer">AtmosSense AI • Deep Learning Assignment 3 (RNN & LSTM) • Deployed as FastAPI on Vercel</div>
  </div>

  <script>
    const form = document.getElementById('predictForm');
    const resultEl = document.getElementById('predictResult');
    const errorEl = document.getElementById('predictError');
    form.addEventListener('submit', async (e) => {{
      e.preventDefault();
      resultEl.style.display = 'none';
      errorEl.style.display = 'none';
      const fileInput = document.getElementById('csvFile');
      if (!fileInput.files.length) return;
      const fd = new FormData();
      fd.append('file', fileInput.files[0]);
      resultEl.style.display = 'block';
      resultEl.textContent = 'Running prediction...';
      try {{
        const res = await fetch('/api/predict', {{ method: 'POST', body: fd }});
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Prediction failed');
        const r = data.result;
        resultEl.innerHTML = `
          <strong>Prediction complete</strong><br>
          RNN next-hour temperature: <strong>${{Number(r.rnn_celsius).toFixed(2)}} °C</strong><br>
          LSTM next-hour temperature: <strong>${{Number(r.lstm_celsius).toFixed(2)}} °C</strong><br>
          Last observed temperature (input window): ${{Number(r.last_observed_celsius).toFixed(2)}} °C<br>
          Absolute model difference: ${{Math.abs(r.rnn_celsius - r.lstm_celsius).toFixed(2)}} °C
        `;
      }} catch (err) {{
        resultEl.style.display = 'none';
        errorEl.style.display = 'block';
        errorEl.textContent = err.message || String(err);
      }}
    }});
  </script>
</body>
</html>"""
    return HTMLResponse(content=html)
