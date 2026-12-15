"""
Vercel-compatible FastAPI entrypoint for AtmosSense AI.

Uses lightweight NumPy inference (no TensorFlow, no pandas) to keep the serverless
bundle under Vercel limits.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.inference_numpy import NumpyForecaster, load_json

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
REPORT_PDF = ROOT / "report" / "AtmosSense_AI_Report.pdf"
FEATURE_COLUMNS_DEFAULT = ["T (degC)", "p (mbar)", "rh (%)", "wv (m/s)", "max. wv (m/s)"]
LOOKBACK_DEFAULT = 24

# Project links shown on the demo page (replace placeholders with your real URLs).
PROJECT_LINKS = {
    "github": "https://github.com/Alamgeer-dev/AtmosSense-AI",
    "report_pdf": "https://drive.google.com/file/d/1-7eXynnwcyWk77En2uINp9UpEQzgtdmp/view?usp=drive_link",
    "demo_video": "https://youtu.be/60wyCth1aRA",  # e.g. https://youtu.be/...
    "linkedin_post": "https://lnkd.in/p/dxbqSSZs",  # e.g. https://www.linkedin.com/posts/...
}

# A few real test-set examples from results/sample_predictions.csv (Actual vs predictions).
EXAMPLE_PREDICTIONS = [
    {"label": "Sample 1", "actual": 34.90, "rnn": 35.94, "lstm": 35.92},
    {"label": "Sample 2", "actual": 27.50, "rnn": 27.12, "lstm": 27.34},
    {"label": "Sample 3", "actual": 33.30, "rnn": 34.70, "lstm": 33.68},
    {"label": "Sample 4", "actual": 36.00, "rnn": 35.13, "lstm": 35.42},
    {"label": "Sample 5", "actual": 28.00, "rnn": 28.54, "lstm": 28.70},
]

app = FastAPI(title="AtmosSense AI", version="1.0.0")
application = app
handler = app

if RESULTS_DIR.exists():
    app.mount("/results", StaticFiles(directory=str(RESULTS_DIR)), name="results")


def _load_forecaster():
    required = [
        MODELS_DIR / "model_metadata.json",
        MODELS_DIR / "scaler_params.json",
        MODELS_DIR / "rnn_model_weights.npz",
        MODELS_DIR / "lstm_model_weights.npz",
    ]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        return None, load_json(MODELS_DIR / "model_metadata.json") or {}, missing
    return NumpyForecaster(MODELS_DIR), load_json(MODELS_DIR / "model_metadata.json") or {}, []


FORECASTER, METADATA, MISSING_ARTIFACTS = _load_forecaster()


def _parse_csv_rows(content: bytes) -> list[dict[str, str]]:
    text = content.decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("CSV file has no header row.")
    rows = []
    for row in reader:
        # normalize keys
        clean = {(k or "").strip(): (v.strip() if isinstance(v, str) else v) for k, v in row.items()}
        if any(str(v).strip() != "" for v in clean.values()):
            rows.append(clean)
    if not rows:
        raise ValueError("CSV file contains no data rows.")
    return rows


def _to_float(value: str, col: str) -> float:
    try:
        return float(value)
    except Exception as e:
        raise ValueError(f"Invalid numeric value for '{col}': {value!r}") from e


def _prepare_window(rows: list[dict[str, str]], feature_columns: list[str], lookback: int):
    # Optional datetime sort
    dt_col = next((c for c in ["Date Time", "datetime", "date", "timestamp", "time"] if c in rows[0].keys()), None)
    if dt_col:
        from datetime import datetime

        def parse_dt(v):
            for fmt in ("%d.%m.%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%d/%m/%Y %H:%M", "%Y-%m-%d %H:%M"):
                try:
                    return datetime.strptime(v, fmt)
                except Exception:
                    pass
            return None

        decorated = []
        for r in rows:
            decorated.append((parse_dt(str(r.get(dt_col, "")).strip()), r))
        if any(dt is not None for dt, _ in decorated):
            # keep original order for unparseable rows but sort parseable by dt
            decorated.sort(key=lambda t: (t[0] is None, t[0] or 0))
            rows = [r for _, r in decorated]

    missing = [c for c in feature_columns if c not in rows[0].keys()]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Required: {feature_columns}")

    data = []
    for row in rows:
        item = {}
        for col in feature_columns:
            raw = str(row.get(col, "")).strip()
            if raw == "" or raw.lower() in {"nan", "null", "none"}:
                item[col] = float("nan")
            else:
                val = _to_float(raw, col)
                if val == -9999.0:
                    val = float("nan")
                item[col] = val
        data.append(item)

    # simple interpolation/fill for NaNs
    cols = {c: [r[c] for r in data] for c in feature_columns}
    for c, vals in cols.items():
        # forward fill
        last = None
        for i, v in enumerate(vals):
            if v == v:  # not nan
                last = v
            elif last is not None:
                vals[i] = last
        # back fill
        nxt = None
        for i in range(len(vals) - 1, -1, -1):
            v = vals[i]
            if v == v:
                nxt = v
            elif nxt is not None:
                vals[i] = nxt
        # if still nan, fail
        if any(v != v for v in vals):
            raise ValueError(f"Column '{c}' contains missing values that could not be repaired.")
    repaired = [{c: cols[c][i] for c in feature_columns} for i in range(len(data))]

    if len(repaired) < lookback:
        raise ValueError(f"Need at least {lookback} rows; got {len(repaired)}.")
    return repaired[-lookback:]


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "models_loaded": FORECASTER is not None,
        "missing_artifacts": MISSING_ARTIFACTS,
        "project": "AtmosSense AI",
        "runtime": "numpy",
    }


@app.get("/api/metadata")
def metadata():
    return JSONResponse(
        {
            "project": "AtmosSense AI",
            "models_loaded": FORECASTER is not None,
            "missing_artifacts": MISSING_ARTIFACTS,
            "metadata": METADATA,
        }
    )


@app.get("/report-pdf")
def report_pdf():
    if not REPORT_PDF.exists():
        raise HTTPException(status_code=404, detail="Report PDF not found.")
    return FileResponse(str(REPORT_PDF), media_type="application/pdf", filename="AtmosSense_AI_Report.pdf")


@app.post("/api/predict")
async def predict_csv(file: UploadFile = File(...)):
    if FORECASTER is None:
        raise HTTPException(status_code=500, detail=f"Model artifacts missing: {MISSING_ARTIFACTS}")
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file.")
    try:
        content = await file.read()
        rows = _parse_csv_rows(content)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not read CSV: {e}")

    feature_columns = METADATA.get("feature_columns", FEATURE_COLUMNS_DEFAULT)
    lookback = int(METADATA.get("lookback_hours", LOOKBACK_DEFAULT))

    try:
        window = _prepare_window(rows, feature_columns, lookback)
        result = FORECASTER.predict_from_window(window)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

    return {"ok": True, "result": result}


@app.get("/", response_class=HTMLResponse)
def index():
    meta = METADATA or {}
    metrics = (meta.get("metrics") or {})
    rnn = metrics.get("rnn", {})
    lstm = metrics.get("lstm", {})
    feature_columns = meta.get("feature_columns", FEATURE_COLUMNS_DEFAULT)
    lookback = meta.get("lookback_hours", LOOKBACK_DEFAULT)
    dataset_name = meta.get("dataset_name", "lahore_hourly_weather_2021_2024.csv")
    dataset_source = "Open-Meteo Historical Archive API"

    def fmt(v, d=4):
        try:
            return f"{float(v):.{d}f}"
        except Exception:
            return "N/A"

    rnn_mae = fmt(rnn.get("mae_c"))
    lstm_mae = fmt(lstm.get("mae_c"))
    rnn_rmse = fmt(rnn.get("rmse_c"))
    lstm_rmse = fmt(lstm.get("rmse_c"))
    rnn_time = fmt(rnn.get("training_time_sec"), 2)
    lstm_time = fmt(lstm.get("training_time_sec"), 2)
    n_test = meta.get("n_test_sequences", "N/A")
    models_status = "Loaded" if FORECASTER is not None else "Missing artifacts"
    status_color = "#7ef0b2" if FORECASTER is not None else "#ffcc80"
    missing_html = ""
    if MISSING_ARTIFACTS:
        missing_html = f"<div class='warn'>Missing: {', '.join(MISSING_ARTIFACTS)}. Include exported model weight files in deployment.</div>"
    cols_list = "".join(f"<li><code>{c}</code></li>" for c in feature_columns)

    example_rows = ""
    for ex in EXAMPLE_PREDICTIONS:
        rnn_err = abs(ex["rnn"] - ex["actual"])
        lstm_err = abs(ex["lstm"] - ex["actual"])
        closer = "RNN" if rnn_err < lstm_err else ("LSTM" if lstm_err < rnn_err else "Tie")
        example_rows += (
            f"<tr><td>{ex['label']}</td><td>{ex['actual']:.2f}</td><td>{ex['rnn']:.2f}</td>"
            f"<td>{ex['lstm']:.2f}</td><td>{rnn_err:.2f}</td><td>{lstm_err:.2f}</td><td>{closer}</td></tr>"
        )

    def link_item(label: str, url: str, hint: str = "") -> str:
        if url:
            safe = url.replace('"', "%22")
            return f'<a class="linkbtn" href="{safe}" target="_blank" rel="noopener noreferrer">{label}</a>'
        hint_html = f' <span class="muted small">({hint})</span>' if hint else ""
        return f'<span class="linkbtn disabled">{label}{hint_html}</span>'

    links_html = f"""
      <div class="links">
        {link_item("GitHub Repo", PROJECT_LINKS.get("github", ""))}
        {link_item("Report (PDF)", PROJECT_LINKS.get("report_pdf", ""))}
        {link_item("Demo Video", PROJECT_LINKS.get("demo_video", ""), "add link in app.py")}
        {link_item("LinkedIn Post", PROJECT_LINKS.get("linkedin_post", ""), "add link in app.py")}
      </div>
    """

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>AtmosSense AI</title>
  <style>
    :root {{ --bg:#081a2b; --bg2:#102a43; --line:rgba(140,190,255,.18); --text:#e9f2fb; --muted:#a9c7e6; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; font-family:ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,Arial,sans-serif; color:var(--text); background:linear-gradient(180deg,var(--bg),var(--bg2)); }}
    .wrap {{ max-width:1200px; margin:0 auto; padding:24px 16px 40px; }}
    .hero,.panel,.card {{ border:1px solid var(--line); border-radius:16px; background:rgba(255,255,255,.04); }}
    .hero {{ padding:28px; background:linear-gradient(135deg,rgba(37,99,168,.45),rgba(12,39,66,.75)); }}
    h1 {{ margin:0; font-size:2rem; }} .sub {{ color:#c7def5; margin-top:8px; }}
    .badges {{ margin-top:14px; display:flex; gap:8px; flex-wrap:wrap; }}
    .badge {{ padding:6px 10px; border-radius:999px; border:1px solid var(--line); background:rgba(255,255,255,.05); font-size:.78rem; }}
    .grid {{ display:grid; gap:14px; margin-top:18px; }} .g4 {{ grid-template-columns:repeat(4,minmax(0,1fr)); }} .g2 {{ grid-template-columns:repeat(2,minmax(0,1fr)); }}
    @media (max-width:980px) {{ .g4 {{ grid-template-columns:repeat(2,minmax(0,1fr)); }} .g2 {{ grid-template-columns:1fr; }} }}
    @media (max-width:560px) {{ .g4 {{ grid-template-columns:1fr; }} }}
    .card {{ padding:16px; }} .panel {{ padding:18px; }}
    .label {{ color:var(--muted); font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; }}
    .value {{ font-size:1.7rem; font-weight:700; margin-top:6px; }} .note {{ color:#9ec0e3; font-size:.82rem; margin-top:6px; }}
    .section {{ margin:22px 0 10px; font-size:1.15rem; }} .muted {{ color:var(--muted); }}
    input[type=file] {{ width:100%; padding:10px; border-radius:10px; border:1px solid var(--line); background:#0d2238; color:var(--text); }}
    button {{ margin-top:10px; background:#2e7fd8; color:white; border:none; padding:10px 16px; border-radius:10px; font-weight:600; cursor:pointer; }}
    .result,.warn {{ margin-top:12px; padding:12px; border-radius:10px; display:none; }}
    .result {{ display:none; background:rgba(78,161,255,.1); border:1px solid rgba(78,161,255,.25); }}
    .warn {{ background:rgba(255,180,80,.1); border:1px solid rgba(255,180,80,.25); color:#ffd9a8; }}
    table {{ width:100%; border-collapse:collapse; margin-top:8px; }} th,td {{ padding:10px 8px; border-bottom:1px solid rgba(255,255,255,.08); text-align:left; vertical-align:top; }}
    th {{ color:#d7e9fb; }} td {{ color:#d1e3f6; }} code {{ background:rgba(255,255,255,.06); padding:2px 6px; border-radius:6px; }}
    ul {{ margin:8px 0 0 18px; }} .footer {{ margin-top:26px; color:#8fb3d9; font-size:.82rem; text-align:center; }}
    .status {{ color:{status_color}; font-weight:700; }}
    .links {{ display:flex; gap:10px; flex-wrap:wrap; margin-top:14px; }}
    .linkbtn {{ display:inline-block; padding:9px 12px; border-radius:10px; border:1px solid var(--line); background:rgba(255,255,255,.06); color:#eaf4ff; text-decoration:none; font-size:.86rem; }}
    .linkbtn:hover {{ background:rgba(255,255,255,.12); }}
    .linkbtn.disabled {{ opacity:.65; cursor:default; }}
    .small {{ font-size:.8rem; }}
    .plot {{ width:100%; border-radius:12px; border:1px solid var(--line); margin-top:10px; background:#0d2238; }}
    .plot-caption {{ color:#9ec0e3; font-size:.82rem; margin-top:6px; }}
    .analysis li {{ margin-bottom:6px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hero">
      <h1>🌦️ AtmosSense AI</h1>
      <div class="sub">Intelligent Weather Forecasting Using RNN &amp; LSTM (self-collected Lahore weather dataset)</div>
      <div class="badges">
        <span class="badge">Deep Learning</span><span class="badge">RNN vs LSTM</span><span class="badge">Next-Hour Temperature</span>
        <span class="badge">Dataset: Lahore 2021–2024 (Open-Meteo)</span>
        <span class="badge">Status: <span class="status">{models_status}</span></span>
      </div>
      {missing_html}
      {links_html}
    </div>

    <h2 class="section">Actual Test Results (from saved training artifacts)</h2>
    <div class="grid g4">
      <div class="card"><div class="label">RNN MAE</div><div class="value">{rnn_mae} °C</div><div class="note">Lower is better</div></div>
      <div class="card"><div class="label">LSTM MAE</div><div class="value">{lstm_mae} °C</div><div class="note">Lower is better</div></div>
      <div class="card"><div class="label">RNN RMSE</div><div class="value">{rnn_rmse} °C</div><div class="note">Test set</div></div>
      <div class="card"><div class="label">LSTM RMSE</div><div class="value">{lstm_rmse} °C</div><div class="note">Test set</div></div>
    </div>
    <div class="grid g4">
      <div class="card"><div class="label">RNN Training Time</div><div class="value">{rnn_time} s</div><div class="note">Measured</div></div>
      <div class="card"><div class="label">LSTM Training Time</div><div class="value">{lstm_time} s</div><div class="note">Measured</div></div>
      <div class="card"><div class="label">Test Sequences</div><div class="value">{n_test}</div><div class="note">Chronological holdout</div></div>
      <div class="card"><div class="label">Lookback</div><div class="value">{lookback} hrs</div><div class="note">Input window</div></div>
    </div>

    <div class="grid g2" style="margin-top:18px;">
      <div class="panel">
        <h2 class="section" style="margin-top:0;">Live Prediction (Upload CSV)</h2>
        <p class="muted">Upload at least <strong>{lookback}</strong> hourly rows. The app uses the last {lookback} rows to predict next-hour temperature (°C).</p>
        <form id="predictForm">
          <input id="csvFile" type="file" name="file" accept=".csv" required />
          <button type="submit">Predict Next-Hour Temperature</button>
        </form>
        <div id="predictResult" class="result"></div>
        <div id="predictError" class="warn"></div>
        <p class="muted" style="margin-top:12px;">Required columns:</p>
        <ul>{cols_list}</ul>
      </div>
      <div class="panel">
        <h2 class="section" style="margin-top:0;">Project Summary</h2>
        <p class="muted">AtmosSense AI compares a Basic RNN and an LSTM trained on the same self-collected Lahore hourly weather dataset using identical preprocessing and a chronological split.</p>
        <table>
          <tr><th>Item</th><th>Value</th></tr>
          <tr><td>Dataset</td><td>{dataset_name}</td></tr>
          <tr><td>Source</td><td>{dataset_source}</td></tr>
          <tr><td>Location / Range</td><td>Lahore, Pakistan (2021-01-01 to 2024-12-31, hourly)</td></tr>
          <tr><td>Input</td><td>{lookback} hourly observations (5 weather features)</td></tr>
          <tr><td>Target</td><td>Next-hour temperature (°C)</td></tr>
          <tr><td>Models</td><td>SimpleRNN vs LSTM (same setup)</td></tr>
          <tr><td>Metrics</td><td>MAE, MSE, RMSE (°C)</td></tr>
        </table>
        <p class="muted" style="margin-top:12px;">API: <code>/api/health</code>, <code>/api/metadata</code>, <code>/api/predict</code></p>
      </div>
    </div>

    <div class="panel" style="margin-top:18px;">
      <h2 class="section" style="margin-top:0;">Model Comparison (Actual Metrics)</h2>
      <table>
        <thead><tr><th>Model</th><th>MAE (°C)</th><th>MSE (°C²)</th><th>RMSE (°C)</th><th>Training Time (s)</th><th>Inference (ms/sample)</th></tr></thead>
        <tbody>
          <tr><td>Basic RNN</td><td>{rnn_mae}</td><td>{fmt(rnn.get('mse_c'))}</td><td>{rnn_rmse}</td><td>{rnn_time}</td><td>{fmt(rnn.get('inference_time_ms_per_sample'))}</td></tr>
          <tr><td>LSTM</td><td>{lstm_mae}</td><td>{fmt(lstm.get('mse_c'))}</td><td>{lstm_rmse}</td><td>{lstm_time}</td><td>{fmt(lstm.get('inference_time_ms_per_sample'))}</td></tr>
        </tbody>
      </table>
    </div>

    <div class="panel" style="margin-top:18px;">
      <h2 class="section" style="margin-top:0;">Example Predictions (Real Test Samples)</h2>
      <p class="muted">These are real examples from the saved test-set predictions (<code>results/sample_predictions.csv</code>). They show the actual next-hour temperature vs. what each model predicted.</p>
      <table>
        <thead><tr><th>Example</th><th>Actual (°C)</th><th>RNN Pred (°C)</th><th>LSTM Pred (°C)</th><th>RNN Abs. Error</th><th>LSTM Abs. Error</th><th>Closer</th></tr></thead>
        <tbody>
          {example_rows}
        </tbody>
      </table>
      <p class="muted small" style="margin-top:10px;">Note: small differences are expected. Overall test metrics above summarize performance across the full chronological holdout set.</p>
    </div>

    <div class="grid g2" style="margin-top:18px;">
      <div class="panel">
        <h2 class="section" style="margin-top:0;">Training Curves</h2>
        <p class="muted">Training vs. validation MSE loss for both models (same settings, early stopping).</p>
        <img class="plot" src="/results/training_loss.png" alt="Training and validation loss curves for RNN and LSTM" loading="lazy" />
        <div class="plot-caption">Figure: Training/validation loss curves (RNN vs LSTM).</div>
      </div>
      <div class="panel">
        <h2 class="section" style="margin-top:0;">Actual vs Predicted (Test Sample)</h2>
        <p class="muted">Visual comparison on a held-out test sample window.</p>
        <img class="plot" src="/results/prediction_comparison.png" alt="Actual vs predicted temperature comparison" loading="lazy" />
        <div class="plot-caption">Figure: Actual vs predicted next-hour temperature.</div>
      </div>
    </div>

    <div class="panel" style="margin-top:18px;">
      <h2 class="section" style="margin-top:0;">Short Analysis (RNN vs LSTM)</h2>
      <ul class="analysis muted">
        <li><strong>Fair setup:</strong> Both models used the same Lahore hourly dataset, same 5 features, same 24-hour lookback, same chronological 70/15/15 split, and the same training settings (Adam, MSE, batch 64, early stopping).</li>
        <li><strong>Overall result:</strong> On this run, the Basic RNN achieved slightly lower test error (MAE {rnn_mae} °C, RMSE {rnn_rmse} °C) than LSTM (MAE {lstm_mae} °C, RMSE {lstm_rmse} °C), while training much faster ({rnn_time}s vs {lstm_time}s) with fewer parameters.</li>
        <li><strong>Where they behave similarly:</strong> Both models track the normal daily/hourly temperature pattern closely, as seen in the sample predictions and prediction plot.</li>
        <li><strong>Where errors increase:</strong> Larger errors appear around sharper temperature swings/spikes and rapid transitions, where the next-hour value changes more abruptly than the recent 24-hour trend suggests.</li>
        <li><strong>Practical takeaway:</strong> For this short-horizon next-hour task, the simpler RNN was enough and more efficient; LSTM remains useful when longer-range dependencies matter more.</li>
      </ul>
    </div>

    <div class="panel" style="margin-top:18px;">
      <h2 class="section" style="margin-top:0;">Project Links</h2>
      <p class="muted">Submission/demo verification links:</p>
      {links_html}
      <p class="muted small" style="margin-top:10px;">Tip: update the GitHub/video/LinkedIn URLs in <code>app.py</code> (<code>PROJECT_LINKS</code>) before final submission.</p>
    </div>

    <div class="footer">AtmosSense AI • Deep Learning Assignment 3 (RNN &amp; LSTM) • Dataset: Lahore Hourly Weather 2021–2024 (Open-Meteo) • FastAPI + NumPy on Vercel</div>
  </div>
  <script>
    const form = document.getElementById('predictForm');
    const resultEl = document.getElementById('predictResult');
    const errorEl = document.getElementById('predictError');
    form.addEventListener('submit', async (e) => {{
      e.preventDefault();
      resultEl.style.display = 'none'; errorEl.style.display = 'none';
      const fileInput = document.getElementById('csvFile');
      if (!fileInput.files.length) return;
      const fd = new FormData(); fd.append('file', fileInput.files[0]);
      resultEl.style.display = 'block'; resultEl.textContent = 'Running prediction...';
      try {{
        const res = await fetch('/api/predict', {{ method: 'POST', body: fd }});
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Prediction failed');
        const r = data.result;
        resultEl.innerHTML = `<strong>Prediction complete</strong><br>
          RNN next-hour temperature: <strong>${{Number(r.rnn_celsius).toFixed(2)}} °C</strong><br>
          LSTM next-hour temperature: <strong>${{Number(r.lstm_celsius).toFixed(2)}} °C</strong><br>
          Last observed temperature (input window): ${{Number(r.last_observed_celsius).toFixed(2)}} °C<br>
          Absolute model difference: ${{Math.abs(r.rnn_celsius - r.lstm_celsius).toFixed(2)}} °C`;
      }} catch (err) {{
        resultEl.style.display = 'none'; errorEl.style.display = 'block'; errorEl.textContent = err.message || String(err);
      }}
    }});
  </script>
</body>
</html>"""
    return HTMLResponse(content=html)
