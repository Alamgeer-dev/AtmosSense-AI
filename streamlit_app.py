"""
AtmosSense AI — Streamlit Web Application
Intelligent Weather Forecasting Using RNN & LSTM

This app loads the ACTUAL trained models and metadata produced by the training
pipeline (src/train.py or the Colab notebook). It does not fabricate results.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import tensorflow as tf

# ---------------------------------------------------------------------------
# Paths / config
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

FEATURE_COLUMNS = ["T (degC)", "p (mbar)", "rh (%)", "wv (m/s)", "max. wv (m/s)"]
TARGET_COLUMN = "T (degC)"
TARGET_INDEX = FEATURE_COLUMNS.index(TARGET_COLUMN)
LOOKBACK_HOURS = 24

# ---------------------------------------------------------------------------
# Page config & styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AtmosSense AI",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background: linear-gradient(180deg, #0b1e33 0%, #102a43 40%, #0f2238 100%);
        color: #e6eef7;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #091a2b 0%, #0e243a 100%);
        border-right: 1px solid rgba(255,255,255,0.06);
    }
    [data-testid="stSidebar"] * { color: #e6eef7 !important; }
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    h1, h2, h3 { color: #f0f6fc !important; }
    .hero {
        background: linear-gradient(135deg, rgba(27,79,138,0.55), rgba(14,42,71,0.75));
        border: 1px solid rgba(120,180,255,0.18);
        padding: 28px 28px 22px 28px;
        border-radius: 16px;
        margin-bottom: 18px;
        box-shadow: 0 8px 28px rgba(0,0,0,0.25);
    }
    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        margin: 0;
        color: #f3f8ff;
        letter-spacing: 0.3px;
    }
    .hero-sub {
        font-size: 1.05rem;
        color: #b9d7f5;
        margin-top: 6px;
        margin-bottom: 0;
    }
    .metric-card {
        background: linear-gradient(180deg, rgba(255,255,255,0.06), rgba(255,255,255,0.03));
        border: 1px solid rgba(140, 190, 255, 0.15);
        border-radius: 14px;
        padding: 18px 18px 14px 18px;
        box-shadow: 0 4px 14px rgba(0,0,0,0.18);
        min-height: 110px;
    }
    .metric-label { color: #a9c7e6; font-size: 0.85rem; margin-bottom: 4px; text-transform: uppercase; letter-spacing: 0.6px; }
    .metric-value { color: #ffffff; font-size: 1.8rem; font-weight: 700; line-height: 1.2; }
    .metric-note { color: #8fb3d9; font-size: 0.8rem; margin-top: 6px; }
    .info-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(140, 190, 255, 0.12);
        border-radius: 14px;
        padding: 18px;
        margin-bottom: 12px;
    }
    .badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 6px;
    }
    .badge-blue { background: rgba(66, 153, 225, 0.2); color: #90cdf4; border: 1px solid rgba(66,153,225,0.35); }
    .badge-green { background: rgba(72, 187, 120, 0.18); color: #9ae6b4; border: 1px solid rgba(72,187,120,0.35); }
    .badge-amber { background: rgba(237, 137, 54, 0.18); color: #fbd38d; border: 1px solid rgba(237,137,54,0.35); }
    .small-muted { color: #9bb6d3; font-size: 0.9rem; }
    .stDataFrame { border-radius: 10px; overflow: hidden; }
    div[data-testid="stMetric"] {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(140,190,255,0.12);
        padding: 10px 14px;
        border-radius: 12px;
    }
    /* Make plotly charts blend in */
    .js-plotly-plot .plotly .main-svg { border-radius: 10px; }
    .footer-note { color: #7fa3c7; font-size: 0.82rem; margin-top: 24px; text-align: center; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_artifacts():
    """Load trained models, scaler, and metadata. Returns dict with status."""
    result = {
        "rnn": None,
        "lstm": None,
        "scaler": None,
        "metadata": None,
        "errors": [],
    }
    meta_path = MODELS_DIR / "model_metadata.json"
    scaler_path = MODELS_DIR / "scaler.pkl"
    rnn_path = MODELS_DIR / "rnn_model.keras"
    lstm_path = MODELS_DIR / "lstm_model.keras"

    if meta_path.exists():
        try:
            result["metadata"] = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception as e:
            result["errors"].append(f"Failed to read metadata: {e}")
    else:
        result["errors"].append("model_metadata.json not found.")

    if scaler_path.exists():
        try:
            result["scaler"] = joblib.load(scaler_path)
        except Exception as e:
            result["errors"].append(f"Failed to load scaler: {e}")
    else:
        result["errors"].append("scaler.pkl not found.")

    if rnn_path.exists():
        try:
            result["rnn"] = tf.keras.models.load_model(rnn_path, compile=False)
        except Exception as e:
            result["errors"].append(f"Failed to load RNN model: {e}")
    else:
        result["errors"].append("rnn_model.keras not found.")

    if lstm_path.exists():
        try:
            result["lstm"] = tf.keras.models.load_model(lstm_path, compile=False)
        except Exception as e:
            result["errors"].append(f"Failed to load LSTM model: {e}")
    else:
        result["errors"].append("lstm_model.keras not found.")

    return result


def artifacts_ready(art: dict) -> bool:
    return all(art.get(k) is not None for k in ["rnn", "lstm", "scaler", "metadata"])


def metric_card(label: str, value: str, note: str = "") -> str:
    note_html = f'<div class="metric-note">{note}</div>' if note else ""
    return f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        {note_html}
    </div>
    """


def get_meta(art: dict, key: str, default=None):
    meta = art.get("metadata") or {}
    return meta.get(key, default)


def fmt_num(value, digits=4):
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def inverse_transform_target(scaled_values: np.ndarray, scaler, feature_columns, target_index: int) -> np.ndarray:
    scaled_values = np.array(scaled_values).reshape(-1)
    n_features = len(feature_columns)
    dummy = np.zeros((len(scaled_values), n_features), dtype=np.float32)
    dummy[:, target_index] = scaled_values
    inversed = scaler.inverse_transform(dummy)
    return inversed[:, target_index]


def validate_and_prepare_input(df: pd.DataFrame, feature_columns, lookback: int):
    """
    Validate uploaded CSV and return the last `lookback` rows as a float DataFrame.
    Returns (prepared_df, errors, warnings).
    """
    errors = []
    warnings = []

    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    # Try to parse datetime column if present (for ordering)
    dt_col = None
    for cand in ["Date Time", "datetime", "date", "timestamp", "time"]:
        if cand in df.columns:
            dt_col = cand
            break
    if dt_col is not None:
        parsed = pd.to_datetime(df[dt_col], errors="coerce", dayfirst=True)
        if parsed.notna().sum() == 0:
            # try without dayfirst
            parsed = pd.to_datetime(df[dt_col], errors="coerce", dayfirst=False)
        if parsed.notna().sum() > 0:
            df[dt_col] = parsed
            df = df.sort_values(dt_col)
        else:
            warnings.append(f"Could not parse datetime column '{dt_col}'. Using the row order as provided.")
    else:
        warnings.append("No datetime column found. Using the row order as provided (assumed chronological).")

    # Check required columns
    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        errors.append(
            "Missing required columns: " + ", ".join(missing)
            + ". Required columns: " + ", ".join(feature_columns)
        )
        return None, errors, warnings

    # Keep only required columns in correct order
    data = df[feature_columns].copy()
    for col in feature_columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    # Handle bad sentinel values like -9999
    data = data.replace(-9999.0, np.nan)

    nan_counts = data.isna().sum()
    if nan_counts.any():
        bad_cols = [f"{c} ({int(n)})" for c, n in nan_counts.items() if n > 0]
        warnings.append("Missing/invalid values detected and interpolated in: " + ", ".join(bad_cols))
        data = data.interpolate(limit_direction="both").ffill().bfill()

    if data.isna().any().any():
        errors.append("Input still contains missing values after interpolation. Please provide clean numeric data.")
        return None, errors, warnings

    if len(data) < lookback:
        errors.append(f"Not enough rows. Need at least {lookback} hourly observations; got {len(data)}.")
        return None, errors, warnings

    if len(data) > lookback:
        warnings.append(f"Received {len(data)} rows. Using the last {lookback} hourly observations for prediction.")

    window = data.tail(lookback).reset_index(drop=True).astype(np.float32)
    return window, errors, warnings


def predict_next_hour(art: dict, window_df: pd.DataFrame):
    """Run RNN and LSTM predictions on a validated 24-row window."""
    meta = art["metadata"]
    feature_columns = meta.get("feature_columns", FEATURE_COLUMNS)
    target_index = int(meta.get("target_index", TARGET_INDEX))
    scaler = art["scaler"]

    X = window_df[feature_columns].values.astype(np.float32)
    X_scaled = scaler.transform(X).astype(np.float32)
    X_scaled = np.expand_dims(X_scaled, axis=0)  # (1, 24, 5)

    rnn_scaled = float(art["rnn"].predict(X_scaled, verbose=0).reshape(-1)[0])
    lstm_scaled = float(art["lstm"].predict(X_scaled, verbose=0).reshape(-1)[0])

    rnn_c = float(inverse_transform_target(np.array([rnn_scaled]), scaler, feature_columns, target_index)[0])
    lstm_c = float(inverse_transform_target(np.array([lstm_scaled]), scaler, feature_columns, target_index)[0])

    return {
        "rnn_celsius": rnn_c,
        "lstm_celsius": lstm_c,
        "rnn_scaled": rnn_scaled,
        "lstm_scaled": lstm_scaled,
    }


def load_results_csv():
    path = RESULTS_DIR / "model_comparison.csv"
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return None
    return None


def make_comparison_chart(meta: dict):
    metrics = meta.get("metrics", {})
    rnn = metrics.get("rnn", {})
    lstm = metrics.get("lstm", {})
    categories = ["MAE (°C)", "RMSE (°C)", "MSE (°C²)"]
    rnn_vals = [rnn.get("mae_c"), rnn.get("rmse_c"), rnn.get("mse_c")]
    lstm_vals = [lstm.get("mae_c"), lstm.get("rmse_c"), lstm.get("mse_c")]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="RNN", x=categories, y=rnn_vals, marker_color="#4ea1ff",
                         text=[fmt_num(v) for v in rnn_vals], textposition="auto"))
    fig.add_trace(go.Bar(name="LSTM", x=categories, y=lstm_vals, marker_color="#f6a35a",
                         text=[fmt_num(v) for v in lstm_vals], textposition="auto"))
    fig.update_layout(
        barmode="group",
        title="Model Error Comparison (Lower is Better)",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e6eef7"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=50, b=20),
        height=380,
    )
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.08)")
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.05)")
    return fig


def make_time_chart(meta: dict):
    metrics = meta.get("metrics", {})
    rnn = metrics.get("rnn", {})
    lstm = metrics.get("lstm", {})
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Training Time (s)",
        x=["RNN", "LSTM"],
        y=[rnn.get("training_time_sec"), lstm.get("training_time_sec")],
        marker_color=["#4ea1ff", "#f6a35a"],
        text=[fmt_num(rnn.get("training_time_sec"), 2), fmt_num(lstm.get("training_time_sec"), 2)],
        textposition="auto",
    ))
    fig.update_layout(
        title="Training Time Comparison",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e6eef7"),
        margin=dict(l=20, r=20, t=50, b=20),
        height=340,
        showlegend=False,
    )
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.08)", title="Seconds")
    return fig


# ---------------------------------------------------------------------------
# Load artifacts
# ---------------------------------------------------------------------------
art = load_artifacts()
meta = art.get("metadata") or {}
metrics = meta.get("metrics", {})

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🌦️ AtmosSense AI")
    st.markdown(
        '<span class="small-muted">Intelligent weather forecasting using RNN & LSTM.</span>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["🏠 Home Dashboard", "🔮 Weather Prediction", "📊 Model Comparison", "ℹ️ About Project", "🧠 Model Information"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**Project**")
    st.caption("Deep Learning 6A & 6B — Assignment 3 (RNN & LSTM)")
    st.caption("Dataset: Lahore Hourly Weather (2021–2024, Open-Meteo)")
    if artifacts_ready(art):
        st.success("Models loaded", icon="✅")
    else:
        st.warning("Models not fully loaded", icon="⚠️")
        with st.expander("Details"):
            for err in art["errors"]:
                st.write(f"- {err}")
            st.caption("Run `python -m src.train` to generate models and metrics.")


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="hero-title">🌦️ AtmosSense AI</div>
        <div class="hero-sub">Intelligent Weather Forecasting Using RNN &amp; LSTM</div>
        <div style="margin-top:12px;">
            <span class="badge badge-blue">Deep Learning</span>
            <span class="badge badge-green">Time-Series Forecasting</span>
            <span class="badge badge-amber">RNN vs LSTM</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
if page == "🏠 Home Dashboard":
    st.subheader("Project Overview")
    c1, c2 = st.columns([1.6, 1])
    with c1:
        st.markdown(
            """
            <div class="info-card">
            <b>AtmosSense AI</b> is a deep learning weather forecasting project that compares two sequence models:
            a <b>Basic RNN</b> and an <b>LSTM</b>. Both models are trained on the same self-collected Lahore hourly weather dataset (Open-Meteo) using the
            same preprocessing, 24-hour input window, and evaluation protocol to ensure a fair comparison.
            <br><br>
            <b>Task:</b> Use the previous <b>24 hourly observations</b> (temperature, pressure, humidity, wind speed, max wind speed)
            to predict the <b>next hour's temperature in °C</b>.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### What this dashboard shows")
        st.markdown(
            """
            - **Real trained models** (RNN and LSTM) loaded from the `models/` folder.
            - **Actual evaluation metrics** measured on the same unseen test split.
            - **Interactive prediction** from your own CSV input (24 hourly rows).
            - **Transparent comparison** with charts and a metrics table.
            """
        )

    with c2:
        st.markdown(
            """
            <div class="info-card">
            <b>Dataset</b><br>
            Lahore Hourly Weather (2021–2024)<br>
            <span class="small-muted">Self-collected via Open-Meteo Historical Archive API (Lahore, Pakistan)</span><br><br>
            <b>Input window</b><br>24 hours (hourly resampled)<br><br>
            <b>Target</b><br>Next-hour temperature (°C)
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Latest Experimental Results")
    if artifacts_ready(art):
        rnn = metrics.get("rnn", {})
        lstm = metrics.get("lstm", {})
        # Determine better model by MAE (lower is better) - based on actual metrics
        better = None
        if rnn.get("mae_c") is not None and lstm.get("mae_c") is not None:
            better = "LSTM" if lstm["mae_c"] < rnn["mae_c"] else ("RNN" if rnn["mae_c"] < lstm["mae_c"] else "Tie")

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(metric_card("RNN MAE (Test)", f"{fmt_num(rnn.get('mae_c'))} °C", "Lower is better"), unsafe_allow_html=True)
        with k2:
            st.markdown(metric_card("LSTM MAE (Test)", f"{fmt_num(lstm.get('mae_c'))} °C", "Lower is better"), unsafe_allow_html=True)
        with k3:
            st.markdown(metric_card("RNN RMSE (Test)", f"{fmt_num(rnn.get('rmse_c'))} °C", "Lower is better"), unsafe_allow_html=True)
        with k4:
            st.markdown(metric_card("LSTM RMSE (Test)", f"{fmt_num(lstm.get('rmse_c'))} °C", "Lower is better"), unsafe_allow_html=True)

        st.markdown("")
        n1, n2, n3, n4 = st.columns(4)
        with n1:
            st.markdown(metric_card("RNN Training Time", f"{fmt_num(rnn.get('training_time_sec'), 2)} s", f"Epochs: {rnn.get('epochs_trained', 'N/A')}"), unsafe_allow_html=True)
        with n2:
            st.markdown(metric_card("LSTM Training Time", f"{fmt_num(lstm.get('training_time_sec'), 2)} s", f"Epochs: {lstm.get('epochs_trained', 'N/A')}"), unsafe_allow_html=True)
        with n3:
            st.markdown(metric_card("Test Sequences", str(meta.get("n_test_sequences", "N/A")), "Chronological holdout"), unsafe_allow_html=True)
        with n4:
            st.markdown(metric_card("Best MAE (This Run)", better or "N/A", "Based on measured test MAE"), unsafe_allow_html=True)

        st.markdown("#### Quick Comparison")
        st.plotly_chart(make_comparison_chart(meta), use_container_width=True)

        st.caption("Metrics shown are loaded from `models/model_metadata.json` produced by the training pipeline.")
    else:
        st.info(
            "No trained model artifacts were found yet. Run the training pipeline to generate real metrics and models:\n\n"
            "`python -m src.train`\n\n"
            "Once training finishes, refresh this page to see the actual results.",
            icon="ℹ️",
        )


elif page == "🔮 Weather Prediction":
    st.subheader("Next-Hour Temperature Prediction")
    st.markdown(
        "Upload a CSV containing the required weather columns. The app will validate the data, use the **last 24 hourly observations**, "
        "and predict the **next hour temperature (°C)** using both trained models."
    )

    if not artifacts_ready(art):
        st.error("Trained models are not available. Run `python -m src.train` first to generate `models/rnn_model.keras`, `models/lstm_model.keras`, `models/scaler.pkl`, and `models/model_metadata.json`.")
        st.stop()

    meta_local = art["metadata"]
    feature_columns = meta_local.get("feature_columns", FEATURE_COLUMNS)
    lookback = int(meta_local.get("lookback_hours", LOOKBACK_HOURS))

    with st.expander("Required CSV format", expanded=False):
        st.markdown("**Required columns (exact names):**")
        st.code("\n".join(feature_columns))
        st.markdown(
            f"- Provide at least **{lookback} hourly rows** (more is fine; the last {lookback} will be used).\n"
            "- Optional `Date Time` column is supported and will be used to sort rows chronologically.\n"
            "- Values must be numeric. Missing values/sentinel `-9999` are interpolated when possible."
        )
        sample = pd.DataFrame({
            "Date Time": pd.date_range("2016-12-31 00:00:00", periods=24, freq="h").strftime("%d.%m.%Y %H:%M:%S"),
            "T (degC)": np.linspace(-1.0, 2.5, 24).round(2),
            "p (mbar)": np.linspace(996, 999, 24).round(2),
            "rh (%)": np.linspace(85, 78, 24).round(2),
            "wv (m/s)": np.linspace(1.2, 2.0, 24).round(2),
            "max. wv (m/s)": np.linspace(2.0, 3.5, 24).round(2),
        })
        st.dataframe(sample, use_container_width=True, hide_index=True)
        st.download_button(
            "Download sample CSV template",
            data=sample.to_csv(index=False).encode("utf-8"),
            file_name="atmosense_sample_input_24h.csv",
            mime="text/csv",
        )

    uploaded = st.file_uploader("Upload weather history CSV", type=["csv"])

    if uploaded is not None:
        try:
            input_df = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"Could not read the CSV file: {e}")
            st.stop()

        st.markdown("**Preview (uploaded data)**")
        st.dataframe(input_df.head(10), use_container_width=True)

        window, errors, warnings = validate_and_prepare_input(input_df, feature_columns, lookback)

        for w in warnings:
            st.warning(w)
        if errors:
            for err in errors:
                st.error(err)
            st.stop()

        st.markdown("**Input window used for prediction (last 24 hourly observations)**")
        st.dataframe(window, use_container_width=True)

        # Show a quick context chart of the input temperature window
        temp_fig = go.Figure()
        temp_fig.add_trace(go.Scatter(
            y=window[TARGET_COLUMN],
            mode="lines+markers",
            name="Input Temperature (last 24h)",
            line=dict(color="#7dd3fc", width=3),
            marker=dict(size=6),
        ))
        temp_fig.update_layout(
            title="Input Temperature Window (°C)",
            xaxis_title="Hour index (oldest → newest)",
            yaxis_title="Temperature (°C)",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e6eef7"),
            height=320,
            margin=dict(l=20, r=20, t=45, b=20),
        )
        temp_fig.update_yaxes(gridcolor="rgba(255,255,255,0.08)")
        temp_fig.update_xaxes(gridcolor="rgba(255,255,255,0.05)")
        st.plotly_chart(temp_fig, use_container_width=True)

        if st.button("Predict Next-Hour Temperature", type="primary", use_container_width=False):
            with st.spinner("Running trained RNN and LSTM models..."):
                pred = predict_next_hour(art, window)

            st.markdown("### Prediction Result")
            p1, p2, p3 = st.columns(3)
            with p1:
                st.markdown(metric_card("RNN Prediction", f"{pred['rnn_celsius']:.2f} °C", "Next hour temperature"), unsafe_allow_html=True)
            with p2:
                st.markdown(metric_card("LSTM Prediction", f"{pred['lstm_celsius']:.2f} °C", "Next hour temperature"), unsafe_allow_html=True)
            with p3:
                diff = abs(pred['lstm_celsius'] - pred['rnn_celsius'])
                st.markdown(metric_card("Model Difference", f"{diff:.2f} °C", "Absolute difference"), unsafe_allow_html=True)

            # Comparison bar
            pred_fig = go.Figure()
            pred_fig.add_trace(go.Bar(
                x=["RNN", "LSTM"],
                y=[pred["rnn_celsius"], pred["lstm_celsius"]],
                marker_color=["#4ea1ff", "#f6a35a"],
                text=[f"{pred['rnn_celsius']:.2f} °C", f"{pred['lstm_celsius']:.2f} °C"],
                textposition="auto",
            ))
            pred_fig.update_layout(
                title="Predicted Next-Hour Temperature (°C)",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e6eef7"),
                height=340,
                margin=dict(l=20, r=20, t=45, b=20),
            )
            pred_fig.update_yaxes(gridcolor="rgba(255,255,255,0.08)", title="°C")
            st.plotly_chart(pred_fig, use_container_width=True)

            last_actual = float(window[TARGET_COLUMN].iloc[-1])
            st.info(
                f"Last observed temperature in the input window: **{last_actual:.2f} °C**. "
                f"RNN predicts **{pred['rnn_celsius']:.2f} °C**; LSTM predicts **{pred['lstm_celsius']:.2f} °C** for the next hour. "
                "These are model predictions (not guarantees).",
                icon="🌡️",
            )
    else:
        st.info("Upload a CSV file to start. You can also download the sample template from the format panel above.")


elif page == "📊 Model Comparison":
    st.subheader("Model Performance Comparison")
    if not artifacts_ready(art):
        st.error("No trained model metrics found. Run `python -m src.train` to generate real comparison results.")
        st.stop()

    rnn = metrics.get("rnn", {})
    lstm = metrics.get("lstm", {})

    # Metric cards
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(metric_card("RNN MAE", f"{fmt_num(rnn.get('mae_c'))} °C", "Mean Absolute Error"), unsafe_allow_html=True)
        st.markdown(metric_card("RNN MSE", f"{fmt_num(rnn.get('mse_c'))} °C²", "Mean Squared Error"), unsafe_allow_html=True)
        st.markdown(metric_card("RNN RMSE", f"{fmt_num(rnn.get('rmse_c'))} °C", "Root Mean Squared Error"), unsafe_allow_html=True)
    with c2:
        st.markdown(metric_card("LSTM MAE", f"{fmt_num(lstm.get('mae_c'))} °C", "Mean Absolute Error"), unsafe_allow_html=True)
        st.markdown(metric_card("LSTM MSE", f"{fmt_num(lstm.get('mse_c'))} °C²", "Mean Squared Error"), unsafe_allow_html=True)
        st.markdown(metric_card("LSTM RMSE", f"{fmt_num(lstm.get('rmse_c'))} °C", "Root Mean Squared Error"), unsafe_allow_html=True)
    with c3:
        st.markdown(metric_card("RNN Training Time", f"{fmt_num(rnn.get('training_time_sec'), 2)} s", f"Params: {rnn.get('trainable_params', 'N/A')}"), unsafe_allow_html=True)
        st.markdown(metric_card("LSTM Training Time", f"{fmt_num(lstm.get('training_time_sec'), 2)} s", f"Params: {lstm.get('trainable_params', 'N/A')}"), unsafe_allow_html=True)
        # winner by MAE
        if rnn.get('mae_c') is not None and lstm.get('mae_c') is not None:
            winner = "LSTM" if lstm['mae_c'] < rnn['mae_c'] else ("RNN" if rnn['mae_c'] < lstm['mae_c'] else "Tie")
            st.markdown(metric_card("Lower MAE (Test)", winner, "Based on actual measured MAE"), unsafe_allow_html=True)

    st.markdown("#### Visual Comparison")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(make_comparison_chart(meta), use_container_width=True)
    with right:
        st.plotly_chart(make_time_chart(meta), use_container_width=True)

    st.markdown("#### Detailed Metrics Table")
    results_df = load_results_csv()
    if results_df is not None:
        st.dataframe(results_df, use_container_width=True, hide_index=True)
    else:
        # Build from metadata
        table = pd.DataFrame([
            {"Model": "Basic RNN", **{k: v for k, v in rnn.items()}},
            {"Model": "LSTM", **{k: v for k, v in lstm.items()}},
        ])
        st.dataframe(table, use_container_width=True, hide_index=True)

    st.markdown("#### Training & Prediction Plots (from training run)")
    img1 = RESULTS_DIR / "training_loss.png"
    img2 = RESULTS_DIR / "prediction_comparison.png"
    img3 = RESULTS_DIR / "performance_comparison.png"
    img4 = RESULTS_DIR / "error_distribution.png"

    cols = st.columns(2)
    with cols[0]:
        if img1.exists():
            st.image(str(img1), caption="Training & Validation Loss (RNN vs LSTM)", use_container_width=True)
        if img3.exists():
            st.image(str(img3), caption="Performance Comparison", use_container_width=True)
    with cols[1]:
        if img2.exists():
            st.image(str(img2), caption="Actual vs Predicted Temperature", use_container_width=True)
        if img4.exists():
            st.image(str(img4), caption="Prediction Error Distribution", use_container_width=True)

    if not any(p.exists() for p in [img1, img2, img3, img4]):
        st.info("Training plots will appear here after running `python -m src.train` (saved to `results/`).")

    # Evidence-based note
    if rnn.get("mae_c") is not None and lstm.get("mae_c") is not None:
        better = "LSTM" if lstm["mae_c"] < rnn["mae_c"] else ("RNN" if rnn["mae_c"] < lstm["mae_c"] else "both models (tie)")
        st.success(
            f"**Conclusion (from actual test metrics):** {better} achieved the lower MAE on this run. "
            "Both models were evaluated on the same unseen chronological test split using the same preprocessing and lookback window. "
            "Metrics were calculated in °C after inverse-transforming predictions.",
            icon="✅",
        )


elif page == "ℹ️ About Project":
    st.subheader("About AtmosSense AI")
    st.markdown(
        """
        <div class="info-card">
        <b>AtmosSense AI</b> is a university deep learning project that forecasts the next-hour temperature from recent weather history.
        It demonstrates an end-to-end workflow: data cleaning, sequence modeling, model training, evaluation, and deployment in a web app.
        </div>
        """,
        unsafe_allow_html=True,
    )

    a1, a2 = st.columns(2)
    with a1:
        st.markdown("#### What is a Recurrent Neural Network (RNN)?")
        st.markdown(
            """
            An RNN is a neural network designed for sequence data. It processes inputs one step at a time and keeps a hidden state
            (a kind of memory) that passes information forward through the sequence.

            **In this project:** the RNN reads 24 hourly weather observations in order and learns patterns that help predict the next hour's temperature.

            **Limitation:** basic RNNs can struggle with longer sequences because older information can fade (the vanishing gradient problem).
            """
        )

        st.markdown("#### What is an LSTM?")
        st.markdown(
            """
            LSTM (Long Short-Term Memory) is a special type of RNN that uses gates to control what information to keep, forget, or output.
            This helps it remember useful patterns over longer time steps.

            **In this project:** LSTM uses the same 24-hour input but has a gated memory cell, which often improves performance on time-series tasks.
            """
        )

    with a2:
        st.markdown("#### What is Sequence Learning?")
        st.markdown(
            """
            Sequence learning means learning from ordered data where position matters. Weather is a sequence problem because
            today's temperature depends on recent past conditions.

            We convert the time series into supervised examples:
            - **Input:** previous 24 hours of features
            - **Output:** next hour temperature
            """
        )

        st.markdown("#### Why Weather Forecasting?")
        st.markdown(
            """
            Weather forecasting is useful for planning, agriculture, energy management, and safety. Even a simple next-hour temperature forecast
            shows how deep learning can learn temporal patterns from historical sensor data.

            This project focuses on a clear, measurable task: **next-hour temperature prediction** using real historical weather observations.
            """
        )

    st.markdown("#### Experiment Fairness")
    st.markdown(
        """
        - Both models use the **same self-collected dataset** (Lahore hourly weather, 2021–2024, Open-Meteo).
        - Both use the **same 5 features** and **same 24-hour lookback**.
        - Both use the **same chronological split** and **same scaler** (fit on training data only).
        - Both are evaluated with **MAE, MSE, RMSE** in **°C** on the same test set.
        - The app displays **actual measured metrics** loaded from training artifacts.
        """
    )


elif page == "🧠 Model Information":
    st.subheader("Model & Training Information")
    if not artifacts_ready(art):
        st.warning("Model metadata is not available yet. Run `python -m src.train` to generate it.")
        st.stop()

    m1, m2 = st.columns(2)
    with m1:
        st.markdown("#### Basic RNN Architecture")
        st.markdown(
            """
            - Input: `(24, 5)` (24 hours × 5 features)
            - `SimpleRNN(64, activation='tanh')`
            - `Dropout(0.1)`
            - `Dense(1)` (linear output for regression)
            """
        )
        rnn = metrics.get("rnn", {})
        st.markdown(
            f"""
            <div class="info-card">
            <b>RNN (measured)</b><br>
            Trainable params: {rnn.get('trainable_params', 'N/A')}<br>
            Epochs trained: {rnn.get('epochs_trained', 'N/A')}<br>
            Training time: {fmt_num(rnn.get('training_time_sec'), 2)} s<br>
            Inference: {fmt_num(rnn.get('inference_time_ms_per_sample'), 4)} ms/sample
            </div>
            """,
            unsafe_allow_html=True,
        )

    with m2:
        st.markdown("#### LSTM Architecture")
        st.markdown(
            """
            - Input: `(24, 5)` (24 hours × 5 features)
            - `LSTM(64, activation='tanh')`
            - `Dropout(0.1)`
            - `Dense(1)` (linear output for regression)
            """
        )
        lstm = metrics.get("lstm", {})
        st.markdown(
            f"""
            <div class="info-card">
            <b>LSTM (measured)</b><br>
            Trainable params: {lstm.get('trainable_params', 'N/A')}<br>
            Epochs trained: {lstm.get('epochs_trained', 'N/A')}<br>
            Training time: {fmt_num(lstm.get('training_time_sec'), 2)} s<br>
            Inference: {fmt_num(lstm.get('inference_time_ms_per_sample'), 4)} ms/sample
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Training Configuration")
    cfg = {
        "Dataset": "Lahore Hourly Weather 2021–2024 (Open-Meteo, self-collected)",
        "Features": ", ".join(meta.get("feature_columns", FEATURE_COLUMNS)),
        "Target": meta.get("target_column", TARGET_COLUMN),
        "Lookback": f"{meta.get('lookback_hours', LOOKBACK_HOURS)} hours",
        "Horizon": f"{meta.get('horizon_hours', 1)} hour",
        "Resampling": meta.get("resample_rule", "1h"),
        "Train/Val/Test Split": f"{meta.get('train_ratio', 0.7):.0%} / {meta.get('val_ratio', 0.15):.0%} / {meta.get('test_ratio', 0.15):.0%} (chronological)",
        "Scaler": "MinMaxScaler (fit on training data only)",
        "Optimizer": f"Adam (lr={meta.get('learning_rate', 'N/A')})",
        "Loss": "MSE",
        "Batch Size": meta.get("batch_size", "N/A"),
        "Max Epochs": meta.get("epochs_max", "N/A"),
        "Early Stopping Patience": meta.get("patience", "N/A"),
        "Random Seed": meta.get("random_seed", "N/A"),
        "Train Sequences": meta.get("n_train_sequences", "N/A"),
        "Validation Sequences": meta.get("n_val_sequences", "N/A"),
        "Test Sequences": meta.get("n_test_sequences", "N/A"),
    }
    cfg_df = pd.DataFrame({"Setting": list(cfg.keys()), "Value": [str(v) for v in cfg.values()]})
    st.dataframe(cfg_df, use_container_width=True, hide_index=True)

    st.markdown("#### Loaded Artifacts")
    st.code(
        f"models/rnn_model.keras      -> {'OK' if art.get('rnn') else 'MISSING'}\n"
        f"models/lstm_model.keras     -> {'OK' if art.get('lstm') else 'MISSING'}\n"
        f"models/scaler.pkl           -> {'OK' if art.get('scaler') else 'MISSING'}\n"
        f"models/model_metadata.json  -> {'OK' if art.get('metadata') else 'MISSING'}"
    )


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="footer-note">AtmosSense AI • Deep Learning Assignment (RNN & LSTM) • Built with TensorFlow & Streamlit</div>',
    unsafe_allow_html=True,
)
