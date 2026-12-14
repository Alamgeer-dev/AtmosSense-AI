"""
Generate the AtmosSense AI academic PDF report.

- Uses actual measured metrics from models/model_metadata.json when available.
- If metrics are not available, clearly marks results as pending and does not fabricate numbers.
- Leaves student/course identity fields as editable placeholders.

Run:
    python report/generate_report.py
"""

from __future__ import annotations

import json
from pathlib import Path
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, ListFlowable, ListItem, Image, KeepTogether
)
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY

ROOT = Path(__file__).resolve().parent.parent
META_PATH = ROOT / "models" / "model_metadata.json"
RESULTS_CSV = ROOT / "results" / "model_comparison.csv"
OUT_PATH = ROOT / "report" / "AtmosSense_AI_Report.pdf"
TRAINING_LOSS = ROOT / "results" / "training_loss.png"
PRED_COMP = ROOT / "results" / "prediction_comparison.png"
PERF_COMP = ROOT / "results" / "performance_comparison.png"
ERR_DIST = ROOT / "results" / "error_distribution.png"


def load_metadata():
    if META_PATH.exists():
        return json.loads(META_PATH.read_text(encoding="utf-8"))
    return None


def fmt(v, digits=4):
    if v is None:
        return "PENDING (run training)"
    try:
        return f"{float(v):.{digits}f}"
    except Exception:
        return str(v)


def build():
    meta = load_metadata()
    metrics = (meta or {}).get("metrics", {})
    rnn = metrics.get("rnn", {})
    lstm = metrics.get("lstm", {})

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="DocTitle", parent=styles["Title"], fontSize=24, leading=30, alignment=TA_CENTER, spaceAfter=18, textColor=colors.HexColor("#123a63")))
    styles.add(ParagraphStyle(name="DocSub", parent=styles["Normal"], fontSize=12, leading=16, alignment=TA_CENTER, spaceAfter=10, textColor=colors.HexColor("#2d4f73")))
    styles.add(ParagraphStyle(name="Center", parent=styles["Normal"], alignment=TA_CENTER, spaceAfter=8))
    styles.add(ParagraphStyle(name="Justify", parent=styles["Normal"], alignment=TA_JUSTIFY, spaceAfter=8, leading=13))
    styles.add(ParagraphStyle(name="Small", parent=styles["Normal"], fontSize=9, leading=11, textColor=colors.HexColor("#333333")))
    styles.add(ParagraphStyle(name="Section", parent=styles["Heading2"], textColor=colors.HexColor("#123a63"), spaceBefore=6, spaceAfter=6))
    styles.add(ParagraphStyle(name="SubSection", parent=styles["Heading3"], textColor=colors.HexColor("#1f4f7a"), spaceBefore=4, spaceAfter=4))

    story = []

    # Title page
    story.append(Spacer(1, 1.0 * inch))
    story.append(Paragraph("AtmosSense AI", styles["DocTitle"]))
    story.append(Paragraph("Intelligent Weather Forecasting Using RNN and LSTM", styles["DocSub"]))
    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph("<b>Deep Learning 6A &amp; 6B — Assignment 3</b>", styles["Center"]))
    story.append(Paragraph("Project Part (B): RNN and LSTM (5 Marks)", styles["Center"]))
    story.append(Spacer(1, 0.5 * inch))

    info = [
        ["Student Name", "[Your Full Name]"],
        ["Registration Number", "[Your Registration Number]"],
        ["Course / Section", "Deep Learning 6A & 6B"],
        ["Instructor Name", "[Instructor Name]"],
        ["University / Department", "[University / Department Name]"],
        ["Submission Date", "[Submission Date]"],
        ["GitHub Repository", "https://github.com/<your-username>/AtmosSense-AI"],
    ]
    t = Table(info, colWidths=[2.2*inch, 4.2*inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (0,-1), colors.HexColor("#eef5fb")),
        ("BOX", (0,0), (-1,-1), 0.75, colors.HexColor("#7aa6d6")),
        ("INNERGRID", (0,0), (-1,-1), 0.5, colors.HexColor("#a9c7e6")),
        ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ("PADDING", (0,0), (-1,-1), 8),
        ("FONTNAME", (0,0), (0,-1), "Helvetica-Bold"),
    ]))
    story.append(t)
    story.append(Spacer(1, 0.5 * inch))
    story.append(Paragraph(f"<i>Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</i>", styles["Center"]))
    story.append(PageBreak())

    # Abstract
    story.append(Paragraph("1. Abstract", styles["Section"]))
    story.append(Paragraph(
        "This project, AtmosSense AI, develops and compares two deep learning sequence models—a Basic Recurrent Neural Network (RNN) "
        "and a Long Short-Term Memory (LSTM) network—for short-term weather forecasting using the self-collected Lahore weather dataset. "
        "Both models are trained from scratch on the same preprocessed time-series data, using the previous 24 hourly observations "
        "to predict the next hour's temperature in degrees Celsius. The project applies chronological data splitting, training-only "
        "normalization to prevent data leakage, and identical training/evaluation settings for a fair comparison. Performance is "
        "evaluated using MAE, MSE, and RMSE on an unseen test set, alongside training and inference time measurements. "
        "The final deliverables include a reproducible notebook, trained model artifacts, a Streamlit web application, and this report.",
        styles["Justify"]
    ))

    story.append(Paragraph("2. Introduction", styles["Section"]))
    story.append(Paragraph(
        "Weather forecasting is a time-dependent problem: future conditions are influenced by recent historical observations. "
        "Traditional approaches can struggle to capture nonlinear temporal patterns in multivariate weather data. Deep learning "
        "sequence models such as RNNs and LSTMs are designed to learn patterns from ordered data, making them suitable for "
        "forecasting tasks. This project implements both models on the same dataset and compares their performance fairly to "
        "understand their practical differences for next-hour temperature prediction.",
        styles["Justify"]
    ))

    story.append(Paragraph("3. Problem Statement", styles["Section"]))
    story.append(Paragraph(
        "Given the last 24 hours of weather observations (temperature, pressure, relative humidity, wind speed, and maximum wind speed), "
        "predict the next hour's air temperature accurately. The challenge is to build a reliable preprocessing and modeling pipeline "
        "and to determine whether a Basic RNN or an LSTM performs better under the same experimental conditions.",
        styles["Justify"]
    ))

    story.append(Paragraph("4. Project Objectives", styles["Section"]))
    objectives = [
        "Build and train a Basic RNN model for next-hour temperature forecasting.",
        "Build and train an LSTM model for the same forecasting task.",
        "Use the same dataset, features, preprocessing, sequence length, and split for both models.",
        "Evaluate both models using MAE, MSE, RMSE, and training time on the same test set.",
        "Compare results fairly and present actual measured outcomes in a web app and report.",
    ]
    story.append(ListFlowable([ListItem(Paragraph(o, styles["Normal"])) for o in objectives], bulletType='bullet', leftIndent=14))

    story.append(Paragraph("5. Background of Deep Learning", styles["Section"]))
    story.append(Paragraph(
        "Deep learning is a subset of machine learning that uses multi-layer neural networks to learn representations from data. "
        "For time-series forecasting, deep learning models can learn nonlinear relationships and temporal dependencies directly "
        "from historical sequences. Unlike static models that treat each input independently, sequence models process observations "
        "in order, which is important for weather data where recent measurements influence near-future values.",
        styles["Justify"]
    ))

    story.append(Paragraph("6. Recurrent Neural Network (RNN)", styles["Section"]))
    story.append(Paragraph(
        "A Recurrent Neural Network (RNN) processes sequence elements one time step at a time and maintains a hidden state that "
        "carries information forward. At each step, the RNN uses the current input and the previous hidden state to produce a new "
        "hidden state. This makes RNNs suitable for sequential data. However, basic RNNs can suffer from vanishing or exploding "
        "gradients, which can limit their ability to learn long-term dependencies.",
        styles["Justify"]
    ))

    story.append(Paragraph("7. Long Short-Term Memory (LSTM)", styles["Section"]))
    story.append(Paragraph(
        "LSTM is a specialized RNN architecture designed to address the vanishing gradient problem. It introduces a cell state and "
        "three gates: the forget gate (what to discard), the input gate (what new information to store), and the output gate "
        "(what to expose). These gates allow LSTM networks to retain or discard information selectively, often improving performance "
        "on sequence tasks with temporal dependencies.",
        styles["Justify"]
    ))

    story.append(Paragraph("8. Dataset Description (Self-Collected)", styles["Section"]))
    story.append(Paragraph(
        "The project uses a self-collected hourly weather dataset for Lahore, Pakistan, gathered via the Open-Meteo Historical Archive API "
        "(no API key required). The collection script (<font name='Courier'>src/collect_data.py</font>) requests hourly variables for "
        "latitude 31.5204, longitude 74.3587 over 2021-01-01 to 2024-12-31, maps API fields to the project schema, and saves "
        "<font name='Courier'>data/raw/lahore_hourly_weather_2021_2024.csv</font> plus a metadata JSON documenting the source and settings. "
        "The collected file contains 35,064 hourly observations.",
        styles["Justify"]
    ))
    story.append(Paragraph(
        "<b>Preparation:</b> timestamps were parsed and sorted chronologically; five features were selected (temperature, pressure, "
        "relative humidity, wind speed, max wind gust). Missing/sentinel values were handled by numeric coercion, replacing -9999 with NaN, "
        "interpolation, and forward/back fill. Data was resampled to hourly means (consistency check), scaled with MinMaxScaler fit on the "
        "training split only (no leakage), converted into 24-hour input &rarr; next-hour temperature sequences, and split chronologically "
        "into 70% train / 15% validation / 15% test.",
        styles["Justify"]
    ))
    feat_data = [["Selected Feature", "Column Name", "Role"],
                 ["Temperature", "T (degC)", "Input + Target"],
                 ["Pressure", "p (mbar)", "Input"],
                 ["Relative Humidity", "rh (%)", "Input"],
                 ["Wind Speed", "wv (m/s)", "Input"],
                 ["Max Wind Speed", "max. wv (m/s)", "Input"]]
    ft = Table(feat_data, colWidths=[1.8*inch, 2.2*inch, 2.2*inch])
    ft.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#1f4f7a")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#f3f8fd")]),
        ("BOX", (0,0), (-1,-1), 0.75, colors.HexColor("#7aa6d6")),
        ("INNERGRID", (0,0), (-1,-1), 0.5, colors.HexColor("#a9c7e6")),
        ("PADDING", (0,0), (-1,-1), 6),
    ]))
    story.append(ft)

    story.append(Paragraph("9. System Architecture", styles["Section"]))
    story.append(Paragraph(
        "The system pipeline is: Dataset Download → Cleaning & Hourly Resampling → Chronological Split (Train/Val/Test) → "
        "MinMax Scaling (fit on train only) → 24-hour Sequence Generation → RNN/LSTM Training → Test Evaluation (°C) → "
        "Model Saving → Streamlit Dashboard for live prediction and comparison.",
        styles["Justify"]
    ))

    story.append(Paragraph("10. Data Preprocessing", styles["Section"]))
    prep = [
        "Parsed Date Time and sorted records chronologically.",
        "Selected the 5 required weather features.",
        "Converted values to numeric and replaced invalid sentinel values (-9999) with NaN.",
        "Resampled 10-minute records to hourly means.",
        "Interpolated missing values (time-based) and filled edge gaps.",
        "Split data chronologically: 70% train, 15% validation, 15% test.",
        "Applied MinMaxScaler fit on training data only, then transformed validation/test sets.",
        "Generated sliding windows: 24-hour input → next-hour temperature target.",
    ]
    story.append(ListFlowable([ListItem(Paragraph(p, styles["Normal"])) for p in prep], bulletType='1', leftIndent=14))

    story.append(Paragraph("11. Model Implementation", styles["Section"]))
    story.append(Paragraph(
        "Both models were implemented in TensorFlow/Keras with comparable architectures. The Basic RNN uses a SimpleRNN layer "
        "with 64 units and tanh activation. The LSTM model uses an LSTM layer with 64 units and tanh activation. Both include "
        "a dropout layer (0.1) and a single dense output neuron for regression. Both were compiled with Adam optimizer "
        "(learning rate 0.001) and MSE loss, trained with early stopping (patience 5) and batch size 64.",
        styles["Justify"]
    ))

    story.append(Paragraph("12. Experimental Setup", styles["Section"]))
    setup_rows = [
        ["Parameter", "Value"],
        ["Lookback window", "24 hours"],
        ["Prediction horizon", "1 hour (next-hour temperature)"],
        ["Resampling", "1 hour mean"],
        ["Train/Val/Test split", "70% / 15% / 15% (chronological)"],
        ["Scaler", "MinMaxScaler (fit on train only)"],
        ["Optimizer / LR", "Adam / 0.001"],
        ["Loss", "MSE"],
        ["Batch size", "64"],
        ["Max epochs", "30 (early stopping patience 5)"],
        ["Random seed", "42"],
    ]
    stt = Table(setup_rows, colWidths=[2.8*inch, 3.6*inch])
    stt.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#1f4f7a")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#f3f8fd")]),
        ("BOX", (0,0), (-1,-1), 0.75, colors.HexColor("#7aa6d6")),
        ("INNERGRID", (0,0), (-1,-1), 0.5, colors.HexColor("#a9c7e6")),
        ("PADDING", (0,0), (-1,-1), 6),
    ]))
    story.append(stt)

    story.append(Paragraph("13. Performance Evaluation", styles["Section"]))
    story.append(Paragraph(
        "Models were evaluated on the same unseen chronological test set. Predictions were inverse-transformed back to Celsius "
        "before calculating MAE, MSE, and RMSE. Training time and inference time were also measured.",
        styles["Justify"]
    ))

    # Actual results table
    story.append(Paragraph("14. Results and Comparison", styles["Section"]))
    has_metrics = bool(rnn) and bool(lstm)
    if not has_metrics:
        story.append(Paragraph(
            "<b>Note:</b> Actual measured metrics were not available at report-generation time. "
            "Run <font name='Courier'>python -m src.train</font> and then regenerate this report to populate real results.",
            styles["Justify"]
        ))

    res_rows = [
        ["Model", "MAE (°C)", "MSE (°C²)", "RMSE (°C)", "Train Time (s)", "Infer (ms/sample)", "Params"],
        ["Basic RNN",
         fmt(rnn.get("mae_c")), fmt(rnn.get("mse_c")), fmt(rnn.get("rmse_c")),
         fmt(rnn.get("training_time_sec"), 2), fmt(rnn.get("inference_time_ms_per_sample"), 4), str(rnn.get("trainable_params", "PENDING"))],
        ["LSTM",
         fmt(lstm.get("mae_c")), fmt(lstm.get("mse_c")), fmt(lstm.get("rmse_c")),
         fmt(lstm.get("training_time_sec"), 2), fmt(lstm.get("inference_time_ms_per_sample"), 4), str(lstm.get("trainable_params", "PENDING"))],
    ]
    rt = Table(res_rows, colWidths=[0.9*inch, 0.8*inch, 0.8*inch, 0.8*inch, 0.95*inch, 1.15*inch, 0.8*inch])
    rt.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#1f4f7a")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE", (0,0), (-1,-1), 8),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#f3f8fd")]),
        ("BOX", (0,0), (-1,-1), 0.75, colors.HexColor("#7aa6d6")),
        ("INNERGRID", (0,0), (-1,-1), 0.5, colors.HexColor("#a9c7e6")),
        ("PADDING", (0,0), (-1,-1), 5),
        ("ALIGN", (1,1), (-1,-1), "CENTER"),
    ]))
    story.append(rt)
    story.append(Spacer(1, 0.1 * inch))

    if has_metrics:
        better = "LSTM" if lstm.get("mae_c", 1e9) < rnn.get("mae_c", 1e9) else ("RNN" if rnn.get("mae_c", 1e9) < lstm.get("mae_c", 1e9) else "Both (tie)")
        story.append(Paragraph(
            f"<b>Observed result (actual test metrics):</b> {better} achieved the lower MAE in this run. "
            f"RNN MAE = {fmt(rnn.get('mae_c'))} °C, LSTM MAE = {fmt(lstm.get('mae_c'))} °C. "
            "The conclusion is based on measured test-set performance, not assumptions.",
            styles["Justify"]
        ))

    story.append(Paragraph("15. Graphs and Visualizations", styles["Section"]))
    # Add images if they exist
    img_specs = [
        (TRAINING_LOSS, "Figure 1: Training and validation loss (RNN vs LSTM)"),
        (PRED_COMP, "Figure 2: Actual vs predicted temperature on test samples"),
        (PERF_COMP, "Figure 3: Model performance comparison (MAE/RMSE/MSE)"),
        (ERR_DIST, "Figure 4: Prediction error distribution"),
    ]
    any_img = False
    for path, caption in img_specs:
        if path.exists():
            any_img = True
            img = Image(str(path), width=6.5*inch, height=3.2*inch)
            story.append(KeepTogether([img, Spacer(1, 0.05*inch), Paragraph(f"<i>{caption}</i>", styles["Small"]), Spacer(1, 0.15*inch)]))
    if not any_img:
        story.append(Paragraph(
            "Plots are generated during training and saved in the <font name='Courier'>results/</font> folder. "
            "Run training and regenerate this report to embed the figures.",
            styles["Justify"]
        ))

    story.append(Paragraph("16. Discussion", styles["Section"]))
    story.append(Paragraph(
        "The comparison shows how model architecture affects sequence forecasting. The Basic RNN provides a simpler recurrent baseline, "
        "while LSTM adds gated memory that can better manage information over time. In practice, performance depends on the data, "
        "window length, and tuning. Because this project uses the same data split, preprocessing, and training setup for both models, "
        "the observed differences can be attributed more confidently to model architecture rather than experimental inconsistency. "
        "Inference time and parameter count also matter for deployment: a slightly more accurate model may be preferred only if its "
        "complexity remains acceptable for the target application.",
        styles["Justify"]
    ))

    story.append(Paragraph("17. Conclusion", styles["Section"]))
    if has_metrics:
        better = "LSTM" if lstm.get("mae_c", 1e9) < rnn.get("mae_c", 1e9) else ("RNN" if rnn.get("mae_c", 1e9) < lstm.get("mae_c", 1e9) else "neither model (tie)")
        conclusion = (
            f"AtmosSense AI successfully implemented and compared a Basic RNN and an LSTM for next-hour temperature forecasting using the self-collected Lahore weather dataset. "
            f"Under the same experimental setup, {better} achieved the lower MAE on the unseen test set in this run. "
            "The project demonstrates a complete and fair deep learning workflow, including leakage-safe preprocessing, sequence modeling, evaluation, and deployment through a Streamlit app."
        )
    else:
        conclusion = (
            "AtmosSense AI implements a complete and fair pipeline for comparing a Basic RNN and an LSTM on next-hour temperature forecasting. "
            "This report template is ready; regenerate it after training to insert the actual measured metrics and final evidence-based conclusion."
        )
    story.append(Paragraph(conclusion, styles["Justify"]))

    story.append(Paragraph("18. Limitations", styles["Section"]))
    limits = [
        "The model predicts only the next hour (short horizon).",
        "Only five weather features were used; additional variables may improve accuracy.",
        "The dataset comes from a single geographic location (Lahore, Pakistan).",
        "The models provide point forecasts without uncertainty intervals.",
        "Hyperparameters were kept simple and comparable, not exhaustively optimized.",
    ]
    story.append(ListFlowable([ListItem(Paragraph(l, styles["Normal"])) for l in limits], bulletType='bullet', leftIndent=14))

    story.append(Paragraph("19. Future Work", styles["Section"]))
    future = [
        "Extend to multi-step forecasting (e.g., next 6/24 hours).",
        "Add more meteorological features and external weather sources.",
        "Try bidirectional LSTM, GRU, or attention-based models.",
        "Perform systematic hyperparameter tuning and cross-validation across seasons.",
        "Add prediction intervals and model monitoring for deployment.",
    ]
    story.append(ListFlowable([ListItem(Paragraph(f, styles["Normal"])) for f in future], bulletType='bullet', leftIndent=14))

    story.append(Paragraph("20. References", styles["Section"]))
    refs = [
        "Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation, 9(8), 1735–1780.",
        "Open-Meteo. (n.d.). Historical Weather API. https://open-meteo.com/en/docs/historical-weather-api",
        "TensorFlow. (n.d.). Time series forecasting tutorial. https://www.tensorflow.org/tutorials/structured_data/time_series",
        "Chollet, F. et al. (n.d.). Keras documentation. https://keras.io/",
        "Scikit-learn developers. (n.d.). MinMaxScaler documentation. https://scikit-learn.org/",
    ]
    story.append(ListFlowable([ListItem(Paragraph(r, styles["Normal"])) for r in refs], bulletType='1', leftIndent=14))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(OUT_PATH), pagesize=A4, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    doc.build(story)
    print(f"Report saved to: {OUT_PATH}")


if __name__ == "__main__":
    build()
