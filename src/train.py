"""
Train both RNN and LSTM models on the configured weather time-series dataset
and save artifacts.

This script is the "source of truth" for producing the actual trained models
and measured evaluation results used by the app and report.

Usage:
    python -m src.train
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from . import config
from .data_utils import download_dataset, prepare_datasets, inverse_transform_target
from .model_utils import (
    set_global_seed,
    build_rnn_model,
    build_lstm_model,
    get_callbacks,
    count_trainable_params,
)


def evaluate_model(model, X_test, y_test, scaler):
    """Return metrics dict and predictions in Celsius."""
    # Inference timing
    # Warm-up
    _ = model.predict(X_test[: min(32, len(X_test))], verbose=0)
    start = time.perf_counter()
    y_pred_scaled = model.predict(X_test, verbose=0).reshape(-1)
    infer_time = time.perf_counter() - start

    y_true_c = inverse_transform_target(y_test, scaler)
    y_pred_c = inverse_transform_target(y_pred_scaled, scaler)

    mae = float(np.mean(np.abs(y_true_c - y_pred_c)))
    mse = float(np.mean((y_true_c - y_pred_c) ** 2))
    rmse = float(np.sqrt(mse))

    return {
        "mae_c": mae,
        "mse_c": mse,
        "rmse_c": rmse,
        "inference_time_sec_total": float(infer_time),
        "inference_time_ms_per_sample": float((infer_time / len(X_test)) * 1000),
        "y_true_c": y_true_c,
        "y_pred_c": y_pred_c,
    }


def plot_training_loss(rnn_history, lstm_history, out_path: Path) -> None:
    plt.figure(figsize=(10, 5))
    plt.plot(rnn_history.history["loss"], label="RNN Train Loss", color="#4e79a7")
    plt.plot(rnn_history.history["val_loss"], label="RNN Val Loss", color="#4e79a7", linestyle="--")
    plt.plot(lstm_history.history["loss"], label="LSTM Train Loss", color="#f28e2b")
    plt.plot(lstm_history.history["val_loss"], label="LSTM Val Loss", color="#f28e2b", linestyle="--")
    plt.title("Training and Validation Loss: RNN vs LSTM")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE, scaled)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_predictions(y_true_c, rnn_pred_c, lstm_pred_c, out_path: Path, n_points: int = 300) -> None:
    # Plot a readable window from the test set
    n = min(n_points, len(y_true_c))
    idx = np.arange(n)
    plt.figure(figsize=(12, 5))
    plt.plot(idx, y_true_c[:n], label="Actual Temperature", color="#222222", linewidth=1.5)
    plt.plot(idx, rnn_pred_c[:n], label="RNN Prediction", color="#4e79a7", alpha=0.85)
    plt.plot(idx, lstm_pred_c[:n], label="LSTM Prediction", color="#f28e2b", alpha=0.85)
    plt.title(f"Actual vs Predicted Temperature (First {n} Test Hours)")
    plt.xlabel("Test Sample (hour)")
    plt.ylabel("Temperature (°C)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_performance_comparison(metrics: dict, out_path: Path) -> None:
    labels = ["MAE (°C)", "RMSE (°C)", "MSE (°C²)"]
    rnn_vals = [metrics["rnn"]["mae_c"], metrics["rnn"]["rmse_c"], metrics["rnn"]["mse_c"]]
    lstm_vals = [metrics["lstm"]["mae_c"], metrics["lstm"]["rmse_c"], metrics["lstm"]["mse_c"]]

    x = np.arange(len(labels))
    width = 0.35
    plt.figure(figsize=(9, 5))
    bars1 = plt.bar(x - width / 2, rnn_vals, width, label="RNN", color="#4e79a7")
    bars2 = plt.bar(x + width / 2, lstm_vals, width, label="LSTM", color="#f28e2b")
    plt.title("Model Performance Comparison (Lower is Better)")
    plt.xticks(x, labels)
    plt.ylabel("Error")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        plt.annotate(f"{h:.4f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_error_distribution(y_true_c, rnn_pred_c, lstm_pred_c, out_path: Path) -> None:
    rnn_err = rnn_pred_c - y_true_c
    lstm_err = lstm_pred_c - y_true_c
    plt.figure(figsize=(10, 5))
    plt.hist(rnn_err, bins=60, alpha=0.6, label=f"RNN Error (mean={rnn_err.mean():.3f})", color="#4e79a7")
    plt.hist(lstm_err, bins=60, alpha=0.6, label=f"LSTM Error (mean={lstm_err.mean():.3f})", color="#f28e2b")
    plt.axvline(0, color="black", linewidth=1)
    plt.title("Prediction Error Distribution (Predicted - Actual, °C)")
    plt.xlabel("Error (°C)")
    plt.ylabel("Frequency")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160)
    plt.close()


def main() -> None:
    set_global_seed(config.RANDOM_SEED)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== AtmosSense AI: Training RNN and LSTM ===")
    print(f"TensorFlow version: {__import__('tensorflow').__version__}")

    # 1. Data
    default_csv = config.RAW_DATA_DIR / config.RAW_CSV_NAME
    if default_csv.exists():
        csv_path = default_csv
        print(f"Using local dataset: {csv_path}")
    else:
        # Fall back to downloading the legacy Jena dataset (or configured URL)
        csv_path = download_dataset()
    bundle = prepare_datasets(csv_path)
    X_train, y_train = bundle["X_train"], bundle["y_train"]
    X_val, y_val = bundle["X_val"], bundle["y_val"]
    X_test, y_test = bundle["X_test"], bundle["y_test"]
    scaler = bundle["scaler"]

    print(f"Hourly samples: {len(bundle['hourly_df'])}")
    print(f"Train sequences: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    print(f"Features: {bundle['meta']['feature_columns']}")
    print(f"Target: {bundle['meta']['target_column']} (index {config.TARGET_INDEX})")
    print(f"Lookback: {config.LOOKBACK_HOURS} hours, Horizon: {config.HORIZON} hour")

    input_shape = (X_train.shape[1], X_train.shape[2])

    # 2. Build models
    set_global_seed(config.RANDOM_SEED)
    rnn_model = build_rnn_model(input_shape)
    set_global_seed(config.RANDOM_SEED)
    lstm_model = build_lstm_model(input_shape)

    print("\n--- RNN Summary ---")
    rnn_model.summary()
    print("\n--- LSTM Summary ---")
    lstm_model.summary()

    # 3. Train RNN
    print("\n=== Training Basic RNN ===")
    set_global_seed(config.RANDOM_SEED)
    rnn_start = time.perf_counter()
    rnn_history = rnn_model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        callbacks=get_callbacks(),
        verbose=1,
    )
    rnn_train_time = time.perf_counter() - rnn_start

    # 4. Train LSTM
    print("\n=== Training LSTM ===")
    set_global_seed(config.RANDOM_SEED)
    lstm_start = time.perf_counter()
    lstm_history = lstm_model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        callbacks=get_callbacks(),
        verbose=1,
    )
    lstm_train_time = time.perf_counter() - lstm_start

    # 5. Evaluate
    print("\n=== Evaluating on Test Set ===")
    rnn_eval = evaluate_model(rnn_model, X_test, y_test, scaler)
    lstm_eval = evaluate_model(lstm_model, X_test, y_test, scaler)

    metrics = {
        "rnn": {
            "mae_c": rnn_eval["mae_c"],
            "mse_c": rnn_eval["mse_c"],
            "rmse_c": rnn_eval["rmse_c"],
            "training_time_sec": float(rnn_train_time),
            "inference_time_sec_total": rnn_eval["inference_time_sec_total"],
            "inference_time_ms_per_sample": rnn_eval["inference_time_ms_per_sample"],
            "epochs_trained": len(rnn_history.history["loss"]),
            "trainable_params": count_trainable_params(rnn_model),
        },
        "lstm": {
            "mae_c": lstm_eval["mae_c"],
            "mse_c": lstm_eval["mse_c"],
            "rmse_c": lstm_eval["rmse_c"],
            "training_time_sec": float(lstm_train_time),
            "inference_time_sec_total": lstm_eval["inference_time_sec_total"],
            "inference_time_ms_per_sample": lstm_eval["inference_time_ms_per_sample"],
            "epochs_trained": len(lstm_history.history["loss"]),
            "trainable_params": count_trainable_params(lstm_model),
        },
    }

    # 6. Save models and artifacts
    rnn_model.save(config.MODELS_DIR / "rnn_model.keras")
    lstm_model.save(config.MODELS_DIR / "lstm_model.keras")
    joblib.dump(scaler, config.MODELS_DIR / "scaler.pkl")

    metadata = {
        "project": config.APP_TITLE,
        "dataset_name": Path(str(bundle["meta"]["csv_path"])).name,
        "dataset_path": str(bundle["meta"]["csv_path"]),
        "dataset_url": config.DATA_URL,
        "feature_columns": config.FEATURE_COLUMNS,
        "target_column": config.TARGET_COLUMN,
        "target_index": config.TARGET_INDEX,
        "lookback_hours": config.LOOKBACK_HOURS,
        "horizon_hours": config.HORIZON,
        "resample_rule": config.RESAMPLE_RULE,
        "train_ratio": config.TRAIN_RATIO,
        "val_ratio": config.VAL_RATIO,
        "test_ratio": config.TEST_RATIO,
        "random_seed": config.RANDOM_SEED,
        "epochs_max": config.EPOCHS,
        "batch_size": config.BATCH_SIZE,
        "learning_rate": config.LEARNING_RATE,
        "rnn_units": config.RNN_UNITS,
        "lstm_units": config.LSTM_UNITS,
        "dropout": config.DROPOUT,
        "patience": config.PATIENCE,
        "n_train_sequences": int(len(X_train)),
        "n_val_sequences": int(len(X_val)),
        "n_test_sequences": int(len(X_test)),
        "metrics": metrics,
    }
    with open(config.MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # 7. Comparison table
    comparison_df = pd.DataFrame([
        {
            "Model": "Basic RNN",
            "MAE (°C)": metrics["rnn"]["mae_c"],
            "MSE (°C²)": metrics["rnn"]["mse_c"],
            "RMSE (°C)": metrics["rnn"]["rmse_c"],
            "Training Time (s)": metrics["rnn"]["training_time_sec"],
            "Inference Time (ms/sample)": metrics["rnn"]["inference_time_ms_per_sample"],
            "Trainable Params": metrics["rnn"]["trainable_params"],
            "Epochs Trained": metrics["rnn"]["epochs_trained"],
        },
        {
            "Model": "LSTM",
            "MAE (°C)": metrics["lstm"]["mae_c"],
            "MSE (°C²)": metrics["lstm"]["mse_c"],
            "RMSE (°C)": metrics["lstm"]["rmse_c"],
            "Training Time (s)": metrics["lstm"]["training_time_sec"],
            "Inference Time (ms/sample)": metrics["lstm"]["inference_time_ms_per_sample"],
            "Trainable Params": metrics["lstm"]["trainable_params"],
            "Epochs Trained": metrics["lstm"]["epochs_trained"],
        },
    ])
    comparison_df.to_csv(config.RESULTS_DIR / "model_comparison.csv", index=False)

    # 8. Plots
    plot_training_loss(rnn_history, lstm_history, config.RESULTS_DIR / "training_loss.png")
    plot_predictions(rnn_eval["y_true_c"], rnn_eval["y_pred_c"], lstm_eval["y_pred_c"],
                     config.RESULTS_DIR / "prediction_comparison.png")
    plot_performance_comparison(metrics, config.RESULTS_DIR / "performance_comparison.png")
    plot_error_distribution(rnn_eval["y_true_c"], rnn_eval["y_pred_c"], lstm_eval["y_pred_c"],
                            config.RESULTS_DIR / "error_distribution.png")

    # Also save sample predictions for reference
    sample = pd.DataFrame({
        "actual_temp_c": rnn_eval["y_true_c"][:500],
        "rnn_pred_temp_c": rnn_eval["y_pred_c"][:500],
        "lstm_pred_temp_c": lstm_eval["y_pred_c"][:500],
    })
    sample.to_csv(config.RESULTS_DIR / "sample_predictions.csv", index=False)

    # 9. Print summary
    print("\n=== RESULTS (actual measured values) ===")
    print(comparison_df.to_string(index=False))
    better = "LSTM" if metrics["lstm"]["mae_c"] < metrics["rnn"]["mae_c"] else "RNN"
    print(f"\nLower MAE on this run: {better} (based on actual test-set evaluation).")
    print(f"\nArtifacts saved to: {config.MODELS_DIR} and {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
