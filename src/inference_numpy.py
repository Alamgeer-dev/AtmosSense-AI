"""
Lightweight NumPy inference for the trained AtmosSense AI models.

This avoids TensorFlow at runtime (important for Vercel bundle size limits).
The weights are exported from the trained Keras models into .npz files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_scaler_params(path: Path) -> dict[str, Any]:
    data = load_json(path)
    if not data:
        raise FileNotFoundError(f"Missing scaler params: {path}")
    return data


def scale_minmax(x: np.ndarray, min_: np.ndarray, scale_: np.ndarray) -> np.ndarray:
    # sklearn MinMaxScaler transform: X * scale_ + min_
    return x * scale_ + min_


def inverse_target_from_scaled(scaled_target: np.ndarray, min_: np.ndarray, scale_: np.ndarray, target_index: int) -> np.ndarray:
    # inverse of MinMax for one feature: (x_scaled - min_) / scale_
    return (scaled_target - min_[target_index]) / scale_[target_index]


def rnn_forward(x_seq: np.ndarray, w: dict[str, np.ndarray]) -> float:
    """
    x_seq: (timesteps, features)
    """
    kernel = w["rnn_kernel"]            # (features, units)
    recurrent = w["rnn_recurrent_kernel"]  # (units, units)
    bias = w["rnn_bias"]                # (units,)
    dense_kernel = w["dense_kernel"]    # (units, 1)
    dense_bias = w["dense_bias"]        # (1,)

    h = np.zeros((kernel.shape[1],), dtype=np.float32)
    for t in range(x_seq.shape[0]):
        xt = x_seq[t].astype(np.float32)
        h = np.tanh(xt @ kernel + h @ recurrent + bias)
    y = (h @ dense_kernel + dense_bias)[0]
    return float(y)


def lstm_forward(x_seq: np.ndarray, w: dict[str, np.ndarray]) -> float:
    """
    Keras LSTM weights are packed as (input, recurrent, bias) with gate order i, f, c, o.
    """
    kernel = w["lstm_kernel"]              # (features, 4*units)
    recurrent = w["lstm_recurrent_kernel"] # (units, 4*units)
    bias = w["lstm_bias"]                  # (4*units,)
    dense_kernel = w["dense_kernel"]       # (units, 1)
    dense_bias = w["dense_bias"]           # (1,)

    units = recurrent.shape[0]

    def split_gates(mat):
        # mat shape (..., 4*units) in order i, f, c, o
        i = mat[..., 0:units]
        f = mat[..., units:2 * units]
        c = mat[..., 2 * units:3 * units]
        o = mat[..., 3 * units:4 * units]
        return i, f, c, o

    Wi, Wf, Wc, Wo = split_gates(kernel)
    Ui, Uf, Uc, Uo = split_gates(recurrent)
    bi, bf, bc, bo = split_gates(bias)

    h = np.zeros((units,), dtype=np.float32)
    c = np.zeros((units,), dtype=np.float32)

    for t in range(x_seq.shape[0]):
        xt = x_seq[t].astype(np.float32)
        i = 1.0 / (1.0 + np.exp(-(xt @ Wi + h @ Ui + bi)))
        f = 1.0 / (1.0 + np.exp(-(xt @ Wf + h @ Uf + bf)))
        g = np.tanh(xt @ Wc + h @ Uc + bc)
        o = 1.0 / (1.0 + np.exp(-(xt @ Wo + h @ Uo + bo)))
        c = f * c + i * g
        h = o * np.tanh(c)

    y = (h @ dense_kernel + dense_bias)[0]
    return float(y)


class NumpyForecaster:
    def __init__(self, models_dir: Path):
        self.models_dir = models_dir
        self.meta = load_json(models_dir / "model_metadata.json") or {}
        self.scaler = load_scaler_params(models_dir / "scaler_params.json")
        self.rnn = dict(np.load(models_dir / "rnn_model_weights.npz"))
        self.lstm = dict(np.load(models_dir / "lstm_model_weights.npz"))

        self.feature_columns = self.meta.get("feature_columns", self.scaler.get("feature_columns"))
        self.target_index = int(self.meta.get("target_index", self.scaler.get("target_index", 0)))
        self.lookback_hours = int(self.meta.get("lookback_hours", self.scaler.get("lookback_hours", 24)))
        self.target_column = self.meta.get("target_column", self.scaler.get("target_column", "T (degC)"))
        self.min_ = np.array(self.scaler["min_"], dtype=np.float32)
        self.scale_ = np.array(self.scaler["scale_"], dtype=np.float32)

    def predict_from_window(self, window_rows: list[dict[str, float]] | np.ndarray):
        if isinstance(window_rows, np.ndarray):
            x = window_rows.astype(np.float32)
        else:
            x = np.array([[float(row[c]) for c in self.feature_columns] for row in window_rows], dtype=np.float32)

        if x.shape != (self.lookback_hours, len(self.feature_columns)):
            raise ValueError(f"Expected shape {(self.lookback_hours, len(self.feature_columns))}, got {x.shape}")

        x_scaled = scale_minmax(x, self.min_, self.scale_).astype(np.float32)
        rnn_scaled = rnn_forward(x_scaled, self.rnn)
        lstm_scaled = lstm_forward(x_scaled, self.lstm)

        rnn_c = inverse_target_from_scaled(np.array([rnn_scaled], dtype=np.float32), self.min_, self.scale_, self.target_index)[0]
        lstm_c = inverse_target_from_scaled(np.array([lstm_scaled], dtype=np.float32), self.min_, self.scale_, self.target_index)[0]

        # last observed target value from input window (unscaled)
        last_observed = float(x[-1, self.target_index])
        return {
            "rnn_celsius": float(rnn_c),
            "lstm_celsius": float(lstm_c),
            "last_observed_celsius": last_observed,
            "lookback_hours": self.lookback_hours,
            "features": self.feature_columns,
        }
