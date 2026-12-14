import json
from pathlib import Path

import joblib
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

meta = json.loads((MODELS / "model_metadata.json").read_text(encoding="utf-8"))
scaler = joblib.load(MODELS / "scaler.pkl")

scaler_out = {
    "feature_columns": meta["feature_columns"],
    "target_index": meta["target_index"],
    "lookback_hours": meta.get("lookback_hours", 24),
    "target_column": meta.get("target_column", "T (degC)"),
    "min_": np.array(scaler.min_).tolist(),
    "scale_": np.array(scaler.scale_).tolist(),
    "data_min_": np.array(scaler.data_min_).tolist(),
    "data_max_": np.array(scaler.data_max_).tolist(),
}
(MODELS / "scaler_params.json").write_text(json.dumps(scaler_out, indent=2), encoding="utf-8")
print("saved scaler_params.json")

# RNN
m = tf.keras.models.load_model(MODELS / "rnn_model.keras", compile=False)
rnn = m.layers[0]
dense = m.layers[2]
np.savez(
    MODELS / "rnn_model_weights.npz",
    rnn_kernel=rnn.cell.kernel.numpy(),
    rnn_recurrent_kernel=rnn.cell.recurrent_kernel.numpy(),
    rnn_bias=rnn.cell.bias.numpy(),
    dense_kernel=dense.kernel.numpy(),
    dense_bias=dense.bias.numpy(),
)
print("saved rnn_model_weights.npz")

# LSTM
m = tf.keras.models.load_model(MODELS / "lstm_model.keras", compile=False)
lstm = m.layers[0]
dense = m.layers[2]
np.savez(
    MODELS / "lstm_model_weights.npz",
    lstm_kernel=lstm.cell.kernel.numpy(),
    lstm_recurrent_kernel=lstm.cell.recurrent_kernel.numpy(),
    lstm_bias=lstm.cell.bias.numpy(),
    dense_kernel=dense.kernel.numpy(),
    dense_bias=dense.bias.numpy(),
)
print("saved lstm_model_weights.npz")
