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
    "min_": np.array(scaler.min_).tolist(),
    "scale_": np.array(scaler.scale_).tolist(),
    "data_min_": np.array(scaler.data_min_).tolist(),
    "data_max_": np.array(scaler.data_max_).tolist(),
}
(MODELS / "scaler_params.json").write_text(json.dumps(scaler_out, indent=2), encoding="utf-8")
print("saved scaler_params.json")


def export_rnn():
    m = tf.keras.models.load_model(MODELS / "rnn_model.keras", compile=False)
    rnn = m.layers[0]
    dense = m.layers[2]
    np.savez(
        MODELS / "rnn_model_weights.npz",
        rnn_kernel=rnn.kernel.numpy(),
        rnn_recurrent_kernel=rnn.recurrent_kernel.numpy(),
        rnn_bias=rnn.bias.numpy(),
        dense_kernel=dense.kernel.numpy(),
        dense_bias=dense.bias.numpy(),
    )
    print("saved rnn_model_weights.npz")


def export_lstm():
    m = tf.keras.models.load_model(MODELS / "lstm_model.keras", compile=False)
    lstm = m.layers[0]
    dense = m.layers[2]
    np.savez(
        MODELS / "lstm_model_weights.npz",
        lstm_kernel=lstm.kernel.numpy(),
        lstm_recurrent_kernel=lstm.recurrent_kernel.numpy(),
        lstm_bias=lstm.bias.numpy(),
        dense_kernel=dense.kernel.numpy(),
        dense_bias=dense.bias.numpy(),
    )
    print("saved lstm_model_weights.npz")


if __name__ == "__main__":
    export_rnn()
    export_lstm()
