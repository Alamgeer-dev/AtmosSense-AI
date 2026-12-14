"""
Model building utilities for AtmosSense AI.

Both models are intentionally simple, comparable, and trained from scratch.
"""

from __future__ import annotations

import random
from typing import Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks

from . import config


def set_global_seed(seed: int = config.RANDOM_SEED) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_rnn_model(
    input_shape: Tuple[int, int],
    units: int = config.RNN_UNITS,
    dropout: float = config.DROPOUT,
    learning_rate: float = config.LEARNING_RATE,
) -> tf.keras.Model:
    """
    Build a basic RNN model.

    Architecture:
    - SimpleRNN layer (returns final hidden state)
    - Dropout for regularization
    - Dense output layer (1 unit, linear) for temperature regression
    """
    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.SimpleRNN(units, activation="tanh"),
            layers.Dropout(dropout),
            layers.Dense(1),
        ],
        name="Basic_RNN",
    )
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model


def build_lstm_model(
    input_shape: Tuple[int, int],
    units: int = config.LSTM_UNITS,
    dropout: float = config.DROPOUT,
    learning_rate: float = config.LEARNING_RATE,
) -> tf.keras.Model:
    """
    Build an LSTM model.

    Architecture:
    - LSTM layer (returns final hidden state)
    - Dropout for regularization
    - Dense output layer (1 unit, linear) for temperature regression
    """
    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.LSTM(units, activation="tanh"),
            layers.Dropout(dropout),
            layers.Dense(1),
        ],
        name="LSTM_Model",
    )
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model


def get_callbacks(patience: int = config.PATIENCE) -> list:
    """Common training callbacks."""
    return [
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        )
    ]


def count_trainable_params(model: tf.keras.Model) -> int:
    return int(np.sum([np.prod(v.shape) for v in model.trainable_variables]))
