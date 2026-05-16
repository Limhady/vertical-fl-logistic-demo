"""Metrics used by the VFL teaching demo."""

from __future__ import annotations

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid function."""
    x = np.clip(x, -40, 40)
    return 1.0 / (1.0 + np.exp(-x))


def binary_cross_entropy(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute binary cross-entropy loss."""
    eps = 1e-12
    y_prob = np.clip(y_prob, eps, 1.0 - eps)
    loss = -(y_true * np.log(y_prob) + (1.0 - y_true) * np.log(1.0 - y_prob))
    return float(np.mean(loss))


def accuracy(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute binary classification accuracy."""
    y_pred = (y_prob >= 0.5).astype(float)
    return float(np.mean(y_pred == y_true))
