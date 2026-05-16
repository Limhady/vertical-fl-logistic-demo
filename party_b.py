"""Party B: the non-label feature-holding party in the VFL demo."""

from __future__ import annotations

import numpy as np


class PartyB:
    """Party B owns another part of the feature columns."""

    def __init__(self, num_features: int, learning_rate: float, l2_reg: float, seed: int = 7):
        rng = np.random.default_rng(seed)
        self.weights = rng.normal(loc=0.0, scale=0.01, size=num_features)
        self.learning_rate = learning_rate
        self.l2_reg = l2_reg

    def local_logit(self, x_b: np.ndarray) -> np.ndarray:
        """Compute Party B's contribution to the global logit."""
        return x_b @ self.weights

    def update(self, x_b: np.ndarray, residual: np.ndarray) -> None:
        """Update Party B's local parameters using residuals from the label side."""
        num_samples = x_b.shape[0]
        grad_w = (x_b.T @ residual) / num_samples + self.l2_reg * self.weights
        self.weights -= self.learning_rate * grad_w
