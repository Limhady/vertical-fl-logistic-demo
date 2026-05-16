"""Party A: the label-holding party in the VFL demo."""

from __future__ import annotations

import numpy as np


class PartyA:
    """Party A owns partial features and labels."""

    def __init__(self, num_features: int, learning_rate: float, l2_reg: float, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.weights = rng.normal(loc=0.0, scale=0.01, size=num_features)
        self.bias = 0.0
        self.learning_rate = learning_rate
        self.l2_reg = l2_reg

    def local_logit(self, x_a: np.ndarray) -> np.ndarray:
        """Compute Party A's contribution to the global logit."""
        return x_a @ self.weights

    def compute_residual(self, probability: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute prediction residuals using the labels held by Party A."""
        return probability - y

    def update(self, x_a: np.ndarray, residual: np.ndarray) -> None:
        """Update Party A's local parameters."""
        num_samples = x_a.shape[0]
        grad_w = (x_a.T @ residual) / num_samples + self.l2_reg * self.weights
        grad_b = float(np.mean(residual))

        self.weights -= self.learning_rate * grad_w
        self.bias -= self.learning_rate * grad_b
