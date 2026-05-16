"""Coordinator for the vertical federated logistic regression demo."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from metrics import accuracy, binary_cross_entropy, sigmoid
from party_a import PartyA
from party_b import PartyB


@dataclass
class EpochRecord:
    epoch: int
    train_loss: float
    train_acc: float
    test_loss: float
    test_acc: float


class VFLCoordinator:
    """Coordinate a two-party vertical federated logistic regression workflow."""

    def __init__(self, party_a: PartyA, party_b: PartyB):
        self.party_a = party_a
        self.party_b = party_b
        self.history: list[EpochRecord] = []

    def predict_probability(self, x_a: np.ndarray, x_b: np.ndarray) -> np.ndarray:
        """Combine local logits and return global prediction probabilities."""
        z_a = self.party_a.local_logit(x_a)
        z_b = self.party_b.local_logit(x_b)
        return sigmoid(z_a + z_b + self.party_a.bias)

    def train_one_epoch(self, x_a: np.ndarray, x_b: np.ndarray, y: np.ndarray) -> None:
        """Run one full-batch training epoch."""
        probability = self.predict_probability(x_a, x_b)
        residual = self.party_a.compute_residual(probability, y)

        self.party_a.update(x_a, residual)
        self.party_b.update(x_b, residual)

    def evaluate(self, x_a: np.ndarray, x_b: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        """Evaluate the current joint model."""
        probability = self.predict_probability(x_a, x_b)
        return binary_cross_entropy(y, probability), accuracy(y, probability)

    def fit(
        self,
        x_a_train: np.ndarray,
        x_b_train: np.ndarray,
        y_train: np.ndarray,
        x_a_test: np.ndarray,
        x_b_test: np.ndarray,
        y_test: np.ndarray,
        epochs: int,
        log_interval: int = 10,
    ) -> list[EpochRecord]:
        """Train the VFL model and collect evaluation history."""
        for epoch in range(1, epochs + 1):
            self.train_one_epoch(x_a_train, x_b_train, y_train)

            train_loss, train_acc = self.evaluate(x_a_train, x_b_train, y_train)
            test_loss, test_acc = self.evaluate(x_a_test, x_b_test, y_test)
            record = EpochRecord(epoch, train_loss, train_acc, test_loss, test_acc)
            self.history.append(record)

            if epoch == 1 or epoch % log_interval == 0 or epoch == epochs:
                print(
                    f"Epoch {epoch:03d} | "
                    f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f} | "
                    f"test_loss={test_loss:.4f}, test_acc={test_acc:.4f}"
                )

        return self.history
