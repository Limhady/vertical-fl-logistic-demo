"""Dataset creation and vertical feature split utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import config


@dataclass
class VerticalDataset:
    """Container for a vertically split dataset."""

    x_a_train: np.ndarray
    x_b_train: np.ndarray
    y_train: np.ndarray
    x_a_test: np.ndarray
    x_b_test: np.ndarray
    y_test: np.ndarray


def build_vertical_dataset() -> VerticalDataset:
    """Create a synthetic binary classification dataset and split features by party."""
    x, y = make_classification(
        n_samples=config.NUM_SAMPLES,
        n_features=config.NUM_FEATURES,
        n_informative=config.NUM_INFORMATIVE,
        n_redundant=2,
        n_classes=2,
        random_state=config.RANDOM_STATE,
    )

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    split_index = config.PARTY_A_FEATURES
    x_a_train = x_train[:, :split_index]
    x_b_train = x_train[:, split_index:]
    x_a_test = x_test[:, :split_index]
    x_b_test = x_test[:, split_index:]

    return VerticalDataset(
        x_a_train=x_a_train,
        x_b_train=x_b_train,
        y_train=y_train.astype(float),
        x_a_test=x_a_test,
        x_b_test=x_b_test,
        y_test=y_test.astype(float),
    )
