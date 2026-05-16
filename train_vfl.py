"""Run the vertical federated logistic regression teaching demo."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

import config
from coordinator import VFLCoordinator
from data_split import build_vertical_dataset
from party_a import PartyA
from party_b import PartyB


def save_history(history) -> None:
    """Save training history to a CSV file."""
    Path(config.RESULT_DIR).mkdir(exist_ok=True)
    with open(config.HISTORY_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_acc", "test_loss", "test_acc"])
        for record in history:
            writer.writerow([
                record.epoch,
                f"{record.train_loss:.6f}",
                f"{record.train_acc:.6f}",
                f"{record.test_loss:.6f}",
                f"{record.test_acc:.6f}",
            ])


def plot_history(history) -> None:
    """Plot train and test loss curves."""
    epochs = [record.epoch for record in history]
    train_loss = [record.train_loss for record in history]
    test_loss = [record.test_loss for record in history]

    Path(config.RESULT_DIR).mkdir(exist_ok=True)
    plt.figure(figsize=(7, 4))
    plt.plot(epochs, train_loss, label="train loss")
    plt.plot(epochs, test_loss, label="test loss")
    plt.xlabel("Epoch")
    plt.ylabel("Binary Cross-Entropy")
    plt.title("Vertical FL Logistic Regression Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(config.LOSS_FIGURE, dpi=150)
    plt.close()


def run_single_party_baseline(dataset) -> None:
    """Train a simple baseline using only Party A's local features."""
    model = LogisticRegression(max_iter=500, random_state=config.RANDOM_STATE)
    model.fit(dataset.x_a_train, dataset.y_train)
    pred = model.predict(dataset.x_a_test)
    acc = accuracy_score(dataset.y_test, pred)
    print(f"Party-A-only baseline test_acc={acc:.4f}")


def main() -> None:
    dataset = build_vertical_dataset()

    print("Dataset created.")
    print(f"Party A train features: {dataset.x_a_train.shape}")
    print(f"Party B train features: {dataset.x_b_train.shape}")
    run_single_party_baseline(dataset)

    party_a = PartyA(
        num_features=dataset.x_a_train.shape[1],
        learning_rate=config.LEARNING_RATE,
        l2_reg=config.L2_REG,
        seed=config.RANDOM_STATE,
    )
    party_b = PartyB(
        num_features=dataset.x_b_train.shape[1],
        learning_rate=config.LEARNING_RATE,
        l2_reg=config.L2_REG,
        seed=config.RANDOM_STATE + 1,
    )
    coordinator = VFLCoordinator(party_a, party_b)

    print("\nStart vertical federated training...")
    history = coordinator.fit(
        dataset.x_a_train,
        dataset.x_b_train,
        dataset.y_train,
        dataset.x_a_test,
        dataset.x_b_test,
        dataset.y_test,
        epochs=config.EPOCHS,
        log_interval=config.LOG_INTERVAL,
    )

    save_history(history)
    plot_history(history)
    print(f"\nTraining history saved to: {config.HISTORY_FILE}")
    print(f"Loss curve saved to: {config.LOSS_FIGURE}")


if __name__ == "__main__":
    main()
