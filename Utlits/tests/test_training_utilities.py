from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from training_utilities import (
    TrainingHistory,
    Checkpointer,
    EarlyStopping,
    AverageMeter,
)


def test_training_history():
    print("\n" + "=" * 60)
    print("Testing TrainingHistory")
    print("=" * 60)

    history = TrainingHistory()

    history.update(
        epoch=1,
        train_loss=0.80,
        val_loss=0.70,
        val_acc=0.75,
    )

    history.update(
        epoch=2,
        train_loss=0.60,
        val_loss=0.50,
        val_acc=0.85,
    )

    history.print_last()

    print("Epochs:", history.epochs)
    print("Keys:", history.keys)
    print("Train Loss:", history.get("train_loss"))

    best_epoch, best_value = history.best_epoch(
        metric="val_loss",
        mode="min",
    )

    print(
        f"Best val_loss -> Epoch {best_epoch}, "
        f"Value {best_value:.4f}"
    )

    history.to_csv("history_test.csv")
    history.to_json("history_test.json")


def test_average_meter():
    print("\n" + "=" * 60)
    print("Testing AverageMeter")
    print("=" * 60)

    loss_meter = AverageMeter("Loss")

    loss_meter.update(0.5, n=32)
    loss_meter.update(0.4, n=32)
    loss_meter.update(0.3, n=32)

    print(loss_meter)

    print("Current Value:", loss_meter.val)
    print("Average:", loss_meter.avg)
    print("Count:", loss_meter.count)


def test_early_stopping():
    print("\n" + "=" * 60)
    print("Testing EarlyStopping")
    print("=" * 60)

    early_stopping = EarlyStopping(
        patience=3,
        min_delta=0.001,
        mode="min",
    )

    validation_losses = [
        0.80,
        0.70,
        0.60,
        0.60,
        0.61,
        0.62,
        0.63,
    ]

    for epoch, loss in enumerate(validation_losses, start=1):
        should_stop = early_stopping.step(loss)

        print(
            f"Epoch {epoch:02d} | "
            f"Loss={loss:.4f} | "
            f"Counter={early_stopping.counter}"
        )

        if should_stop:
            print("Early stopping triggered.")
            break

    print(early_stopping.status)


def test_checkpointer():
    print("\n" + "=" * 60)
    print("Testing Checkpointer")
    print("=" * 60)

    model = nn.Linear(10, 2)

    optimizer = optim.Adam(
        model.parameters(),
        lr=1e-3,
    )

    checkpoint_dir = Path("test_checkpoints")

    checkpointer = Checkpointer(
        save_dir=checkpoint_dir,
        monitor="val_loss",
        mode="min",
        keep_top_k=2,
    )

    scores = [0.50, 0.40, 0.35, 0.45]

    for epoch, score in enumerate(scores, start=1):
        checkpointer.save(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            score=score,
        )

    best_path = checkpointer.best_path()

    print("Best Checkpoint:")
    print(best_path)

    model, optimizer, metadata = checkpointer.load_best(
        model=model,
        optimizer=optimizer,
    )

    print("Loaded Metadata:")
    print(metadata)


def main():
    test_training_history()
    test_average_meter()
    test_early_stopping()
    test_checkpointer()

    print("\nAll tests completed successfully.")


if __name__ == "__main__":
    main()