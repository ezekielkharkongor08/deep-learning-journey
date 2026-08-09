from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import csv
import json
import numpy as np
import torch
import torch.nn as nn

try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

class TrainingHistory:
    """
    Stores and retrieves per-epoch training/validation metrics.

    Usage
    -----
    history = TrainingHistory()
    history.update(epoch=1, train_loss=0.5, val_loss=0.4, val_acc=0.82)
    history.print_last()
    history.to_csv("run.csv")
    """

    def __init__(self):
        self._data: Dict[str, List] = defaultdict(list)
        self._epochs: List[int] = []

    def update(self, epoch: int, **metrics) -> None:
        """Record metrics for one epoch."""
        self._epochs.append(epoch)

        for metric_name, metric_value in metrics.items():
            self._data[metric_name].append(float(metric_value))

    def get(self, key: str) -> List[float]:
        """Return the history list for a given metric key."""
        return self._data[key]

    @property
    def epochs(self) -> List[int]:
        return self._epochs

    @property
    def keys(self) -> List[str]:
        return list(self._data.keys())

    def print_last(self) -> None:
        """Print the most recent epoch's metrics."""
        if not self._epochs:
            print("No history recorded yet.")
            return

        latest_epoch = self._epochs[-1]

        output_parts = [f"Epoch {latest_epoch:>4d}"]

        for metric_name, metric_values in self._data.items():
            output_parts.append(
                f"{metric_name}: {metric_values[-1]:.4f}"
            )

        print("  |  ".join(output_parts))

    def best_epoch(self, metric: str, mode: str = "min") -> Tuple[int, float]:
        """
        Return (epoch, value) for the best recorded value of a metric.

        Parameters
        ----------
        metric : key name (e.g., 'val_loss')
        mode   : 'min' or 'max'
        """
        metric_values = self._data[metric]

        if not metric_values:
            raise ValueError(f"No data for metric '{metric}'")

        if mode == "min":
            best_index = np.argmin(metric_values)
        else:
            best_index = np.argmax(metric_values)

        best_epoch = self._epochs[best_index]
        best_value = metric_values[best_index]

        return best_epoch, best_value

    def to_dict(self) -> Dict[str, Any]:
        history_dict = {"epoch": self._epochs}
        history_dict.update(dict(self._data))

        return history_dict

    def to_csv(self, path: Union[str, Path]) -> None:
        """Save history to CSV."""
        history_dict = self.to_dict()
        column_names = list(history_dict.keys())

        path = Path(path)

        with open(path, "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=column_names)
            writer.writeheader()

            for epoch_index in range(len(self._epochs)):
                row = {
                    column_name: history_dict[column_name][epoch_index]
                    for column_name in column_names
                }

                writer.writerow(row)

        print(f"[History] Saved to {path}")

    def to_json(self, path: Union[str, Path]) -> None:
        """Save history to JSON."""
        path = Path(path)

        with open(path, "w") as file:
            json.dump(self.to_dict(), file, indent=2)

        print(f"[History] Saved to {path}")


# ──────────────────────────────────────────────────────────────────────────────


class Checkpointer:
    """
    Save and load model checkpoints, keeping only the best N.

    Usage
    -----
    ckpt = Checkpointer("checkpoints/", monitor="val_loss", mode="min")
    ckpt.save(model, optimizer, epoch=5, score=0.34)
    model, optimizer, meta = ckpt.load_best(model, optimizer)
    """

    def __init__(
        self,
        save_dir: Union[str, Path],
        monitor: str = "val_loss",
        mode: str = "min",
        keep_top_k: int = 3,
    ):
        self.save_dir = Path(save_dir)
        self.monitor = monitor
        self.mode = mode
        self.keep_top_k = keep_top_k

        self.save_dir.mkdir(parents=True, exist_ok=True)

        # Stores checkpoint metadata:
        # {path, score, epoch}
        self._records: List[Dict] = []

    def save(
        self,
        model: "nn.Module",
        optimizer: Optional[Any] = None,
        epoch: int = 0,
        score: float = 0.0,
        extra: Optional[Dict] = None,
    ) -> Path:
        """Save a checkpoint and prune old ones beyond keep_top_k."""
        if not _TORCH_AVAILABLE:
            raise RuntimeError("PyTorch required.")

        checkpoint_path = (
            self.save_dir
            / f"ckpt_epoch{epoch:04d}_{self.monitor}{score:.4f}.pt"
        )

        checkpoint_payload: Dict[str, Any] = {
            "epoch": epoch,
            "score": score,
            "monitor": self.monitor,
            "model": model.state_dict(),
        }

        if optimizer is not None:
            checkpoint_payload["optimizer"] = optimizer.state_dict()

        if extra:
            checkpoint_payload.update(extra)

        torch.save(checkpoint_payload, checkpoint_path)

        self._records.append(
            {
                "path": checkpoint_path,
                "score": score,
                "epoch": epoch,
            }
        )

        self._prune()

        print(f"[Ckpt] Saved → {checkpoint_path.name}")

        return checkpoint_path

    def _prune(self) -> None:
        """Remove lowest-ranking checkpoints beyond keep_top_k."""
        sort_descending = self.mode == "max"

        self._records.sort(
            key=lambda record: record["score"],
            reverse=sort_descending,
        )

        while len(self._records) > self.keep_top_k:
            worst_checkpoint = self._records.pop()

            try:
                worst_checkpoint["path"].unlink()

                print(
                    f"[Ckpt] Removed old checkpoint: "
                    f"{worst_checkpoint['path'].name}"
                )

            except FileNotFoundError:
                pass

    def best_path(self) -> Optional[Path]:
        """Return the path of the current best checkpoint."""
        if not self._records:
            return None

        sort_descending = self.mode == "max"

        self._records.sort(
            key=lambda record: record["score"],
            reverse=sort_descending,
        )

        return self._records[0]["path"]

    def load_best(
        self,
        model: "nn.Module",
        optimizer: Optional[Any] = None,
    ) -> Tuple["nn.Module", Optional[Any], Dict]:
        """Load the best checkpoint into model (and optionally optimizer)."""
        checkpoint_path = self.best_path()

        if checkpoint_path is None:
            raise FileNotFoundError("No checkpoints saved yet.")

        checkpoint_payload = torch.load(
            checkpoint_path,
            map_location="cpu",
        )

        model.load_state_dict(checkpoint_payload["model"])

        if optimizer is not None and "optimizer" in checkpoint_payload:
            optimizer.load_state_dict(
                checkpoint_payload["optimizer"]
            )

        metadata = {
            key: value
            for key, value in checkpoint_payload.items()
            if key not in ("model", "optimizer")
        }

        print(
            f"[Ckpt] Loaded best checkpoint: "
            f"{checkpoint_path.name}"
        )

        return model, optimizer, metadata

    @staticmethod
    def load(
        path: Union[str, Path],
        model: "nn.Module",
        optimizer: Optional[Any] = None,
    ) -> Tuple["nn.Module", Optional[Any], Dict]:
        """Load a specific checkpoint file."""
        checkpoint_payload = torch.load(
            path,
            map_location="cpu",
        )

        model.load_state_dict(checkpoint_payload["model"])

        if optimizer is not None and "optimizer" in checkpoint_payload:
            optimizer.load_state_dict(
                checkpoint_payload["optimizer"]
            )

        metadata = {
            key: value
            for key, value in checkpoint_payload.items()
            if key not in ("model", "optimizer")
        }

        return model, optimizer, metadata


# ──────────────────────────────────────────────────────────────────────────────


class EarlyStopping:
    """
    Stop training when a monitored metric stops improving.

    Usage
    -----
    es = EarlyStopping(patience=10, min_delta=1e-4)
    """

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = "min",
    ):
        """
        Parameters
        ----------
        patience  : epochs to wait after last improvement
        min_delta : minimum change to qualify as improvement
        mode      : 'min' (lower is better) or 'max' (higher is better)
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode

        self.best: Optional[float] = None
        self.counter = 0
        self.triggered = False

    def step(self, value: float) -> bool:
        """
        Update state with a new metric value.

        Returns
        -------
        True if early stopping should trigger, False otherwise.
        """
        if self.best is None:
            self.best = value
            return False

        if self.mode == "min":
            improved = value < (self.best - self.min_delta)
        else:
            improved = value > (self.best + self.min_delta)

        if improved:
            self.best = value
            self.counter = 0
        else:
            self.counter += 1

            if self.counter >= self.patience:
                self.triggered = True
                return True

        return False

    def reset(self) -> None:
        """Reset counter and best value."""
        self.best = None
        self.counter = 0
        self.triggered = False

    @property
    def status(self) -> str:
        return (
            f"EarlyStopping | "
            f"best={self.best:.4f} | "
            f"counter={self.counter}/{self.patience}"
        )


# ──────────────────────────────────────────────────────────────────────────────


class AverageMeter:
    """
    Track a running average of a scalar (e.g., batch loss).

    Usage
    -----
    loss_meter = AverageMeter("loss")
    """

    def __init__(self, name: str = ""):
        self.name = name
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = val

        self.sum += val * n
        self.count += n

        self.avg = self.sum / self.count

    def __str__(self) -> str:
        return (
            f"{self.name}: "
            f"{self.avg:.4f} "
            f"(last={self.val:.4f}, n={self.count})"
        )