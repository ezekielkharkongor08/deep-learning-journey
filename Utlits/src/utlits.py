"""
dl_utils.py — Deep Learning Research Utility Library
======================================================
A single-file toolkit covering:
  • Hardware / GPU monitoring
  • Reproducibility
  • Dataset analysis
  • Model inspection  (params, FLOPs, memory)
  • Training utilities (history, checkpoints, early stopping)
  • Metrics           (classification, segmentation, reconstruction)
  • Visualization     (curves, confusion matrices, feature maps,
                       attention maps, embeddings, reconstructions)
  • Profiling & benchmarking
  • Experiment comparison & reporting
  • CSV / JSON / Excel export

Requirements (install as needed):
    pip install torch torchvision numpy matplotlib seaborn
                scikit-learn pandas openpyxl psutil

Author : Your Name
License: MIT
"""

# ──────────────────────────────────────────────────────────────────────────────
# Imports
# ──────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import csv
import json
import math
import os
import platform
import random
import sys
import time
import warnings
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# Optional heavy deps — imported lazily where needed
try:
    import torch
    import torch.nn as nn
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False
    warnings.warn("PyTorch not found. GPU / model utilities will be unavailable.")

try:
    import matplotlib
    matplotlib.use("Agg")          # non-interactive backend safe for servers
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    _MPL_AVAILABLE = True
except ImportError:
    _MPL_AVAILABLE = False
    warnings.warn("Matplotlib not found. Visualization utilities will be unavailable.")

try:
    import seaborn as sns
    _SNS_AVAILABLE = True
except ImportError:
    _SNS_AVAILABLE = False

try:
    from sklearn.manifold import TSNE
    from sklearn.decomposition import PCA
    _SKL_AVAILABLE = True
except ImportError:
    _SKL_AVAILABLE = False

try:
    import pandas as pd
    _PANDAS_AVAILABLE = True
except ImportError:
    _PANDAS_AVAILABLE = False

try:
    import psutil
    _PSUTIL_AVAILABLE = True
except ImportError:
    _PSUTIL_AVAILABLE = False


# ══════════════════════════════════════════════════════════════════════════════
# 1. HARDWARE / GPU MONITORING
# ══════════════════════════════════════════════════════════════════════════════

def get_hardware_info() -> Dict[str, Any]:
    """
    Return a snapshot of the current hardware environment.

    Returns
    -------
    dict with keys: platform, cpu_count, ram_gb, gpus (list of dicts)
    """
    info: Dict[str, Any] = {
        "platform": platform.platform(),
        "python":   sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "ram_gb":   None,
        "gpus":     [],
    }

    if _PSUTIL_AVAILABLE:
        vm = psutil.virtual_memory()
        info["ram_gb"] = round(vm.total / 1e9, 2)

    if _TORCH_AVAILABLE and torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            info["gpus"].append({
                "index":       i,
                "name":        props.name,
                "vram_gb":     round(props.total_memory / 1e9, 2),
                "sm_count":    props.multi_processor_count,
                "cuda_cap":    f"{props.major}.{props.minor}",
            })
    return info


def print_hardware_info() -> None:
    """Pretty-print hardware info to stdout."""
    info = get_hardware_info()
    print("=" * 50)
    print("  Hardware Summary")
    print("=" * 50)
    print(f"  Platform : {info['platform']}")
    print(f"  Python   : {info['python']}")
    print(f"  CPUs     : {info['cpu_count']}")
    if info["ram_gb"]:
        print(f"  RAM      : {info['ram_gb']} GB")
    if info["gpus"]:
        for g in info["gpus"]:
            print(f"  GPU [{g['index']}]  : {g['name']}  "
                  f"({g['vram_gb']} GB VRAM, CUDA {g['cuda_cap']})")
    else:
        print("  GPU      : None detected")
    print("=" * 50)


def get_gpu_memory_usage() -> List[Dict[str, float]]:
    """
    Return allocated / reserved GPU memory for each device.

    Returns
    -------
    List of dicts with keys: device, allocated_gb, reserved_gb
    """
    if not (_TORCH_AVAILABLE and torch.cuda.is_available()):
        return []
    results = []
    for i in range(torch.cuda.device_count()):
        results.append({
            "device":       i,
            "allocated_gb": round(torch.cuda.memory_allocated(i) / 1e9, 3),
            "reserved_gb":  round(torch.cuda.memory_reserved(i) / 1e9, 3),
        })
    return results


def print_gpu_memory() -> None:
    """Print a one-line GPU memory summary to stdout."""
    stats = get_gpu_memory_usage()
    if not stats:
        print("No CUDA devices.")
        return
    for s in stats:
        print(f"GPU {s['device']} | "
              f"Allocated: {s['allocated_gb']:.3f} GB | "
              f"Reserved:  {s['reserved_gb']:.3f} GB")


# ══════════════════════════════════════════════════════════════════════════════
# 2. REPRODUCIBILITY
# ══════════════════════════════════════════════════════════════════════════════

def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """
    Set all random seeds for reproducibility.

    Parameters
    ----------
    seed        : integer seed value
    deterministic: if True, enables CUDA deterministic algorithms (may slow
                   training on some ops)
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    if _TORCH_AVAILABLE:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    print(f"[Seed] All seeds set to {seed}  (deterministic={deterministic})")


def get_reproducibility_state() -> Dict[str, Any]:
    """
    Capture the current random-state snapshot (for debugging).

    Returns
    -------
    dict containing numpy, torch (if available), and python random states
    """
    state: Dict[str, Any] = {
        "numpy":  np.random.get_state(),
        "python": random.getstate(),
    }
    if _TORCH_AVAILABLE:
        state["torch"] = torch.get_rng_state()
        if torch.cuda.is_available():
            state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_reproducibility_state(state: Dict[str, Any]) -> None:
    """Restore a previously captured random-state snapshot."""
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if _TORCH_AVAILABLE and "torch" in state:
        torch.set_rng_state(state["torch"])
        if torch.cuda.is_available() and "torch_cuda" in state:
            torch.cuda.set_rng_state_all(state["torch_cuda"])


# ══════════════════════════════════════════════════════════════════════════════
# 3. DATASET ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def analyze_dataset_labels(
    labels: Sequence[int],
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Compute label distribution statistics for a classification dataset.

    Parameters
    ----------
    labels      : flat list / array of integer class indices
    class_names : optional list of string names aligned with class indices

    Returns
    -------
    dict with keys: n_samples, n_classes, counts, frequencies, imbalance_ratio
    """
    labels = np.asarray(labels, dtype=int)
    classes, counts = np.unique(labels, return_counts=True)
    freq = counts / counts.sum()
    imbalance = counts.max() / counts.max() if counts.max() == 0 else counts.max() / counts.min()

    result = {
        "n_samples":       int(labels.size),
        "n_classes":       int(len(classes)),
        "counts":          {int(c): int(n) for c, n in zip(classes, counts)},
        "frequencies":     {int(c): float(f) for c, f in zip(classes, freq)},
        "imbalance_ratio": float(imbalance),
    }
    if class_names:
        result["class_names"] = {int(c): class_names[c] for c in classes if c < len(class_names)}
    return result


def print_dataset_analysis(
    labels: Sequence[int],
    class_names: Optional[List[str]] = None,
) -> None:
    """Pretty-print dataset label analysis."""
    info = analyze_dataset_labels(labels, class_names)
    print(f"\n{'─'*50}")
    print(f"  Dataset Analysis  ({info['n_samples']} samples, {info['n_classes']} classes)")
    print(f"{'─'*50}")
    names = info.get("class_names", {})
    for cls, cnt in info["counts"].items():
        name = names.get(cls, f"Class {cls}")
        pct  = info["frequencies"][cls] * 100
        bar  = "█" * int(pct / 2)
        print(f"  {name:>20s} | {cnt:>6d} | {pct:5.1f}%  {bar}")
    print(f"  Imbalance ratio: {info['imbalance_ratio']:.2f}x")
    print(f"{'─'*50}\n")


def compute_dataset_statistics(
    data: np.ndarray,
    axis: Optional[Tuple[int, ...]] = None,
) -> Dict[str, np.ndarray]:
    """
    Compute per-channel mean, std, min, max of a dataset array.

    Parameters
    ----------
    data : numpy array of shape (N, C, H, W) or (N, D)
    axis : axes to reduce over (default: all spatial/sample axes)

    Returns
    -------
    dict with keys: mean, std, min, max  (per-channel if C > 1)
    """
    if axis is None:
        # Reduce over all axes except channel (axis=1) if 4-D
        axis = (0, 2, 3) if data.ndim == 4 else tuple(range(data.ndim - 1))
    return {
        "mean": data.mean(axis=axis),
        "std":  data.std(axis=axis),
        "min":  data.min(axis=axis),
        "max":  data.max(axis=axis),
    }


# ══════════════════════════════════════════════════════════════════════════════
# 4. MODEL INSPECTION
# ══════════════════════════════════════════════════════════════════════════════

def count_parameters(model: "nn.Module") -> Dict[str, int]:
    """
    Count trainable and total parameters in a PyTorch model.

    Returns
    -------
    dict with keys: total, trainable, non_trainable
    """
    total       = sum(p.numel() for p in model.parameters())
    trainable   = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total":         total,
        "trainable":     trainable,
        "non_trainable": total - trainable,
    }


def print_model_summary(
    model: "nn.Module",
    input_size: Optional[Tuple[int, ...]] = None,
) -> None:
    """
    Print a concise model summary (layer names, shapes, param counts).

    Parameters
    ----------
    model      : PyTorch nn.Module
    input_size : optional tuple (C, H, W) — if given, forward shapes are shown
    """
    if not _TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required for model inspection.")

    param_info = count_parameters(model)
    print(f"\n{'═'*65}")
    print(f"  Model: {model.__class__.__name__}")
    print(f"{'─'*65}")
    print(f"  {'Layer':<35} {'Type':<20} {'Params':>8}")
    print(f"{'─'*65}")

    for name, module in model.named_modules():
        if name == "":
            continue
        # Only leaf modules (no children)
        if list(module.children()):
            continue
        n_params = sum(p.numel() for p in module.parameters(recurse=False))
        print(f"  {name:<35} {module.__class__.__name__:<20} {n_params:>8,}")

    print(f"{'─'*65}")
    print(f"  Total parameters   : {param_info['total']:>15,}")
    print(f"  Trainable          : {param_info['trainable']:>15,}")
    print(f"  Non-trainable      : {param_info['non_trainable']:>15,}")
    print(f"{'═'*65}\n")


def estimate_model_memory_mb(model: "nn.Module", dtype_bytes: int = 4) -> float:
    """
    Estimate model weight memory in MB.

    Parameters
    ----------
    dtype_bytes : bytes per parameter (4 = float32, 2 = float16)

    Returns
    -------
    float : estimated memory in MB
    """
    total_params = count_parameters(model)["total"]
    return total_params * dtype_bytes / (1024 ** 2)


def estimate_flops(
    model: "nn.Module",
    input_tensor: "torch.Tensor",
) -> int:
    """
    Estimate FLOPs for a forward pass using hook-based counting.

    Supports: Conv2d, Linear, BatchNorm2d.
    Returns approximate FLOPs as an integer.
    """
    if not _TORCH_AVAILABLE:
        raise RuntimeError("PyTorch required.")

    flops_counter: Dict[str, int] = {"total": 0}
    hooks = []

    def _conv2d_hook(module: nn.Conv2d, inp, out):
        # FLOPs = 2 * C_in * kH * kW * C_out * H_out * W_out
        n, c_out, h_out, w_out = out.shape
        kH, kW = module.kernel_size if isinstance(module.kernel_size, tuple) \
                  else (module.kernel_size, module.kernel_size)
        c_in = module.in_channels // module.groups
        flops_counter["total"] += int(2 * c_in * kH * kW * c_out * h_out * w_out * n)

    def _linear_hook(module: nn.Linear, inp, out):
        n = inp[0].shape[0]
        flops_counter["total"] += int(2 * module.in_features * module.out_features * n)

    def _bn_hook(module: nn.BatchNorm2d, inp, out):
        flops_counter["total"] += int(2 * out.numel())

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(_conv2d_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(_linear_hook))
        elif isinstance(m, nn.BatchNorm2d):
            hooks.append(m.register_forward_hook(_bn_hook))

    model.eval()
    with torch.no_grad():
        model(input_tensor)

    for h in hooks:
        h.remove()

    return flops_counter["total"]


def get_layer_output_shapes(
    model: "nn.Module",
    input_tensor: "torch.Tensor",
) -> Dict[str, Tuple]:
    """
    Run one forward pass and record each layer's output shape.

    Returns
    -------
    dict mapping layer name -> output shape tuple
    """
    if not _TORCH_AVAILABLE:
        raise RuntimeError("PyTorch required.")

    shapes: Dict[str, Tuple] = {}
    hooks  = []

    def make_hook(name: str):
        def hook(module, inp, out):
            if isinstance(out, torch.Tensor):
                shapes[name] = tuple(out.shape)
        return hook

    for name, module in model.named_modules():
        if name:
            hooks.append(module.register_forward_hook(make_hook(name)))

    model.eval()
    with torch.no_grad():
        model(input_tensor)

    for h in hooks:
        h.remove()

    return shapes


# ══════════════════════════════════════════════════════════════════════════════
# 5. TRAINING UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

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
        for key, val in metrics.items():
            self._data[key].append(float(val))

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
        epoch = self._epochs[-1]
        parts = [f"Epoch {epoch:>4d}"]
        for key, vals in self._data.items():
            parts.append(f"{key}: {vals[-1]:.4f}")
        print("  |  ".join(parts))

    def best_epoch(self, metric: str, mode: str = "min") -> Tuple[int, float]:
        """
        Return (epoch, value) for the best recorded value of a metric.

        Parameters
        ----------
        metric : key name (e.g., 'val_loss')
        mode   : 'min' or 'max'
        """
        vals = self._data[metric]
        if not vals:
            raise ValueError(f"No data for metric '{metric}'")
        idx = np.argmin(vals) if mode == "min" else np.argmax(vals)
        return self._epochs[idx], vals[idx]

    def to_dict(self) -> Dict[str, Any]:
        d = {"epoch": self._epochs}
        d.update(dict(self._data))
        return d

    def to_csv(self, path: Union[str, Path]) -> None:
        """Save history to CSV."""
        d = self.to_dict()
        keys = list(d.keys())
        path = Path(path)
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            for i in range(len(self._epochs)):
                writer.writerow({k: d[k][i] for k in keys})
        print(f"[History] Saved to {path}")

    def to_json(self, path: Union[str, Path]) -> None:
        """Save history to JSON."""
        path = Path(path)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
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
        mode:    str = "min",
        keep_top_k: int = 3,
    ):
        self.save_dir   = Path(save_dir)
        self.monitor    = monitor
        self.mode       = mode
        self.keep_top_k = keep_top_k
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self._records: List[Dict] = []           # list of {path, score, epoch}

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

        fname = self.save_dir / f"ckpt_epoch{epoch:04d}_{self.monitor}{score:.4f}.pt"
        payload: Dict[str, Any] = {
            "epoch":     epoch,
            "score":     score,
            "monitor":   self.monitor,
            "model":     model.state_dict(),
        }
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        if extra:
            payload.update(extra)

        torch.save(payload, fname)
        self._records.append({"path": fname, "score": score, "epoch": epoch})
        self._prune()
        print(f"[Ckpt] Saved → {fname.name}")
        return fname

    def _prune(self) -> None:
        """Remove lowest-ranking checkpoints beyond keep_top_k."""
        reverse = (self.mode == "max")
        self._records.sort(key=lambda r: r["score"], reverse=reverse)
        while len(self._records) > self.keep_top_k:
            old = self._records.pop()        # worst is at the end
            try:
                old["path"].unlink()
                print(f"[Ckpt] Removed old checkpoint: {old['path'].name}")
            except FileNotFoundError:
                pass

    def best_path(self) -> Optional[Path]:
        """Return the path of the current best checkpoint."""
        if not self._records:
            return None
        reverse = (self.mode == "max")
        self._records.sort(key=lambda r: r["score"], reverse=reverse)
        return self._records[0]["path"]

    def load_best(
        self,
        model: "nn.Module",
        optimizer: Optional[Any] = None,
    ) -> Tuple["nn.Module", Optional[Any], Dict]:
        """Load the best checkpoint into model (and optionally optimizer)."""
        path = self.best_path()
        if path is None:
            raise FileNotFoundError("No checkpoints saved yet.")
        payload = torch.load(path, map_location="cpu")
        model.load_state_dict(payload["model"])
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        meta = {k: v for k, v in payload.items() if k not in ("model", "optimizer")}
        print(f"[Ckpt] Loaded best checkpoint: {path.name}")
        return model, optimizer, meta

    @staticmethod
    def load(
        path: Union[str, Path],
        model: "nn.Module",
        optimizer: Optional[Any] = None,
    ) -> Tuple["nn.Module", Optional[Any], Dict]:
        """Load a specific checkpoint file."""
        payload = torch.load(path, map_location="cpu")
        model.load_state_dict(payload["model"])
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        meta = {k: v for k, v in payload.items() if k not in ("model", "optimizer")}
        return model, optimizer, meta


# ──────────────────────────────────────────────────────────────────────────────

class EarlyStopping:
    """
    Stop training when a monitored metric stops improving.

    Usage
    -----
    es = EarlyStopping(patience=10, min_delta=1e-4)
    for epoch in ...:
        val_loss = ...
        if es.step(val_loss):
            print("Early stopping triggered")
            break
    """

    def __init__(
        self,
        patience:  int   = 10,
        min_delta: float = 0.0,
        mode:      str   = "min",
    ):
        """
        Parameters
        ----------
        patience  : epochs to wait after last improvement
        min_delta : minimum change to qualify as improvement
        mode      : 'min' (lower is better) or 'max' (higher is better)
        """
        self.patience  = patience
        self.min_delta = min_delta
        self.mode      = mode
        self.best:  Optional[float] = None
        self.counter  = 0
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
            improved = value < self.best - self.min_delta
        else:
            improved = value > self.best + self.min_delta

        if improved:
            self.best    = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.triggered = True
                return True
        return False

    def reset(self) -> None:
        """Reset counter and best value."""
        self.best      = None
        self.counter   = 0
        self.triggered = False

    @property
    def status(self) -> str:
        return (f"EarlyStopping | best={self.best:.4f} | "
                f"counter={self.counter}/{self.patience}")


# ──────────────────────────────────────────────────────────────────────────────

class AverageMeter:
    """
    Track a running average of a scalar (e.g., batch loss).

    Usage
    -----
    loss_meter = AverageMeter("loss")
    for batch in loader:
        loss_meter.update(batch_loss.item(), n=len(batch))
    print(loss_meter.avg)
    """

    def __init__(self, name: str = ""):
        self.name = name
        self.reset()

    def reset(self) -> None:
        self.val   = 0.0
        self.avg   = 0.0
        self.sum   = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val    = val
        self.sum   += val * n
        self.count += n
        self.avg    = self.sum / self.count

    def __str__(self) -> str:
        return f"{self.name}: {self.avg:.4f} (last={self.val:.4f}, n={self.count})"


# ══════════════════════════════════════════════════════════════════════════════
# 6. METRICS
# ══════════════════════════════════════════════════════════════════════════════

# ── 6a. Classification ────────────────────────────────────────────────────────

def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: Optional[int] = None,
    average: str = "macro",
) -> Dict[str, float]:
    """
    Compute accuracy, precision, recall, F1 for multi-class classification.

    Parameters
    ----------
    y_true      : ground truth labels (1-D int array)
    y_pred      : predicted labels    (1-D int array)
    num_classes : inferred if None
    average     : 'macro', 'micro', or 'weighted'

    Returns
    -------
    dict: accuracy, precision, recall, f1
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if num_classes is None:
        num_classes = int(max(y_true.max(), y_pred.max())) + 1

    acc = float((y_true == y_pred).mean())

    # Per-class counts
    tp = np.zeros(num_classes)
    fp = np.zeros(num_classes)
    fn = np.zeros(num_classes)
    for c in range(num_classes):
        tp[c] = int(((y_pred == c) & (y_true == c)).sum())
        fp[c] = int(((y_pred == c) & (y_true != c)).sum())
        fn[c] = int(((y_pred != c) & (y_true == c)).sum())

    prec_per = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
    rec_per  = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
    f1_per   = np.where(prec_per + rec_per > 0,
                        2 * prec_per * rec_per / (prec_per + rec_per), 0.0)

    support = np.array([(y_true == c).sum() for c in range(num_classes)])

    if average == "macro":
        prec = float(prec_per.mean())
        rec  = float(rec_per.mean())
        f1   = float(f1_per.mean())
    elif average == "micro":
        tp_sum = tp.sum(); fp_sum = fp.sum(); fn_sum = fn.sum()
        prec = float(tp_sum / (tp_sum + fp_sum)) if tp_sum + fp_sum > 0 else 0.0
        rec  = float(tp_sum / (tp_sum + fn_sum)) if tp_sum + fn_sum > 0 else 0.0
        f1   = (2 * prec * rec / (prec + rec)) if prec + rec > 0 else 0.0
    else:  # weighted
        w = support / support.sum()
        prec = float((prec_per * w).sum())
        rec  = float((rec_per  * w).sum())
        f1   = float((f1_per   * w).sum())

    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: Optional[int] = None,
) -> np.ndarray:
    """
    Compute confusion matrix (rows=true, cols=predicted).

    Returns
    -------
    np.ndarray of shape (num_classes, num_classes)
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if num_classes is None:
        num_classes = int(max(y_true.max(), y_pred.max())) + 1
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def compute_top_k_accuracy(
    logits: np.ndarray,
    labels: np.ndarray,
    k: int = 5,
) -> float:
    """
    Compute top-k accuracy given logits and ground truth labels.

    Parameters
    ----------
    logits : array of shape (N, C)
    labels : array of shape (N,)
    k      : number of top predictions to consider

    Returns
    -------
    float accuracy in [0, 1]
    """
    logits = np.asarray(logits)
    labels = np.asarray(labels, dtype=int)
    top_k  = np.argsort(logits, axis=1)[:, -k:]   # highest k scores
    correct = np.any(top_k == labels[:, None], axis=1)
    return float(correct.mean())


# ── 6b. Segmentation ─────────────────────────────────────────────────────────

def compute_iou(
    pred_mask: np.ndarray,
    true_mask: np.ndarray,
    num_classes: int,
    ignore_index: int = -1,
) -> Dict[str, float]:
    """
    Compute per-class and mean IoU (Intersection over Union).

    Parameters
    ----------
    pred_mask    : (H, W) array of predicted class indices
    true_mask    : (H, W) array of ground truth class indices
    num_classes  : total number of semantic classes
    ignore_index : pixels with this label in true_mask are skipped

    Returns
    -------
    dict: per_class_iou (list), mean_iou (float)
    """
    iou_per_class: List[float] = []
    for c in range(num_classes):
        valid = (true_mask != ignore_index)
        intersection = int(((pred_mask == c) & (true_mask == c) & valid).sum())
        union        = int(((pred_mask == c) | (true_mask == c)) & valid).sum()
        iou_per_class.append(intersection / union if union > 0 else float("nan"))

    valid_ious = [v for v in iou_per_class if not math.isnan(v)]
    mean_iou   = float(np.mean(valid_ious)) if valid_ious else 0.0
    return {"per_class_iou": iou_per_class, "mean_iou": mean_iou}


def compute_dice(
    pred_mask: np.ndarray,
    true_mask: np.ndarray,
    num_classes: int,
) -> Dict[str, float]:
    """
    Compute per-class and mean Dice coefficient.

    Returns
    -------
    dict: per_class_dice (list), mean_dice (float)
    """
    dice_per_class: List[float] = []
    for c in range(num_classes):
        tp  = int(((pred_mask == c) & (true_mask == c)).sum())
        fp  = int(((pred_mask == c) & (true_mask != c)).sum())
        fn  = int(((pred_mask != c) & (true_mask == c)).sum())
        denom = 2 * tp + fp + fn
        dice_per_class.append(2 * tp / denom if denom > 0 else float("nan"))

    valid_dice = [v for v in dice_per_class if not math.isnan(v)]
    mean_dice  = float(np.mean(valid_dice)) if valid_dice else 0.0
    return {"per_class_dice": dice_per_class, "mean_dice": mean_dice}


# ── 6c. Reconstruction / Image Quality ───────────────────────────────────────

def compute_psnr(original: np.ndarray, reconstructed: np.ndarray, max_val: float = 1.0) -> float:
    """Peak Signal-to-Noise Ratio in dB."""
    mse = np.mean((original.astype(float) - reconstructed.astype(float)) ** 2)
    if mse == 0:
        return float("inf")
    return float(10 * math.log10(max_val ** 2 / mse))


def compute_ssim(
    img1: np.ndarray,
    img2: np.ndarray,
    window_size: int = 11,
    C1: float = 0.01 ** 2,
    C2: float = 0.03 ** 2,
) -> float:
    """
    Structural Similarity Index (SSIM) between two grayscale images.

    Parameters
    ----------
    img1, img2   : 2-D arrays, values in [0, 1]
    window_size  : local window size for statistics
    C1, C2       : stability constants

    Returns
    -------
    float in [-1, 1] where 1 = identical
    """
    from scipy.ndimage import uniform_filter  # type: ignore

    x = img1.astype(float)
    y = img2.astype(float)
    w = window_size

    mu_x  = uniform_filter(x, w)
    mu_y  = uniform_filter(y, w)
    mu_xx = uniform_filter(x * x, w) - mu_x ** 2
    mu_yy = uniform_filter(y * y, w) - mu_y ** 2
    mu_xy = uniform_filter(x * y, w) - mu_x * mu_y

    num   = (2 * mu_x * mu_y + C1) * (2 * mu_xy + C2)
    denom = (mu_x ** 2 + mu_y ** 2 + C1) * (mu_xx + mu_yy + C2)
    return float(np.mean(num / denom))


def compute_mse_mae(
    original: np.ndarray,
    reconstructed: np.ndarray,
) -> Dict[str, float]:
    """Compute MSE and MAE between two arrays."""
    diff = original.astype(float) - reconstructed.astype(float)
    return {
        "mse": float(np.mean(diff ** 2)),
        "mae": float(np.mean(np.abs(diff))),
    }


# ══════════════════════════════════════════════════════════════════════════════
# 7. VISUALIZATION
# ══════════════════════════════════════════════════════════════════════════════

def _require_mpl():
    if not _MPL_AVAILABLE:
        raise ImportError("Matplotlib is required for visualization.")


def plot_training_curves(
    history: TrainingHistory,
    metrics: Optional[List[str]] = None,
    save_path: Optional[Union[str, Path]] = None,
    figsize: Tuple[int, int] = (12, 4),
) -> "plt.Figure":
    """
    Plot training and validation curves for selected metrics.

    Parameters
    ----------
    history   : TrainingHistory object
    metrics   : list of metric keys to plot; defaults to all keys
    save_path : if given, saves figure to this path
    figsize   : figure size in inches

    Returns
    -------
    matplotlib Figure
    """
    _require_mpl()
    keys = metrics or history.keys
    n    = len(keys)
    fig, axes = plt.subplots(1, n, figsize=(figsize[0] * n // max(n, 1), figsize[1]))
    if n == 1:
        axes = [axes]

    epochs = history.epochs
    for ax, key in zip(axes, keys):
        vals = history.get(key)
        ax.plot(epochs, vals, marker="o", markersize=3, linewidth=1.5, label=key)
        ax.set_title(key.replace("_", " ").title())
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Plot] Training curves saved → {save_path}")
    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Optional[List[str]] = None,
    normalize: bool = True,
    save_path: Optional[Union[str, Path]] = None,
    figsize: Tuple[int, int] = (8, 6),
    cmap: str = "Blues",
) -> "plt.Figure":
    """
    Plot a confusion matrix as a heat map.

    Parameters
    ----------
    cm          : (C, C) confusion matrix (rows=true, cols=predicted)
    class_names : optional class label strings
    normalize   : if True, rows are normalized to show recall per class
    save_path   : save figure here if given

    Returns
    -------
    matplotlib Figure
    """
    _require_mpl()
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_plot  = np.where(row_sums > 0, cm.astype(float) / row_sums, 0.0)
        fmt = ".2f"
    else:
        cm_plot = cm
        fmt = "d"

    n   = cm.shape[0]
    ticks = class_names if class_names else [str(i) for i in range(n)]

    fig, ax = plt.subplots(figsize=figsize)
    img = ax.imshow(cm_plot, interpolation="nearest", cmap=cmap, vmin=0, vmax=1 if normalize else None)
    plt.colorbar(img, ax=ax)

    ax.set_xticks(range(n)); ax.set_xticklabels(ticks, rotation=45, ha="right")
    ax.set_yticks(range(n)); ax.set_yticklabels(ticks)
    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")
    ax.set_title("Confusion Matrix" + (" (normalized)" if normalize else ""))

    thresh = cm_plot.max() / 2.0
    for i in range(n):
        for j in range(n):
            val = f"{cm_plot[i, j]:{fmt}}"
            ax.text(j, i, val, ha="center", va="center",
                    color="white" if cm_plot[i, j] > thresh else "black", fontsize=8)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Plot] Confusion matrix saved → {save_path}")
    return fig


def plot_feature_maps(
    feature_tensor: "torch.Tensor",
    max_maps: int = 16,
    save_path: Optional[Union[str, Path]] = None,
    figsize: Tuple[int, int] = (12, 8),
) -> "plt.Figure":
    """
    Visualize feature maps from a convolutional layer.

    Parameters
    ----------
    feature_tensor : tensor of shape (1, C, H, W) or (C, H, W)
    max_maps       : how many channels to display
    save_path      : optional path to save the figure

    Returns
    -------
    matplotlib Figure
    """
    _require_mpl()
    t = feature_tensor.detach().cpu()
    if t.dim() == 4:
        t = t[0]                   # take first sample → (C, H, W)
    n = min(t.shape[0], max_maps)
    cols = min(8, n)
    rows = math.ceil(n / cols)

    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    axes = np.array(axes).flatten()

    for i in range(len(axes)):
        ax = axes[i]
        if i < n:
            fm = t[i].numpy()
            ax.imshow(fm, cmap="viridis")
            ax.set_title(f"ch {i}", fontsize=7)
        ax.axis("off")

    plt.suptitle("Feature Maps", fontsize=12)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Plot] Feature maps saved → {save_path}")
    return fig


def plot_attention_map(
    attention: np.ndarray,
    image: Optional[np.ndarray] = None,
    save_path: Optional[Union[str, Path]] = None,
    alpha: float = 0.5,
    cmap: str = "hot",
) -> "plt.Figure":
    """
    Overlay an attention / saliency map on the original image.

    Parameters
    ----------
    attention : 2-D array (H, W), values in any range (will be normalised)
    image     : optional (H, W, 3) background image in [0, 1]
    alpha     : blending factor for the overlay (0 = image only, 1 = map only)
    save_path : optional save path

    Returns
    -------
    matplotlib Figure
    """
    _require_mpl()
    att = attention.astype(float)
    att = (att - att.min()) / (att.max() - att.min() + 1e-8)

    ncols = 3 if image is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 4))
    if ncols == 1:
        axes = [axes]

    axes[0].imshow(att, cmap=cmap)
    axes[0].set_title("Attention Map"); axes[0].axis("off")

    if image is not None:
        axes[1].imshow(image)
        axes[1].set_title("Original"); axes[1].axis("off")

        # Resize attention to match image if needed
        from PIL import Image as PILImage  # type: ignore
        att_resized = np.array(
            PILImage.fromarray((att * 255).astype(np.uint8)).resize(
                (image.shape[1], image.shape[0]), PILImage.BILINEAR
            )
        ) / 255.0
        axes[2].imshow(image)
        axes[2].imshow(att_resized, cmap=cmap, alpha=alpha)
        axes[2].set_title("Overlay"); axes[2].axis("off")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Plot] Attention map saved → {save_path}")
    return fig


def plot_embeddings(
    embeddings: np.ndarray,
    labels: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None,
    method: str = "tsne",
    n_components: int = 2,
    save_path: Optional[Union[str, Path]] = None,
    figsize: Tuple[int, int] = (8, 6),
) -> "plt.Figure":
    """
    Reduce high-dimensional embeddings to 2-D and scatter-plot them.

    Parameters
    ----------
    embeddings   : (N, D) array
    labels       : (N,) integer class array for colouring
    class_names  : optional label strings
    method       : 'tsne' or 'pca'
    n_components : dimensionality after reduction (2 or 3; 3 = 3-D scatter)
    save_path    : optional save path

    Returns
    -------
    matplotlib Figure
    """
    _require_mpl()
    if not _SKL_AVAILABLE:
        raise ImportError("scikit-learn required for embedding visualization.")

    if method == "tsne":
        reducer = TSNE(n_components=n_components, random_state=42, perplexity=min(30, len(embeddings) - 1))
    else:
        reducer = PCA(n_components=n_components)

    coords = reducer.fit_transform(embeddings)

    fig = plt.figure(figsize=figsize)
    if n_components == 3:
        ax = fig.add_subplot(111, projection="3d")
    else:
        ax = fig.add_subplot(111)

    if labels is not None:
        unique_labels = np.unique(labels)
        colors = plt.cm.get_cmap("tab10", len(unique_labels))
        for i, lbl in enumerate(unique_labels):
            mask = labels == lbl
            name = class_names[lbl] if class_names and lbl < len(class_names) else str(lbl)
            if n_components == 3:
                ax.scatter(coords[mask, 0], coords[mask, 1], coords[mask, 2],
                           c=[colors(i)], label=name, alpha=0.7, s=15)
            else:
                ax.scatter(coords[mask, 0], coords[mask, 1],
                           c=[colors(i)], label=name, alpha=0.7, s=15)
        ax.legend(fontsize=8, markerscale=1.5)
    else:
        if n_components == 3:
            ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2], alpha=0.7, s=15)
        else:
            ax.scatter(coords[:, 0], coords[:, 1], alpha=0.7, s=15)

    ax.set_title(f"{method.upper()} Projection")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Plot] Embeddings saved → {save_path}")
    return fig


def plot_reconstructions(
    originals: np.ndarray,
    reconstructions: np.ndarray,
    n: int = 8,
    save_path: Optional[Union[str, Path]] = None,
    figsize: Optional[Tuple[int, int]] = None,
) -> "plt.Figure":
    """
    Show original vs. reconstructed image pairs in a grid.

    Parameters
    ----------
    originals        : (N, H, W) or (N, H, W, 3) array in [0, 1]
    reconstructions  : same shape as originals
    n                : number of pairs to display

    Returns
    -------
    matplotlib Figure
    """
    _require_mpl()
    n = min(n, len(originals))
    figsize = figsize or (2 * n, 4)
    fig, axes = plt.subplots(2, n, figsize=figsize)

    for i in range(n):
        for row, img in enumerate([originals[i], reconstructions[i]]):
            ax = axes[row, i]
            if img.ndim == 2 or (img.ndim == 3 and img.shape[-1] in (1, 3)):
                cmap = "gray" if img.ndim == 2 or img.shape[-1] == 1 else None
                if img.ndim == 3 and img.shape[-1] == 1:
                    img = img[..., 0]
                ax.imshow(np.clip(img, 0, 1), cmap=cmap)
            ax.axis("off")
            if i == 0:
                ax.set_title(["Original", "Reconstructed"][row], fontsize=9)

    plt.suptitle("Reconstructions", fontsize=12)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Plot] Reconstructions saved → {save_path}")
    return fig


def plot_lr_schedule(
    scheduler: Any,
    optimizer: "torch.optim.Optimizer",
    n_epochs: int = 50,
    save_path: Optional[Union[str, Path]] = None,
) -> "plt.Figure":
    """
    Preview a learning-rate schedule over n_epochs without training.

    Returns
    -------
    matplotlib Figure
    """
    _require_mpl()
    lrs = []
    for _ in range(n_epochs):
        lrs.append(optimizer.param_groups[0]["lr"])
        scheduler.step()

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(range(1, n_epochs + 1), lrs, linewidth=2)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Learning Rate")
    ax.set_title("LR Schedule Preview"); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# 8. PROFILING & BENCHMARKING
# ══════════════════════════════════════════════════════════════════════════════

@contextmanager
def timer(label: str = ""):
    """Context manager that prints elapsed wall-clock time."""
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        tag = f"[{label}] " if label else ""
        print(f"{tag}Elapsed: {elapsed:.4f}s")


def benchmark_model_throughput(
    model: "nn.Module",
    input_shape: Tuple[int, ...],
    n_warmup: int = 10,
    n_runs: int = 50,
    device: Optional[str] = None,
) -> Dict[str, float]:
    """
    Measure forward-pass throughput (samples/sec) and latency.

    Parameters
    ----------
    model       : PyTorch model
    input_shape : (N, C, H, W) or any valid input shape
    n_warmup    : warm-up iterations (not timed)
    n_runs      : timed iterations
    device      : 'cpu', 'cuda', or auto-detect

    Returns
    -------
    dict: avg_latency_ms, std_latency_ms, throughput_samples_per_sec
    """
    if not _TORCH_AVAILABLE:
        raise RuntimeError("PyTorch required.")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = model.to(device).eval()
    dummy = torch.randn(*input_shape, device=device)

    # Warm-up
    with torch.no_grad():
        for _ in range(n_warmup):
            model(dummy)

    if device == "cuda":
        torch.cuda.synchronize()

    times: List[float] = []
    with torch.no_grad():
        for _ in range(n_runs):
            t0 = time.perf_counter()
            model(dummy)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)  # ms

    times_arr = np.array(times)
    batch_size = input_shape[0]
    avg_ms     = float(times_arr.mean())
    std_ms     = float(times_arr.std())
    throughput = float(batch_size / (avg_ms / 1000))

    results = {
        "avg_latency_ms":          round(avg_ms, 3),
        "std_latency_ms":          round(std_ms, 3),
        "throughput_samples_sec":  round(throughput, 1),
        "device":                  device,
        "batch_size":              batch_size,
    }
    print(f"[Benchmark] {avg_ms:.2f} ± {std_ms:.2f} ms/batch  "
          f"| {throughput:.1f} samples/sec  | device={device}")
    return results


def profile_memory_usage(
    model: "nn.Module",
    input_tensor: "torch.Tensor",
    device: str = "cuda",
) -> Dict[str, float]:
    """
    Measure GPU memory before and after a forward pass.

    Returns
    -------
    dict: before_gb, after_gb, delta_gb
    """
    if not (_TORCH_AVAILABLE and torch.cuda.is_available()):
        raise RuntimeError("CUDA required for GPU memory profiling.")

    model = model.to(device).eval()
    x     = input_tensor.to(device)

    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated(device) / 1e9

    with torch.no_grad():
        model(x)

    torch.cuda.synchronize()
    after = torch.cuda.memory_allocated(device) / 1e9

    return {
        "before_gb": round(before, 4),
        "after_gb":  round(after, 4),
        "delta_gb":  round(after - before, 4),
    }


# ══════════════════════════════════════════════════════════════════════════════
# 9. EXPERIMENT COMPARISON & REPORTING
# ══════════════════════════════════════════════════════════════════════════════

class ExperimentTracker:
    """
    Lightweight multi-run experiment log.

    Usage
    -----
    tracker = ExperimentTracker("my_project")
    tracker.log("run_1", lr=1e-3, val_acc=0.92, val_loss=0.25)
    tracker.log("run_2", lr=1e-4, val_acc=0.95, val_loss=0.18)
    tracker.print_summary()
    tracker.to_csv("experiments.csv")
    """

    def __init__(self, project: str = "experiment"):
        self.project = project
        self._runs: List[Dict[str, Any]] = []

    def log(self, run_name: str, **kwargs) -> None:
        """Record a single experiment run."""
        entry: Dict[str, Any] = {
            "run":       run_name,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        entry.update(kwargs)
        self._runs.append(entry)

    @property
    def runs(self) -> List[Dict[str, Any]]:
        return self._runs

    def best_run(self, metric: str, mode: str = "max") -> Dict[str, Any]:
        """Return the run dict with the best value for a given metric."""
        valid = [r for r in self._runs if metric in r]
        if not valid:
            raise ValueError(f"Metric '{metric}' not found in any run.")
        return (max if mode == "max" else min)(valid, key=lambda r: r[metric])

    def print_summary(self, sort_by: Optional[str] = None, ascending: bool = True) -> None:
        """Print a formatted table of all experiment runs."""
        if not self._runs:
            print("No experiments recorded.")
            return
        runs = list(self._runs)
        if sort_by and sort_by in runs[0]:
            runs.sort(key=lambda r: r.get(sort_by, 0), reverse=not ascending)

        # Determine column widths
        all_keys = list(runs[0].keys())
        widths   = {k: max(len(k), max(len(str(r.get(k, ""))) for r in runs)) for k in all_keys}
        header   = "  ".join(k.ljust(widths[k]) for k in all_keys)
        sep      = "─" * len(header)
        print(f"\n{sep}")
        print(f"  Experiment: {self.project}")
        print(sep)
        print(f"  {header}")
        print(sep)
        for r in runs:
            row = "  ".join(str(r.get(k, "")).ljust(widths[k]) for k in all_keys)
            print(f"  {row}")
        print(sep + "\n")

    def to_dict(self) -> List[Dict[str, Any]]:
        return self._runs

    def to_csv(self, path: Union[str, Path]) -> None:
        """Export all experiment runs to CSV."""
        if not self._runs:
            return
        path = Path(path)
        keys = list(self._runs[0].keys())
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self._runs)
        print(f"[Tracker] Saved to {path}")

    def to_json(self, path: Union[str, Path]) -> None:
        """Export all experiment runs to JSON."""
        path = Path(path)
        with open(path, "w") as f:
            json.dump(self._runs, f, indent=2, default=str)
        print(f"[Tracker] Saved to {path}")

    def to_excel(self, path: Union[str, Path]) -> None:
        """Export all experiment runs to Excel (.xlsx)."""
        if not _PANDAS_AVAILABLE:
            raise ImportError("pandas + openpyxl required for Excel export.")
        path = Path(path)
        pd.DataFrame(self._runs).to_excel(path, index=False, engine="openpyxl")
        print(f"[Tracker] Saved to {path}")


# ══════════════════════════════════════════════════════════════════════════════
# 10. CSV / JSON / EXCEL EXPORT HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def save_metrics_csv(
    metrics: Dict[str, Any],
    path: Union[str, Path],
) -> None:
    """
    Save a flat metrics dict (or list of dicts) to CSV.

    Parameters
    ----------
    metrics : dict or list of dicts
    path    : output file path
    """
    path = Path(path)
    rows = metrics if isinstance(metrics, list) else [metrics]
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"[Export] CSV → {path}")


def save_metrics_json(
    metrics: Any,
    path: Union[str, Path],
    indent: int = 2,
) -> None:
    """Save any JSON-serialisable object to disk."""
    path = Path(path)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=indent, default=str)
    print(f"[Export] JSON → {path}")


def save_metrics_excel(
    data: Union[Dict[str, Any], List[Dict[str, Any]]],
    path: Union[str, Path],
    sheet_name: str = "Metrics",
) -> None:
    """
    Save metrics to an Excel workbook.

    Requires: pandas, openpyxl
    """
    if not _PANDAS_AVAILABLE:
        raise ImportError("pandas + openpyxl required for Excel export.")
    path = Path(path)
    rows = data if isinstance(data, list) else [data]
    pd.DataFrame(rows).to_excel(path, sheet_name=sheet_name, index=False, engine="openpyxl")
    print(f"[Export] Excel → {path}")


def load_metrics_csv(path: Union[str, Path]) -> List[Dict[str, str]]:
    """Load a CSV file and return list of row dicts."""
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_metrics_json(path: Union[str, Path]) -> Any:
    """Load JSON from disk."""
    with open(path) as f:
        return json.load(f)


# ══════════════════════════════════════════════════════════════════════════════
# 11. MISCELLANEOUS HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def freeze_layers(model: "nn.Module", names_to_freeze: List[str]) -> None:
    """Freeze parameters of named layers (substring match)."""
    for name, param in model.named_parameters():
        if any(n in name for n in names_to_freeze):
            param.requires_grad = False
    print(f"[Freeze] Frozen layers matching: {names_to_freeze}")


def unfreeze_layers(model: "nn.Module", names_to_unfreeze: List[str]) -> None:
    """Unfreeze parameters of named layers (substring match)."""
    for name, param in model.named_parameters():
        if any(n in name for n in names_to_unfreeze):
            param.requires_grad = True
    print(f"[Unfreeze] Unfrozen layers matching: {names_to_unfreeze}")


def lr_range_test(
    model: "nn.Module",
    loader,
    criterion,
    optimizer: "torch.optim.Optimizer",
    start_lr: float = 1e-7,
    end_lr:   float = 10.0,
    n_steps:  int   = 100,
    device:   str   = "cpu",
) -> Tuple[List[float], List[float]]:
    """
    Run a learning-rate range test (LR Finder).

    Returns
    -------
    (lrs, losses) lists for plotting
    """
    if not _TORCH_AVAILABLE:
        raise RuntimeError("PyTorch required.")

    model   = model.to(device).train()
    mult    = (end_lr / start_lr) ** (1 / n_steps)
    lr      = start_lr
    for g in optimizer.param_groups:
        g["lr"] = lr

    saved_state = deepcopy(model.state_dict())
    lrs:    List[float] = []
    losses: List[float] = []
    best_loss: float    = float("inf")

    data_iter = iter(loader)
    for step in range(n_steps):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch     = next(data_iter)

        inputs, targets = batch
        inputs  = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss    = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        loss_val = float(loss.item())
        # Smoothed
        smoothed = loss_val if not losses else 0.98 * losses[-1] + 0.02 * loss_val
        lrs.append(lr)
        losses.append(smoothed)

        if smoothed < best_loss:
            best_loss = smoothed
        if smoothed > 4 * best_loss:
            break

        lr *= mult
        for g in optimizer.param_groups:
            g["lr"] = lr

    model.load_state_dict(saved_state)    # restore original weights
    return lrs, losses


# ══════════════════════════════════════════════════════════════════════════════
# 12. IMAGE PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════
#
# All functions in this section operate on:
#   • numpy arrays  — shape (H, W), (H, W, C), or (N, H, W, C) in float32 [0,1]
#                     or uint8 [0,255].  Output is always float32 in [0, 1]
#                     unless stated otherwise.
#   • torch tensors — shape (C, H, W) or (N, C, H, W) in float32 [0, 1].
#
# PIL / torchvision are used where available; pure-numpy fallbacks are
# provided so the section works even without them.
# ──────────────────────────────────────────────────────────────────────────────

try:
    from PIL import Image as _PILImage
    import PIL.ImageFilter as _PILFilter
    import PIL.ImageEnhance as _PILEnhance
    _PIL_AVAILABLE = True
except ImportError:
    _PIL_AVAILABLE = False

try:
    import torchvision.transforms as _TVT
    import torchvision.transforms.functional as _TVF
    _TV_AVAILABLE = True
except ImportError:
    _TV_AVAILABLE = False


# ── Helpers ───────────────────────────────────────────────────────────────────

def _to_float32(img: np.ndarray) -> np.ndarray:
    """Convert uint8 [0,255] → float32 [0,1]; leave float arrays unchanged."""
    if img.dtype == np.uint8:
        return img.astype(np.float32) / 255.0
    return img.astype(np.float32)


def _to_uint8(img: np.ndarray) -> np.ndarray:
    """Convert float32 [0,1] → uint8 [0,255]."""
    return np.clip(img * 255.0, 0, 255).astype(np.uint8)


def _as_pil(img: np.ndarray) -> "_PILImage.Image":
    """Convert (H,W) or (H,W,C) float/uint8 numpy array to PIL Image."""
    if not _PIL_AVAILABLE:
        raise ImportError("Pillow is required: pip install Pillow")
    u8 = _to_uint8(img) if img.dtype != np.uint8 else img
    if u8.ndim == 2:
        return _PILImage.fromarray(u8, mode="L")
    return _PILImage.fromarray(u8)


def _from_pil(pil_img: "_PILImage.Image") -> np.ndarray:
    """Convert PIL Image → float32 numpy array in [0,1]."""
    return np.array(pil_img).astype(np.float32) / 255.0


# ── 12a. Loading & Saving ─────────────────────────────────────────────────────

def load_image(
    path: Union[str, Path],
    grayscale: bool = False,
    size: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """
    Load an image from disk as a float32 numpy array in [0, 1].

    Parameters
    ----------
    path      : file path (jpg, png, bmp, tiff, …)
    grayscale : if True, convert to single-channel (H, W)
    size      : optional (W, H) to resize immediately after loading

    Returns
    -------
    np.ndarray of shape (H, W) for grayscale or (H, W, 3) for RGB, float32
    """
    if not _PIL_AVAILABLE:
        raise ImportError("Pillow required: pip install Pillow")
    img = _PILImage.open(path).convert("L" if grayscale else "RGB")
    if size is not None:
        img = img.resize(size, _PILImage.BILINEAR)
    return _from_pil(img)


def save_image(img: np.ndarray, path: Union[str, Path], quality: int = 95) -> None:
    """
    Save a float32 [0,1] or uint8 [0,255] numpy array to disk.

    Parameters
    ----------
    img     : (H, W) or (H, W, C)
    path    : output file path; format inferred from extension
    quality : JPEG quality (ignored for lossless formats)
    """
    pil = _as_pil(img)
    save_kwargs: Dict[str, Any] = {}
    if str(path).lower().endswith((".jpg", ".jpeg")):
        save_kwargs["quality"] = quality
    pil.save(path, **save_kwargs)


def load_image_batch(
    paths: List[Union[str, Path]],
    grayscale: bool = False,
    size: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """
    Load multiple images into a single (N, H, W, C) float32 array.

    All images are resized to `size` (required if images vary in resolution).

    Returns
    -------
    np.ndarray of shape (N, H, W) for grayscale or (N, H, W, 3) for RGB
    """
    imgs = [load_image(p, grayscale=grayscale, size=size) for p in paths]
    return np.stack(imgs, axis=0)


# ── 12b. Resizing & Cropping ──────────────────────────────────────────────────

def resize_image(
    img: np.ndarray,
    size: Tuple[int, int],
    interpolation: str = "bilinear",
) -> np.ndarray:
    """
    Resize an image to (W, H).

    Parameters
    ----------
    img           : (H, W) or (H, W, C) float32/uint8
    size          : (width, height)
    interpolation : 'bilinear', 'nearest', 'bicubic', or 'lanczos'

    Returns
    -------
    float32 array of shape (new_H, new_W[, C])
    """
    interp_map = {
        "bilinear": _PILImage.BILINEAR,
        "nearest":  _PILImage.NEAREST,
        "bicubic":  _PILImage.BICUBIC,
        "lanczos":  _PILImage.LANCZOS,
    }
    pil = _as_pil(_to_float32(img))
    pil = pil.resize(size, interp_map.get(interpolation, _PILImage.BILINEAR))
    return _from_pil(pil)


def center_crop(img: np.ndarray, crop_size: Tuple[int, int]) -> np.ndarray:
    """
    Crop the centre of an image.

    Parameters
    ----------
    img       : (H, W[, C]) float32
    crop_size : (crop_H, crop_W)

    Returns
    -------
    float32 array of shape (crop_H, crop_W[, C])
    """
    h, w = img.shape[:2]
    ch, cw = crop_size
    top  = max(0, (h - ch) // 2)
    left = max(0, (w - cw) // 2)
    return img[top: top + ch, left: left + cw]


def random_crop(
    img: np.ndarray,
    crop_size: Tuple[int, int],
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Randomly crop a patch from an image.

    Parameters
    ----------
    img       : (H, W[, C]) float32
    crop_size : (crop_H, crop_W)
    rng       : optional numpy Generator for reproducible crops

    Returns
    -------
    float32 array of shape (crop_H, crop_W[, C])
    """
    if rng is None:
        rng = np.random.default_rng()
    h, w = img.shape[:2]
    ch, cw = crop_size
    top  = int(rng.integers(0, max(1, h - ch + 1)))
    left = int(rng.integers(0, max(1, w - cw + 1)))
    return img[top: top + ch, left: left + cw]


def pad_image(
    img: np.ndarray,
    pad: Union[int, Tuple[int, int, int, int]],
    mode: str = "constant",
    value: float = 0.0,
) -> np.ndarray:
    """
    Pad an image with a border.

    Parameters
    ----------
    img   : (H, W[, C]) float32
    pad   : int (same all sides) or (top, bottom, left, right)
    mode  : numpy pad mode: 'constant', 'reflect', 'edge', 'wrap', …
    value : fill value for 'constant' mode

    Returns
    -------
    padded float32 array
    """
    if isinstance(pad, int):
        p = (pad, pad, pad, pad)
    else:
        p = pad  # (top, bottom, left, right)

    if img.ndim == 2:
        pad_width = ((p[0], p[1]), (p[2], p[3]))
    else:
        pad_width = ((p[0], p[1]), (p[2], p[3]), (0, 0))

    kw: Dict[str, Any] = {"mode": mode}
    if mode == "constant":
        kw["constant_values"] = value
    return np.pad(img, pad_width, **kw)


def five_crops(
    img: np.ndarray,
    crop_size: Tuple[int, int],
) -> List[np.ndarray]:
    """
    Return five crops: four corners + centre.

    Parameters
    ----------
    img       : (H, W[, C]) float32
    crop_size : (crop_H, crop_W)

    Returns
    -------
    List of 5 float32 arrays
    """
    h, w = img.shape[:2]
    ch, cw = crop_size
    crops = [
        img[0:ch,          0:cw],           # top-left
        img[0:ch,          w - cw:w],       # top-right
        img[h - ch:h,      0:cw],           # bottom-left
        img[h - ch:h,      w - cw:w],       # bottom-right
        center_crop(img, crop_size),        # centre
    ]
    return crops


# ── 12c. Flipping & Rotation ──────────────────────────────────────────────────

def flip_horizontal(img: np.ndarray) -> np.ndarray:
    """Flip image left-right."""
    return np.fliplr(img)


def flip_vertical(img: np.ndarray) -> np.ndarray:
    """Flip image top-bottom."""
    return np.flipud(img)


def rotate_image(
    img: np.ndarray,
    angle: float,
    expand: bool = False,
    fill: float = 0.0,
) -> np.ndarray:
    """
    Rotate an image by `angle` degrees (counter-clockwise).

    Parameters
    ----------
    img    : (H, W[, C]) float32
    angle  : rotation angle in degrees
    expand : if True, expand output to fit the full rotated image
    fill   : background fill value (float32)

    Returns
    -------
    float32 array
    """
    pil = _as_pil(img)
    pil = pil.rotate(angle, expand=expand, fillcolor=int(fill * 255))
    return _from_pil(pil)


def random_rotate(
    img: np.ndarray,
    max_angle: float = 30.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Rotate by a uniformly sampled angle in [-max_angle, max_angle]."""
    if rng is None:
        rng = np.random.default_rng()
    angle = float(rng.uniform(-max_angle, max_angle))
    return rotate_image(img, angle)


# ── 12d. Colour-Space Transforms ─────────────────────────────────────────────

def rgb_to_grayscale(img: np.ndarray) -> np.ndarray:
    """
    Convert (H, W, 3) RGB → (H, W) grayscale using BT.601 coefficients.

    Returns
    -------
    float32 array of shape (H, W)
    """
    img = _to_float32(img)
    if img.ndim == 2:
        return img
    return (0.2989 * img[..., 0] +
            0.5870 * img[..., 1] +
            0.1140 * img[..., 2]).astype(np.float32)


def grayscale_to_rgb(img: np.ndarray) -> np.ndarray:
    """Stack a (H, W) grayscale image to (H, W, 3) by repeating the channel."""
    img = _to_float32(img)
    if img.ndim == 3 and img.shape[2] == 3:
        return img
    return np.stack([img, img, img], axis=-1)


def rgb_to_hsv(img: np.ndarray) -> np.ndarray:
    """
    Convert (H, W, 3) float32 RGB [0,1] → HSV [0,1].

    Returns
    -------
    float32 array (H, W, 3); H in [0,1), S and V in [0,1]
    """
    img = _to_float32(img)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    v    = maxc
    diff = maxc - minc
    s    = np.where(maxc != 0, diff / maxc, 0.0)

    rc = np.where(diff != 0, (maxc - r) / diff, 0.0)
    gc = np.where(diff != 0, (maxc - g) / diff, 0.0)
    bc = np.where(diff != 0, (maxc - b) / diff, 0.0)

    h = np.where(
        maxc == minc, 0.0,
        np.where(r == maxc, bc - gc,
        np.where(g == maxc, 2.0 + rc - bc,
                             4.0 + gc - rc))
    )
    h = (h / 6.0) % 1.0
    return np.stack([h, s, v], axis=-1).astype(np.float32)


def hsv_to_rgb(img: np.ndarray) -> np.ndarray:
    """
    Convert (H, W, 3) float32 HSV [0,1] → RGB [0,1].

    Returns
    -------
    float32 array (H, W, 3)
    """
    h, s, v = img[..., 0], img[..., 1], img[..., 2]
    i = (h * 6.0).astype(int) % 6
    f = h * 6.0 - i
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)

    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], axis=-1).astype(np.float32)


# ── 12e. Normalisation & Standardisation ─────────────────────────────────────

def normalize_image(
    img: np.ndarray,
    mean: Union[float, Sequence[float]],
    std:  Union[float, Sequence[float]],
) -> np.ndarray:
    """
    Standardise an image by subtracting mean and dividing by std.

    Equivalent to torchvision.transforms.Normalize but operates on numpy.

    Parameters
    ----------
    img  : float32 (H, W) or (H, W, C)
    mean : scalar or per-channel sequence
    std  : scalar or per-channel sequence

    Returns
    -------
    float32 array (may contain values outside [0,1])
    """
    img  = _to_float32(img)
    mean = np.array(mean, dtype=np.float32)
    std  = np.array(std,  dtype=np.float32)
    return (img - mean) / (std + 1e-8)


def denormalize_image(
    img: np.ndarray,
    mean: Union[float, Sequence[float]],
    std:  Union[float, Sequence[float]],
) -> np.ndarray:
    """Reverse normalize_image; output is clipped to [0, 1]."""
    mean = np.array(mean, dtype=np.float32)
    std  = np.array(std,  dtype=np.float32)
    return np.clip(img * std + mean, 0.0, 1.0).astype(np.float32)


# ImageNet normalization constants (widely used)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


def normalize_imagenet(img: np.ndarray) -> np.ndarray:
    """Apply ImageNet mean/std normalisation (input must be float32 in [0,1])."""
    return normalize_image(img, IMAGENET_MEAN, IMAGENET_STD)


def denormalize_imagenet(img: np.ndarray) -> np.ndarray:
    """Undo ImageNet normalisation and clip to [0,1]."""
    return denormalize_image(img, IMAGENET_MEAN, IMAGENET_STD)


def min_max_scale(img: np.ndarray, new_min: float = 0.0, new_max: float = 1.0) -> np.ndarray:
    """
    Linearly rescale an array to [new_min, new_max].

    Useful for feature maps, depth maps, heatmaps, etc.
    """
    img = img.astype(np.float32)
    lo, hi = img.min(), img.max()
    if hi == lo:
        return np.full_like(img, (new_min + new_max) / 2.0)
    scaled = (img - lo) / (hi - lo)
    return (scaled * (new_max - new_min) + new_min).astype(np.float32)


def per_image_standardize(img: np.ndarray) -> np.ndarray:
    """
    Subtract the per-image mean and divide by the adjusted std.

    Equivalent to tf.image.per_image_standardization.
    """
    img  = _to_float32(img)
    mean = img.mean()
    std  = max(img.std(), 1.0 / math.sqrt(img.size))
    return ((img - mean) / std).astype(np.float32)


# ── 12f. Colour Augmentations ─────────────────────────────────────────────────

def adjust_brightness(img: np.ndarray, factor: float) -> np.ndarray:
    """
    Multiply pixel values by `factor` and clip to [0, 1].

    factor < 1 → darker, factor > 1 → brighter.
    """
    return np.clip(_to_float32(img) * factor, 0.0, 1.0)


def adjust_contrast(img: np.ndarray, factor: float) -> np.ndarray:
    """
    Blend between a mean-grey image (factor=0) and the original (factor=1).

    factor > 1 increases contrast; factor < 1 reduces it.
    """
    img  = _to_float32(img)
    grey = img.mean()
    return np.clip(grey + factor * (img - grey), 0.0, 1.0).astype(np.float32)


def adjust_saturation(img: np.ndarray, factor: float) -> np.ndarray:
    """
    Adjust colour saturation of an RGB image.

    factor=0 → grayscale; factor=1 → unchanged; factor>1 → more vivid.
    """
    img  = _to_float32(img)
    grey = rgb_to_grayscale(img)
    grey3 = grayscale_to_rgb(grey)
    return np.clip(grey3 + factor * (img - grey3), 0.0, 1.0).astype(np.float32)


def adjust_hue(img: np.ndarray, delta: float) -> np.ndarray:
    """
    Shift hue of an RGB image by `delta` (in [-0.5, 0.5]).

    Converts to HSV, shifts H, converts back.
    """
    img  = _to_float32(img)
    hsv  = rgb_to_hsv(img)
    hsv[..., 0] = (hsv[..., 0] + delta) % 1.0
    return np.clip(hsv_to_rgb(hsv), 0.0, 1.0)


def color_jitter(
    img: np.ndarray,
    brightness: float = 0.2,
    contrast:   float = 0.2,
    saturation: float = 0.2,
    hue:        float = 0.05,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Apply random colour jitter (brightness, contrast, saturation, hue).

    Applies each transform in random order with random magnitude sampled
    uniformly within ±factor.

    Parameters
    ----------
    brightness  : max ±fraction to change brightness
    contrast    : max ±fraction to change contrast
    saturation  : max ±fraction to change saturation
    hue         : max ±fraction to shift hue (should be ≤ 0.5)

    Returns
    -------
    float32 array
    """
    if rng is None:
        rng = np.random.default_rng()

    img = _to_float32(img)
    order = rng.permutation(4)

    for op in order:
        if op == 0 and brightness > 0:
            f = float(rng.uniform(1 - brightness, 1 + brightness))
            img = adjust_brightness(img, f)
        elif op == 1 and contrast > 0:
            f = float(rng.uniform(1 - contrast, 1 + contrast))
            img = adjust_contrast(img, f)
        elif op == 2 and saturation > 0:
            f = float(rng.uniform(1 - saturation, 1 + saturation))
            img = adjust_saturation(img, f)
        elif op == 3 and hue > 0:
            d = float(rng.uniform(-hue, hue))
            img = adjust_hue(img, d)

    return img


def random_grayscale(
    img: np.ndarray,
    p: float = 0.1,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Convert to grayscale with probability `p` (keeps 3 channels if RGB input)."""
    if rng is None:
        rng = np.random.default_rng()
    if rng.random() < p and img.ndim == 3 and img.shape[2] == 3:
        grey = rgb_to_grayscale(img)
        return grayscale_to_rgb(grey)
    return img


# ── 12g. Geometric Augmentations ─────────────────────────────────────────────

def random_horizontal_flip(
    img: np.ndarray,
    p: float = 0.5,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Flip left-right with probability `p`."""
    if rng is None:
        rng = np.random.default_rng()
    return np.fliplr(img) if rng.random() < p else img


def random_vertical_flip(
    img: np.ndarray,
    p: float = 0.5,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Flip top-bottom with probability `p`."""
    if rng is None:
        rng = np.random.default_rng()
    return np.flipud(img) if rng.random() < p else img


def random_resized_crop(
    img: np.ndarray,
    output_size: Tuple[int, int],
    scale: Tuple[float, float] = (0.08, 1.0),
    ratio: Tuple[float, float] = (3 / 4, 4 / 3),
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Random crop with random scale and aspect ratio, then resize.

    Matches the behaviour of torchvision.transforms.RandomResizedCrop.

    Parameters
    ----------
    output_size : (H, W) of the returned patch
    scale       : (min_area_fraction, max_area_fraction)
    ratio       : (min_aspect_ratio, max_aspect_ratio)

    Returns
    -------
    float32 array of shape (*output_size[, C])
    """
    if rng is None:
        rng = np.random.default_rng()

    h, w = img.shape[:2]
    area = h * w

    for _ in range(10):   # try up to 10 times
        target_area = float(rng.uniform(*scale)) * area
        log_ratio   = (math.log(ratio[0]), math.log(ratio[1]))
        aspect      = math.exp(float(rng.uniform(*log_ratio)))
        cw = int(round(math.sqrt(target_area * aspect)))
        ch = int(round(math.sqrt(target_area / aspect)))
        if 0 < cw <= w and 0 < ch <= h:
            top  = int(rng.integers(0, h - ch + 1))
            left = int(rng.integers(0, w - cw + 1))
            crop = img[top: top + ch, left: left + cw]
            return resize_image(crop, (output_size[1], output_size[0]))   # PIL uses (W, H)

    # Fallback: centre crop then resize
    crop = center_crop(img, (min(h, w), min(h, w)))
    return resize_image(crop, (output_size[1], output_size[0]))


def shear_image(
    img: np.ndarray,
    shear_x: float = 0.0,
    shear_y: float = 0.0,
) -> np.ndarray:
    """
    Apply affine shear to an image.

    Parameters
    ----------
    shear_x, shear_y : shear factors (e.g. 0.2 for 20% shear)

    Returns
    -------
    float32 array (same shape as input)
    """
    from PIL.Image import AFFINE  # type: ignore
    pil = _as_pil(img)
    w, h = pil.size
    # Affine matrix: [1, shear_x, -shear_x*h/2, shear_y, 1, -shear_y*w/2]
    m = (1, shear_x, -shear_x * h / 2,
         shear_y, 1, -shear_y * w / 2)
    pil = pil.transform((w, h), AFFINE, m, _PILImage.BILINEAR)
    return _from_pil(pil)


def elastic_transform(
    img: np.ndarray,
    alpha: float = 34.0,
    sigma: float = 4.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Apply elastic deformation (Simard et al., 2003).

    Random displacement fields are smoothed with a Gaussian filter to
    produce smooth, locally smooth distortions useful for data augmentation
    in medical / handwriting tasks.

    Parameters
    ----------
    alpha : displacement magnitude scale
    sigma : smoothing sigma for the Gaussian filter

    Returns
    -------
    float32 array (same shape as input)
    """
    from scipy.ndimage import gaussian_filter, map_coordinates  # type: ignore

    if rng is None:
        rng = np.random.default_rng()

    img = _to_float32(img)
    h, w = img.shape[:2]

    dx = gaussian_filter(rng.random((h, w)) * 2 - 1, sigma) * alpha
    dy = gaussian_filter(rng.random((h, w)) * 2 - 1, sigma) * alpha

    gy, gx = np.meshgrid(np.arange(w), np.arange(h))
    indices = (np.clip(gx + dx, 0, h - 1).ravel(),
               np.clip(gy + dy, 0, w - 1).ravel())

    if img.ndim == 2:
        return map_coordinates(img, indices, order=1).reshape(h, w).astype(np.float32)

    channels = [
        map_coordinates(img[..., c], indices, order=1).reshape(h, w)
        for c in range(img.shape[2])
    ]
    return np.stack(channels, axis=-1).astype(np.float32)


# ── 12h. Noise & Filtering ────────────────────────────────────────────────────

def add_gaussian_noise(
    img: np.ndarray,
    std: float = 0.05,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Add zero-mean Gaussian noise with standard deviation `std`."""
    if rng is None:
        rng = np.random.default_rng()
    img = _to_float32(img)
    noise = rng.normal(0.0, std, size=img.shape).astype(np.float32)
    return np.clip(img + noise, 0.0, 1.0)


def add_salt_pepper_noise(
    img: np.ndarray,
    amount: float = 0.02,
    salt_vs_pepper: float = 0.5,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Add salt-and-pepper noise to an image.

    Parameters
    ----------
    amount          : fraction of pixels to corrupt
    salt_vs_pepper  : fraction of corruptions that are 'salt' (1.0)
    """
    if rng is None:
        rng = np.random.default_rng()
    img = _to_float32(img).copy()
    n_corrupt = int(amount * img.size)
    # Salt
    n_salt = int(n_corrupt * salt_vs_pepper)
    coords = tuple(rng.integers(0, s, n_salt) for s in img.shape)
    img[coords] = 1.0
    # Pepper
    n_pepper = n_corrupt - n_salt
    coords = tuple(rng.integers(0, s, n_pepper) for s in img.shape)
    img[coords] = 0.0
    return img


def gaussian_blur(img: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Apply Gaussian blur with given sigma."""
    from scipy.ndimage import gaussian_filter  # type: ignore
    img = _to_float32(img)
    if img.ndim == 2:
        return gaussian_filter(img, sigma).astype(np.float32)
    # Apply per channel
    blurred = np.stack(
        [gaussian_filter(img[..., c], sigma) for c in range(img.shape[2])],
        axis=-1,
    )
    return blurred.astype(np.float32)


def sharpen_image(img: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """
    Sharpen via unsharp masking: out = img + strength * (img − blurred).

    strength=0 → original; strength=1 → standard sharpening.
    """
    blurred = gaussian_blur(img, sigma=1.0)
    sharpened = img + strength * (img - blurred)
    return np.clip(sharpened, 0.0, 1.0).astype(np.float32)


def median_filter(img: np.ndarray, size: int = 3) -> np.ndarray:
    """Apply median filter (good for salt-pepper noise removal)."""
    from scipy.ndimage import median_filter as _mf  # type: ignore
    img = _to_float32(img)
    if img.ndim == 2:
        return _mf(img, size=size).astype(np.float32)
    return np.stack(
        [_mf(img[..., c], size=size) for c in range(img.shape[2])], axis=-1
    ).astype(np.float32)


# ── 12i. Advanced Augmentations ───────────────────────────────────────────────

def cutout(
    img: np.ndarray,
    n_holes: int = 1,
    hole_size: Union[int, Tuple[int, int]] = 32,
    fill_value: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Apply CutOut regularisation (DeVries & Taylor, 2017).

    Randomly masks square patches with a constant fill value.

    Parameters
    ----------
    n_holes    : number of patches to cut
    hole_size  : side length in pixels (int or (H, W) tuple)
    fill_value : fill value (0.0 = black, 0.5 = grey, etc.)

    Returns
    -------
    float32 array (same shape as input)
    """
    if rng is None:
        rng = np.random.default_rng()
    img = _to_float32(img).copy()
    h, w = img.shape[:2]
    hh, hw = (hole_size, hole_size) if isinstance(hole_size, int) else hole_size

    for _ in range(n_holes):
        cy = int(rng.integers(0, h))
        cx = int(rng.integers(0, w))
        y1, y2 = max(0, cy - hh // 2), min(h, cy + hh // 2)
        x1, x2 = max(0, cx - hw // 2), min(w, cx + hw // 2)
        img[y1:y2, x1:x2] = fill_value
    return img


def mixup(
    img1: np.ndarray,
    img2: np.ndarray,
    label1: np.ndarray,
    label2: np.ndarray,
    alpha: float = 0.2,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    MixUp augmentation (Zhang et al., 2018).

    Parameters
    ----------
    img1, img2     : (H, W, C) float32 images
    label1, label2 : one-hot or soft label arrays
    alpha          : Beta distribution parameter (0 = no mixing)

    Returns
    -------
    (mixed_image, mixed_label) as float32 arrays
    """
    if rng is None:
        rng = np.random.default_rng()
    lam = float(rng.beta(alpha, alpha)) if alpha > 0 else 1.0
    mixed_img   = (lam * _to_float32(img1) + (1 - lam) * _to_float32(img2))
    mixed_label = lam * label1.astype(np.float32) + (1 - lam) * label2.astype(np.float32)
    return mixed_img.astype(np.float32), mixed_label


def cutmix(
    img1: np.ndarray,
    img2: np.ndarray,
    label1: np.ndarray,
    label2: np.ndarray,
    alpha: float = 1.0,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    CutMix augmentation (Yun et al., 2019).

    A randomly-sized rectangular patch from img2 is cut and pasted onto img1.
    Labels are mixed proportionally to the patch area.

    Returns
    -------
    (mixed_image, mixed_label)
    """
    if rng is None:
        rng = np.random.default_rng()

    img1 = _to_float32(img1).copy()
    img2 = _to_float32(img2)
    h, w = img1.shape[:2]

    lam = float(rng.beta(alpha, alpha))
    cut_ratio = math.sqrt(1.0 - lam)
    cut_h = int(h * cut_ratio)
    cut_w = int(w * cut_ratio)

    cx = int(rng.integers(0, w))
    cy = int(rng.integers(0, h))
    x1, x2 = max(0, cx - cut_w // 2), min(w, cx + cut_w // 2)
    y1, y2 = max(0, cy - cut_h // 2), min(h, cy + cut_h // 2)

    img1[y1:y2, x1:x2] = img2[y1:y2, x1:x2]
    actual_lam = 1.0 - (y2 - y1) * (x2 - x1) / (h * w)
    mixed_label = (actual_lam * label1.astype(np.float32) +
                   (1 - actual_lam) * label2.astype(np.float32))
    return img1, mixed_label


def random_erasing(
    img: np.ndarray,
    p: float = 0.5,
    scale: Tuple[float, float] = (0.02, 0.33),
    ratio: Tuple[float, float] = (0.3, 3.3),
    value: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Random Erasing augmentation (Zhong et al., 2020).

    Randomly erases a rectangle from the image (like CutOut but with
    randomised aspect ratio and scale).
    """
    if rng is None:
        rng = np.random.default_rng()
    if rng.random() > p:
        return img

    img = _to_float32(img).copy()
    h, w = img.shape[:2]
    area = h * w

    for _ in range(100):
        erase_area = float(rng.uniform(*scale)) * area
        aspect     = float(rng.uniform(*ratio))
        eh = int(round(math.sqrt(erase_area * aspect)))
        ew = int(round(math.sqrt(erase_area / aspect)))
        if eh <= h and ew <= w:
            y = int(rng.integers(0, h - eh + 1))
            x = int(rng.integers(0, w - ew + 1))
            img[y: y + eh, x: x + ew] = value
            return img
    return img


def grid_distortion(
    img: np.ndarray,
    num_steps: int = 5,
    distort_limit: float = 0.3,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Apply grid-based random distortion.

    The image is divided into a (num_steps+1)² grid; each grid point is
    displaced independently, then the entire image is remapped via bilinear
    interpolation.

    Parameters
    ----------
    num_steps     : grid resolution (higher = more local deformations)
    distort_limit : max displacement as a fraction of cell size

    Returns
    -------
    float32 array (same shape as input)
    """
    from scipy.ndimage import map_coordinates  # type: ignore

    if rng is None:
        rng = np.random.default_rng()

    img = _to_float32(img)
    h, w = img.shape[:2]

    # Build distorted grid
    xs = np.linspace(0, w - 1, num_steps + 1)
    ys = np.linspace(0, h - 1, num_steps + 1)
    cell_w = (w - 1) / num_steps
    cell_h = (h - 1) / num_steps

    dxs = xs + rng.uniform(-distort_limit * cell_w,
                             distort_limit * cell_w,
                             size=xs.shape)
    dys = ys + rng.uniform(-distort_limit * cell_h,
                             distort_limit * cell_h,
                             size=ys.shape)
    dxs = np.clip(dxs, 0, w - 1)
    dys = np.clip(dys, 0, h - 1)

    # Interpolate to full resolution
    map_x = np.zeros((h, w), dtype=np.float32)
    map_y = np.zeros((h, w), dtype=np.float32)
    for yi in range(num_steps):
        for xi in range(num_steps):
            patch_x0 = int(round(xs[xi]))
            patch_x1 = int(round(xs[xi + 1]))
            patch_y0 = int(round(ys[yi]))
            patch_y1 = int(round(ys[yi + 1]))
            px = patch_x1 - patch_x0
            py = patch_y1 - patch_y0
            if px <= 0 or py <= 0:
                continue
            gx = np.linspace(dxs[xi], dxs[xi + 1], px, endpoint=False)
            gy = np.linspace(dys[yi], dys[yi + 1], py, endpoint=False)
            for r, gy_val in enumerate(gy):
                for c, gx_val in enumerate(gx):
                    if patch_y0 + r < h and patch_x0 + c < w:
                        map_y[patch_y0 + r, patch_x0 + c] = gy_val
                        map_x[patch_y0 + r, patch_x0 + c] = gx_val

    coords = (map_y.ravel(), map_x.ravel())
    if img.ndim == 2:
        return map_coordinates(img, coords, order=1).reshape(h, w).astype(np.float32)
    return np.stack(
        [map_coordinates(img[..., c], coords, order=1).reshape(h, w)
         for c in range(img.shape[2])],
        axis=-1,
    ).astype(np.float32)


# ── 12j. Histogram & Equalisation ────────────────────────────────────────────

def histogram_equalization(img: np.ndarray) -> np.ndarray:
    """
    Apply global histogram equalisation to a grayscale image.

    Input  : (H, W) float32 in [0,1] or uint8 in [0,255]
    Output : float32 in [0,1]
    """
    u8   = _to_uint8(img if img.ndim == 2 else rgb_to_grayscale(img))
    hist, _ = np.histogram(u8.flatten(), bins=256, range=(0, 256))
    cdf  = hist.cumsum()
    cdf  = (cdf - cdf.min()) * 255 / (cdf.max() - cdf.min())
    eq   = np.interp(u8.flatten(), np.arange(256), cdf).reshape(u8.shape)
    return (eq / 255.0).astype(np.float32)


def clahe(
    img: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """
    Contrast-Limited Adaptive Histogram Equalisation (CLAHE).

    Requires OpenCV (cv2).

    Parameters
    ----------
    img        : (H, W) grayscale or (H, W, 3) RGB, float32/uint8
    clip_limit : threshold for contrast limiting
    tile_grid  : (rows, cols) of the tile grid

    Returns
    -------
    float32 array in [0,1]
    """
    try:
        import cv2  # type: ignore
    except ImportError:
        raise ImportError("OpenCV required for CLAHE: pip install opencv-python")

    u8 = _to_uint8(img)
    _clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)

    if u8.ndim == 2:
        out = _clahe.apply(u8)
    else:
        lab = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB)
        lab[..., 0] = _clahe.apply(lab[..., 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    return out.astype(np.float32) / 255.0


def compute_image_histogram(
    img: np.ndarray,
    bins: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute a per-channel histogram of an image.

    Returns
    -------
    (hist, bin_edges)
    hist      : (C, bins) for RGB or (bins,) for grayscale
    bin_edges : (bins+1,)
    """
    img = _to_float32(img)
    _, edges = np.histogram(img.ravel(), bins=bins, range=(0.0, 1.0))
    if img.ndim == 2:
        hist, _ = np.histogram(img.ravel(), bins=bins, range=(0.0, 1.0))
        return hist, edges
    hists = np.stack([
        np.histogram(img[..., c].ravel(), bins=bins, range=(0.0, 1.0))[0]
        for c in range(img.shape[2])
    ])
    return hists, edges


def plot_image_histogram(
    img: np.ndarray,
    bins: int = 64,
    save_path: Optional[Union[str, Path]] = None,
) -> "plt.Figure":
    """Plot per-channel pixel-value histogram for an image."""
    _require_mpl()
    hist, edges = compute_image_histogram(img, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2

    fig, ax = plt.subplots(figsize=(7, 3))
    if hist.ndim == 1:
        ax.bar(centers, hist, width=edges[1] - edges[0], color="gray", alpha=0.8)
    else:
        colors = ["red", "green", "blue"]
        for c, color in enumerate(colors[:hist.shape[0]]):
            ax.plot(centers, hist[c], color=color, linewidth=1.5, label=color.upper())
        ax.legend(fontsize=8)

    ax.set_xlabel("Pixel value"); ax.set_ylabel("Count")
    ax.set_title("Pixel Value Histogram"); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Plot] Histogram saved → {save_path}")
    return fig


# ── 12k. Patch & Tile Utilities ───────────────────────────────────────────────

def extract_patches(
    img: np.ndarray,
    patch_size: Tuple[int, int],
    stride: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """
    Extract non-overlapping (or strided) patches from an image.

    Parameters
    ----------
    img        : (H, W[, C]) float32
    patch_size : (pH, pW)
    stride     : (sH, sW); defaults to patch_size (non-overlapping)

    Returns
    -------
    np.ndarray of shape (n_patches_H, n_patches_W, pH, pW[, C])
    """
    if stride is None:
        stride = patch_size
    ph, pw = patch_size
    sh, sw = stride
    h, w   = img.shape[:2]

    patches = []
    for y in range(0, h - ph + 1, sh):
        row = []
        for x in range(0, w - pw + 1, sw):
            row.append(img[y: y + ph, x: x + pw])
        if row:
            patches.append(row)
    return np.array(patches)    # shape: (nH, nW, pH, pW[, C])


def reconstruct_from_patches(
    patches: np.ndarray,
    image_size: Tuple[int, int],
    stride: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """
    Reconstruct an image from overlapping patches using averaging.

    Parameters
    ----------
    patches    : (nH, nW, pH, pW[, C]) array from extract_patches
    image_size : (H, W) of the original image
    stride     : (sH, sW) used during extraction

    Returns
    -------
    float32 array of shape (H, W[, C])
    """
    nH, nW, ph, pw = patches.shape[:4]
    has_channel    = patches.ndim == 5
    C              = patches.shape[4] if has_channel else 1

    if stride is None:
        stride = (ph, pw)
    sh, sw   = stride
    H, W     = image_size
    canvas   = np.zeros((H, W, C), dtype=np.float32)
    count    = np.zeros((H, W, C), dtype=np.float32)

    for r in range(nH):
        for c in range(nW):
            y, x = r * sh, c * sw
            patch = patches[r, c]
            if not has_channel:
                patch = patch[..., None]
            canvas[y: y + ph, x: x + pw] += patch
            count[y: y + ph,  x: x + pw] += 1.0

    out = np.where(count > 0, canvas / count, 0.0).astype(np.float32)
    return out[..., 0] if not has_channel else out


# ── 12l. PyTorch-Integrated Preprocessing ────────────────────────────────────

def numpy_to_tensor(img: np.ndarray) -> "torch.Tensor":
    """
    Convert a numpy image (H, W[, C]) float32 [0,1] → torch tensor (C, H, W).

    Grayscale (H, W) → (1, H, W).
    """
    if not _TORCH_AVAILABLE:
        raise RuntimeError("PyTorch required.")
    img = _to_float32(img)
    if img.ndim == 2:
        return torch.from_numpy(img).unsqueeze(0)       # (1, H, W)
    return torch.from_numpy(img).permute(2, 0, 1)       # (H,W,C) → (C,H,W)


def tensor_to_numpy(tensor: "torch.Tensor") -> np.ndarray:
    """
    Convert a torch tensor (C, H, W) or (N, C, H, W) → numpy (H, W, C) or (N, H, W, C).

    Values are clipped to [0, 1].
    """
    t = tensor.detach().cpu().float()
    if t.dim() == 3:
        return np.clip(t.permute(1, 2, 0).numpy(), 0.0, 1.0)
    if t.dim() == 4:
        return np.clip(t.permute(0, 2, 3, 1).numpy(), 0.0, 1.0)
    return t.numpy()


def get_torchvision_transforms(
    mode:          str                          = "train",
    image_size:    Union[int, Tuple[int, int]]  = 224,
    mean:          Tuple[float, ...]            = IMAGENET_MEAN,
    std:           Tuple[float, ...]            = IMAGENET_STD,
    extra_train:   Optional[List]               = None,
    extra_val:     Optional[List]               = None,
) -> "Any":
    """
    Build a standard torchvision transform pipeline.

    Parameters
    ----------
    mode        : 'train' or 'val'/'test'
    image_size  : int (square) or (H, W)
    mean / std  : normalisation constants (default = ImageNet)
    extra_train : additional transforms inserted before ToTensor in train mode
    extra_val   : additional transforms inserted before ToTensor in val mode

    Returns
    -------
    torchvision.transforms.Compose object

    Example
    -------
    train_tf = get_torchvision_transforms("train", image_size=224)
    val_tf   = get_torchvision_transforms("val",   image_size=224)
    dataset  = ImageFolder("data/", transform=train_tf)
    """
    if not _TV_AVAILABLE:
        raise ImportError("torchvision required: pip install torchvision")

    size = (image_size, image_size) if isinstance(image_size, int) else image_size

    if mode == "train":
        base = [
            _TVT.RandomResizedCrop(size),
            _TVT.RandomHorizontalFlip(),
            _TVT.ColorJitter(brightness=0.2, contrast=0.2,
                             saturation=0.2, hue=0.05),
        ]
        if extra_train:
            base.extend(extra_train)
        base += [_TVT.ToTensor(), _TVT.Normalize(mean, std)]
    else:
        resize_to = (int(size[0] * 256 / 224), int(size[1] * 256 / 224))
        base = [_TVT.Resize(resize_to), _TVT.CenterCrop(size)]
        if extra_val:
            base.extend(extra_val)
        base += [_TVT.ToTensor(), _TVT.Normalize(mean, std)]

    return _TVT.Compose(base)


def apply_tta(
    model: "nn.Module",
    img_tensor: "torch.Tensor",
    tta_transforms: Optional[List[Callable]] = None,
    device: str = "cpu",
) -> "torch.Tensor":
    """
    Test-Time Augmentation: average predictions over multiple augmented views.

    Parameters
    ----------
    model           : PyTorch model (should output logits)
    img_tensor      : (C, H, W) or (1, C, H, W) tensor
    tta_transforms  : list of callables; each takes a tensor and returns a tensor.
                      Defaults to: original + h-flip.
    device          : target device

    Returns
    -------
    Averaged output tensor of shape (1, num_classes)
    """
    if not _TORCH_AVAILABLE:
        raise RuntimeError("PyTorch required.")

    if tta_transforms is None:
        tta_transforms = [
            lambda x: x,
            lambda x: torch.flip(x, dims=[-1]),   # h-flip
        ]

    if img_tensor.dim() == 3:
        img_tensor = img_tensor.unsqueeze(0)

    model = model.to(device).eval()
    preds = []
    with torch.no_grad():
        for tf in tta_transforms:
            aug = tf(img_tensor.to(device))
            preds.append(model(aug))

    return torch.stack(preds).mean(dim=0)


# ── 12m. Visualisation Helpers for Preprocessing ─────────────────────────────

def show_augmentation_grid(
    img: np.ndarray,
    augment_fn: Callable[[np.ndarray], np.ndarray],
    n: int = 8,
    save_path: Optional[Union[str, Path]] = None,
    figsize: Optional[Tuple[int, int]] = None,
) -> "plt.Figure":
    """
    Display `n` independent augmented versions of the same image in a grid.

    Parameters
    ----------
    img         : (H, W[, C]) float32 source image
    augment_fn  : callable that takes an image array and returns augmented array
    n           : number of augmented samples to show
    save_path   : optional save path

    Returns
    -------
    matplotlib Figure
    """
    _require_mpl()
    cols = min(n, 8)
    rows = math.ceil(n / cols) + 1   # +1 for the original at the top
    figsize = figsize or (cols * 2, rows * 2)

    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    axes      = np.array(axes).reshape(rows, cols)

    cmap = "gray" if img.ndim == 2 else None

    # Top row: original (tiled)
    for c in range(cols):
        axes[0, c].imshow(np.clip(img, 0, 1), cmap=cmap)
        axes[0, c].set_title("Original" if c == 0 else "", fontsize=7)
        axes[0, c].axis("off")

    # Remaining rows: augmented
    for i in range(n):
        r = i // cols + 1
        c = i %  cols
        aug = augment_fn(img)
        axes[r, c].imshow(np.clip(aug, 0, 1), cmap=cmap)
        axes[r, c].set_title(f"aug {i+1}", fontsize=7)
        axes[r, c].axis("off")

    plt.suptitle("Augmentation Grid", fontsize=11)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Plot] Augmentation grid saved → {save_path}")
    return fig


def show_preprocessing_pipeline(
    img: np.ndarray,
    steps: List[Tuple[str, Callable[[np.ndarray], np.ndarray]]],
    save_path: Optional[Union[str, Path]] = None,
) -> "plt.Figure":
    """
    Visualise a sequence of preprocessing steps applied one at a time.

    Parameters
    ----------
    img   : source image
    steps : list of (label, transform_fn) pairs
    save_path : optional save path

    Returns
    -------
    matplotlib Figure showing original + each intermediate result

    Example
    -------
    show_preprocessing_pipeline(img, [
        ("Resize",      lambda x: resize_image(x, (128, 128))),
        ("H-Flip",      flip_horizontal),
        ("ColorJitter", lambda x: color_jitter(x, brightness=0.3)),
        ("Normalize",   normalize_imagenet),
    ])
    """
    _require_mpl()
    n = len(steps) + 1
    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3))

    current = _to_float32(img)
    cmap    = "gray" if current.ndim == 2 else None
    display_imgs = [("Original", current)]

    for label, fn in steps:
        current = fn(current)
        # Clip / normalise for display even if values went outside [0,1]
        disp = min_max_scale(current) if (current.min() < 0 or current.max() > 1) else current
        display_imgs.append((label, disp))

    for ax, (label, dimg) in zip(axes, display_imgs):
        ax.imshow(np.clip(dimg, 0, 1), cmap=cmap)
        ax.set_title(label, fontsize=8)
        ax.axis("off")

    plt.suptitle("Preprocessing Pipeline", fontsize=11)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Plot] Pipeline visualisation saved → {save_path}")
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# ██████████████████████  EXAMPLE USAGE  ██████████████████████████████████████
# ══════════════════════════════════════════════════════════════════════════════
#
# To run this example:
#   python dl_utils.py
#
if __name__ == "__main__":
    print("\n" + "▀" * 65)
    print("  dl_utils — Small PyTorch Demo")
    print("▄" * 65 + "\n")

    # ── Reproducibility ──────────────────────────────────────────────────────
    set_seed(42)

    # ── Hardware info ─────────────────────────────────────────────────────────
    print_hardware_info()

    # ── Tiny CNN model ────────────────────────────────────────────────────────
    device = "cuda" if (_TORCH_AVAILABLE and torch.cuda.is_available()) else "cpu"

    class TinyCNN(nn.Module):
        def __init__(self, num_classes: int = 10):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                nn.AdaptiveAvgPool2d(4),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(64 * 4 * 4, 128), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(128, num_classes),
            )

        def forward(self, x):
            return self.classifier(self.features(x))

    model = TinyCNN(num_classes=10).to(device)

    # ── Model inspection ──────────────────────────────────────────────────────
    print_model_summary(model)
    mem_mb = estimate_model_memory_mb(model)
    print(f"  Estimated weight memory: {mem_mb:.2f} MB\n")

    # FLOPs estimate
    dummy_input = torch.randn(1, 1, 28, 28, device=device)
    flops = estimate_flops(model, dummy_input)
    print(f"  Estimated FLOPs (single image): {flops:,}\n")

    # ── Synthetic training loop ───────────────────────────────────────────────
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset

    N_TRAIN = 512
    N_VAL   = 128
    EPOCHS  = 12

    # Random MNIST-like data
    x_train = torch.randn(N_TRAIN, 1, 28, 28)
    y_train = torch.randint(0, 10, (N_TRAIN,))
    x_val   = torch.randn(N_VAL, 1, 28, 28)
    y_val   = torch.randint(0, 10, (N_VAL,))

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=64, shuffle=True)
    val_loader   = DataLoader(TensorDataset(x_val,   y_val),   batch_size=64)

    criterion  = nn.CrossEntropyLoss()
    optimizer  = optim.Adam(model.parameters(), lr=1e-3)
    scheduler  = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    history    = TrainingHistory()
    checkpointer = Checkpointer("./demo_checkpoints", monitor="val_loss", mode="min")
    early_stop   = EarlyStopping(patience=5, mode="min")

    print("  Training …")
    for epoch in range(1, EPOCHS + 1):
        # ── Train ─────────────────────────────────────────────────────────
        model.train()
        train_loss = AverageMeter("train_loss")
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss   = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss.update(loss.item(), n=len(yb))

        # ── Validate ──────────────────────────────────────────────────────
        model.eval()
        val_loss = AverageMeter("val_loss")
        all_preds, all_true = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss   = criterion(logits, yb)
                val_loss.update(loss.item(), n=len(yb))
                all_preds.append(logits.argmax(1).cpu().numpy())
                all_true.append(yb.cpu().numpy())

        val_preds = np.concatenate(all_preds)
        val_true  = np.concatenate(all_true)
        metrics   = compute_classification_metrics(val_true, val_preds)

        history.update(
            epoch      = epoch,
            train_loss = train_loss.avg,
            val_loss   = val_loss.avg,
            val_acc    = metrics["accuracy"],
            val_f1     = metrics["f1"],
        )
        history.print_last()
        checkpointer.save(model, optimizer, epoch=epoch, score=val_loss.avg)
        scheduler.step()

        if early_stop.step(val_loss.avg):
            print(f"\n  ⏹ Early stopping at epoch {epoch}")
            break

    # ── Save history ─────────────────────────────────────────────────────────
    Path("demo_output").mkdir(exist_ok=True)
    history.to_csv("demo_output/history.csv")
    history.to_json("demo_output/history.json")

    # ── Metrics & confusion matrix ────────────────────────────────────────────
    print("\n  Final classification metrics:")
    final_metrics = compute_classification_metrics(val_true, val_preds)
    for k, v in final_metrics.items():
        print(f"    {k:<12}: {v:.4f}")

    cm = compute_confusion_matrix(val_true, val_preds, num_classes=10)

    # ── Dataset analysis ──────────────────────────────────────────────────────
    print_dataset_analysis(y_train.numpy(), class_names=[str(i) for i in range(10)])

    # ── Experiment tracker ────────────────────────────────────────────────────
    tracker = ExperimentTracker("demo")
    best_ep, best_loss_val = history.best_epoch("val_loss", mode="min")
    tracker.log(
        "tinyCNN_adam",
        lr       = 1e-3,
        epochs   = epoch,
        best_val_loss = round(best_loss_val, 4),
        **{f"final_{k}": round(v, 4) for k, v in final_metrics.items()},
    )
    tracker.print_summary()
    tracker.to_json("demo_output/experiments.json")

    # ── Visualization (only if matplotlib present) ────────────────────────────
    if _MPL_AVAILABLE:
        plot_training_curves(history, save_path="demo_output/training_curves.png")
        plot_confusion_matrix(cm, class_names=[str(i) for i in range(10)],
                              save_path="demo_output/confusion_matrix.png")

        # Feature maps from the first conv block
        model.eval()
        with torch.no_grad():
            feat = model.features[:2](dummy_input.to(device))  # after first Conv+BN
        plot_feature_maps(feat, save_path="demo_output/feature_maps.png")

        # Embedding visualisation (just use random vecs as placeholder)
        fake_embeds = np.random.randn(200, 64)
        fake_labels = np.random.randint(0, 10, 200)
        plot_embeddings(
            fake_embeds, labels=fake_labels,
            class_names=[str(i) for i in range(10)],
            method="pca",
            save_path="demo_output/embeddings.png",
        )

        # Reconstruction grid (random, just as shape demo)
        fake_imgs  = np.random.rand(8, 28, 28)
        fake_recon = np.clip(fake_imgs + np.random.randn(8, 28, 28) * 0.1, 0, 1)
        plot_reconstructions(fake_imgs, fake_recon, save_path="demo_output/reconstructions.png")

        plt.close("all")
        print("\n  All plots saved to demo_output/")

    # ── Benchmark ─────────────────────────────────────────────────────────────
    benchmark_model_throughput(model, input_shape=(32, 1, 28, 28), device=device)

    # ── Export metrics ────────────────────────────────────────────────────────
    save_metrics_csv(final_metrics,        "demo_output/final_metrics.csv")
    save_metrics_json(history.to_dict(),   "demo_output/full_history.json")

    print("\n✓ Demo complete. Outputs written to ./demo_output/\n")