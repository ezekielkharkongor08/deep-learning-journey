# Minimum required imports

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def analyze_dataset_labels(
    labels: Sequence[int],
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Compute label distribution statistics for a classification dataset.

    Parameters
    ----------
    labels : Sequence[int]
        Class labels as integer indices.
    class_names : Optional[List[str]]
        Optional class names aligned with class indices.

    Returns
    -------
    Dict[str, Any]
        Dictionary containing sample count, class count,
        label frequencies, and imbalance ratio.
    """
    label_array = np.asarray(labels, dtype=int)

    unique_classes, class_counts = np.unique(
        label_array,
        return_counts=True,
    )

    class_frequencies = class_counts / class_counts.sum()

    min_class_count = class_counts.min()
    max_class_count = class_counts.max()

    if max_class_count == 0:
        imbalance_ratio = 0.0
    else:
        imbalance_ratio = max_class_count / min_class_count

    analysis_result = {
        "n_samples": int(label_array.size),
        "n_classes": int(len(unique_classes)),
        "counts": {
            int(class_index): int(sample_count)
            for class_index, sample_count in zip(
                unique_classes,
                class_counts,
            )
        },
        "frequencies": {
            int(class_index): float(frequency)
            for class_index, frequency in zip(
                unique_classes,
                class_frequencies,
            )
        },
        "imbalance_ratio": float(imbalance_ratio),
    }

    if class_names:
        analysis_result["class_names"] = {
            int(class_index): class_names[class_index]
            for class_index in unique_classes
            if class_index < len(class_names)
        }

    return analysis_result


def print_dataset_analysis(
    labels: Sequence[int],
    class_names: Optional[List[str]] = None,
) -> None:
    """
    Print a formatted summary of dataset label statistics.
    """
    dataset_info = analyze_dataset_labels(
        labels=labels,
        class_names=class_names,
    )

    separator = "─" * 50

    print(f"\n{separator}")
    print(
        f"  Dataset Analysis "
        f"({dataset_info['n_samples']} samples, "
        f"{dataset_info['n_classes']} classes)"
    )
    print(separator)

    class_name_mapping = dataset_info.get(
        "class_names",
        {},
    )

    for class_index, sample_count in dataset_info["counts"].items():

        class_name = class_name_mapping.get(
            class_index,
            f"Class {class_index}",
        )

        percentage = (
            dataset_info["frequencies"][class_index] * 100
        )

        distribution_bar = "█" * int(percentage / 2)

        print(
            f"  {class_name:>20s} | "
            f"{sample_count:>6d} | "
            f"{percentage:5.1f}%  "
            f"{distribution_bar}"
        )

    print(
        f"  Imbalance ratio: "
        f"{dataset_info['imbalance_ratio']:.2f}x"
    )
    print(f"{separator}\n")


def compute_dataset_statistics(
    data: np.ndarray,
    axis: Optional[Tuple[int, ...]] = None,
) -> Dict[str, np.ndarray]:
    """
    Compute dataset statistics such as mean, standard deviation,
    minimum, and maximum values.

    Parameters
    ----------
    data : np.ndarray
        Dataset array.
        Common shapes:
        - (N, C, H, W)
        - (N, D)

    axis : Optional[Tuple[int, ...]]
        Axes to reduce over.

    Returns
    -------
    Dict[str, np.ndarray]
        Dictionary containing:
        - mean
        - std
        - min
        - max
    """
    if axis is None:
        # For image data, keep the channel dimension.
        if data.ndim == 4:
            axis = (0, 2, 3)

        # For tabular/features data, compute statistics
        # across all samples.
        else:
            axis = tuple(range(data.ndim - 1))

    statistics = {
        "mean": data.mean(axis=axis),
        "std": data.std(axis=axis),
        "min": data.min(axis=axis),
        "max": data.max(axis=axis),
    }

    return statistics