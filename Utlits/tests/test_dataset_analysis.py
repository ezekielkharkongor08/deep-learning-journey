import numpy as np

# Import your functions
from dataset_analysis import (
    analyze_dataset_labels,
    print_dataset_analysis,
    compute_dataset_statistics,
)


def main():

    print("=" * 60)
    print("TEST 1: LABEL ANALYSIS")
    print("=" * 60)

    labels = [
        0, 0, 0, 0,
        1, 1, 1,
        2, 2,
        3
    ]

    class_names = [
        "Cat",
        "Dog",
        "Bird",
        "Horse",
    ]

    analysis = analyze_dataset_labels(
        labels=labels,
        class_names=class_names,
    )

    print("Returned Dictionary:")
    print(analysis)

    print("\n" + "=" * 60)
    print("TEST 2: PRETTY PRINT")
    print("=" * 60)

    print_dataset_analysis(
        labels=labels,
        class_names=class_names,
    )

    print("=" * 60)
    print("TEST 3: IMAGE DATASET STATISTICS")
    print("=" * 60)

    # Shape: (N=5, C=3, H=32, W=32)
    image_data = np.random.rand(
        5,
        3,
        32,
        32,
    ).astype(np.float32)

    image_stats = compute_dataset_statistics(
        image_data
    )

    print("Mean:")
    print(image_stats["mean"])

    print("\nStd:")
    print(image_stats["std"])

    print("\nMin:")
    print(image_stats["min"])

    print("\nMax:")
    print(image_stats["max"])

    print("\n" + "=" * 60)
    print("TEST 4: FEATURE DATASET STATISTICS")
    print("=" * 60)

    # Shape: (N=100, D=4)
    feature_data = np.random.rand(
        100,
        4,
    ).astype(np.float32)

    feature_stats = compute_dataset_statistics(
        feature_data
    )

    print("Mean:")
    print(feature_stats["mean"])

    print("\nStd:")
    print(feature_stats["std"])

    print("\nMin:")
    print(feature_stats["min"])

    print("\nMax:")
    print(feature_stats["max"])


if __name__ == "__main__":
    main()