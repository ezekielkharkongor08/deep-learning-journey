# test_model_inspection.py

import torch
import torch.nn as nn

from model_inspection import (
    count_parameters,
    print_model_summary,
    estimate_model_memory_mb,
    estimate_flops,
    get_layer_output_shapes,
)


class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(
                in_channels=3,
                out_channels=16,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm2d(16),
            nn.ReLU(),

            nn.Conv2d(
                in_channels=16,
                out_channels=32,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.classifier = nn.Linear(
            in_features=32,
            out_features=10,
        )

    def forward(self, inputs):
        outputs = self.features(inputs)
        outputs = torch.flatten(outputs, start_dim=1)
        outputs = self.classifier(outputs)
        return outputs


def main():

    model = SimpleCNN()

    input_tensor = torch.randn(
        1,   # Batch size
        3,   # Channels
        32,  # Height
        32,  # Width
    )

    print("\n" + "=" * 70)
    print("TEST 1: PARAMETER COUNT")
    print("=" * 70)

    parameter_info = count_parameters(model)

    print(parameter_info)

    print("\n" + "=" * 70)
    print("TEST 2: MODEL SUMMARY")
    print("=" * 70)

    print_model_summary(model)

    print("\n" + "=" * 70)
    print("TEST 3: MEMORY ESTIMATION")
    print("=" * 70)

    memory_mb = estimate_model_memory_mb(model)

    print(f"Estimated Memory: {memory_mb:.4f} MB")

    print("\n" + "=" * 70)
    print("TEST 4: FLOPS ESTIMATION")
    print("=" * 70)

    flops = estimate_flops(
        model=model,
        input_tensor=input_tensor,
    )

    print(f"Estimated FLOPs: {flops:,}")

    print("\n" + "=" * 70)
    print("TEST 5: LAYER OUTPUT SHAPES")
    print("=" * 70)

    output_shapes = get_layer_output_shapes(
        model=model,
        input_tensor=input_tensor,
    )

    for layer_name, shape in output_shapes.items():
        print(f"{layer_name:<30} {shape}")


if __name__ == "__main__":
    main()