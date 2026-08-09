# Minimum required imports

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """
    Count total, trainable, and non-trainable parameters in a model.

    Parameters
    ----------
    model : nn.Module
        PyTorch model.

    Returns
    -------
    Dict[str, int]
        Dictionary containing parameter counts.
    """
    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    parameter_info = {
        "total": total_parameters,
        "trainable": trainable_parameters,
        "non_trainable": total_parameters - trainable_parameters,
    }

    return parameter_info


def print_model_summary(
    model: nn.Module,
    input_size: Optional[Tuple[int, ...]] = None,
) -> None:
    """
    Print a concise summary of model layers and parameter counts.

    Parameters
    ----------
    model : nn.Module
        PyTorch model.
    input_size : Optional[Tuple[int, ...]]
        Reserved for future use.
    """
    parameter_info = count_parameters(model)

    separator = "═" * 65
    sub_separator = "─" * 65

    print(f"\n{separator}")
    print(f"  Model: {model.__class__.__name__}")
    print(sub_separator)
    print(f"  {'Layer':<35} {'Type':<20} {'Params':>8}")
    print(sub_separator)

    for layer_name, layer_module in model.named_modules():

        # Skip the root model
        if layer_name == "":
            continue

        # Only show leaf modules
        if list(layer_module.children()):
            continue

        layer_parameter_count = sum(
            parameter.numel()
            for parameter in layer_module.parameters(
                recurse=False
            )
        )

        print(
            f"  {layer_name:<35} "
            f"{layer_module.__class__.__name__:<20} "
            f"{layer_parameter_count:>8,}"
        )

    print(sub_separator)
    print(
        f"  Total parameters   : "
        f"{parameter_info['total']:>15,}"
    )
    print(
        f"  Trainable          : "
        f"{parameter_info['trainable']:>15,}"
    )
    print(
        f"  Non-trainable      : "
        f"{parameter_info['non_trainable']:>15,}"
    )
    print(f"{separator}\n")


def estimate_model_memory_mb(
    model: nn.Module,
    dtype_bytes: int = 4,
) -> float:
    """
    Estimate model parameter memory usage in MB.

    Parameters
    ----------
    model : nn.Module
        PyTorch model.
    dtype_bytes : int
        Number of bytes per parameter.
        Examples:
        - float32 = 4
        - float16 = 2

    Returns
    -------
    float
        Estimated memory usage in MB.
    """
    total_parameters = count_parameters(model)["total"]

    memory_mb = (
        total_parameters * dtype_bytes
    ) / (1024 ** 2)

    return memory_mb


def estimate_flops(
    model: nn.Module,
    input_tensor: torch.Tensor,
) -> int:
    """
    Estimate forward-pass FLOPs using hooks.

    Supported layers:
    - Conv2d
    - Linear
    - BatchNorm2d

    Returns
    -------
    int
        Approximate FLOPs.
    """
    flops_counter = {"total": 0}
    hook_handles = []

    def conv2d_hook(
        module: nn.Conv2d,
        inputs,
        outputs,
    ) -> None:
        batch_size, output_channels, output_height, output_width = (
            outputs.shape
        )

        if isinstance(module.kernel_size, tuple):
            kernel_height, kernel_width = (
                module.kernel_size
            )
        else:
            kernel_height = module.kernel_size
            kernel_width = module.kernel_size

        input_channels = (
            module.in_channels // module.groups
        )

        layer_flops = (
            2
            * input_channels
            * kernel_height
            * kernel_width
            * output_channels
            * output_height
            * output_width
            * batch_size
        )

        flops_counter["total"] += int(layer_flops)

    def linear_hook(
        module: nn.Linear,
        inputs,
        outputs,
    ) -> None:
        batch_size = inputs[0].shape[0]

        layer_flops = (
            2
            * module.in_features
            * module.out_features
            * batch_size
        )

        flops_counter["total"] += int(layer_flops)

    def batchnorm_hook(
        module: nn.BatchNorm2d,
        inputs,
        outputs,
    ) -> None:
        layer_flops = 2 * outputs.numel()

        flops_counter["total"] += int(layer_flops)

    for layer_module in model.modules():

        if isinstance(layer_module, nn.Conv2d):
            hook_handles.append(
                layer_module.register_forward_hook(
                    conv2d_hook
                )
            )

        elif isinstance(layer_module, nn.Linear):
            hook_handles.append(
                layer_module.register_forward_hook(
                    linear_hook
                )
            )

        elif isinstance(layer_module, nn.BatchNorm2d):
            hook_handles.append(
                layer_module.register_forward_hook(
                    batchnorm_hook
                )
            )

    model.eval()

    with torch.no_grad():
        model(input_tensor)

    for hook_handle in hook_handles:
        hook_handle.remove()

    return flops_counter["total"]


def get_layer_output_shapes(
    model: nn.Module,
    input_tensor: torch.Tensor,
) -> Dict[str, Tuple]:
    """
    Record output shapes for all model layers.

    Parameters
    ----------
    model : nn.Module
        PyTorch model.
    input_tensor : torch.Tensor
        Input tensor for a forward pass.

    Returns
    -------
    Dict[str, Tuple]
        Mapping of layer name to output shape.
    """
    output_shapes: Dict[str, Tuple] = {}
    hook_handles = []

    def create_shape_hook(
        layer_name: str,
    ):
        def shape_hook(
            module,
            inputs,
            outputs,
        ):
            if isinstance(outputs, torch.Tensor):
                output_shapes[layer_name] = tuple(
                    outputs.shape
                )

        return shape_hook

    for layer_name, layer_module in model.named_modules():

        if layer_name:
            hook_handles.append(
                layer_module.register_forward_hook(
                    create_shape_hook(layer_name)
                )
            )

    model.eval()

    with torch.no_grad():
        model(input_tensor)

    for hook_handle in hook_handles:
        hook_handle.remove()

    return output_shapes