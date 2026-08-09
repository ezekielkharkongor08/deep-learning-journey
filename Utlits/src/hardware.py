import os
import platform
import sys

from typing import Any, Dict, List

import psutil
import torch


def get_hardware_info() -> Dict[str, Any]:
    """
    Return information about CPU, RAM and GPU.
    """

    hardware_info = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "ram_gb": None,
        "gpus": [],
    }

    # Get RAM information
    memory_info = psutil.virtual_memory()
    hardware_info["ram_gb"] = round(memory_info.total / 1e9, 2)

    # Get GPU information
    if torch.cuda.is_available():

        gpu_count = torch.cuda.device_count()

        for gpu_index in range(gpu_count):

            gpu_properties = torch.cuda.get_device_properties(gpu_index)

            gpu_info = {
                "index": gpu_index,
                "name": gpu_properties.name,
                "vram_gb": round(
                    gpu_properties.total_memory / 1e9,
                    2
                ),
                "sm_count": gpu_properties.multi_processor_count,
                "cuda_cap": (
                    f"{gpu_properties.major}."
                    f"{gpu_properties.minor}"
                ),
            }

            hardware_info["gpus"].append(gpu_info)

    return hardware_info


def print_hardware_info() -> None:
    """
    Print hardware information.
    """

    hardware_info = get_hardware_info()

    print("\n" + "=" * 50)
    print("Hardware Summary")
    print("=" * 50)

    print(f"Platform : {hardware_info['platform']}")
    print(f"Python   : {hardware_info['python']}")
    print(f"CPUs     : {hardware_info['cpu_count']}")

    if hardware_info["ram_gb"] is not None:
        print(f"RAM      : {hardware_info['ram_gb']} GB")

    if hardware_info["gpus"]:

        for gpu_info in hardware_info["gpus"]:

            print(
                f"GPU [{gpu_info['index']}] : "
                f"{gpu_info['name']} "
                f"({gpu_info['vram_gb']} GB VRAM, "
                f"CUDA {gpu_info['cuda_cap']})"
            )

    else:
        print("GPU      : None detected")

    print("=" * 50)


def get_gpu_memory_usage() -> List[Dict[str, float]]:
    """
    Return allocated and reserved GPU memory.
    """

    if not torch.cuda.is_available():
        return []

    gpu_memory_stats = []

    gpu_count = torch.cuda.device_count()

    for gpu_index in range(gpu_count):

        allocated_memory = round(
            torch.cuda.memory_allocated(gpu_index) / 1e9,
            3
        )

        reserved_memory = round(
            torch.cuda.memory_reserved(gpu_index) / 1e9,
            3
        )

        gpu_memory_stats.append(
            {
                "device": gpu_index,
                "allocated_gb": allocated_memory,
                "reserved_gb": reserved_memory,
            }
        )

    return gpu_memory_stats


def print_gpu_memory() -> None:
    """
    Print GPU memory usage.
    """

    gpu_memory_stats = get_gpu_memory_usage()

    if not gpu_memory_stats:
        print("No CUDA devices detected.")
        return

    print("\nGPU Memory Usage")

    for gpu_info in gpu_memory_stats:

        print(
            f"GPU {gpu_info['device']} | "
            f"Allocated: {gpu_info['allocated_gb']:.3f} GB | "
            f"Reserved: {gpu_info['reserved_gb']:.3f} GB"
        )


if __name__ == "__main__":

    print_hardware_info()

    print("\n")

    print_gpu_memory()

    print("\n")

    print("PyTorch Version :", torch.__version__)
    print("CUDA Version    :", torch.version.cuda)
    print("CUDA Available  :", torch.cuda.is_available())
    print("Device Count    :", torch.cuda.device_count())

    if torch.cuda.is_available():

        print(
            "GPU Name        :",
            torch.cuda.get_device_name(0)
        )