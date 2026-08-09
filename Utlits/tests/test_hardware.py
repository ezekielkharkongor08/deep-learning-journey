from hardware import (
    get_hardware_info,
    print_hardware_info,
    get_gpu_memory_usage,
    print_gpu_memory,
)

# Get hardware information as a dictionary
hardware_info = get_hardware_info()

print("\nReturned Dictionary:")
print(hardware_info)

print("\n" + "=" * 60)

# Pretty formatted output
print_hardware_info()

print("\n" + "=" * 60)

# Get GPU memory information as a list
gpu_memory_stats = get_gpu_memory_usage()

print("\nGPU Memory Dictionary:")
print(gpu_memory_stats)

print("\n" + "=" * 60)

# Pretty formatted GPU memory output
print_gpu_memory()