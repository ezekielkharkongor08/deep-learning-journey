import random
import numpy as np
import torch

# Import your functions
from reproducibility import (
    set_seed,
    get_reproducibility_state,
    restore_reproducibility_state,
)


def main():
    print("=" * 60)
    print("Testing set_seed()")
    print("=" * 60)

    set_seed(42)

    python_random_1 = random.random()
    numpy_random_1 = np.random.rand()
    torch_random_1 = torch.rand(1).item()

    set_seed(42)

    python_random_2 = random.random()
    numpy_random_2 = np.random.rand()
    torch_random_2 = torch.rand(1).item()

    print(f"Python Random Match : {python_random_1 == python_random_2}")
    print(f"NumPy Random Match  : {numpy_random_1 == numpy_random_2}")
    print(f"PyTorch Random Match: {torch_random_1 == torch_random_2}")

    print("\n" + "=" * 60)
    print("Testing state save/restore")
    print("=" * 60)

    set_seed(123)

    saved_state = get_reproducibility_state()

    first_python = random.random()
    first_numpy = np.random.rand()
    first_torch = torch.rand(1).item()

    restore_reproducibility_state(saved_state)

    second_python = random.random()
    second_numpy = np.random.rand()
    second_torch = torch.rand(1).item()

    print(f"Python State Restored : {first_python == second_python}")
    print(f"NumPy State Restored  : {first_numpy == second_numpy}")
    print(f"PyTorch State Restored: {first_torch == second_torch}")

    print("\n" + "=" * 60)
    print("Sample Values")
    print("=" * 60)

    print(f"Python Random : {first_python}")
    print(f"NumPy Random  : {first_numpy}")
    print(f"PyTorch Random: {first_torch}")


if __name__ == "__main__":
    main()