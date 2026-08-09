import os
import random
from typing import Any, Dict

import numpy as np
import torch

try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """
    Set all random seeds for reproducibility.

    Parameters
    ----------
    seed : int
        Random seed value.
    deterministic : bool
        If True, enables deterministic CUDA behavior.
        This may reduce performance for some operations.
    """
    # Python random seed
    random.seed(seed)

    # NumPy random seed
    np.random.seed(seed)

    # Python hash seed
    os.environ["PYTHONHASHSEED"] = str(seed)

    if _TORCH_AVAILABLE:
        # PyTorch CPU seed
        torch.manual_seed(seed)

        # PyTorch CUDA seeds
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        # Enable deterministic behavior when requested
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    print(
        f"[Seed] All seeds set to {seed} "
        f"(deterministic={deterministic})"
    )


def get_reproducibility_state() -> Dict[str, Any]:
    """
    Capture the current random state for Python, NumPy, and PyTorch.

    Returns
    -------
    Dict[str, Any]
        Dictionary containing all available random states.
    """
    reproducibility_state: Dict[str, Any] = {
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }

    if _TORCH_AVAILABLE:
        reproducibility_state["torch"] = torch.get_rng_state()

        if torch.cuda.is_available():
            reproducibility_state["torch_cuda"] = (
                torch.cuda.get_rng_state_all()
            )

    return reproducibility_state


def restore_reproducibility_state(
    state: Dict[str, Any]
) -> None:
    """
    Restore a previously captured random state.
    """
    # Restore NumPy state
    np.random.set_state(state["numpy"])

    # Restore Python random state
    random.setstate(state["python"])

    if _TORCH_AVAILABLE and "torch" in state:
        # Restore PyTorch CPU state
        torch.set_rng_state(state["torch"])

        # Restore PyTorch CUDA state
        if (
            torch.cuda.is_available()
            and "torch_cuda" in state
        ):
            torch.cuda.set_rng_state_all(
                state["torch_cuda"]
            )