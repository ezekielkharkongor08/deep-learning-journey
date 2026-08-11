# Deep Learning Utilities & Test Suite (`Utlits`)

**Focus:** Engineering reusable, modular, and **unit-tested** Python utilities for production-style Deep Learning workflows—covering hardware diagnostics, deterministic reproducibility, dataset profiling, model inspection, and training loop management.

## Key Skills Demonstrated
- **Software Engineering for ML:** Writing clean, type-annotated, modular Python packages (`src/`) separated from automated `pytest` unit tests (`tests/`).
- **Reproducibility & Diagnostics:** Deterministic seeding across `random`, `numpy`, and `torch`, plus CPU/RAM/CUDA hardware inspection.
- **Training Infrastructure:** Implementing `TrainingHistory` (CSV/JSON logging), `AverageMeter`, `EarlyStopping`, and `Checkpointer` utilities verified by automated tests.

## Folder Structure

```text
Utlits/
├── src/
│   ├── dataset_analysis.py
│   ├── hardware.py
│   ├── model_inspection.py
│   ├── reproducibility.py
│   ├── training_utilities.py
│   └── utlits.py
├── tests/
│   ├── conftest.py
│   ├── test_dataset_analysis.py
│   ├── test_hardware.py
│   ├── test_model_inspection.py
│   ├── test_reproducibility.py
│   └── test_training_utilities.py
└── README.md
```

## Modules Breakdown (`src/`)

| Module | Test File | What It Does |
| :--- | :--- | :--- |
| [hardware.py](src/hardware.py) | [test_hardware.py](tests/test_hardware.py) | Inspects CPU, RAM (`psutil`), CUDA/GPU availability, and device properties. |
| [reproducibility.py](src/reproducibility.py) | [test_reproducibility.py](tests/test_reproducibility.py) | Enforces deterministic random seeds across `random`, `numpy`, and `torch` (CPU/CUDA). |
| [dataset_analysis.py](src/dataset_analysis.py) | [test_dataset_analysis.py](tests/test_dataset_analysis.py) | Computes dataset summary statistics, shapes, and class distributions. |
| [model_inspection.py](src/model_inspection.py) | [test_model_inspection.py](tests/test_model_inspection.py) | Summarizes PyTorch model architectures, layer shapes, and trainable vs. total parameter counts. |
| [training_utilities.py](src/training_utilities.py) | [test_training_utilities.py](tests/test_training_utilities.py) | Provides `TrainingHistory` (CSV/JSON export), `AverageMeter`, `EarlyStopping`, and `Checkpointer`. |
| [utlits.py](src/utlits.py) | — | Comprehensive consolidated deep learning utility library. |

## Running Tests

```bash
pytest Utlits/tests -v
```
