# Deep Learning Utilities (`Utlits`)

Modular Python utilities for hardware/GPU inspection, reproducibility, dataset analysis, model inspection, and training helpers, accompanied by `pytest` unit tests.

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

## Modules Overview (`src/`)

| Module | Description |
| :--- | :--- |
| [hardware.py](src/hardware.py) | Inspects CPU, RAM, CUDA/GPU availability, device properties, and system hardware stats. |
| [reproducibility.py](src/reproducibility.py) | Sets deterministic random seeds across Python `random`, `numpy`, and `torch` (CPU/CUDA). |
| [dataset_analysis.py](src/dataset_analysis.py) | Computes dataset statistics, class distributions, and feature summaries. |
| [model_inspection.py](src/model_inspection.py) | Summarizes PyTorch model architectures, parameter counts (trainable vs. total), and layer shapes. |
| [training_utilities.py](src/training_utilities.py) | Training loop helpers including metric tracking, history export (CSV/JSON), and checkpoint saving/loading. |
| [utlits.py](src/utlits.py) | Combined/legacy comprehensive utility module aggregating deep learning helpers. |

## Running Tests

```bash
pytest Utlits/tests -v
```
