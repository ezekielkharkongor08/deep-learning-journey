# Convolutional Neural Networks (CNN)

Notebooks exploring Convolutional Neural Network architectures, image classification on CIFAR-10 / CIFAR-100 and Playing Cards datasets, and automated hyperparameter optimization with **Optuna**.

## Folder Structure

```text
CNN/
├── data/
│   ├── CIFAR10/             # Gitignored local CIFAR pickled dataset files
│   └── cards/
│       ├── cards.csv        # Playing cards metadata CSV
│       ├── train/           # Gitignored training images
│       ├── valid/           # Gitignored validation images
│       ├── test/            # Gitignored test images
│       └── *.h5             # Gitignored pre-trained Keras weights (>100 MB)
├── notebooks/
│   ├── CNN_Architecture.ipynb
│   ├── CIFAR_10.ipynb
│   ├── CIFAR_10_Using_Optuna.ipynb
│   ├── CNN_using_PyTorch_CIFAR_100.ipynb
│   ├── Using_Optuna.ipynb
│   └── Cards.ipynb
└── README.md
```

## Notebooks Overview

| Notebook | Framework | Dataset | Description |
| :--- | :--- | :--- | :--- |
| [CNN_Architecture.ipynb](notebooks/CNN_Architecture.ipynb) | TensorFlow / Keras | — | Foundational CNN architecture building blocks using Keras layers. |
| [CIFAR_10.ipynb](notebooks/CIFAR_10.ipynb) | PyTorch + Keras Datasets | CIFAR-10 (`keras.datasets.cifar10`) | PyTorch CNN trained on CIFAR-10 images. |
| [CIFAR_10_Using_Optuna.ipynb](notebooks/CIFAR_10_Using_Optuna.ipynb) | PyTorch + Optuna | CIFAR-10 (`keras.datasets.cifar10`) | Hyperparameter tuning (optimizer, learning rate, weight decay) for CIFAR-10 CNN using Optuna. |
| [CNN_using_PyTorch_CIFAR_100.ipynb](notebooks/CNN_using_PyTorch_CIFAR_100.ipynb) | PyTorch | `../data/CIFAR10` (pickled batches) | Custom `pickle` loader and PyTorch CNN training pipeline. |
| [Using_Optuna.ipynb](notebooks/Using_Optuna.ipynb) | PyTorch + Optuna | `../data/CIFAR10` (pickled batches) | Optuna hyperparameter search on the pickled CIFAR dataset pipeline. |
| [Cards.ipynb](notebooks/Cards.ipynb) | PyTorch (`ImageFolder`) | `../data/cards/` | 53-class Playing Cards image classification using PyTorch `ImageFolder` and transfer/CNN training. |

## Datasets

* `data/cards/cards.csv` — Class labels and metadata for the 53-class Playing Cards dataset.
* `data/cards/{train,valid,test}/` & `*.h5` — Image folders and large `.h5` weights are excluded via `.gitignore` to stay under GitHub's file size limits.
* `data/CIFAR10/` — Local CIFAR pickled dataset batches (excluded via `.gitignore`).
