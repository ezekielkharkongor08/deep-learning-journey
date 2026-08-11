# Convolutional Neural Networks (`CNN`)

**Focus:** Building and optimizing Convolutional Neural Networks for multi-class image classification—covering custom dataset loaders, Keras & PyTorch architectures, Optuna hyperparameter tuning, and a 53-class Playing Cards vision project.

## Key Skills Demonstrated
- **CNN Architecture Design:** Stacking `Conv2d`, pooling, normalization, and classification heads in PyTorch and Keras.
- **Custom Data Pipelines:** Loading raw `pickle` CIFAR batches as well as directory-structured image corpora via `torchvision.datasets.ImageFolder`.
- **Hyperparameter Optimization:** Using Optuna to tune optimizers (`Adam`, `SGD`, `RMSprop`), learning rates, and weight decay.

## Folder Structure

```text
CNN/
├── data/
│   ├── CIFAR10/             # Gitignored local CIFAR pickled dataset files
│   └── cards/
│       ├── cards.csv        # 53-class playing cards metadata CSV
│       ├── train/           # Gitignored training images
│       ├── valid/           # Gitignored validation images
│       ├── test/            # Gitignored test images
│       └── *.h5             # Gitignored pre-trained Keras weights
├── notebooks/
│   ├── CNN_Architecture.ipynb
│   ├── CIFAR_10.ipynb
│   ├── CIFAR_10_Using_Optuna.ipynb
│   ├── CNN_using_PyTorch_CIFAR_100.ipynb
│   ├── Using_Optuna.ipynb
│   └── Cards.ipynb
└── README.md
```

## Notebooks Breakdown

| Notebook | Framework | Dataset | What Was Built / Learned |
| :--- | :--- | :--- | :--- |
| [CNN_Architecture.ipynb](notebooks/CNN_Architecture.ipynb) | TensorFlow / Keras | — | Foundational CNN layer building blocks using Keras. |
| [CIFAR_10.ipynb](notebooks/CIFAR_10.ipynb) | PyTorch | CIFAR-10 (`keras.datasets.cifar10`) | PyTorch CNN trained for 10-class object recognition. |
| [CIFAR_10_Using_Optuna.ipynb](notebooks/CIFAR_10_Using_Optuna.ipynb) | PyTorch + Optuna | CIFAR-10 (`keras.datasets.cifar10`) | Optuna study tuning optimizer choice, learning rate, and weight decay. |
| [CNN_using_PyTorch_CIFAR_100.ipynb](notebooks/CNN_using_PyTorch_CIFAR_100.ipynb) | PyTorch | `../data/CIFAR10` (pickled batches) | Custom `pickle` batch reader and PyTorch CNN training pipeline. |
| [Using_Optuna.ipynb](notebooks/Using_Optuna.ipynb) | PyTorch + Optuna | `../data/CIFAR10` (pickled batches) | Optuna hyperparameter search integrated into the pickled CIFAR pipeline. |
| [Cards.ipynb](notebooks/Cards.ipynb) | PyTorch (`ImageFolder`) | `../data/cards/` | End-to-end 53-class Playing Cards image classification pipeline with train/valid/test splits. |
