# Autoencoders

PyTorch implementations of Linear and Convolutional Autoencoders trained on CIFAR-10 and custom Pokemon image datasets for unsupervised representation learning and image reconstruction.

## Folder Structure

```text
AutoEncoder/
├── data/                    # Gitignored datasets (CIFAR-10, pokemon, pokemon_jpg)
├── notebooks/
│   ├── Autoencoder_Linear.ipynb
│   ├── Autoencoder_CNN.ipynb
│   └── Autoencoder_CNN_Optim.ipynb
└── README.md
```

## Notebooks Overview

| Notebook | Architecture | Dataset | Description |
| :--- | :--- | :--- | :--- |
| [Autoencoder_Linear.ipynb](notebooks/Autoencoder_Linear.ipynb) | Linear (MLP) Autoencoder | CIFAR-10 (`../data`) | Flattened fully-connected encoder and decoder reconstructing CIFAR-10 images. |
| [Autoencoder_CNN.ipynb](notebooks/Autoencoder_CNN.ipynb) | Convolutional Autoencoder | CIFAR-10 (`../data`) | `Conv2d` / `ConvTranspose2d` encoder-decoder preserving spatial structure on CIFAR-10. |
| [Autoencoder_CNN_Optim.ipynb](notebooks/Autoencoder_CNN_Optim.ipynb) | Optimized CNN Autoencoder | Pokemon (`../data/pokemon_jpg`) | Custom `PokemonDataset` loader with RGB conversion and convolutional autoencoder training. |

## Datasets

* `data/cifar-10-batches-py` — CIFAR-10 dataset (downloaded via `torchvision.datasets.CIFAR10`, gitignored).
* `data/pokemon/` & `data/pokemon_jpg/` — Local Pokemon sprite/image datasets (gitignored).
