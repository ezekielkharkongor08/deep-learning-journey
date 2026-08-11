# Autoencoders (`AutoEncoder`)

**Focus:** Unsupervised representation learning and image reconstruction in **PyTorch**—comparing fully-connected Linear Autoencoders against spatial Convolutional (`Conv2d` / `ConvTranspose2d`) Autoencoders on CIFAR-10 and custom Pokemon image datasets.

## Key Skills Demonstrated
- **Bottleneck Representation Learning:** Compressing high-dimensional images into low-dimensional latent spaces and reconstructing them with MSE loss.
- **Spatial Encoder–Decoder Design:** Using `Conv2d` downsampling and `ConvTranspose2d` upsampling to preserve spatial structure.
- **Custom Dataset Engineering:** Building a custom `PokemonDataset` (`Dataset`) handling RGBA/transparency-to-RGB conversion via PIL.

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

## Notebooks Breakdown

| Notebook | Architecture | Dataset | What Was Built / Learned |
| :--- | :--- | :--- | :--- |
| [Autoencoder_Linear.ipynb](notebooks/Autoencoder_Linear.ipynb) | Linear (MLP) Autoencoder | CIFAR-10 (`../data`) | Flattened fully-connected encoder and decoder reconstructing CIFAR-10 images. |
| [Autoencoder_CNN.ipynb](notebooks/Autoencoder_CNN.ipynb) | Convolutional Autoencoder | CIFAR-10 (`../data`) | `Conv2d` / `ConvTranspose2d` encoder-decoder preserving 2D spatial features on CIFAR-10. |
| [Autoencoder_CNN_Optim.ipynb](notebooks/Autoencoder_CNN_Optim.ipynb) | Custom CNN Autoencoder | Pokemon (`../data/pokemon_jpg`) | Custom `PokemonDataset` loader with RGB normalization and convolutional reconstruction. |
