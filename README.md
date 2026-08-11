# Deep Learning Engineering Portfolio

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![Optuna](https://img.shields.io/badge/Optuna-4D77CF?style=flat-square)
![HuggingFace](https://img.shields.io/badge/HuggingFace-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![pytest](https://img.shields.io/badge/Tested%20with-pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white)

An end-to-end Deep Learning portfolio documenting my progression from **low-level tensor mechanics and automatic differentiation** to **CNNs, Autoencoders, RNNs, Transformers implemented from scratch, automated hyperparameter optimization, and unit-tested Python ML utilities**.

Clone the repository and explore any module below to inspect the notebooks, architectures, and tested utility code:

```bash
git clone <repository-url>
```

---

## Core Engineering Highlights

- **Transformers from Scratch (`Transformer/`):** Built the full Encoder–Decoder Transformer (`MultiHeadAttentionBlock`, `PositionalEncoding`, `LayerNormalization`, `ResidualConnection`) directly in PyTorch alongside a HuggingFace `WordLevel` tokenizer pipeline.
- **Multi-Framework Fluency (`ANN/`, `CNN/`, `RNN/`):** Implemented models across both **PyTorch** (`Dataset`, `DataLoader`, custom training loops, `ImageFolder`) and **TensorFlow/Keras** (Sequential & Functional APIs) on tabular and vision benchmarks (Fashion-MNIST, CIFAR-10/100, Heart Disease, Wine Quality, IMDB, and 53-Class Playing Cards).
- **Automated Hyperparameter Optimization (`ANN/`, `CNN/`):** Integrated **Optuna** studies to systematically tune network depth, hidden units, dropout, weight decay, learning rates, and optimizers.
- **Production-Minded ML Utilities (`Utlits/`):** Engineered modular Python utilities for hardware/CUDA inspection, deterministic seeding, dataset analysis, model parameter inspection, early stopping, and checkpointing—backed by a `pytest` suite.

---

## Portfolio Roadmap & Module Directory

| # | Module | Focus Area | Key Technologies |
| :-: | :--- | :--- | :--- |
| 1 | **[PyTorch Notes](Pytorch_notes/README.md)** | Tensors, Autograd, `nn.Module`, `DataLoader`, Training Loops | PyTorch, `scikit-learn` |
| 2 | **[Image Preprocessing](Image_Preprocessing/README.md)** | Image I/O, Resizing, Cropping, Color Spaces & Channels | OpenCV (`cv2`), NumPy |
| 3 | **[Artificial Neural Networks](ANN/README.md)** | Tabular & Vision MLPs, Optuna Hyperparameter Search | PyTorch, TensorFlow/Keras, Optuna |
| 4 | **[Convolutional Neural Networks](CNN/README.md)** | CIFAR-10/100, 53-Class Playing Cards, Optuna CNN Tuning | PyTorch, `torchvision`, Keras, Optuna |
| 5 | **[Autoencoders](AutoEncoder/README.md)** | Linear & Convolutional Autoencoders, Representation Learning | PyTorch, `torchvision` |
| 6 | **[Recurrent Neural Networks](RNN/README.md)** | Text Tokenization, Embeddings, `SimpleRNN` Sentiment Analysis | TensorFlow/Keras |
| 7 | **[Transformers](Transformer/README.md)** | Attention & Encoder–Decoder Transformer from Scratch | PyTorch, HuggingFace `tokenizers` & `datasets` |
| 8 | **[Deep Learning Utilities](Utlits/README.md)** | Hardware Inspection, Reproducibility, Checkpointing & Tests | Python, PyTorch, `pytest` |

---

## Complete File Guide

### 1. [PyTorch Notes](Pytorch_notes/README.md)
*Foundational mechanics of PyTorch from raw tensor operations to structured `DataLoader` training loops.*
- [tensors_pytorch.ipynb](Pytorch_notes/notebooks/tensors_pytorch.ipynb) — Tensor creation, shapes, indexing, broadcasting, math/matrix ops, and GPU/CPU device placement.
- [Autograd_pytorch_1.ipynb](Pytorch_notes/notebooks/Autograd_pytorch_1.ipynb) — Automatic differentiation, `requires_grad`, computational graphs, and `backward()`.
- [Autograd_pytorch_2.ipynb](Pytorch_notes/notebooks/Autograd_pytorch_2.ipynb) — Manual derivative verification vs. `autograd`, gradient accumulation, and `torch.no_grad()`.
- [NN_module.ipynb](Pytorch_notes/notebooks/NN_module.ipynb) — Building custom layers and models by subclassing `torch.nn.Module`.
- [NN_module_containers.ipynb](Pytorch_notes/notebooks/NN_module_containers.ipynb) — Composing architectures cleanly with `nn.Sequential`.
- [Dataset_Dataloader.ipynb](Pytorch_notes/notebooks/Dataset_Dataloader.ipynb) — Implementing custom `Dataset` classes (`__len__`, `__getitem__`) and mini-batching with `DataLoader`.
- [Traning_pipeline.ipynb](Pytorch_notes/notebooks/Traning_pipeline.ipynb) — End-to-end binary classification training loop built from scratch with raw tensors.
- [Traning_pipeline_using_nn_module.ipynb](Pytorch_notes/notebooks/Traning_pipeline_using_nn_module.ipynb) — Refactoring the training loop to use `nn.Module`, loss functions, and `torch.optim`.
- [Taining_pipeline_using_dataset_and_dataloader.ipynb](Pytorch_notes/notebooks/Taining_pipeline_using_dataset_and_dataloader.ipynb) — Complete mini-batch training pipeline combining `nn.Module`, `Dataset`, and `DataLoader`.

### 2. [Image Preprocessing](Image_Preprocessing/README.md)
*Computer vision preprocessing primitives implemented with OpenCV (`cv2`).*
- [readimage.ipynb](Image_Preprocessing/notebooks/readimage.ipynb) — Image loading and display with `cv2.imread()`.
- [resize_image.ipynb](Image_Preprocessing/notebooks/resize_image.ipynb) — Fixed (`512x512`) and aspect-ratio-preserving image resizing.
- [converting_to_grayscale.ipynb](Image_Preprocessing/notebooks/converting_to_grayscale.ipynb) — Color-space conversion from BGR to grayscale (`cv2.cvtColor`).
- [cropping.ipynb](Image_Preprocessing/notebooks/cropping.ipynb) — NumPy array slicing for region-of-interest cropping and image export.
- [flipping.ipynb](Image_Preprocessing/notebooks/flipping.ipynb) — Vertical, horizontal, and combined axis transformations (`cv2.flip`).
- [removing_channels.ipynb](Image_Preprocessing/notebooks/removing_channels.ipynb) — BGR channel isolation and zeroing.
- [Drawing_shapes_Text_on_images.ipynb](Image_Preprocessing/notebooks/Drawing_shapes_Text_on_images.ipynb) — Workspace for OpenCV annotation and shape overlays.

### 3. [Artificial Neural Networks (ANN)](ANN/README.md)
*Feedforward neural networks for tabular and image classification with Optuna tuning.*
- [ANN_using_Pyrorch.ipynb](ANN/notebooks/ANN_using_Pyrorch.ipynb) — PyTorch MLP classifier on Fashion-MNIST using custom `Dataset` and `DataLoader`.
- [Hyperparameter_Tuning_the_ANN_using_Optuna.ipynb](ANN/notebooks/Hyperparameter_Tuning_the_ANN_using_Optuna.ipynb) — Optuna search over architecture depth, hidden units, dropout, learning rate, and optimizers.
- [Fashion_MNIST.ipynb](ANN/notebooks/Fashion_MNIST.ipynb) — Keras Functional API classifier on `tf.keras.datasets.fashion_mnist`.
- [heartdiseases.ipynb](ANN/notebooks/heartdiseases.ipynb) — Binary classification neural network on `heart_1.csv`.
- [Wine.ipynb](ANN/notebooks/Wine.ipynb) — Tabular neural network on `white_wine.csv`.

### 4. [Convolutional Neural Networks (CNN)](CNN/README.md)
*Spatial feature extraction, multi-class image classification, and Optuna optimization.*
- [CNN_Architecture.ipynb](CNN/notebooks/CNN_Architecture.ipynb) — Foundational CNN layer architecture in TensorFlow/Keras.
- [CIFAR_10.ipynb](CNN/notebooks/CIFAR_10.ipynb) — PyTorch CNN trained on CIFAR-10.
- [CIFAR_10_Using_Optuna.ipynb](CNN/notebooks/CIFAR_10_Using_Optuna.ipynb) — Optuna hyperparameter tuning (optimizer, learning rate, weight decay) for CIFAR-10.
- [CNN_using_PyTorch_CIFAR_100.ipynb](CNN/notebooks/CNN_using_PyTorch_CIFAR_100.ipynb) — Custom `pickle` batch loader and PyTorch CNN pipeline.
- [Using_Optuna.ipynb](CNN/notebooks/Using_Optuna.ipynb) — Optuna hyperparameter search on the pickled CIFAR pipeline.
- [Cards.ipynb](CNN/notebooks/Cards.ipynb) — 53-class Playing Cards image classifier using PyTorch `ImageFolder` (`CNN/data/cards/`).

### 5. [Autoencoders](AutoEncoder/README.md)
*Unsupervised representation learning and image reconstruction in PyTorch.*
- [Autoencoder_Linear.ipynb](AutoEncoder/notebooks/Autoencoder_Linear.ipynb) — Fully-connected linear encoder-decoder trained on CIFAR-10.
- [Autoencoder_CNN.ipynb](AutoEncoder/notebooks/Autoencoder_CNN.ipynb) — Convolutional (`Conv2d` / `ConvTranspose2d`) autoencoder preserving spatial structure on CIFAR-10.
- [Autoencoder_CNN_Optim.ipynb](AutoEncoder/notebooks/Autoencoder_CNN_Optim.ipynb) — Custom `PokemonDataset` convolutional autoencoder trained on RGB Pokemon images.

### 6. [Recurrent Neural Networks (RNN)](RNN/README.md)
*Sequential text processing, embeddings, and sentiment classification.*
- [integer_encoding.ipynb](RNN/notebooks/integer_encoding.ipynb) — IMDB sentiment classification with `pad_sequences`, `Embedding`, and `SimpleRNN`.
- [Sentiment_Analysis.ipynb](RNN/notebooks/Sentiment_Analysis.ipynb) — Text tokenization (`Tokenizer`, `texts_to_sequences`, `pad_sequences`) and Keras `Embedding` layers.

### 7. [Transformers](Transformer/README.md)
*Attention mechanisms and sequence-to-sequence Transformer built from first principles.*
- [model.ipynb](Transformer/notebooks/model.ipynb) — Full PyTorch Transformer (`InputEmbeddings`, `PositionalEncoding`, `LayerNormalization`, `MultiHeadAttentionBlock`, `FeedForwardBlock`, `ResidualConnection`, `Encoder`, `Decoder`, `ProjectionLayer`, and `build_transformer`).
- [tokenizer.ipynb](Transformer/notebooks/tokenizer.ipynb) — Word-level `Tokenizer` builder and `opus_books` dataset pipeline using HuggingFace `tokenizers` and `datasets`.

### 8. [Deep Learning Utilities (`Utlits`)](Utlits/README.md)
*Modular, unit-tested Python utilities for reproducible Deep Learning workflows.*
- [hardware.py](Utlits/src/hardware.py) — CPU, RAM, and CUDA/GPU device inspection.
- [reproducibility.py](Utlits/src/reproducibility.py) — Deterministic seeding across `random`, `numpy`, and `torch`.
- [dataset_analysis.py](Utlits/src/dataset_analysis.py) — Dataset statistics, class distribution, and feature summaries.
- [model_inspection.py](Utlits/src/model_inspection.py) — Model architecture summaries and trainable/total parameter counts.
- [training_utilities.py](Utlits/src/training_utilities.py) — `TrainingHistory` (CSV/JSON export), `AverageMeter`, `EarlyStopping`, and `Checkpointer`.
- [utlits.py](Utlits/src/utlits.py) — Consolidated deep learning helper library.
- `tests/` — `pytest` unit test suite (`test_*.py` + `conftest.py`).
