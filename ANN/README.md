# Artificial Neural Networks (ANN)

Notebooks exploring Artificial Neural Networks using both **PyTorch** and **TensorFlow/Keras** across tabular datasets (Heart Disease, White Wine Quality) and image classification (Fashion-MNIST), including automated hyperparameter tuning with **Optuna**.

## Folder Structure

```text
ANN/
├── data/
│   ├── Fashion_MNIST/       # Gitignored local Fashion-MNIST CSVs
│   ├── heart_1.csv          # Heart disease tabular dataset
│   └── white_wine.csv       # White wine quality dataset (semicolon-separated)
├── notebooks/
│   ├── ANN_using_Pyrorch.ipynb
│   ├── Hyperparameter_Tuning_the_ANN_using_Optuna.ipynb
│   ├── Fashion_MNIST.ipynb
│   ├── heartdiseases.ipynb
│   └── Wine.ipynb
└── README.md
```

## Notebooks Overview

| Notebook | Framework | Dataset | Description |
| :--- | :--- | :--- | :--- |
| [ANN_using_Pyrorch.ipynb](notebooks/ANN_using_Pyrorch.ipynb) | PyTorch | Fashion-MNIST (`../data/Fashion_MNIST/`) | Custom `Dataset`/`DataLoader` and multi-layer perceptron (MLP) classifier trained on GPU/CPU. |
| [Hyperparameter_Tuning_the_ANN_using_Optuna.ipynb](notebooks/Hyperparameter_Tuning_the_ANN_using_Optuna.ipynb) | PyTorch + Optuna | Fashion-MNIST (`../data/Fashion_MNIST/`) | Automated hyperparameter search (layers, units, dropout, learning rate, optimizer) using Optuna. |
| [Fashion_MNIST.ipynb](notebooks/Fashion_MNIST.ipynb) | TensorFlow / Keras | `tf.keras.datasets.fashion_mnist` | Keras Functional API model for 10-class Fashion-MNIST classification with model architecture visualization. |
| [heartdiseases.ipynb](notebooks/heartdiseases.ipynb) | TensorFlow / Keras | `../data/heart_1.csv` | Binary classification neural network predicting heart disease with Keras Functional API. |
| [Wine.ipynb](notebooks/Wine.ipynb) | TensorFlow / Keras | `../data/white_wine.csv` | Tabular neural network on the White Wine quality dataset. |

## Datasets

* `data/heart_1.csv` — Tabular clinical features for heart disease prediction.
* `data/white_wine.csv` — Physicochemical properties and quality scores for white wine (`;` delimiter).
* `data/Fashion_MNIST/` — Local Fashion-MNIST CSVs (excluded from Git via `.gitignore` due to size).
