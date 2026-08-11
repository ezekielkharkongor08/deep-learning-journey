# Artificial Neural Networks (`ANN`)

**Focus:** Designing, training, and tuning Multi-Layer Perceptrons (MLPs) across both **PyTorch** and **TensorFlow/Keras** on structured tabular datasets and vision benchmarks, with automated hyperparameter search via **Optuna**.

## Key Skills Demonstrated
- **Cross-Framework Implementation:** Building equivalent neural network architectures in both PyTorch (`nn.Module` + `DataLoader`) and Keras (Functional API).
- **Tabular & Vision Modeling:** Preprocessing CSV datasets (`heart_1.csv`, `white_wine.csv`) and image-tabular benchmarks (Fashion-MNIST).
- **Automated Hyperparameter Tuning:** Writing Optuna objective functions to optimize layer counts, hidden units, dropout rates, learning rates, and optimizers.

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

## Notebooks Breakdown

| Notebook | Framework | Dataset | What Was Built / Learned |
| :--- | :--- | :--- | :--- |
| [ANN_using_Pyrorch.ipynb](notebooks/ANN_using_Pyrorch.ipynb) | PyTorch | Fashion-MNIST (`../data/Fashion_MNIST/`) | Custom `Dataset`/`DataLoader` and GPU-accelerated MLP classifier. |
| [Hyperparameter_Tuning_the_ANN_using_Optuna.ipynb](notebooks/Hyperparameter_Tuning_the_ANN_using_Optuna.ipynb) | PyTorch + Optuna | Fashion-MNIST (`../data/Fashion_MNIST/`) | Automated hyperparameter search (layers, units, dropout, LR, optimizer) maximizing validation accuracy. |
| [Fashion_MNIST.ipynb](notebooks/Fashion_MNIST.ipynb) | TensorFlow / Keras | `tf.keras.datasets.fashion_mnist` | Keras Functional API classifier for 10-class clothing recognition with architecture visualization. |
| [heartdiseases.ipynb](notebooks/heartdiseases.ipynb) | TensorFlow / Keras | `../data/heart_1.csv` | Binary classification neural network predicting heart disease risk. |
| [Wine.ipynb](notebooks/Wine.ipynb) | TensorFlow / Keras | `../data/white_wine.csv` | Tabular neural network modeling white wine physicochemical properties. |
