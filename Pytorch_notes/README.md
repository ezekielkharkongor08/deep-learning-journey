# PyTorch Notes

A step-by-step collection of foundational PyTorch notebooks covering tensors, automatic differentiation (`autograd`), `torch.nn.Module`, `Dataset` / `DataLoader`, and end-to-end training pipelines.

## Folder Structure

```text
Pytorch_notes/
├── notebooks/
│   ├── tensors_pytorch.ipynb
│   ├── Autograd_pytorch_1.ipynb
│   ├── Autograd_pytorch_2.ipynb
│   ├── NN_module.ipynb
│   ├── NN_module_containers.ipynb
│   ├── Dataset_Dataloader.ipynb
│   ├── Traning_pipeline.ipynb
│   ├── Traning_pipeline_using_nn_module.ipynb
│   └── Taining_pipeline_using_dataset_and_dataloader.ipynb
└── README.md
```

## Notebooks Overview

| Notebook | Topic | Description |
| :--- | :--- | :--- |
| [tensors_pytorch.ipynb](notebooks/tensors_pytorch.ipynb) | **Tensors & Operations** | Creating tensors, shapes, indexing, broadcasting, math/matrix operations, and GPU/CPU device handling. |
| [Autograd_pytorch_1.ipynb](notebooks/Autograd_pytorch_1.ipynb) | **Autograd Basics** | Introduction to PyTorch's automatic differentiation engine, `requires_grad`, computational graphs, and `backward()`. |
| [Autograd_pytorch_2.ipynb](notebooks/Autograd_pytorch_2.ipynb) | **Autograd Deep Dive** | Manual derivative verification vs. `autograd`, gradient accumulation, clearing gradients, and `torch.no_grad()`. |
| [NN_module.ipynb](notebooks/NN_module.ipynb) | **`nn.Module` Basics** | Building custom neural network layers and models by subclassing `torch.nn.Module`. |
| [NN_module_containers.ipynb](notebooks/NN_module_containers.ipynb) | **`nn.Module` Containers** | Composing layers cleanly using `nn.Sequential` and modular container patterns. |
| [Dataset_Dataloader.ipynb](notebooks/Dataset_Dataloader.ipynb) | **Dataset & DataLoader** | Implementing custom `Dataset` classes (`__len__`, `__getitem__`), transforms, and mini-batching with `DataLoader`. |
| [Traning_pipeline.ipynb](notebooks/Traning_pipeline.ipynb) | **Manual Training Pipeline** | End-to-end binary classification training loop (Breast Cancer dataset) built from scratch using raw PyTorch tensors. |
| [Traning_pipeline_using_nn_module.ipynb](notebooks/Traning_pipeline_using_nn_module.ipynb) | **Training with `nn.Module`** | Refactoring the training pipeline to use `nn.Module`, built-in loss functions, and `torch.optim`. |
| [Taining_pipeline_using_dataset_and_dataloader.ipynb](notebooks/Taining_pipeline_using_dataset_and_dataloader.ipynb) | **Full Pipeline with DataLoader** | Complete mini-batch training pipeline combining `nn.Module`, `Dataset`, and `DataLoader`. |
