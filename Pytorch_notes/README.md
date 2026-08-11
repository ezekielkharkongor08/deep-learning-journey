# PyTorch Foundations (`Pytorch_notes`)

**Focus:** Mastering the core building blocks of PyTorch—moving step-by-step from low-level tensor math and automatic differentiation (`autograd`) to modular `nn.Module` architectures and `DataLoader` training pipelines.

## Key Skills Demonstrated
- **Tensor Mechanics:** Device-agnostic (CPU/CUDA) tensor operations, broadcasting, reshaping, and matrix algebra.
- **Automatic Differentiation:** Understanding computational graphs, verifying `autograd` against manual calculus, and managing gradient state (`zero_grad()`, `torch.no_grad()`).
- **Modular Engineering:** Refactoring raw tensor training scripts into clean, reusable `nn.Module`, `Dataset`, and `DataLoader` pipelines.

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

## Notebooks Breakdown

| Notebook | Concept | What Was Built / Learned |
| :--- | :--- | :--- |
| [tensors_pytorch.ipynb](notebooks/tensors_pytorch.ipynb) | **Tensors & Operations** | Tensor initialization, shapes, indexing, broadcasting, math/matrix ops, and GPU/CPU device handling. |
| [Autograd_pytorch_1.ipynb](notebooks/Autograd_pytorch_1.ipynb) | **Autograd Fundamentals** | `requires_grad`, dynamic computational graphs, and `backward()` gradient computation. |
| [Autograd_pytorch_2.ipynb](notebooks/Autograd_pytorch_2.ipynb) | **Autograd Verification** | Manual derivative checks vs. `autograd`, gradient accumulation pitfalls, and `torch.no_grad()`. |
| [NN_module.ipynb](notebooks/NN_module.ipynb) | **`torch.nn.Module`** | Subclassing `nn.Module` to encapsulate parameters and forward passes. |
| [NN_module_containers.ipynb](notebooks/NN_module_containers.ipynb) | **Module Containers** | Composing multi-layer architectures cleanly using `nn.Sequential`. |
| [Dataset_Dataloader.ipynb](notebooks/Dataset_Dataloader.ipynb) | **`Dataset` & `DataLoader`** | Custom `__len__` / `__getitem__` datasets, transforms, and shuffled mini-batch iteration. |
| [Traning_pipeline.ipynb](notebooks/Traning_pipeline.ipynb) | **Raw Tensor Pipeline** | End-to-end binary classification loop (Breast Cancer dataset) built without `nn.Module`. |
| [Traning_pipeline_using_nn_module.ipynb](notebooks/Traning_pipeline_using_nn_module.ipynb) | **`nn.Module` Pipeline** | Refactored training loop using `nn.Module`, built-in loss functions, and `torch.optim`. |
| [Taining_pipeline_using_dataset_and_dataloader.ipynb](notebooks/Taining_pipeline_using_dataset_and_dataloader.ipynb) | **Production-Style Pipeline** | Full mini-batch training loop integrating `nn.Module`, `Dataset`, and `DataLoader`. |
