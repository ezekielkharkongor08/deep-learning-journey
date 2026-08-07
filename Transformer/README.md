# Transformer (From Scratch in PyTorch)

PyTorch implementation of the Transformer architecture ("Attention Is All You Need") from scratch, along with a HuggingFace `tokenizers` + `datasets` word-level tokenizer pipeline.

## Folder Structure

```text
Transformer/
├── notebooks/
│   ├── model.ipynb
│   └── tokenizer.ipynb
└── README.md
```

## Notebooks Overview

| Notebook | Framework | Topic | Description |
| :--- | :--- | :--- | :--- |
| [model.ipynb](notebooks/model.ipynb) | PyTorch | **Transformer Architecture** | Implements `InputEmbeddings`, `PositionalEncoding`, `LayerNormalization`, `MultiHeadAttentionBlock`, `FeedForwardBlock`, `ResidualConnection`, `Encoder`, `Decoder`, `ProjectionLayer`, and `build_transformer`. |
| [tokenizer.ipynb](notebooks/tokenizer.ipynb) | PyTorch + HuggingFace | **Tokenizer & Dataset Pipeline** | Builds/loads word-level `WordLevel` tokenizers with `tokenizers` and loads the `opus_books` translation dataset via `datasets.load_dataset`. |
