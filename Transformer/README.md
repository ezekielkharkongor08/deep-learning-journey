# Transformer Architecture from Scratch (`Transformer`)

**Focus:** Implementing the complete Encoder–Decoder **Transformer** architecture (*"Attention Is All You Need"*) from first principles in **PyTorch**, paired with a **HuggingFace `tokenizers` & `datasets`** word-level tokenization pipeline.

## Key Skills Demonstrated
- **Attention Mechanisms from First Principles:** Implementing scaled dot-product attention, multi-head splitting/concatenation, and causal/padding masking (`MultiHeadAttentionBlock`).
- **Core Transformer Blocks:** Building `InputEmbeddings`, sinusoidal `PositionalEncoding`, `LayerNormalization`, `FeedForwardBlock`, `ResidualConnection`, `Encoder`, `Decoder`, and `ProjectionLayer` as modular `nn.Module` components.
- **NLP Data & Tokenizer Pipeline:** Training and persisting `WordLevel` tokenizers with HuggingFace `tokenizers` on the `opus_books` translation dataset.

## Folder Structure

```text
Transformer/
├── notebooks/
│   ├── model.ipynb
│   └── tokenizer.ipynb
└── README.md
```

## Notebooks Breakdown

| Notebook | Framework | Topic | What Was Built / Learned |
| :--- | :--- | :--- | :--- |
| [model.ipynb](notebooks/model.ipynb) | PyTorch | **Transformer Architecture** | Full modular implementation of `Encoder`, `Decoder`, `MultiHeadAttentionBlock`, `PositionalEncoding`, and `build_transformer`. |
| [tokenizer.ipynb](notebooks/tokenizer.ipynb) | PyTorch + HuggingFace | **Tokenizer & Dataset Pipeline** | Builds/loads `WordLevel` tokenizers (`tokenizers`) and processes the `opus_books` corpus (`datasets.load_dataset`). |
