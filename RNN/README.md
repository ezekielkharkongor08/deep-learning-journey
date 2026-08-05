# Recurrent Neural Networks (RNN)

Notebooks covering text sequence preprocessing, integer encoding, word embeddings, and SimpleRNN sentiment analysis using TensorFlow/Keras.

## Folder Structure

```text
RNN/
├── notebooks/
│   ├── integer_encoding.ipynb
│   └── Sentiment_Analysis.ipynb
└── README.md
```

## Notebooks Overview

| Notebook | Framework | Topic | Description |
| :--- | :--- | :--- | :--- |
| [integer_encoding.ipynb](notebooks/integer_encoding.ipynb) | TensorFlow / Keras | **IMDB Sentiment with `SimpleRNN`** | Loads `keras.datasets.imdb`, pads sequences with `pad_sequences`, and trains a `SimpleRNN` + `Embedding` classifier. |
| [Sentiment_Analysis.ipynb](notebooks/Sentiment_Analysis.ipynb) | TensorFlow / Keras | **Text Tokenization & Embeddings** | Uses `Tokenizer`, `texts_to_sequences`, `pad_sequences`, and Keras `Embedding` layers on a custom text corpus. |
