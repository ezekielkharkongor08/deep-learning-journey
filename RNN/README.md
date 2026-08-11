# Recurrent Neural Networks (`RNN`)

**Focus:** Sequential text modeling and Natural Language Processing (NLP) in **TensorFlow/Keras**—covering tokenization, integer encoding, sequence padding, learned word embeddings, and `SimpleRNN` sentiment classification.

## Key Skills Demonstrated
- **Text Preprocessing Pipelines:** Converting raw text corpora into padded integer sequences using `Tokenizer`, `texts_to_sequences`, and `pad_sequences`.
- **Word Embeddings:** Mapping discrete token indices into dense vector representations via Keras `Embedding` layers.
- **Sequence Modeling:** Training `SimpleRNN` architectures for binary sentiment classification on the IMDB movie review benchmark.

## Folder Structure

```text
RNN/
├── notebooks/
│   ├── integer_encoding.ipynb
│   └── Sentiment_Analysis.ipynb
└── README.md
```

## Notebooks Breakdown

| Notebook | Framework | Topic | What Was Built / Learned |
| :--- | :--- | :--- | :--- |
| [integer_encoding.ipynb](notebooks/integer_encoding.ipynb) | TensorFlow / Keras | **IMDB Sentiment (`SimpleRNN`)** | Loads `keras.datasets.imdb`, pads variable-length reviews, and trains an `Embedding` + `SimpleRNN` classifier. |
| [Sentiment_Analysis.ipynb](notebooks/Sentiment_Analysis.ipynb) | TensorFlow / Keras | **Tokenization & Embeddings** | Implements `Tokenizer(oov_token='<nothing>')`, sequence padding, and `Embedding` layer representations on text corpora. |
