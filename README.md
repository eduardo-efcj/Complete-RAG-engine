# From-Scratch Transformer & RAG Engine

This repository contains a manual implementation of a Transformer Encoder and a Retrieval-Augmented Generation (RAG) pipeline.

## Features

### 1. Transformer Implementation (`model.py`)
A PyTorch implementation of the original Transformer Encoder architecture (Vaswani et al., 2017).
* **Multi-Head Attention:** Implemented from scratch (linear projections, head splitting, scaled dot-product).
* **Positional Encoding:** Sinusoidal injection for sequence order awareness.
* **Encoder Layer:** Residual connections, LayerNorm, and Feed-Forward networks.

### 2. Custom Vector Store (`vector_store.py`)
A lightweight, NumPy-based semantic search engine.
* Uses **Cosine Similarity** (via Dot Product) for retrieval.
* Vectorized operations (no loops) for high-performance search.

### 3. RAG Pipeline (`main.py`)
An end-to-end question-answering system.
* **Embeddings:** Uses `all-MiniLM-L6-v2` via `sentence-transformers`.
* **Generator:** Connects to local LLMs (Llama 3.2) via **Ollama**.

## Usage

### Option A: Using `uv` (Recommended for Speed)
This project uses [uv](https://github.com/astral-sh/uv) for fast dependency management.

1. Run the RAG pipeline directly:
   ```bash
   uv run main.py