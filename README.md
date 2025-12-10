# From-Scratch Transformer & RAG Engine

This repository contains a manual implementation of a Transformer Encoder and a Retrieval-Augmented Generation (RAG) pipeline.

**Goal:** Better understand Large Language Models by rebuilding the core engine (Self-Attention, Positional Embeddings) and the retrieval system (Vector Database) purely from scratch using PyTorch and NumPy, without relying on high-level abstractions like `LangChain` or `nn.Transformer`.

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

## 📸 Demo
![RAG Demo](image.png)
> *The system retrieving context about a fictional project and generating an accurate answer via Llama 3.2.*

## 📂 Project Structure
```text
scratch_rag_transformer/
├── model.py            # The Brain: Manual implementation of Multi-Head Attention & Encoder
├── vector_store.py     # The Memory: NumPy-based Vector DB using Cosine Similarity
├── generator.py        # The Voice: Client for local LLM inference (Ollama)
├── main.py             # The Pipeline: End-to-end RAG system entry point
├── tests.py            # Verification: Unit tests for shapes and math logic
├── requirements.txt    # Dependencies
└── README.md           # Documentation
