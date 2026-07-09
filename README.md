# RAG for SEC Filings — Local Retrieval-Augmented Analysis of 10-K Reports

A fully local Retrieval-Augmented Generation (RAG) pipeline that ingests a company's latest 10-K filing from SEC EDGAR, indexes it with FAISS, and lets a local LLM (via Ollama) answer analyst-style questions — for example, extracting and categorizing the company's key risk factors.

## Overview

Annual reports are hundreds of pages long, far beyond what fits comfortably in a single LLM prompt. This project (`RAG_v4.ipynb`) solves that with the classic RAG pattern: split the filing into chunks, embed each chunk into a vector space, retrieve only the chunks most relevant to a question, and pass those to an LLM with a task-specific prompt. Everything runs locally — no OpenAI or cloud API keys required — using Ollama for both embeddings and generation.

## Pipeline design

The notebook is organized as a five-stage pipeline:

### 1. Ingestion (SEC EDGAR)
Uses the `edgartools` library to pull the latest **10-K** for a chosen ticker (Apple in the demo) directly from EDGAR:
```python
company = Company("AAPL")
filings = company.get_filings(form="10-K").latest()
data_text = filings.text()
```

### 2. Cleaning & chunking
Regex-based normalization collapses redundant whitespace and line breaks, then a custom `split_text()` splitter breaks the document into ~1,024-character chunks on word boundaries so no chunk cuts a word in half.

### 3. Embedding (Ollama)
Each chunk is embedded with the **`mxbai-embed-large`** model through the Ollama API. A helper handles both the `embedding` and `embeddings` response formats and returns `float32` NumPy vectors.

### 4. Vector index (FAISS)
Vectors are stored in a FAISS index with a few deliberate design choices:

- **Cosine similarity** via `IndexFlatIP` on L2-normalized vectors (an `l2` metric is also supported through a config switch).
- **`IndexIDMap2`** wrapper so each vector has a stable ID mapped to its source chunk.
- **Persistence** — the index is saved to `chunks.faiss` and the ID→chunk mapping is pickled to `id2doc.pkl`, so ingestion only needs to happen once; later sessions just load from disk.
- **Dimension guard** — on load, the code verifies the index dimension matches the embedding model, preventing silent mixing of incompatible embedding models.

### 5. Retrieval + generation
`search(query, k)` embeds the question, retrieves the top-k chunks, and concatenates them into context. The context is then sent to a local Ollama chat model with a **financial-analyst system prompt** that asks it to identify and summarize key risks, categorize them (operational, regulatory, financial, market, cybersecurity, geopolitical, …), assess impact and likelihood, and finish with a numeric risk rating.

## Example use case

The included query — *"What risks are associated with this company?"* — retrieves the risk-factor sections of Apple's 10-K and produces a structured risk assessment suitable for investment analysis or risk reporting. Swapping the ticker or the question turns the same pipeline into a general filing-Q&A tool.

## Tech stack

Python, `edgartools`, `ollama` (local LLM + embeddings), `faiss` (vector search), `numpy`, `pickle`, `re`.

## Setup

1. Install [Ollama](https://ollama.com/) and pull the models:
   ```bash
   ollama pull mxbai-embed-large
   ollama pull llama3   # or any chat model you prefer for generation
   ```
2. Install Python dependencies:
   ```bash
   pip install edgartools ollama faiss-cpu numpy
   ```
3. In the notebook, set your identity for EDGAR (required by SEC fair-use policy):
   ```python
   set_identity("your_email@example.com")
   ```
4. Run the cells top to bottom: ingest → chunk → embed/index → query.

## Possible extensions

- Section-aware chunking (Item 1A Risk Factors, MD&A, etc.) instead of fixed-size chunks.
- Multi-filing ingestion to compare risk disclosures year over year.
- A simple chat UI (Streamlit/Gradio) on top of `search()`.
