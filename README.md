# TTP Mapper

![Docker](https://img.shields.io/badge/docker-24.0-blue)
![Python](https://img.shields.io/badge/python-3.12-blue)

TTP Mapper is a fully local MITRE ATT&CK assistant that maps suspicious logs or activity descriptions to the most relevant ATT&CK technique and explains why it fits.
The project is built as a lightweight RAG pipeline with a local LLM. Everything runs inside Docker — no external APIs required.

## How it works

A user submits suspicious logs or a short incident description.
The system retrieves Top-K candidate techniques from a FAISS index built on MITRE ATT&CK data.

If enabled, a cross-encoder reranks the candidates.
The top results and the original query are then passed to a local LLM, which selects a single technique and provides a concise explanation.

The goal is to create a transparent, local mini-assistant.

## Architecture

The project consists of three containers:

* `init/` – downloads MITRE ATT&CK data and required models
* `rag/` – FAISS search + Streamlit interface
* `llama-server` – serves the local LLM via `llama.cpp`

All configuration is handled through a `.env` file.

## Models Used

* Embeddings: `BAAI/bge-small-en-v1.5`
* Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`
* LLM: `unsloth/Qwen3-4B-Instruct-2507-GGUF`

All models run locally.

## Installation

```bash
git clone https://github.com/andrey-ermilov/ttp-mapper.git
cd ttp-mapper
docker compose up --build
```

Once containers are running, open:

```
http://localhost:8501
```

## Example

![Example](images/example.png)

