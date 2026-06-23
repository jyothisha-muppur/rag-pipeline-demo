# Minimal RAG Pipeline

A small, working Retrieval-Augmented Generation (RAG) system built from scratch in Python, using ChromaDB for vector search and Anthropic's Claude for grounded answer generation.

I built this to demonstrate the core RAG pipeline end to end — the same class of system I work on in production, where the focus is grounding LLM responses in retrieved context to reduce hallucination.

## How it works

1. **Load** — reads `.txt` files from `documents/`
2. **Chunk** — splits text into overlapping chunks for retrieval precision
3. **Embed & store** — ChromaDB converts chunks to vectors and indexes them
4. **Retrieve** — embeds the question and finds the most similar chunks via vector search
5. **Generate** — sends retrieved chunks + question to Claude with an instruction to answer only from the provided context

## Setup

Install dependencies:

    pip install anthropic chromadb python-dotenv

Create a `.env` file with your Anthropic API key:

    ANTHROPIC_API_KEY=sk-ant-your-key-here

The `.env` file is gitignored and never committed.

## Usage

Run the pipeline:

    python rag.py

Then ask questions about the documents, for example:

    What are the five stages of a RAG pipeline?

Type `quit` to exit.

## Design notes

- **Chunk size and overlap** are tunable. During testing, a chunk size that was too small split a key paragraph across chunks, so retrieval returned incomplete context — a classic RAG tuning issue. Increasing chunk size, overlap, and top-K resolved it.
- **Grounding** — the prompt instructs the model to answer only from retrieved context and to say so when the answer isn't present, which reduces hallucination.
- **Secrets** — the API key is loaded from a gitignored `.env` file, never hardcoded.

## Built with

Python 3 · Anthropic Claude API · ChromaDB · python-dotenv
