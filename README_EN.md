# RAG Demo System (Learning)

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-red.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A local RAG (Retrieval-Augmented Generation) system built with Python, Streamlit, ChromaDB, and Ollama. Upload PDF lecture materials, build a vector index, and ask questions with LLM-powered answers.

[Japanese](README.md) | [English](README_EN.md) | [中文](README_ZH.md)

## Developer's Endeavors

This project was built to gain end-to-end experience in RAG system design, implementation, and evaluation, resulting in a practical demo that runs locally.

### Overview

| Area | Content |
|------|---------|
| **Architecture** | Implemented a 6-step learning flow: PDF → OCR/text extraction → chunking → embedding → vector search → RAG generation. Separated backend (services) from UI (components) for extensibility. |
| **OCR Integration** | Layout analysis + OCR via Ollama Vision models (e.g. deepseek-ocr). Extracts PDFs with images/charts into Markdown. Implemented streaming for processing visibility. |
| **Batch Evaluation** | Background worker runs evaluation; UI stays responsive and shows progress. Supports HF datasets (Japanese PDF, English text). Evaluation prompts auto-switch by dataset (ja/en). |
| **Multi-Provider** | Embedding, generation, and evaluation support Ollama / OpenAI / OpenRouter / Gemini. Single UI for provider switching. |
| **Eval Persistence** | SQLite for evaluation history. Supports checkpoint resume and CSV export. |

### Tech Stack

Streamlit | ChromaDB | Ollama / OpenAI / OpenRouter / Gemini | pypdf · PyMuPDF · tiktoken · pandas

## Screenshots

| Step 1: Document Import | Step 2: Preprocessing & Chunking |
|:---:|:---:|
| ![Step 1](asset/step1.png) | ![Step 2](asset/step2.png) |

---

## Table of Contents

- [Developer's Endeavors](#developers-endeavors)
- [Screenshots](#screenshots)
- [Features](#features)
- [Requirements](#requirements)
- [Setup and Run](#setup-and-run)
- [Documentation](#documentation)
- [FAQ](#faq)
- [Project Structure](#project-structure)

## Features

- **PDF Upload**: Upload multiple PDF files.
- **Text Extraction & Chunking**: Split text into appropriate sizes with overlap.
- **Vector Database**: Uses [ChromaDB](https://www.trychroma.com/) for local storage.
- **RAG**: Generate answers with Ollama, OpenAI, or other providers.
- **Source Attribution**: Shows which document and page each answer is based on.
- **Batch Evaluation (Step 6)**: Select HF datasets (Japanese PDF, English text, etc.). Run OCR → embedding → RAG generation → LLM evaluation in one flow. Evaluation prompts switch automatically by dataset (Japanese/English).

## Requirements

- Python 3.8+
- [Ollama](https://ollama.com/) (for local use)
- OpenAI / OpenRouter / Gemini API keys (only if using those providers)

## Setup and Run

1. **Install dependencies** (virtual environment recommended):
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Start Ollama and pull models** (recommended for local use):
   ```bash
   # Run in a separate terminal
   ollama serve
   ```
   ```bash
   # Recommended models (generation, evaluation, OCR, embedding)
   ollama pull gpt-oss:20b
   ollama pull deepseek-ocr:latest  # OCR (vision-capable)
   ollama pull nomic-embed-text     # Embedding (or qwen3-embedding:4b)
   ```

3. **Verify Ollama connection**:
   ```bash
   curl http://localhost:11434/api/tags
   ```
   If you get a JSON list of models, the connection is successful.

4. **Run the application**:
   ```bash
   streamlit run app.py
   ```
   Using the venv from step 1:
   ```bash
   ./venv/bin/streamlit run app.py
   ```

5. **Usage**:
   - For local use, select `Provider: Ollama` in the sidebar.
   - Set `Ollama Base URL` to `http://localhost:11434` if needed.
   - For API providers, enter keys in the sidebar `API Settings`.
   - Upload PDFs and process in order: Step 1 → Step 2 → Step 3.
   - Ask questions in Step 4 and tune parameters in Step 5.

## Notes

**Evaluation results**  
Local Ollama models may produce results that differ from official benchmarks due to model, inference, and chunk settings.

**Step 6 batch evaluation**  
Dataset selection (Japanese PDF, English text, etc.). Evaluation prompts switch automatically by dataset (Japanese/English). Runs 300 items × 4 stages; may take 30+ minutes. Embedding uses `http://localhost:11434` only.

## Documentation

- [Launch Guide (Local)](docs/起動方法.md) - Detailed setup (Japanese)
- [Prompt Definitions](docs/プロンプト定義まとめ.md) - RAG, reranking, evaluation prompts (Japanese)
- [Evaluation & Datasets](docs/評価とデータセット.md) - Available datasets and evaluation modes for batch eval (Japanese)
- [Web Verification](docs/OpenWebPage.md) - Quick browser check (Japanese)

## FAQ

**What is RAG?**  
Retrieval-Augmented Generation: retrieve relevant context, pass it to an LLM, and generate answers based on that context.

**Where is ChromaDB data stored?**  
In the `chroma_db/` directory. The vector index built from your PDFs is stored there.

**How does Ollama integrate with RAG?**  
Select `Provider: Ollama` in the sidebar and set `Ollama Base URL` to `http://localhost:11434`. You can then use Ollama for RAG answers, embeddings, and evaluation.

**Can't upload PDF in Streamlit?**  
Use the file uploader in Step 1, then run text extraction and chunking in Step 2. If ChromaDB is empty, run embedding in Step 3.

## Project Structure

- `app.py`: Main Streamlit application.
- `components/`: UI components for each step.
- `services/`: Backend logic (PDF, ChromaDB, LLM).
- `chroma_db/`: Vector database storage directory.
