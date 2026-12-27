#  LLM RAG Performance Analytics

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20DB-red.svg)](https://qdrant.tech/)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20LLMs-black.svg)](https://ollama.com/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **A high-performance benchmark & evaluation platform for comparing local (Ollama) and cloud LLMs in Retrieval-Augmented Generation (RAG) pipelines.**

Designed around a **zero API-cost policy** — evaluating open-weight local models against free-tier cloud APIs (Groq, Google AI Studio) under identical, scientifically controlled retrieval conditions.

---

##  Highlights

- **Local & Cloud LLM Orchestration:** Seamlessly switch between local models (Ollama: GPT-OSS 20B, Gemma 4 26B A4B) and free-tier cloud APIs (Groq, Google AI Studio).
- **Fixed-Retrieval Control:** Compares generators objectively by holding embeddings (`all-MiniLM-L6-v2`) and vector search (Qdrant) constant across multiple chunk sizes (`256`, `512`, `1024`) and optional cross-encoder reranking.
- **Automated & LLM-as-Judge Evaluation:** Real-time scoring using lexical metrics (Exact Match, Token F1), refusal detection, retrieval diagnostics, and automated LLM-as-judge verdicts (Faithfulness, Correctness, Relevance).
- **Human-in-the-Loop Validation:** Built-in stratified sampling, two-rater manual review workflows, and inter-rater reliability analysis (Cohen’s kappa).
- **Multi-Format Persistence:** All benchmark runs, latencies, tokens/sec, and retry accounting are stored durably across **JSONL**, **CSV**, and a queryable **SQLite** database.
- **Interactive Web UI & CLI:** Modern single-page web dashboard for live queries and visual comparisons, backed by a production-ready FastAPI backend.

---

##  Evaluated Models

The registry contains four models arranged as two same-model local/cloud pairs, with reasoning controls aligned within each pair:

| Pair | Local (Ollama) | Cloud (free tier) | Reasoning |
|---|---|---|---|
| GPT-OSS 20B | `gpt-oss:20b` (MXFP4) | Groq `openai/gpt-oss-20b` | low / low |
| Gemma 4 26B A4B | `gemma4:26b-a4b-it-qat` (Q4_0) | Google AI Studio `gemma-4-26b-a4b-it` | off / off |

The QAT quantisation of the local Gemma model is used to fit within 16 GB of VRAM.

---

##  Architecture

```mermaid
flowchart LR
    A[Corpora<br/>Wiki / SQuAD / TriviaQA] --> B[Loader + Chunker]
    B --> C[Embeddings<br/>all-MiniLM-L6-v2]
    C --> D[(Qdrant Vector DB)]
    Q[User Question] --> E[Retriever<br/>top-k + reranker]
    D --> E
    E --> F[Prompt Assembly]
    F --> G[LLM Generator<br/>Ollama / Groq / Google]
    G --> H[Answer & Timings]
    H --> I[Automated Metrics<br/>+ LLM Judge]
    I --> K[(JSONL / CSV / SQLite)]
```

---

##  Quick Start

Get the entire stack running locally in under 2 minutes:

### 1. Prerequisites
- **Python 3.12+** & [uv](https://docs.astral.sh/uv/) package manager
- **Docker** (for Qdrant vector database)
- **Ollama** (for local models, e.g. `curl -fsSL https://ollama.com/install.sh | sh`)

### 2. Setup Environment
```bash
git clone https://github.com/your-username/llm-rag-performance-analytics.git
cd llm-rag-performance-analytics

# Installs dependencies with uv and sets up .env
make setup
```
*(Optional)* Add your free-tier API keys (`GROQ_API_KEY`, `GOOGLE_API_KEY`) to `.env` if you want to test cloud providers.

### 3. Start Services & Ingest Sample Data
```bash
# 1. Start Qdrant vector database
make docker-up

# 2. Pull the local models (GPT-OSS 20B and Gemma 4 26B A4B QAT)
make pull-models
# Or pull a single model, e.g.:
# ollama pull gpt-oss:20b

# 3. Ingest Wikipedia sample corpus into Qdrant
uv run python -m src.data.ingest --dataset wiki --chunk-size 512
```

### 4. Launch the Web App
```bash
make dev
```
Open **[http://localhost:8000](http://localhost:8000)** to explore the web interface!  
Interactive Swagger API docs are available at **[http://localhost:8000/docs](http://localhost:8000/docs)**.

---

##  Running Benchmarks

Run reproducible evaluations across models, datasets, and RAG configurations via CLI:

```bash
# Smoke test (quick sanity check on 5 questions)
uv run python -m src.evaluation.run_eval \
  --benchmark wikipedia-simple \
  --models "GPT-OSS 20B" \
  --rag-config basic-512 \
  --limit 5

# Full evaluation run with LLM-as-judge
uv run python -m src.evaluation.run_eval \
  --benchmark squad \
  --models "GPT-OSS 20B" \
  --rag-config basic-512 \
  --judge-model "GPT-OSS 20B"
```

### Inspecting Results

Results are immediately saved and queryable:
```bash
# Query aggregate performance and quality via SQLite
sqlite3 data/evaluation/evaluation.sqlite \
  "SELECT model_name, rag_config, COUNT(*), ROUND(AVG(f1), 3) as avg_f1, ROUND(AVG(generation_time_ms), 1) as avg_latency_ms \
   FROM runs JOIN results USING(run_id) \
   GROUP BY 1, 2;"
```

---

##  Repository Structure

```text
├── src/
│   ├── api/            # FastAPI web server and REST routes
│   ├── config/         # Model registry, RAG configs, and settings
│   ├── data/           # Loaders, chunking strategies, embeddings, Qdrant ingestion
│   ├── evaluation/     # Benchmarks, metrics (EM/F1), LLM-judge, runners, SQLite store
│   ├── rag/            # Retriever (top-k, reranking), prompt templates, model adapters
│   └── web/            # Single-page frontend dashboard (Vanilla JS/CSS)
├── docs/               # Detailed technical documentation and research protocols
├── tests/              # Test suite (pytest, offline-ready)
├── docker-compose.yml  # Qdrant vector DB container definition
└── Makefile            # Developer automation shortcuts
```

---

##  Developer Commands

| Command | Action |
|---|---|
| `make setup` | Install Python dependencies with `uv` and configure `.env` |
| `make dev` | Start FastAPI development server with auto-reload |
| `make docker-up` | Start Qdrant vector database container |
| `make docker-down` | Stop Docker containers |
| `make pull-models` | Pull default local models via Ollama |
| `make test` | Run automated test suite (`pytest`) |
| `make lint` / `make format` | Check and auto-format code with `ruff` |

---

##  Documentation & Research

For in-depth details on the experimental setup, benchmark datasets, and statistical protocols:

- [Methodology & Protocols](docs/methodology.md) — Research questions, threats to validity, confidence intervals, and citation.
- [Evaluation & Metrics](docs/evaluation.md) — Exact match, F1, refusal detection, LLM-as-judge rubric, and manual scoring.
- [Benchmark Datasets](docs/benchmarks.md) — Corpus provenance, schemas, and alignment validation (SQuAD, TriviaQA, Simple Wiki).

---

##  License

This project is licensed under the [MIT License](LICENSE).
