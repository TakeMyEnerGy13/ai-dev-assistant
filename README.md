# AI Dev Assistant

A multi-agent developer assistant built on LangGraph. Demonstrates RAG, multi-agent orchestration, tool use, and dependency-injected LLMs for testability.

## Architecture

A LangGraph supervisor routes user messages to one of three specialized agents:

- **Code Agent** — explains, reviews, and generates documentation for code
- **RAG Agent** — answers questions over a local Chroma vector store with source citations
- **Notes Agent** — saves and retrieves session notes via tool calls

All agents share a single `AgentState` TypedDict. The LLM is dependency-injected into agent factories, allowing unit tests to mock it without API calls.

```
User → Supervisor → {Code | RAG | Notes} → User
```

## Setup

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash
pip install -e ".[dev]"
cp .env.example .env
# fill in OPENAI_API_KEY
```

## Loading documentation for RAG

```bash
python scripts/ingest_docs.py path/to/your/docs
```

## Running the UI

```bash
streamlit run app.py
```

## Running tests

```bash
pytest -v
```

All tests run with mocked LLMs — no API key required for CI.

## Tech Stack

LangChain · LangGraph · Chroma · OpenAI · Streamlit · pytest
