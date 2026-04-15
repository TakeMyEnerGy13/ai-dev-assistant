from pathlib import Path
from unittest.mock import MagicMock
from langchain_core.embeddings import FakeEmbeddings
from src.rag.ingest import ingest_directory
from src.rag.retriever import load_retriever
from src.tools.vector_search import make_vector_search_tool


def test_vector_search_tool_returns_chunks_with_sources(tmp_path: Path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "a.md").write_text("LangGraph orchestrates multi-agent systems.", encoding="utf-8")

    persist_dir = tmp_path / "chroma"
    embeddings = FakeEmbeddings(size=64)
    ingest_directory(docs_dir, persist_dir, embeddings)

    retriever = load_retriever(persist_dir, embeddings, k=2)
    vector_search = make_vector_search_tool(retriever)

    result = vector_search.invoke({"query": "LangGraph"})
    assert "LangGraph" in result
    assert "a.md" in result


def test_vector_search_returns_error_string_on_retriever_failure():
    retriever = MagicMock()
    retriever.invoke.side_effect = RuntimeError("Chroma connection failed")
    vector_search = make_vector_search_tool(retriever)

    result = vector_search.invoke({"query": "anything"})
    assert "error" in result.lower()
    assert isinstance(result, str)
