from pathlib import Path
from langchain_core.embeddings import FakeEmbeddings
from src.rag.ingest import ingest_directory
from src.rag.retriever import load_retriever


def test_ingest_directory_persists_chunks(tmp_path: Path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "a.md").write_text("LangGraph is a framework for building stateful agents.", encoding="utf-8")
    (docs_dir / "b.md").write_text("Chroma is a local vector database.", encoding="utf-8")

    persist_dir = tmp_path / "chroma"
    embeddings = FakeEmbeddings(size=64)

    count = ingest_directory(
        docs_dir=docs_dir,
        persist_dir=persist_dir,
        embeddings=embeddings,
    )

    assert count >= 2
    assert persist_dir.exists()


def test_load_retriever_returns_relevant_chunks(tmp_path: Path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "a.md").write_text("LangGraph is a framework for building stateful agents.", encoding="utf-8")
    (docs_dir / "b.md").write_text("Chroma is a local vector database.", encoding="utf-8")

    persist_dir = tmp_path / "chroma"
    embeddings = FakeEmbeddings(size=64)
    ingest_directory(docs_dir, persist_dir, embeddings)

    retriever = load_retriever(persist_dir, embeddings, k=2)
    docs = retriever.invoke("LangGraph framework")

    assert len(docs) <= 2
    assert any("LangGraph" in d.page_content for d in docs)
