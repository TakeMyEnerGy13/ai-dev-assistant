from pathlib import Path
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStoreRetriever


def load_retriever(
    persist_dir: Path,
    embeddings: Embeddings,
    k: int = 5,
) -> VectorStoreRetriever:
    """Open an existing Chroma store and return a retriever."""
    store = Chroma(
        persist_directory=str(persist_dir),
        embedding_function=embeddings,
    )
    return store.as_retriever(search_kwargs={"k": k})
