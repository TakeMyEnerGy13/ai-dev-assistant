"""CLI: ingest a directory of markdown docs into the local Chroma store.

Usage:
    python scripts/ingest_docs.py <docs_dir>
"""
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from src.rag.ingest import ingest_directory


def main() -> int:
    load_dotenv()
    if len(sys.argv) != 2:
        print("Usage: python scripts/ingest_docs.py <docs_dir>")
        return 1

    docs_dir = Path(sys.argv[1])
    if not docs_dir.is_dir():
        print(f"Error: {docs_dir} is not a directory")
        return 1

    persist_dir = Path(os.getenv("CHROMA_PERSIST_DIR", "./chroma_db"))
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    print(f"Ingesting from {docs_dir} → {persist_dir}")
    count = ingest_directory(docs_dir, persist_dir, embeddings)
    print(f"Done. {count} chunks written.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
