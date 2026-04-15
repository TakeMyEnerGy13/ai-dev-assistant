from langchain_core.tools import tool
from langchain_core.vectorstores import VectorStoreRetriever


def make_vector_search_tool(retriever: VectorStoreRetriever):
    """Factory that binds a vector_search tool to a specific retriever."""

    @tool
    def vector_search(query: str) -> str:
        """Search the loaded documentation/codebase for relevant chunks.

        Returns matching chunks with their source filenames so you can cite them.
        """
        try:
            docs = retriever.invoke(query)
        except Exception as e:
            return f"Error: retrieval failed: {e}"
        if not docs:
            return "No matching documents found."
        chunks = []
        for d in docs:
            source = d.metadata.get("source", "unknown")
            name = source.split("/")[-1].split("\\")[-1]
            chunks.append(f"[{name}]\n{d.page_content}")
        return "\n\n".join(chunks)

    return vector_search
