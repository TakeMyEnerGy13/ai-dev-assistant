from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.vectorstores import VectorStoreRetriever
from src.state import AgentState


RAG_AGENT_PROMPT = """You answer questions using ONLY the provided context chunks.

Rules:
- If the answer is not in the context, say so explicitly.
- Always cite the source filename in square brackets after each claim, e.g. [a.md].
- Be concise."""


def _format_context(docs) -> str:
    parts = []
    for d in docs:
        source = d.metadata.get("source", "unknown")
        name = source.split("/")[-1].split("\\")[-1]
        parts.append(f"[{name}]\n{d.page_content}")
    return "\n\n".join(parts)


def make_rag_agent(llm: BaseChatModel, retriever: VectorStoreRetriever):
    """Build the RAG agent node."""

    def rag_node(state: AgentState) -> dict:
        query = state["messages"][-1].content
        docs = retriever.invoke(query)

        if not docs:
            return {
                "messages": [AIMessage(
                    content="No relevant documents found for your query. "
                            "If you haven't loaded any documents yet, run `python scripts/ingest_docs.py` first."
                )],
                "context": [],
            }

        context_text = _format_context(docs)
        prompt = [
            SystemMessage(content=RAG_AGENT_PROMPT),
            SystemMessage(content=f"Context:\n{context_text}"),
            state["messages"][-1],
        ]
        response = llm.invoke(prompt)
        return {"messages": [response], "context": docs}

    return rag_node
