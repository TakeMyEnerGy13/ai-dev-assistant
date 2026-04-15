from unittest.mock import MagicMock
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from src.agents.rag_agent import make_rag_agent


def test_rag_agent_uses_retriever_and_returns_answer():
    retriever = MagicMock()
    retriever.invoke.return_value = [
        Document(page_content="LangGraph is for stateful agents.", metadata={"source": "docs/a.md"}),
    ]

    fake_llm = MagicMock()
    fake_llm.invoke.return_value = AIMessage(content="LangGraph builds stateful multi-agent systems. [a.md]")

    node = make_rag_agent(fake_llm, retriever)
    state = {
        "messages": [HumanMessage(content="what is LangGraph?")],
        "intent": "rag",
        "context": [],
        "code_input": None,
        "notes": [],
        "next": "rag",
    }
    result = node(state)

    retriever.invoke.assert_called_once_with("what is LangGraph?")
    assert "messages" in result
    assert "context" in result
    assert len(result["context"]) == 1
    assert "LangGraph" in result["messages"][0].content


def test_rag_agent_handles_no_results():
    retriever = MagicMock()
    retriever.invoke.return_value = []

    fake_llm = MagicMock()
    node = make_rag_agent(fake_llm, retriever)
    state = {
        "messages": [HumanMessage(content="anything")],
        "intent": "rag",
        "context": [],
        "code_input": None,
        "notes": [],
        "next": "rag",
    }
    result = node(state)

    fake_llm.invoke.assert_not_called()
    assert "no relevant documents" in result["messages"][0].content.lower()
