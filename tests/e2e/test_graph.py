from pathlib import Path
from unittest.mock import MagicMock
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from src.graph import build_graph
from src.state import RouterDecision
from src.tools.notes_manager import make_notes_tools


def _build_fake_llm(router_next: str, response_text: str) -> MagicMock:
    fake_llm = MagicMock()

    structured = MagicMock()
    structured.invoke.return_value = RouterDecision(next=router_next)
    fake_llm.with_structured_output.return_value = structured

    fake_llm.invoke.return_value = AIMessage(content=response_text)

    bound = MagicMock()
    bound.invoke.return_value = AIMessage(content=response_text)
    fake_llm.bind_tools.return_value = bound

    return fake_llm


def test_graph_routes_to_code(tmp_path: Path):
    fake_llm = _build_fake_llm("code", "Here is the explanation.")
    save_note, read_notes = make_notes_tools(tmp_path / "notes")
    retriever = MagicMock()
    retriever.invoke.return_value = []

    app = build_graph(fake_llm, retriever, save_note, read_notes)
    result = app.invoke({
        "messages": [HumanMessage(content="explain this")],
        "intent": "",
        "context": [],
        "code_input": None,
        "notes": [],
        "next": "",
    })

    assert any("explanation" in m.content.lower() for m in result["messages"] if hasattr(m, "content"))


def test_graph_routes_to_rag_with_results(tmp_path: Path):
    fake_llm = _build_fake_llm("rag", "From the docs: LangGraph orchestrates agents. [a.md]")
    save_note, read_notes = make_notes_tools(tmp_path / "notes")
    retriever = MagicMock()
    retriever.invoke.return_value = [
        Document(page_content="LangGraph orchestrates agents.", metadata={"source": "a.md"}),
    ]

    app = build_graph(fake_llm, retriever, save_note, read_notes)
    result = app.invoke({
        "messages": [HumanMessage(content="what is LangGraph?")],
        "intent": "",
        "context": [],
        "code_input": None,
        "notes": [],
        "next": "",
    })

    assert any("langgraph" in m.content.lower() for m in result["messages"] if hasattr(m, "content"))


def test_graph_routes_to_notes(tmp_path: Path):
    fake_llm = _build_fake_llm("notes", "Saved your note.")
    save_note, read_notes = make_notes_tools(tmp_path / "notes")
    retriever = MagicMock()

    app = build_graph(fake_llm, retriever, save_note, read_notes)
    result = app.invoke({
        "messages": [HumanMessage(content="save: chroma dir is ./chroma_db")],
        "intent": "",
        "context": [],
        "code_input": None,
        "notes": [],
        "next": "",
    })

    assert any("saved" in m.content.lower() for m in result["messages"] if hasattr(m, "content"))


def test_notes_agent_actually_persists_note(tmp_path: Path):
    """ToolNode executes save_note when LLM returns a tool_call — note must appear on disk."""
    notes_dir = tmp_path / "notes"
    save_note, read_notes = make_notes_tools(notes_dir)

    fake_llm = MagicMock()
    structured = MagicMock()
    structured.invoke.return_value = RouterDecision(next="notes")
    fake_llm.with_structured_output.return_value = structured

    tool_call_msg = AIMessage(
        content="",
        tool_calls=[{
            "name": "save_note",
            "args": {"text": "langgraph uses operator.add for messages"},
            "id": "call_001",
            "type": "tool_call",
        }],
    )
    bound = MagicMock()
    bound.invoke.return_value = tool_call_msg
    fake_llm.bind_tools.return_value = bound
    fake_llm.invoke.return_value = AIMessage(content="unused")

    app = build_graph(fake_llm, MagicMock(), save_note, read_notes)
    app.invoke({
        "messages": [HumanMessage(content="save: langgraph uses operator.add for messages")],
        "intent": "",
        "context": [],
        "code_input": None,
        "notes": [],
        "next": "",
    })

    notes_files = list(notes_dir.glob("*.md"))
    assert len(notes_files) == 1
    assert "operator.add" in notes_files[0].read_text(encoding="utf-8")
