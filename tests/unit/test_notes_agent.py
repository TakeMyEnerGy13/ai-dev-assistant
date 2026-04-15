from pathlib import Path
from unittest.mock import MagicMock
from langchain_core.messages import AIMessage, HumanMessage
from src.agents.notes_agent import make_notes_agent
from src.tools.notes_manager import make_notes_tools


def test_notes_agent_calls_llm_with_tools(tmp_path: Path):
    save_note, read_notes = make_notes_tools(tmp_path)

    fake_llm = MagicMock()
    bound_llm = MagicMock()
    bound_llm.invoke.return_value = AIMessage(content="Saved your note.")
    fake_llm.bind_tools.return_value = bound_llm

    node = make_notes_agent(fake_llm, save_note, read_notes)
    state = {
        "messages": [HumanMessage(content="save: chroma persist dir is ./chroma_db")],
        "intent": "notes",
        "context": [],
        "code_input": None,
        "notes": [],
        "next": "notes",
    }
    result = node(state)

    fake_llm.bind_tools.assert_called_once()
    assert "messages" in result
    assert isinstance(result["messages"][0], AIMessage)
