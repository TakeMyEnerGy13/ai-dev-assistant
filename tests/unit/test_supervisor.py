from unittest.mock import MagicMock
from langchain_core.messages import HumanMessage
from src.agents.supervisor import make_supervisor
from src.state import RouterDecision


def _state_with(text: str) -> dict:
    return {
        "messages": [HumanMessage(content=text)],
        "intent": "",
        "context": [],
        "code_input": None,
        "notes": [],
        "next": "",
    }


def test_supervisor_routes_to_code():
    fake_llm = MagicMock()
    structured = MagicMock()
    structured.invoke.return_value = RouterDecision(next="code")
    fake_llm.with_structured_output.return_value = structured

    node = make_supervisor(fake_llm)
    result = node(_state_with("explain this function"))
    assert result["next"] == "code"
    assert result["intent"] == "code"


def test_supervisor_routes_to_rag():
    fake_llm = MagicMock()
    structured = MagicMock()
    structured.invoke.return_value = RouterDecision(next="rag")
    fake_llm.with_structured_output.return_value = structured

    node = make_supervisor(fake_llm)
    result = node(_state_with("what does the docs say about X?"))
    assert result["next"] == "rag"
