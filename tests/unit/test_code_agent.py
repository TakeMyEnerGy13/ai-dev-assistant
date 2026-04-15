from unittest.mock import MagicMock
from langchain_core.messages import AIMessage, HumanMessage
from src.agents.code_agent import make_code_agent


def test_code_agent_appends_assistant_message():
    fake_llm = MagicMock()
    fake_llm.invoke.return_value = AIMessage(content="This function adds two numbers.")

    node = make_code_agent(fake_llm)
    state = {
        "messages": [HumanMessage(content="explain: def add(a,b): return a+b")],
        "intent": "code",
        "context": [],
        "code_input": None,
        "notes": [],
        "next": "code",
    }
    result = node(state)

    assert "messages" in result
    assert len(result["messages"]) == 1
    assert isinstance(result["messages"][0], AIMessage)
    assert "adds two numbers" in result["messages"][0].content
