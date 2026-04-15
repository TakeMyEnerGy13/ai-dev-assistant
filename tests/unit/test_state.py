from langchain_core.messages import HumanMessage
from src.state import AgentState, RouterDecision


def test_agent_state_can_be_constructed():
    state: AgentState = {
        "messages": [HumanMessage(content="hi")],
        "intent": "",
        "context": [],
        "code_input": None,
        "notes": [],
        "next": "",
    }
    assert state["messages"][0].content == "hi"
    assert state["next"] == ""


def test_router_decision_validates_literal():
    decision = RouterDecision(next="code")
    assert decision.next == "code"
