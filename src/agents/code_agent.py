from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage
from src.state import AgentState


CODE_AGENT_PROMPT = """You are a senior code reviewer and explainer.

Given the user message, do exactly what they ask:
- "explain X" → walk through the code clearly, mention edge cases
- "review X" → list concrete issues with severity (critical/minor/style)
- "docstring for X" → return only the docstring in standard format
- "PR description" → write a markdown PR description with sections: Summary, Changes, Test plan"""


def make_code_agent(llm: BaseChatModel):
    """Build the code agent node."""

    def code_node(state: AgentState) -> dict:
        messages = [SystemMessage(content=CODE_AGENT_PROMPT)] + state["messages"]
        response = llm.invoke(messages)
        return {"messages": [response]}

    return code_node
