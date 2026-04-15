from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langchain_core.tools import BaseTool
from src.state import AgentState


NOTES_AGENT_PROMPT = """You manage the user's session notes.

You have two tools:
- save_note(text): persist a note
- read_notes(): list all existing notes

Decide which tool to call based on the user's message. After calling the tool,
respond conversationally with the result."""


def make_notes_agent(
    llm: BaseChatModel,
    save_note: BaseTool,
    read_notes: BaseTool,
):
    """Build the notes agent node."""
    tools = [save_note, read_notes]
    bound = llm.bind_tools(tools)

    def notes_node(state: AgentState) -> dict:
        messages = [SystemMessage(content=NOTES_AGENT_PROMPT)] + state["messages"]
        response = bound.invoke(messages)
        return {"messages": [response]}

    return notes_node
