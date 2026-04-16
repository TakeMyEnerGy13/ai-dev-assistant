from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langchain_core.vectorstores import VectorStoreRetriever
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from src.agents.code_agent import make_code_agent
from src.agents.notes_agent import make_notes_agent
from src.agents.rag_agent import make_rag_agent
from src.agents.supervisor import make_supervisor
from src.state import AgentState


def _notes_routing(state: AgentState) -> str:
    """Route to ToolNode if the notes agent issued tool calls, else end."""
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "notes_tools"
    return END


def build_graph(
    llm: BaseChatModel,
    retriever: VectorStoreRetriever,
    save_note: BaseTool,
    read_notes: BaseTool,
):
    """Assemble the full LangGraph app."""
    supervisor = make_supervisor(llm)
    code_agent = make_code_agent(llm)
    rag_agent = make_rag_agent(llm, retriever)
    notes_agent = make_notes_agent(llm, save_note, read_notes)
    notes_tool_node = ToolNode([save_note, read_notes])

    graph = StateGraph(AgentState)
    graph.add_node("supervisor", supervisor)
    graph.add_node("code", code_agent)
    graph.add_node("rag", rag_agent)
    graph.add_node("notes", notes_agent)
    graph.add_node("notes_tools", notes_tool_node)

    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        lambda state: state["next"],
        {
            "code": "code",
            "rag": "rag",
            "notes": "notes",
            "end": END,
        },
    )
    graph.add_edge("code", END)
    graph.add_edge("rag", END)
    graph.add_conditional_edges(
        "notes",
        _notes_routing,
        {"notes_tools": "notes_tools", END: END},
    )
    graph.add_edge("notes_tools", END)

    return graph.compile()
