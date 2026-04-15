from langchain_core.language_models import BaseChatModel
from src.state import AgentState, RouterDecision


SUPERVISOR_PROMPT = """You route user messages to the correct specialized agent.

Choose ONE of:
- "code"  : user wants help with code (explain, review, generate docstrings, write PR description)
- "rag"   : user asks about documentation, project knowledge, or anything that needs search
- "notes" : user wants to save, list, or recall session notes
- "end"   : user is just chatting and no agent is needed

Reply only with the routing decision."""


def make_supervisor(llm: BaseChatModel):
    """Build the supervisor router node."""
    router = llm.with_structured_output(RouterDecision)

    def supervisor_node(state: AgentState) -> dict:
        last = state["messages"][-1].content
        decision: RouterDecision = router.invoke(
            f"{SUPERVISOR_PROMPT}\n\nUser message: {last}"
        )
        return {"next": decision.next, "intent": decision.next}

    return supervisor_node
