from operator import add
from typing import Annotated, Literal, TypedDict
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from pydantic import BaseModel


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add]
    intent: str
    context: list[Document]
    code_input: str | None
    notes: list[str]
    next: str


class RouterDecision(BaseModel):
    """Output schema for the supervisor router."""
    next: Literal["code", "rag", "notes", "end"]
