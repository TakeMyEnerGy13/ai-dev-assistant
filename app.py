"""Streamlit entrypoint for the AI Dev Assistant."""
import os
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from src.graph import build_graph
from src.rag.retriever import load_retriever
from src.tools.notes_manager import make_notes_tools


load_dotenv()

st.set_page_config(page_title="AI Dev Assistant", page_icon="🤖")
st.title("AI Dev Assistant")


@st.cache_resource
def get_app():
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    persist_dir = Path(os.getenv("CHROMA_PERSIST_DIR", "./chroma_db"))
    notes_dir = Path(os.getenv("NOTES_DIR", "./notes"))

    if persist_dir.exists():
        retriever = load_retriever(persist_dir, embeddings, k=5)
    else:
        from unittest.mock import MagicMock
        retriever = MagicMock()
        retriever.invoke = lambda q: []

    save_note, read_notes = make_notes_tools(notes_dir)
    return build_graph(llm, retriever, save_note, read_notes)


if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(msg.content)

if prompt := st.chat_input("Ask me to explain code, search docs, or save a note..."):
    user_msg = HumanMessage(content=prompt)
    st.session_state.messages.append(user_msg)
    with st.chat_message("user"):
        st.markdown(prompt)

    app = get_app()
    state = {
        "messages": st.session_state.messages,
        "intent": "",
        "context": [],
        "code_input": None,
        "notes": [],
        "next": "",
    }
    result = app.invoke(state)

    new_messages = result["messages"][len(st.session_state.messages):]
    for msg in new_messages:
        if isinstance(msg, AIMessage):
            st.session_state.messages.append(msg)
            with st.chat_message("assistant"):
                st.markdown(msg.content)
