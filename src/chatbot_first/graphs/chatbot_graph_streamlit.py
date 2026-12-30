"""Streamlit chat interface backed by a LangGraph workflow.

This module contains both the web interface and the LangGraph setup used by
the application. It keeps the visible chat messages in Streamlit session
state, while LangGraph and ``MemorySaver`` keep the conversation state for
each thread ID.
"""

import warnings

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from chatbot_first.nodes.chatbot_nodes import chat_node
from chatbot_first.state.chatbot_state import ChatState
from chatbot_first.utils.chatbot_utils import generate_thread_id

# Gemini/LangChain can emit this informational warning at startup.  Suppress
# only that specific warning so that unrelated application warnings remain
# visible in the terminal.
warnings.filterwarnings(
    "ignore",
    message=".*Fixed sampling defaults.*",
    category=UserWarning,
)

# Load API keys and other configuration from a local .env file into the
# process environment.  Individual LangChain components read these variables.
load_dotenv()


def add_thread_to_conversation(thread_id):
    """Add a thread ID to the sidebar conversation list if it is new.

    Streamlit reruns this script for every interaction.  The conversation
    list is therefore stored in ``st.session_state`` instead of a normal
    local variable.
    """
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def derive_thread_title(messages: list[dict], fallback: str) -> str:
    for msg in messages:
        if msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                words = content.strip().split()
                return " ".join(words[:3])
    return fallback


def reset_chat():
    """Start a fresh conversation and register its thread ID.

    Changing the thread ID makes LangGraph create a separate checkpoint,
    rather than continuing from the previous conversation.
    """
    # Generate a unique identifier that LangGraph uses as this chat's key.
    st.session_state["thread_id"] = generate_thread_id()

    # Clear the messages rendered for the previous conversation.
    st.session_state["message_history"] = []

    # Make the new conversation available in the Recent chats sidebar.
    add_thread_to_conversation(st.session_state["thread_id"])


@st.cache_resource
def get_workflow():
    """Build and cache the compiled LangGraph conversation workflow.

    ``@st.cache_resource`` ensures the graph is created once across Streamlit
    reruns.  ``MemorySaver`` stores graph checkpoints in process memory and
    uses the configured thread ID to isolate individual conversations.
    """
    # The checkpointer saves state after graph runs, allowing history to be
    # restored for a previously selected thread ID.
    check_point = MemorySaver()

    # ChatState defines the state fields that flow through the graph.
    graph = StateGraph(ChatState)

    # The graph has one node: chat_node calls the configured language model.
    graph.add_node("chat_node", chat_node)

    # Execute the chat node immediately after START and finish afterward.
    graph.add_edge(START, "chat_node")
    graph.add_edge("chat_node", END)

    # Compilation turns the graph definition into an object that can invoke
    # or stream requests and persist state through check_point.
    return graph.compile(checkpointer=check_point)


# Build the workflow once and reuse it for all Streamlit interactions.
workflow = get_workflow()

# Main application heading.
st.title("Primus Agentic chatbot")


# Message history mirrors LangGraph messages into Streamlit's chat UI.
# Initializing these values prevents KeyError on the application's first run.
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

# A thread ID is created only once per browser session.  It identifies the
# active LangGraph checkpoint and therefore the active conversation.
if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

# This list represents all conversations shown in the Recent chats sidebar.
if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = []

if "thread_titles" not in st.session_state:
    st.session_state["thread_titles"] = {}


# Register the current conversation even if it was already initialized above.
add_thread_to_conversation(st.session_state["thread_id"])

# LangGraph reads this configuration to select which checkpoint to read and
# update.  Each conversation has a distinct thread_id.
config = {"configurable": {"thread_id": st.session_state["thread_id"]}}


# The sidebar lets the user start or switch between conversation threads.
st.sidebar.title("Recent chats")

# A Streamlit button is false until it is clicked; on a click, reset_chat()
# creates a new thread and st.rerun() immediately redraws the interface.
if st.sidebar.button("New Chat"):
    reset_chat()

    # Rerun so the main area reflects the newly selected empty conversation.
    st.rerun()


def load_chat_history(thread_id: str):
    """Restore one conversation's messages from LangGraph into Streamlit.

    Args:
        thread_id: The LangGraph checkpoint/thread ID to restore.

    HumanMessage and AIMessage objects have separate roles.  They are
    converted to the small dictionaries used by the Streamlit chat renderer.
    """
    # Build thread-specific configuration instead of using the active global
    # config, because the requested thread may not be the currently active one.
    config = {"configurable": {"thread_id": thread_id}}

    # Retrieve the saved LangGraph state associated with this thread.
    saved_state = workflow.get_state(config)

    # ChatState stores the ordered conversation under the "message" key.
    # An empty list is used if no saved state exists.
    messages = saved_state.values.get("message", [])

    # Remove messages displayed for the previous active thread before restoring.
    st.session_state["message_history"] = []

    st.session_state["thread_titles"].setdefault(
        thread_id,
        derive_thread_title(st.session_state["message_history"], thread_id[:8]),
    )

    # Restore supported LangChain message types into a Streamlit-friendly shape.
    for message in messages:
        if isinstance(message, HumanMessage):
            st.session_state["message_history"].append(
                {"role": "user", "content": message.text}
            )
        elif isinstance(message, AIMessage):
            st.session_state["message_history"].append(
                {"role": "assistant", "content": message.text}
            )


# Reverse the list so the newest thread appears first in the sidebar.
for thread_id in reversed(st.session_state["chat_threads"]):
    # Each thread needs its own stable button key.  use_container_width makes
    # the button fill the sidebar instead of retaining a short fixed width.
    label = st.session_state["thread_titles"].get(thread_id, thread_id[:8])
    if st.sidebar.button(label, key=f"chat_{thread_id}", use_container_width=True):
        # Switch the active thread and restore that thread's checkpoint.
        st.session_state["thread_id"] = thread_id

        load_chat_history(thread_id)

        # Redraw the page so the selected conversation replaces the old one.
        st.rerun()


# Render the conversation currently stored in session state.  The loop wraps
# each saved message in the appropriate Streamlit chat bubble.
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.text(message["content"])


def stream_text_only(prompt: str):
    """Stream text from the LangGraph workflow as a text-only generator.

    Args:
        prompt: The user's latest message.

    Yields:
        Each usable string fragment produced by the assistant.

    The workflow's ``messages`` stream mode emits both message chunks and
    metadata.  This function ignores metadata and non-AI chunks, yielding only
    text content that Streamlit can display incrementally.
    """
    # Send the prompt to LangGraph.  HumanMessage marks it as a user message,
    # while config selects the active conversation thread.
    for message_chunk, metadata in workflow.stream(
        {"message": [HumanMessage(content=prompt)]},
        config=config,
        stream_mode="messages",
    ):
        # Some stream items do not represent assistant text; skip them.
        if not isinstance(message_chunk, AIMessageChunk):
            continue

        content = message_chunk.content
        if isinstance(content, str):
            # Most model responses provide plain text in a string chunk.
            yield content
        elif isinstance(content, list):
            # Other model providers or response formats can split content into
            # typed blocks.  Preserve only text blocks and ignore other types.
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    text = block.get("text", "")
                    if text:
                        yield text


# Render a chat input at the bottom of the page.  It returns text only after
# the user submits it, otherwise it returns None.
user_input = st.chat_input("Type here")

if user_input:
    # Persist the submitted prompt before streaming the answer, so a rerun can
    # reproduce the user message even while the assistant is responding.
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    active_id = st.session_state["thread_id"]
    st.session_state["thread_titles"].setdefault(
        active_id,
        derive_thread_title(st.session_state["message_history"], active_id[:8]),
    )

    with st.chat_message("user"):
        st.text(user_input)

    # write_stream consumes the generator and renders each yielded fragment
    # incrementally.  It also returns the complete assistant text for storage.
    with st.chat_message("assistant"):
        ai_message = st.write_stream(stream_text_only(user_input))

    # Save the final response in session state for rendering after reruns.
    st.session_state["message_history"].append(
        {"role": "assistant", "content": ai_message}
    )
