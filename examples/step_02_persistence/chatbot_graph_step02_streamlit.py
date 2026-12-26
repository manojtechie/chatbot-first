import warnings
from langgraph.graph import START, END, StateGraph
from langchain_core.messages import HumanMessage, AIMessageChunk
#  The following import used as a in-memory persistance
from langgraph.checkpoint.memory import MemorySaver
import streamlit as st
from dotenv import load_dotenv

from chatbot_first.state.chatbot_state import ChatState
from chatbot_first.nodes.chatbot_nodes import chat_node

warnings.filterwarnings(
    "ignore",
    message=".*Fixed sampling defaults.*",
    category=UserWarning,
)

load_dotenv()

check_point = MemorySaver()
graph = StateGraph(ChatState)

# add nodes
graph.add_node("chat_node", chat_node)

# add edges
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)


workflow = graph.compile(checkpointer=check_point)

# Primus Agentic chatbot with LangGraph
st.title("Primus Agentic chatbot")

config = {"configurable": {"thread_id": "manoj-cli-session"}}

if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

# loading the conversation history
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])


def stream_text_only(prompt: str):
    for message_chunk, metadata in workflow.stream(
        {"message": [HumanMessage(content=prompt)]},
        config=config,
        stream_mode="messages",
    ):
        if not isinstance(message_chunk, AIMessageChunk):
            continue

        content = message_chunk.content
        if isinstance(content, str):
            yield content
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    text = block.get("text", "")
                    if text:
                        yield text


user_input = st.chat_input("Type here")

if user_input:
    # first add the message to the message_history
    st.session_state["message_history"].append(
        {'role': 'user', 'content': user_input})
    with st.chat_message("User"):
        st.text(user_input)

    with st.chat_message("assistant"):
        ai_message = st.write_stream(stream_text_only(user_input))

    st.session_state["message_history"].append(
        {'role': 'assistant', 'content': ai_message})
