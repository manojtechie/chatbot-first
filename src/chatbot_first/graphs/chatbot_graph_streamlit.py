import warnings

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessageChunk, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from chatbot_first.nodes.chatbot_nodes import chat_node
from chatbot_first.state.chatbot_state import ChatState
from chatbot_first.utils.chatbot_utils import generate_thread_id

warnings.filterwarnings(
    "ignore",
    message=".*Fixed sampling defaults.*",
    category=UserWarning,
)

load_dotenv()


# add a new thread id to the conversation list
def add_thread_to_conversation(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


#  Create a completely new chat conversation
def reset_chat():
    # genarate and assign new thread id
    st.session_state["thread_id"] = generate_thread_id()

    # clear current chat messages from the UI
    st.session_state["message_history"] = []

    # add the new thread to the conversation list
    add_thread_to_conversation(st.session_state["thread_id"])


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

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

# create a thread ID when the app runs for the first time
if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

#  Create a list for storing all the conversation thread IDs
if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = []

# Add the side bar to the UI
st.sidebar.title("Recent chats")

# Create a button for starting a new Conversation
if st.sidebar.button("New Chat"):
    # reset the current chat and create a new thread
    reset_chat()

    #  rerun the streamlit app to update the interface
    st.rerun()

# loading the conversation history
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.text(message["content"])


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
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("User"):
        st.text(user_input)

    with st.chat_message("assistant"):
        ai_message = st.write_stream(stream_text_only(user_input))

    st.session_state["message_history"].append(
        {"role": "assistant", "content": ai_message}
    )

######################################################################
# response = workflow.invoke({
#     "message": [HumanMessage(content=user_input)]
# },
#     config=config
# )
# ai_message = response['message'][-1].text
# #  add the message to the message_history
# st.session_state["message_history"].append(
#     {'role': 'assistant', 'content': ai_message})
# with st.chat_message("assistant"):
#     st.text(ai_message)
######################################################################
# while True:
#     user_message = input("Type here: ")
#     print("User: ", user_message)

#     if user_message.strip().lower() in ['exit', 'quit', 'bye']:
#         break

#     response = workflow.invoke({
#         "message": [HumanMessage(content=user_message)]
#     },
#         config=config
#     )

#     print(f"AI: {response['message'][-1].text}")
# print(f"Response::::: {response}")
