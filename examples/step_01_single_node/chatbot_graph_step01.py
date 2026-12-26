import warnings
from langgraph.graph import START, END, StateGraph
from langchain_core.messages import HumanMessage

from dotenv import load_dotenv

from chatbot_first.state.chatbot_state import ChatState
from chatbot_first.nodes.chatbot_nodes import chat_node

warnings.filterwarnings(
    "ignore",
    message=".*Fixed sampling defaults.*",
    category=UserWarning,
)

load_dotenv()

graph = StateGraph(ChatState)

# add nodes
graph.add_node("chat_node", chat_node)

# add edges
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

workflow = graph.compile()

while True:
    user_message = input("Type here: ")
    print("User: ", user_message)

    if user_message.strip().lower() in ['exit', 'quit', 'bye']:
        break

    response = workflow.invoke({
        "message": [HumanMessage(content=user_message)]
    })

    print(f"AI: {response['message'][-1].text}")
    # print(f"Response::::: {response}")
