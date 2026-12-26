from langgraph.graph import START, END, StateGraph
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from chatbot_first.state.joke_state import joke_state
from chatbot_first.nodes.generate_joke_nodes import generate_joke, generate_explanation

checkpoint = MemorySaver()

graph = StateGraph(joke_state)

# add nodes
graph.add_node("generate_joke", generate_joke)
graph.add_node("generate_explanation", generate_explanation)

# add edges

graph.add_edge(START, "generate_joke")
graph.add_edge("generate_joke", "generate_explanation")
graph.add_edge("generate_explanation", END)

workflow = graph.compile(checkpointer=checkpoint)
