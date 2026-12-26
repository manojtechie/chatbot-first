from chatbot_first.state.chatbot_state import ChatState
from langchain_google_genai import ChatGoogleGenerativeAI

from dotenv import load_dotenv

load_dotenv()

CHAT_MODEL = "gemini-2.5-flash"

llm = ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0)


def chat_node(state: ChatState):
    messages = state["message"]
    response = llm.invoke(messages)

    return {'message': [response]}
