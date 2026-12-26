from chatbot_first.state.joke_state import joke_state
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

CHAT_MODEL = "gemini-2.5-flash"

llm = ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0)


def generate_joke(state: joke_state):
    ...


def generate_explanation(state: joke_state):
    ...
