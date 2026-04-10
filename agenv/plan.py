from typing import TypedDict, Sequence, Annotated, List
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage, SystemMessage
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
import os

import dotenv

dotenv.load_dotenv()

key = os.getenv("GOOGLE_API_KEY")

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", api_key=key)

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


def Agent(state: AgentState) -> AgentState:
    messages = state['messages']
    system_prompt = SystemMessage(content="you are an ai assistance that help the user by aswering the questions")

    all_messages = [system_prompt] + list(messages)

    response = model.invoke(all_messages)

    return {"messages": [response.content]}

graph = StateGraph(AgentState)
graph.add_node("agent", Agent)
graph.set_entry_point("agent")
graph.add_edge("agent", END)
app = graph.compile()

inputs = {"messages": HumanMessage(content="can u tell the color of the sky")}

for event in app.stream(inputs):
    print(event)

