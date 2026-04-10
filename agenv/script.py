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

model = ChatGoogleGenerativeAI(model="gemeni-2.5-flash", api_key=key)

class AgentState(TypedDict):
    topic: str
    research: str
    draft: str
    critic: str

def research(state: AgentState) -> AgentState:
    prompt = f"DO research about this topic {state["topic"]}"

    response = model.invoke(prompt)

    return {"response": response.content}

def draft(state: AgentState) -> AgentState:
    prompt = f"write a detailed artical text based on this research: {state["research"]}"

    response = model.invoke(prompt)

    return {"draft": response.content}

def critic(state: AgentState) -> AgentState:
    prompt = f"critique {state['draft']}"

    response = model.invoke(prompt)

    return {"critic": response.content}

graph = StateGraph(AgentState)
graph.add_node("research", research)
graph.add_node("draft", draft)
graph.add_node("critic", critic)
graph.set_entry_point("research")
graph.add_edge("research", "draft")
graph.add_edge("draft", "critic")
graph.add_edge("critic", END)

app = graph.compile()

result = app.invoke({"topic": "AI"})

print("\n Research:\n", result["research"])
print("\n Draft:\n", result["draft"])
print("\n Critic:\n", result["critic"])
