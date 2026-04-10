from typing import Annotated, Sequence, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage #the fondation class for all message types in langgraph
from langchain_core.messages import ToolMessage #Passes the data back to LLM after it calls a tool such a sthe content as the content and the
from langchain_core.messages import SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
import os

load_dotenv()
key = os.getenv("GOOGLE_API_KEY")
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

@tool
def add(a: int, b: int):
    """this is an addition func that add to number together"""

    return a + b

@tool
def substraction(a: int, b: int):
    """this is an substraction func that add to number together"""

    return a - b

@tool
def multiply(a: int, b: int):
    """this is an multiply func that add to number together"""

    return a * b


tools = [add, multiply, substraction]

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", api_key=key).bind_tools(tools)

def model_call(state:AgentState) -> AgentState:
    system_prompt = SystemMessage(content=
                                  "You are my AI assinstante, please answer my query to the best of your ability."
    )
    response = model.invoke([system_prompt] + state["messages"])
    return {"messages": [response]}

def should_continue(state: AgentState):
    messages = state["messages"]
    last_message = messages[-1]
    if not last_message.tool_calls:
        return "end"
    else:
        return "continue"

graph = StateGraph(AgentState)
graph.add_node("agent", model_call)

tool_node = ToolNode(tools=tools)
graph.add_node("tools", tool_node)

graph.set_entry_point("agent")
graph.add_conditional_edges(
    "agent",
    should_continue,
    {
        "continue": "tools",
        "end": END
    }
)

graph.add_edge("tools", "agent")

app = graph.compile()

def print_stream(stream):
    for s in stream:
        message = s["messages"][-1]
        if isinstance(message, tuple):
            print(message)
        else:
            message.pretty_print()


inputs = {"messages": [("user", " Add 34 + 2 and then multiply the result by 5 ")]}
print_stream(app.stream(inputs, stream_mode="values"))