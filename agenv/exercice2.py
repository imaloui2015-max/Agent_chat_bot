from typing import TypedDict, Sequence, Annotated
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

qa_history = []



class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

@tool
def save_message(filename: str) -> str:
    """this save the conversation btw ai and human in a current file"""
    global qa_history
    if not filename.endswith(".txt"):
        filename = f"{filename}.txt"
    with open(filename, "w") as file:
        for q, a in qa_history:
            file.write(f"Q: {q}\n A: {a}\n\n")
        return f"we saved the conversation in {filename}"

tools = [save_message]

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", api_key=key).bind_tools(tools)

def qa_agent(state: AgentState) -> AgentState:
    system_prompt = SystemMessage(content= f"""YOU ARE A HELPFER AI ASSISTANT TO ANSWER THE USER QUESTIONS MAKE SURE TO ANSWERING WITH PRESICION ND SIMPLY WITHOUT ANY DIFFICLTE.
    THE QUESTIONS:
    {qa_history}  """)

    if not state["messages"]:
        user_input = "HI u can ask a question"
        user_message = HumanMessage(content=user_input)
    else:
        user_input = input("Enter your question: ")
        user_message = HumanMessage(content=user_input)

    all_messages = [system_prompt] + state['messages'] + [user_message]

    response = model.invoke(all_messages)

    if isinstance(response.content, list):
        text = response.content[0].get("text", "")
    else:
        text = response.content

    print(f"\nAI: {text}")

    qa_history.append((user_input, text))

    if hasattr(response, "tool_calls") and response.tool_calls:
        print(f"\nTool Used: {[tc["name"] for tc in response.tool_calls]}")
    
    return {"messages": list(state["messages"]) + [user_message, response]}

def should_contine(state: AgentState) -> AgentState:
    messages = state['messages']

    for message in reversed(messages):
        if isinstance(message, ToolMessage) and "saved" in message.content.lower():
            return "end"
        return "continue"
    
def print_message(messages):
    if not messages:
        return
    
    for message in messages[-3:]:
        if isinstance(message,ToolMessage):
            print("\nTool: {message.content}")

graph = StateGraph(AgentState)
graph.add_node("agent", qa_agent)
graph.add_node("tools", ToolNode(tools))
graph.set_entry_point("agent")
graph.add_edge("agent", "tools")
graph.add_conditional_edges(
    "tools",
    should_contine,
    {
        "continue": "agent",
        "end": END,
    }
)
app = graph.compile()


def run_message():
    print("\n===========Qestion & Answer========")
    state = {"messages": []}

    for step in app.stream(state, stream_mode="values"):
        if "messages" in step:
            print_message(step["messages"])
    print("\n=====Session Ended======")

if __name__=="__main__":
    run_message()
    