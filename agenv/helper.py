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

qa_history = []

class AgentState(TypedDict):
    messsages = Annotated[Sequence[BaseMessage], add_messages]

@tool
def save(filename):
    global qa_history
    """save the current conversation"""
    if not filename.endswith(".txt"):
        filename = f"{filename}.txt"
    with open(filename, "w") as file:
        file.write("Save The conversation btw ai and human.")

        for q, a in qa_history:
            print(f"Q: {q} \nA: {a}")
        return f"save to: {filename}"

tools = [save]

.bind_tools(tools)

def qa_agent(state: AgentState) -> AgentState:
    system_prompt = SystemMessage(content= f"""YOU ARE A HELPFER AI ASSISTANT TO ANSWER THE USER QUESTIONS MAKE SURE TO ANSWERING WITH PRESICION ND SIMPLY WITHOUT ANY DIFFICLTE.
        THE QUESTIONS:
    {qa_history}  """)

    if not state['messages']:
        user_input = "hello i am new please can you help me"
        user_message = HumanMessage(content=user_input)
    
    else:
        user_input = input("You: ")
        user_message = HumanMessage(content=user_input)

    all_messages = [system_prompt] + state["messages"] + [user_message] 

    response = model.invoke(all_messages)

    if isinstance(response.content, list):
        text = response.content[0].get("text", "")

    else:
        text = response.content

    print(f"AI: {text}")

    qa_history.append(user_input, text)
    




        