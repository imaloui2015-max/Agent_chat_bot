from typing import Annotated, Sequence, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage #the fondation class for all message types in langgraph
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

#this is global variable to store document content
document_content = ""

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

@tool
def update(content: str) -> str:
    """Update the document with provides content"""
    global document_content
    document_content = content
    return f"Document has been updated seccseefully! the current content is \n{document_content}"

@tool
def save(filename: str) -> str:
    """save the current document to a text file and finish the process.

    Args:
        filename: Name for the text file.
    """    

    global document_content
    
    if not filename.endswith('.txt'):
        filename = f"{filename}.txt"

    try:
        with open(filename, 'w') as file:
            file.write(document_content)
        print(f"\n Document has been saved to: {filename}")
        return f" Document has been saved to: {filename}"
    
    except Exception as e:
        return f"Error saving Document: {str(e)}"

tools = [update, save]

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", api_key=key).bind_tools(tools)

def our_agent(state: AgentState) -> AgentState:
    system_prompt = SystemMessage(content=f"""
    You are a Drafter, a helpful writing assinstant,You are going to help the user update and modify the document.

    - if the user want to update or modify the content, use the 'update' tool with the complete updated content.
    - if the user want to save and finish, you need to use the 'save' tool.
    - Make sure to always show the current document state after modifictaions.

    the current document content is: {document_content}                                                    
    """)

    if not state['messages']:
        user_input = "i am ready to help you update a document. what would you like to create"
        user_message = HumanMessage(content=user_input)

    else:
        user_input = input("\n what would like to do with the document?")
        print(f"\n User: {user_input}")
        user_message = HumanMessage(content=user_input)

    all_messages = [system_prompt] + list(state['messages'] + [user_message])

    response = model.invoke(all_messages)

    if isinstance(response.content, list):
        text = response.content[0].get("text", "")
    else:
        text = response.content
    print(f"\nAI: {text}")
    if hasattr(response, "tool_calls") and response.tool_calls:
        print(f"USING TOOLS:  {[tc['name'] for tc in response.tool_calls]}")

    return {"messages": list(state['messages']) + [user_message, response]}

def should_continue(state: AgentState) -> AgentState:
    messages = state['messages']

    if not messages:
        return "continue"
    
    #this looks for the most recent tool message..
    for message in reversed(messages):
        if (isinstance(message, ToolMessage) and 
           "saved" in message.content.lower() and
           "document" in message.content.lower()):
            return "end"#goes to end edge wchich leads to the endpoint

    return "continue"

def print_messages(messages):
    """Function i made to print the messages in a more readable format"""
    if not messages:
        return
    
    for message in messages[-3:]:
        if isinstance(message, ToolMessage):
            print(f"\n TOOL RESULT: {message.content}")



graph = StateGraph(AgentState)

graph.add_node("agent", our_agent)
graph.add_node("tools", ToolNode(tools))

graph.set_entry_point("agent")

graph.add_edge("agent", "tools")

graph.add_conditional_edges(
    "tools",
    should_continue,
    {
        "continue": "agent",
        "end": END,
    }
)

app = graph.compile()

def run_document_agent():
    print("\n ========DRAFTER========")

    state = {"messages": []}

    for step in app.stream(state, stream_mode="values"):
        if "messages" in step:
            print_messages(step['messages'])

    print("\n ===========DRAFTER===========")


if __name__ == "__main__":
    run_document_agent()