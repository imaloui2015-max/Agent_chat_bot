from typing import TypedDict, Sequence, Annotated
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage, SystemMessage
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
import os

#----------CREATE OUR SECRET KEY-----
import dotenv
dotenv.load_dotenv()
key = os.getenv("GOOGLE_API_KEY")

#--------CREATE THE GLOBALE VARIABLE TO STORE THE CONVERSATIONS--------
qa_history = []

#---------CREATE OUR STATE----------
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

#------------CREATE THE TOOLS THAT WE NEED IN OUR PROJECT-----------
@tool
def save_history(filename: str) -> str:
    """Save the context in a txt file"""
    global qa_history
    if not filename.endswith(".txt"):
        filename = f"{filename}.txt"
    with open(filename, "w") as f:
        for q, a in qa_history:
            f.write(f"Q: {q}\nA: {a}\n\n")
        return f"We saved the current date of: {filename}"
    

tools = [save_history]


#--------INITIALIZE THE MODELE---------
model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", api_key=key).bind_tools(tools)
                              

#DEFINE THE AGENT FUNCTION
def qa_agent(state: AgentState):
    system_prompt = SystemMessage(content= f"""YOU ARE A HELPFER AI ASSISTANT TO ANSWER THE USER QUESTIONS MAKE SURE TO ANSWERING WITH PRESICION ND SIMPLY WITHOUT ANY DIFFICLTE.
    THE QUESTIONS:
    {qa_history}  """)

#--------USER INPUT----------
    if not state['message']:
        user_input = "HELLO! ASK YOUR QESTION."
        user_message = HumanMessage(content=user_input)
    else:
        user_input = input("\nEnter your question: ")
        user_message = HumanMessage(content=user_input)

    #---------COLLECTIONS ALL MESSAGES----------
    all_messages = [system_prompt] + state['messages'] + [user_message]

    #----------INVOKE THE MODEL----------
    response = model.invoke(all_messages)

    #H--------------ANDLE DEFFERENT RESPONSE TYPES------------
    if isinstance(response.content, list):
        text = response.content[0].get("text", "")
    else:
        text = response.content

    print(f"\nAI: {text}")

    #-------SAVE Q&A--------
    qa_history.append((user_input, text))

    #------Show tools--------
    if hasattr(response, "tool_calls") and response.tool_calls:
        print(f"\nTools Used: {[tc['name'] for tc in response.tool_calls]}")

    return {"messages": list(state['messages'] + [user_message, response])}

    #----Define continuation of the function
def should_continue(state: AgentState) -> AgentState:
    messages = state['messages']
    for message in reversed(messages):
        if isinstance(message, ToolMessage) and "saved" in message.content.lower():
            return "end"
        return "continue"


def print_messages(messages):
    if not messages:
        return
    for message in messages[-3:]:
        if isinstance(message, ToolMessage):
            print(f"\nTool: {message.content}")


#---BUILD THE STATE GRAPH-----
graph = StateGraph(AgentState)
graph.add_node("agent", qa_agent)
graph.add_node("tools" ,ToolNode(tools))
graph.set_entry_point("agent")
graph.add_edge("agent", "tools")
graph.add_conditional_edges(
    "tools",
    should_continue,
    {
        "continue": "agent",
        "end": END
    }
)

app = graph.compile()

#-------RUN THE AGENT

def run_qa_agent():
    print("\n===========Qestion & Answer========")
    state = {"messages": []}

    for step in app.stream(state, stream_mode="values"):
        if 'messages' in step:
          print_messages(step['messages'])
    print("\n=====Session Ended======")

if __name__=="__main__":
    run_qa_agent()
    

   




            
