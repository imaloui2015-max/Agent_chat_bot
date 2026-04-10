from typing import TypedDict, Sequence, Annotated
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
import os
import dotenv

# =========================
# 1. LOAD API KEY
# =========================
dotenv.load_dotenv()
key = os.getenv("GOOGLE_API_KEY")

# =========================
# 2. MODEL
# =========================
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",
    api_key=key,
    temperature=0
)

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    api_key=key
)

# =========================
# 3. LOAD PDF
# =========================
pdf_path = r"C:\Users\USER\Downloads\Agent_chat_bot\agenv\nature_project1\leps106.pdf"

if not os.path.exists(pdf_path):
    raise FileNotFoundError(f"Not found: {pdf_path}")

pdf_loader = PyPDFLoader(pdf_path)
pages = pdf_loader.load()
print(f"PDF loaded successfully. Number of pages: {len(pages)}")

# =========================
# 4. SPLIT DOCUMENTS
# =========================
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
pages_split = text_splitter.split_documents(pages)

# =========================
# 5. CREATE VECTOR STORE
# =========================
persist_directory = r"C:\Users\USER\Downloads\Agent_chat_bot\agenv\nature_project1"
collection_name = "nature"

if not os.path.exists(persist_directory):
    os.makedirs(persist_directory)

vector_store = Chroma.from_documents(
    documents=pages_split,
    embedding=embeddings,
    persist_directory=persist_directory,
    collection_name=collection_name
)
print("Created the vector store successfully.")

# =========================
# 6. CREATE RETRIEVER
# =========================
retriever = vector_store.as_retriever(
    search_kwargs={"k": 5},
    search_type="similarity"
)

# =========================
# 7. STATE TYPE
# =========================
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    suggest: str
    idea: str
    criticism: str
    solution: str
    method: str
    question: str
    conclusion: str

# =========================
# 8. TOOLS
# =========================
@tool
def retrieve_idea(idea: str) -> str:
    """Retrieve information about an idea from the documents"""
    docs = retriever.get_relevant_documents(idea)
    
    if not docs:
        return "No information found"
    
    result = []
    for i, doc in enumerate(docs):
        result.append(f"Document {i+1}:\n{doc.page_content}")
    
    return "\n\n".join(result)


@tool
def save_conversation(messages: Sequence[BaseMessage], filename: str) -> str:
    """Save the conversation to a text file"""
    if not filename.endswith(".txt"):
        filename += ".txt"
    
    # Convert messages to readable text
    content = ""
    for msg in messages:
        role = msg.type if hasattr(msg, "type") else "unknown"
        content += f"{role}: {getattr(msg, 'content', str(msg))}\n"
    
    with open(filename, "w", encoding="utf-8") as f:
        f.write(content)
    
    return f"Conversation saved successfully as {filename}"


# =========================
# 9. TOOLS LIST
# =========================
tools = [retrieve_idea, save_conversation]

llm = model.bind_tools(tools)

# =========================
# 10. AGENT NODES
# =========================
def our_agent(state: AgentState) -> AgentState:
    system_prompt = SystemMessage(content=(
        "You are an assistant that helps the user by answering questions "
        "and providing information about nature. You have access to the following tools: "
        "retrieve_idea, save_conversation."
    ))

    messages = state.get("messages", [])

    all_messages = [system_prompt] + list(messages)

    response = llm.invoke(all_messages)
    print(f"AI: {response.content}")

    return {"messages": list(messages) + [response]}


def suggest(state: AgentState) -> AgentState:
    user_input = input("Enter a suggestion to protect nature: ")
    print("\n[User Suggestion]:", user_input)
    return {"suggest": user_input}


def criticism(state: AgentState) -> AgentState:
    response = llm.invoke([
        HumanMessage(content=f"You are an environmental expert. Critique this: {state['suggest']}")
    ])
    print("\n[Criticism]:\n", response.content)
    return {"criticism": response.content}


def solution(state: AgentState) -> AgentState:
    response = llm.invoke([
        HumanMessage(content=f"Give solutions to protect {state['idea']}")
    ])
    print("\n[Solutions]:\n", response.content)
    return {"solution": response.content}


def method(state: AgentState) -> AgentState:
    response = llm.invoke([
        HumanMessage(content=f"Give a method to apply these solutions: {state['solution']}")
    ])
    print("\n[Method]:\n", response.content)
    return {"method": response.content}


def question(state: AgentState) -> AgentState:
    user_input = input("\nDo you have a question? (type 'no' to stop): ")
    if user_input.lower() == "no":
        return {"question": "no"}
    response = llm.invoke([HumanMessage(content=user_input)])
    print("\n[AI Answer]:\n", response.content)
    return {"question": user_input}


def conclusion(state: AgentState) -> AgentState:
    all_text = f"""
Idea: {state['idea']}
Suggestion: {state['suggest']}
Criticism: {state['criticism']}
Solution: {state['solution']}
Method: {state['method']}
"""
    response = llm.invoke([HumanMessage(content=f"Give a short conclusion (max 120 words): {all_text}")])
    print("\n[Conclusion]:\n", response.content)
    return {"conclusion": response.content}

# =========================
# 11. CONDITIONS
# =========================
def should_continue(state: AgentState):
    return "continue" if state.get("question", "").lower() != "no" else "end"

def should_use_tool(state: AgentState):
    last_msg = state["messages"][-1]
    if not state["messages"][-1]:
        return "continue"
    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        return "tools"
    return "continue"

# =========================
# 12. BUILD GRAPH
# =========================
graph = StateGraph(AgentState)

# ToolNode
tool_node = ToolNode(tools)
graph.add_node("tools", tool_node)

# Main agent nodes
graph.add_node("agent", our_agent)
graph.add_node("suggest", suggest)
graph.add_node("criticism", criticism)
graph.add_node("solution", solution)
graph.add_node("method", method)
graph.add_node("question", question)
graph.add_node("conclusion", conclusion)

# Graph flow
graph.set_entry_point("agent")
graph.add_edge("agent", "tools")      # Agent يقدر يستعمل tool
graph.add_edge("tools", "agent")      # يرجع للـ agent بعد tool
graph.add_conditional_edges(
    "agent",
    should_use_tool,
    {
        "tools": "tools",
        "continue": "suggest"
    }
)

graph.add_edge("suggest", "criticism")
graph.add_edge("criticism", "solution")
graph.add_edge("solution", "method")
graph.add_edge("method", "question")
graph.add_conditional_edges(
    "question",
    should_continue,
    {
        "continue": "conclusion",
        "end": END
    }
)

app = graph.compile()

# =========================
# 13. RUN
# =========================

user_input = input("Give me an idea to protect the envirenement: ")

result = app.invoke({

    "idea": "the environment",
    "messages": [HumanMessage(content=user_input)]
})









        




    

    


 
