from typing import TypedDict, Sequence, Annotated
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END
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
# 5. VECTOR STORE
# =========================
persist_directory = r"C:\Users\USER\Downloads\Agent_chat_bot\agenv\nature_project1"

vector_store = Chroma.from_documents(
    documents=pages_split,
    embedding=embeddings,
    persist_directory=persist_directory,
    collection_name="nature"
)

# =========================
# 6. RETRIEVER
# =========================
retriever = vector_store.as_retriever(search_kwargs={"k": 5})

# =========================
# 7. STATE
# =========================
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    move: bool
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
    docs = retriever.get_relevant_documents(idea)
    if not docs:
        return "No information found"
    return "\n\n".join([doc.page_content for doc in docs])


@tool
def save_conversation(messages: Sequence[BaseMessage], filename: str) -> str:
    if not filename.endswith(".txt"):
        filename += ".txt"

    content = ""
    for msg in messages:
        content += f"{msg.type}: {getattr(msg, 'content', str(msg))}\n"

    with open(filename, "w", encoding="utf-8") as f:
        f.write(content)

    return f"Saved as {filename}"


tools = [retrieve_idea, save_conversation]
llm = model.bind_tools(tools)

# =========================
# 9. AGENT
# =========================
def agent(state: AgentState) -> AgentState:
    messages = state.get("messages", [])

    user_input = input("You (type 'move' to go to exercise): ")

    # 👇 move من user
    if user_input.lower() == "move":
        return {"move": True}

    user = HumanMessage(content=user_input)

    system_prompt = SystemMessage(content=f"""
You are an assistant that helps the user.
Idea: {state.get('idea', '')}
""")

    all_messages = [system_prompt] + list(messages) + [user]

    response = llm.invoke(all_messages)
    print(f"\nAI:\n{response.content}")

    return {
        "messages": list(messages) + [user, response],
        "move": False
    }

# =========================
# 10. OTHER NODES
# =========================
def suggest(state: AgentState) -> AgentState:
    user_input = input("Enter a suggestion: ")
    return {"suggest": user_input}


def criticism(state: AgentState) -> AgentState:
    response = llm.invoke([
        HumanMessage(content=f"Critique: {state.get('suggest', '')}")
    ])
    print("\nCriticism:\n", response.content)
    return {"criticism": response.content}


def solution(state: AgentState) -> AgentState:
    response = llm.invoke([
        HumanMessage(content=f"Solutions for {state.get('idea', '')}")
    ])
    print("\nSolutions:\n", response.content)
    return {"solution": response.content}


def method(state: AgentState) -> AgentState:
    response = llm.invoke([
        HumanMessage(content=f"Method for: {state.get('solution', '')}")
    ])
    print("\nMethod:\n", response.content)
    return {"method": response.content}


def question(state: AgentState) -> AgentState:
    user_input = input("Any question? (no to stop): ")

    if user_input and user_input.lower() == "no":
        return {"question": "no"}

    response = llm.invoke([HumanMessage(content=user_input)])
    print("\nAnswer:\n", response.content)

    return {"question": user_input}


def conclusion(state: AgentState) -> AgentState:
    text = f"""
Idea: {state.get('idea','')}
Suggestion: {state.get('suggest','')}
Criticism: {state.get('criticism','')}
Solution: {state.get('solution','')}
Method: {state.get('method','')}
"""
    response = llm.invoke([HumanMessage(content=f"Write conclusion: {text}")])
    print("\nConclusion:\n", response.content)

    return {"conclusion": response.content}

# =========================
# 11. CONDITIONS
# =========================
def should_move(state: AgentState):
    return "move" if state.get("move") else "stay"


def should_continue(state: AgentState):
    return "end" if state.get("question") == "no" else "continue"

# =========================
# 12. GRAPH
# =========================
graph = StateGraph(AgentState)

graph.add_node("agent", agent)
graph.add_node("suggest", suggest)
graph.add_node("criticism", criticism)
graph.add_node("solution", solution)
graph.add_node("method", method)
graph.add_node("question", question)
graph.add_node("conclusion", conclusion)

graph.set_entry_point("agent")

graph.add_conditional_edges(
    "agent",
    should_move,
    {
        "move": "suggest",
        "stay": "agent"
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

# =========================
# 13. RUN
# =========================
app = graph.compile()

app.invoke({
    "idea": "the environment",
    "messages": [HumanMessage(content="Hello")]
})

