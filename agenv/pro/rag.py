from typing import TypedDict, Sequence, Annotated, List
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage, SystemMessage
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
import os
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
import dotenv
# =========================
# 2. LOAD API KEY
# =========================
dotenv.load_dotenv()
key = os.getenv("GOOGLE_API_KEY")

# =========================
# 4. MODEL
# =========================
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",
    api_key=key,
    temperature = 0
)

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", api_key=key)

pdf_path = r"C:\Users\USER\Downloads\Agent_chat_bot\agenv\pro\FIL_Stock Market.pdf"

if not os.path.exists(pdf_path):
    raise FileNotFoundError(f"PDF file not found: {pdf_path}")

pdf_loader = PyPDFLoader(pdf_path) #This loads the PDF

#chck if the pdf is loaded

try:
    pages = pdf_loader.load()
    print(f"PDF loaded successfully. Number of pages: {len(pages)}")

except Exception as e:
    print(f"Error loading PDF: {e}")
    raise

#chunking process
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
pages_split = text_splitter.split_documents(pages)

presiste_directory = r"C:\Users\USER\Downloads\Agent_chat_bot\agenv\pro"
collection_name = "stock_market"

if not os.path.exists(presiste_directory):
    os.makedirs(presiste_directory)

try:
    #here we are creating the vector store and saving it to the disk
    vector_store = Chroma.from_documents(
        documents=pages_split,
        embedding=embeddings,
        persist_directory=presiste_directory,
        collection_name=collection_name)

    print("Created ChromaDB vector store")    
    


except Exception as e:
    print(f"Error creating vector store: str{e}")
    raise

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5}
)

@tool
def retrieve(query: str) -> str:
    """retrieve relevant information from the vector store based on the query"""
    docs = retriever.invoke(query)

    if not docs:
        return "No relevant information found."

    result = []
    for i, doc in enumerate(docs):
        result.append(f"Document {i+1}:\n{doc.page_content}\n")

    return "\n\n".join(result)

tools = [retrieve]

llm = model.bind_tools(tools)


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


def should_continue(state: AgentState):
    """check if the last message contains tool calls"""
    result = state['messages'][-1]
    return hasattr(result, "tool_calls") and len(result.tool_calls) > 0

system_prompt = """
You are an AI assistant specialized in stock market.

IMPORTANT:
- If the question requires information from documents, you MUST use the retrieve tool.
- Do NOT answer from your own knowledge.
- Always call the tool when the answer is not explicitly given.

After using the tool, use the retrieved data to answer and cite sources.
"""
tools_dict = {our_tool.name: our_tool for our_tool in tools}

# llm Agent

def call_llm(state: AgentState) -> AgentState:
    """fuction call the LLM with the current state"""

    messages = state['messages']
    all_messages = [SystemMessage(content=system_prompt)] + list(messages)

    response = llm.invoke(all_messages)

    print(response.content)

    return {"messages": [response]}

# Retriever Agent
def take_action(state: AgentState) -> AgentState:
    """Execute tool calls from the LLM's response"""
    tool_calls = state['messages'][-1].tool_calls
    results = []
    for t in tool_calls:
        print(f"Calling Tool: {t['name']} with query: {t['args'].get('query', 'No query provided')}")

        if  t['name'] not in tools_dict: #check if a valid tool is present
            print(f"Tool {t['name']} not found. Skipping.")
            result = "Incorrect tool name. No action taken."

        else:
            result = tools_dict[t['name']].invoke(t['args'].get('query', ''))
            print(f"Result lentgh: {len(str(result))}")


        # Append The Tool Message
        results.append(ToolMessage(tool_call_id=t['id'], name=t['name'], content=str(result)))
    print("Tool Excecution Complete. bAck to the model")
    return {'messages': results}


graph = StateGraph(AgentState)
graph.add_node("llm", call_llm)
graph.add_node("agent_ret", take_action)

graph.add_conditional_edges(
    "llm",
    should_continue,
    {
        True: "agent_ret",
        False: END
    }
)
graph.add_edge("agent_ret", "llm")
graph.set_entry_point("llm")

app = graph.compile()

def running_agent():
    print("\n======= RAG AGENT =========")
    while True:
      user_input = input("\nWhat's your question: ")
      if user_input.lower() in ['exit', 'quit']:
        break

      messages = [HumanMessage(content=user_input)]

      result = app.invoke({"messages": messages})
      print(result['messages'][-1].content)

running_agent() 

