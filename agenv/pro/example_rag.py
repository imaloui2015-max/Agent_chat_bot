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

if  not os.path.exists(pdf_path):
    raise FileNotFoundError(f"There isn't any file with that name: {pdf_path}")

loader_pdf = PyPDFLoader(pdf_path)

pages = loader_pdf.load()
print(f"PDF loaded successfully. Number of pages: {len(pages)}")

text_splitter = RecursiveCharacterTextSplitter(oversize="1000", overlap="200")
pages_split = text_splitter.split_documents(pages)

presiste_directory = r"C:\Users\USER\Downloads\Agent_chat_bot\agenv\pro"
collection_name = "Stock_market"

if not os.path.exists(presiste_directory):
    os.makedirs(presiste_directory)

try:
    vector_store = Chroma.from_documents(
        documents=pages_split,
        embedding=embeddings,
        persist_directory=presiste_directory,
        collection_name=collection_name
    )
    print("Vector store created and saved successfully.")
except Exception as e:
    print(f"Error happened: str{e}")
    raise

re







    

