# =========================
# 1. IMPORTS
# =========================
from typing import TypedDict
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
import os
import dotenv

# =========================
# 2. LOAD API KEY
# =========================
dotenv.load_dotenv()
key = os.getenv("GOOGLE_API_KEY")

# =========================
# 3. STATE
# =========================
class AgentState(TypedDict):
    suggest: str
    idea: str
    criticism: str
    solution: str
    method: str
    question: str
    conclusion: str

# =========================
# 4. MODEL
# =========================
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",
    api_key=key
)

# =========================
# 5. NODES
# =========================

def suggest(state: AgentState) -> AgentState:
    user_input = input("Enter a suggestion to protect nature: ")
    print("\n[User Suggestion]:", user_input)
    return {"suggest": user_input}


def criticism(state: AgentState) -> AgentState:
    print("\n[DEBUG] Suggest =", state["suggest"])

    response = model.invoke([
        HumanMessage(content=f"You are an environmental expert. Critique this: {state['suggest']}")
    ])

    print("\n[Criticism]:\n", response.content)
    return {"criticism": response.content}


def solution(state: AgentState) -> AgentState:
    idea = state["idea"]

    response = model.invoke([
        HumanMessage(content=f"Give solutions to protect {idea}")
    ])

    print("\n[Solutions]:\n", response.content)
    return {"solution": response.content}


def method(state: AgentState) -> AgentState:
    response = model.invoke([
        HumanMessage(content=f"Give a method to apply these solutions: {state['solution']}")
    ])

    print("\n[Method]:\n", response.content)
    return {"method": response.content}


def question(state: AgentState) -> AgentState:
    user_input = input("\nDo you have a question? (type 'no' to stop): ")

    if user_input.lower() == "no":
        return {"question": "no"}

    response = model.invoke([
        HumanMessage(content=user_input)
    ])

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

    response = model.invoke([
        HumanMessage(content=f"Give a short conclusion (max 120 words): {all_text}")
    ])

    print("\n[Conclusion]:\n", response.content)

    return {"conclusion": response.content}


# =========================
# 6. CONDITION
# =========================
def should_continue(state: AgentState):
    if state["question"].lower() != "no":
        return "continue"
    return "end"


# =========================
# 7. GRAPH
# =========================
graph = StateGraph(AgentState)

graph.add_node("suggest", suggest)
graph.add_node("criticism", criticism)
graph.add_node("solution", solution)
graph.add_node("method", method)
graph.add_node("question", question)
graph.add_node("conclusion", conclusion)

graph.set_entry_point("suggest")

graph.add_edge("suggest", "criticism")
graph.add_edge("criticism", "solution")
graph.add_edge("solution", "method")
graph.add_edge("method", "question")

graph.add_conditional_edges(
    "question",
    should_continue,
    {
        "continue": "question",
        "end": "conclusion"
    }
)

graph.add_edge("conclusion", END)

app = graph.compile()

# =========================
# 8. RUN
# =========================

result = app.invoke({
    "idea": "the environment"
})