# =========================
# 1. IMPORTS
# =========================
from typing import TypedDict
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langchain_core.tools import tool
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
    idea: str
    architecture: str
    components: str
    flow: str
    plan: str
    final: str   # ← summary

# =========================
# 4. TOOL (SAVE SUMMARY)
# =========================
@tool
def saver(summary: str, filename: str) -> str:
    """Save summary into a file"""

    if not filename.endswith(".txt"):
        filename = f"{filename}.txt"

    with open(filename, "w") as file:
        file.write(summary)

    return f"✅ Summary saved in {filename}"

# =========================
# 5. MODEL
# =========================
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=key
)

# =========================
# 6. NODES
# =========================

# 🧠 Idea
def analyse_idea(state: AgentState):
    response = model.invoke([
        HumanMessage(content=f"Explain this idea briefly: {state['idea']}")
    ])
    return {"idea": response.content}

# 🏗️ Architecture
def design(state: AgentState):
    response = model.invoke([
        HumanMessage(content=f"Design a system architecture for: {state['idea']}")
    ])
    return {"architecture": response.content}

# 🧩 Components
def gen_components(state: AgentState):
    response = model.invoke([
        HumanMessage(content=f"List components needed for: {state['architecture']}")
    ])
    return {"components": response.content}

# 🔄 Flow
def design_flow(state: AgentState):
    response = model.invoke([
        HumanMessage(content=f"Explain data flow between: {state['components']}")
    ])
    return {"flow": response.content}

# 📋 Plan
def create_plan(state: AgentState):
    response = model.invoke([
        HumanMessage(content=f"Create step-by-step plan for: {state['idea']}")
    ])
    return {"plan": response.content}

# 📌 SUMMARY (≤160 chars)
def final_summary(state: AgentState):
    text = f"""
    Idea: {state['idea']}
    Architecture: {state['architecture']}
    Components: {state['components']}
    Flow: {state['flow']}
    Plan: {state['plan']}
    """

    system_message = SystemMessage(
        content="Summarize in less than 160 characters. DO NOT exceed 160 characters."
    )

    response = model.invoke([
        system_message,
        HumanMessage(content=text)
    ])

    return {"final": response.content}

# =========================
# 7. GRAPH
# =========================
graph = StateGraph(AgentState)

graph.add_node("idea", analyse_idea)
graph.add_node("arch", design)
graph.add_node("comp", gen_components)
graph.add_node("flow", design_flow)
graph.add_node("plan", create_plan)
graph.add_node("summary", final_summary)

graph.set_entry_point("idea")

graph.add_edge("idea", "arch")
graph.add_edge("arch", "comp")
graph.add_edge("comp", "flow")
graph.add_edge("flow", "plan")
graph.add_edge("plan", "summary")
graph.add_edge("summary", END)

app = graph.compile()

# =========================
# 8. RUN
# =========================
while True:
    user_input = input("\n💡 Enter your project idea ('exit' to quit): ")


    result = app.invoke({
        "idea": user_input
    })

    if user_input.lower() == "exit":
        print("👋 Goodbye")
        save = input("\n💾 Save summary? (yes/no): ")
        if save.lower() == "yes":
          filename = input("Enter file name: ")

          print(saver.invoke({
            "summary": result["final"],
            "filename": filename
        }))
        break

    result = app.invoke({
        "idea": user_input
    })

    print("\n🧠 IDEA:", result['idea'])
    print("\n🏗️ ARCH:", result['architecture'])
    print("\n🧩 COMPONENTS:", result['components'])
    print("\n🔄 FLOW:", result['flow'])
    print("\n📋 PLAN:", result['plan'])
    print("\n📌 SUMMARY:", result['final'])

    # 💾 save summary
  
