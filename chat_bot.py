import os
import datetime
from typing import TypedDict, List, Union
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
import google.generativeai as genai

# تحميل الإعدادات من ملف .env إذا كان موجوداً
load_dotenv()

# 1. دالة الحفظ في الملف (Logging)
def log_message(sender: str, content: str):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open("logging.txt", "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] {sender}: {content}\n")
        f.write("-" * 50 + "\n")

# 2. تعريف حالة الوكيل (State)
class AgentState(TypedDict):
    messages: List[BaseMessage]

# 3. إعداد الموديل (تأكد من استخدام gemini-1.5-flash)
# يمكنك وضع المفتاح هنا مباشرة أو تركه ليقرأ من os.environ['GOOGLE_API_KEY']
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY") 
)

# 4. دالة المعالجة (Node)
def process(state: AgentState):
    try:
        # الحصول على الرد من Gemini
        response = llm.invoke(state["messages"])
        
        # حفظ رد الـ AI في ملف الـ Logging
        log_message("AI_MESSAGE", response.content)
        
        return {"messages": [response]}
    except Exception as e:
        error_msg = f"Error: {str(e)}"
        print(f"⚠️ {error_msg}")
        return {"messages": [AIMessage(content="حدث خطأ في الاتصال بالسيرفر.")]}

# 5. بناء الرسم البياني (Graph)
workflow = StateGraph(AgentState)
workflow.add_node("agent", process)
workflow.add_edge(START, "agent")
workflow.add_edge("agent", END)

# تحويل الرسم إلى تطبيق قابل للتشغيل
agent = workflow.compile()

# 6. حلقة التشغيل والتفاعل
conversation_history = []
print("--- تم تشغيل البوت بنجاح (اكتب 'exit' للخروج) ---")

while True:
    user_input = input("You: ")
    
    if user_input.lower() in ["exit", "quit", "خروج"]:
        print("مع السلامة!")
        break

    if not user_input.strip():
        continue

    # حفظ رسالة المستخدم في ملف الـ Logging
    log_message("HUMAN_MESSAGE", user_input)

    # إضافة رسالة المستخدم للتاريخ الحالي
    conversation_history.append(HumanMessage(content=user_input))

    # تنفيذ العميل (Invoke)
    try:
        result = agent.invoke({"messages": conversation_history})
        
        # الحصول على الرد الأخير
        last_ai_msg = result["messages"][-1]
        print(f"AI: {last_ai_msg.content}")

        # تحديث التاريخ بالرد الجديد للمرة القادمة
        conversation_history.append(last_ai_msg)
        
    except Exception as e:
        print(f"An Error happen try again: {e}")