import google.generativeai as genai
import os
import dotenv

dotenv.load_dotenv()
key = os.getenv("GOOGLE_API_KEY")


genai.configure(api_key=key)

models = genai.list_models()

for m in models:
    print(m.name)