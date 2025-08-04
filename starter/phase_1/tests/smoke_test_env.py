from dotenv import load_dotenv
import os

load_dotenv()                   
print("Key loaded? ->", "Yes" if os.getenv("OPENAI_API_KEY") else "No")
