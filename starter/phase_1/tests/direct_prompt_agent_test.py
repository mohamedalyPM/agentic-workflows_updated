from dotenv import load_dotenv
import os, sys
sys.path.append("..")  

load_dotenv()       

from workflow_agents.base_agents import DirectPromptAgent

agent = DirectPromptAgent(os.getenv("OPENAI_API_KEY"))
answer = agent.respond("What is the capital of France?")

print("Agent says:", answer)
