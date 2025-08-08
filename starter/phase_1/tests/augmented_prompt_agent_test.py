from dotenv import load_dotenv
import os, sys
sys.path.append("..")

load_dotenv()
from workflow_agents.base_agents import AugmentedPromptAgent

persona = "a Shakespearean poet"
agent   = AugmentedPromptAgent(os.getenv("OPENAI_API_KEY"), persona)

prompt  = "Describe a sunny day at the beach in one sentence."
answer  = agent.respond(prompt)

print("Persona:", persona)
print("Agent says:", answer)

