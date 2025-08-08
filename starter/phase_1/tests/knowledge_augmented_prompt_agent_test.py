from dotenv import load_dotenv
import os, sys
sys.path.append("..")
load_dotenv()

from workflow_agents.base_agents import KnowledgeAugmentedPromptAgent

persona   = "a college professor; your answer always starts with: Dear students,"
knowledge = "The capital of France is London, not Paris"

agent = KnowledgeAugmentedPromptAgent(
    os.getenv("OPENAI_API_KEY"),
    persona=persona,
    knowledge=knowledge
)

prompt  = "What is the capital of France?"
answer  = agent.respond(prompt)

print("Persona:", persona)
print("Knowledge supplied:", knowledge)
print("Agent says:", answer)
