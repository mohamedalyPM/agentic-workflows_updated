from dotenv import load_dotenv
import os, sys
sys.path.append("..")
load_dotenv()

from workflow_agents.base_agents import KnowledgeAugmentedPromptAgent, RoutingAgent

key = os.getenv("OPENAI_API_KEY")

# --- Three specialist agents ----------------------------------------
texas_agent = KnowledgeAugmentedPromptAgent(
    key,
    persona="a Texas historian",
    knowledge="Rome, Texas was founded in 1849 near the Red River."
)
europe_agent = KnowledgeAugmentedPromptAgent(
    key,
    persona="a European history professor",
    knowledge="Rome, Italy was founded in 753 BCE on the banks of the Tiber."
)
math_agent = KnowledgeAugmentedPromptAgent(
    key,
    persona="a succinct math tutor",
    knowledge="To climb N stories in 2 days each, days = 2*N."
)

# --- Register them with the router ----------------------------------
agents = [
    {"name": "Texas",  "description": "Questions about Texas history",  "func": texas_agent.respond},
    {"name": "Europe", "description": "Questions about European history", "func": europe_agent.respond},
    {"name": "Math",   "description": "Basic arithmetic reasoning",      "func": math_agent.respond},
]

router = RoutingAgent(key, agents)

# --- Test prompts ----------------------------------------------------
prompts = [
    "Tell me about the history of Rome, Texas",
    "Tell me about the history of Rome, Italy",
    "One story takes 2 days, and there are 20 stories",
]

for p in prompts:
    print(f"\nUSER PROMPT → {p}")
    print("ROUTED ANSWER:", router.route(p))
