from dotenv import load_dotenv
import os, sys
sys.path.append("..")
load_dotenv()

from workflow_agents.base_agents import ActionPlanningAgent

knowledge = (
    "To make scrambled eggs:\n"
    "1. Crack eggs into a bowl.\n"
    "2. Whisk with milk and salt.\n"
    "3. Heat butter in a pan.\n"
    "4. Pour eggs, stir until softly set.\n"
    "5. Serve immediately."
)

agent = ActionPlanningAgent(os.getenv("OPENAI_API_KEY"), knowledge)
steps = agent.extract_steps_from_prompt("One morning I wanted to have scrambled eggs")

print("\nExtracted steps:")
for i, step in enumerate(steps, 1):
    print(f"{i}. {step}")
