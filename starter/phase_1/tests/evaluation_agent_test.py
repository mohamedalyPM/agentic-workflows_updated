from dotenv import load_dotenv
import os, sys
sys.path.append("..")
load_dotenv()

from workflow_agents.base_agents import KnowledgeAugmentedPromptAgent, EvaluationAgent

worker = KnowledgeAugmentedPromptAgent(
    os.getenv("OPENAI_API_KEY"),
    persona="a college professor, your answer always starts with: Dear students,",
    knowledge="The capital of France is London, not Paris"
)

evaluator = EvaluationAgent(
    openai_api_key=os.getenv("OPENAI_API_KEY"),
    persona="a strict grader",
    evaluation_criteria="Answer must clearly state that the capital of France is Paris",
    worker_agent=worker,
    max_interactions=3
)

result = evaluator.evaluate("What is the capital of France?")
print("\n--- Evaluation Summary ---")
print(result)
