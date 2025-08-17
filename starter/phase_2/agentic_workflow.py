# agentic_workflow.py

from workflow_agents.base_agents import (
    ActionPlanningAgent,
    KnowledgeAugmentedPromptAgent,
    EvaluationAgent,
    RoutingAgent,
)
import os
from dotenv import load_dotenv
from pathlib import Path


load_dotenv(".env", override=True)   
openai_api_key = os.getenv("OPENAI_API_KEY")

# load the product spec
spec_path = Path(__file__).parent / "Product-Spec-Email-Router.txt"
with open(spec_path, "r", encoding="utf-8") as f:
    product_spec = f.read()

# Instantiate all the agents

# Action Planning Agent
knowledge_action_planning = (
    "Stories are defined from a product spec by identifying a "
    "persona, an action, and a desired outcome for each story. "
    "Each story represents a specific functionality of the product "
    "described in the specification. \n"
    "Features are defined by grouping related user stories. \n"
    "Tasks are defined for each story and represent the engineering "
    "work required to develop the product. \n"
    "A development Plan for a product contains all these components"
)


action_planning_agent = ActionPlanningAgent(openai_api_key, knowledge_action_planning)

# Product Manager - Knowledge Augmented Prompt Agent
persona_product_manager = "You are a Product Manager, you are responsible for defining the user stories for a product."
knowledge_product_manager = (
    "Stories are defined by writing sentences with a persona, an action, and a desired outcome. "
    "The sentences always start with: As a "
    "Write several stories for the product spec below, where the personas are the different users of the product. "
    + product_spec
)

product_manager_knowledge_agent = KnowledgeAugmentedPromptAgent(
    openai_api_key,
    persona_product_manager,
    knowledge_product_manager,
)

pm_eval_persona = "You are an evaluation agent that checks the answers of other worker agents"
pm_eval_criteria = (
    "The answer should be stories that follow the following structure: "
    "As a [type of user], I want [an action or feature] so that [benefit/value]."
)

# Product Manager - Evaluation Agent
product_manager_evaluation_agent = EvaluationAgent(
    openai_api_key=openai_api_key,
    persona=pm_eval_persona,
    evaluation_criteria=pm_eval_criteria,
    worker_agent=product_manager_knowledge_agent,
    max_interactions=3,
)


# Program Manager - Knowledge Augmented Prompt Agent
persona_program_manager = "You are a Program Manager, you are responsible for defining the features for a product."
knowledge_program_manager = "Features of a product are defined by organizing similar user stories into cohesive groups."

program_manager_knowledge_agent = KnowledgeAugmentedPromptAgent(
    openai_api_key,
    persona_program_manager,
    knowledge_program_manager
)


# Program Manager - Evaluation Agent
persona_program_manager_eval = "You are an evaluation agent that checks the answers of other worker agents."
pm_feature_eval_criteria = (
    "The answer should be product features that follow the following structure: "
    "Feature Name: A clear, concise title that identifies the capability\n"
    "Description: A brief explanation of what the feature does and its purpose\n"
    "Key Functionality: The specific capabilities or actions the feature provides\n"
    "User Benefit: How this feature creates value for the user"
)

program_manager_evaluation_agent = EvaluationAgent(
    openai_api_key=openai_api_key,
    persona=persona_program_manager_eval,
    evaluation_criteria=pm_feature_eval_criteria,
    worker_agent=program_manager_knowledge_agent,
    max_interactions=3,
)



# Development Engineer - Knowledge Augmented Prompt Agent
persona_dev_engineer = "You are a Development Engineer, you are responsible for defining the development tasks for a product."
knowledge_dev_engineer = "Development tasks are defined by identifying what needs to be built to implement each user story."

development_engineer_knowledge_agent = KnowledgeAugmentedPromptAgent(
    openai_api_key,
    persona_dev_engineer,
    knowledge_dev_engineer
)


# Development Engineer - Evaluation Agent
persona_dev_engineer_eval = "You are an evaluation agent that checks the answers of other worker agents."
dev_eval_criteria = (
    "The answer should be tasks following this exact structure: "
    "Task ID: A unique identifier for tracking purposes\n"
    "Task Title: Brief description of the specific development work\n"
    "Related User Story: Reference to the parent user story\n"
    "Description: Detailed explanation of the technical work required\n"
    "Acceptance Criteria: Specific requirements that must be met for completion\n"
    "Estimated Effort: Time or complexity estimation\n"
    "Dependencies: Any tasks that must be completed first"
)

development_engineer_evaluation_agent = EvaluationAgent(
    openai_api_key=openai_api_key,
    persona=persona_dev_engineer_eval,
    evaluation_criteria=dev_eval_criteria,
    worker_agent=development_engineer_knowledge_agent,
    max_interactions=3,
)




# Routing Agent
# Job function persona support functions

def product_manager_support(step: str):
    """Handle steps related to personas & user stories."""
    draft = product_manager_knowledge_agent.respond(step)
    result_dict = product_manager_evaluation_agent.evaluate(draft)
    return result_dict["final_response"]

def program_manager_support(step: str):
    """Handle steps related to product features."""
    draft = program_manager_knowledge_agent.respond(step)
    result_dict = program_manager_evaluation_agent.evaluate(draft)
    return result_dict["final_response"]

def development_engineer_support(step: str):
    """Handle steps related to engineering tasks."""
    draft = development_engineer_knowledge_agent.respond(step)
    result_dict = development_engineer_evaluation_agent.evaluate(draft)
    return result_dict["final_response"]



routes = [
    {
        "name": "Product Manager",
        "description": (
            "Responsible for defining product personas and user stories only. "
            "Does NOT define features or tasks. Does NOT group stories."
        ),
        "func": product_manager_support,
    },
    {
        "name": "Program Manager",
        "description": (
            "Responsible for converting user stories into clearly-scoped product features. "
            "Does NOT create tasks."
        ),
        "func": program_manager_support,
    },
    {
        "name": "Development Engineer",
        "description": (
            "Responsible for breaking approved features into engineering tasks, "
            "with IDs, estimates, dependencies, and acceptance criteria."
        ),
        "func": development_engineer_support,
    },
]

routing_agent = RoutingAgent(openai_api_key, routes)



# Run the workflow

print("\n*** Workflow execution started ***\n")
# Workflow Prompt
# ****
workflow_prompt = "What would the development tasks for this product be?"
# ****
print(f"Task to complete in this workflow, workflow prompt = {workflow_prompt}")

print("\nDefining workflow steps from the workflow prompt")

workflow_steps = action_planning_agent.extract_steps_from_prompt(workflow_prompt)
completed_steps = []

for idx, s in enumerate(workflow_steps, 1):
    print(f"{idx}. {s}")

for idx, step in enumerate(workflow_steps, 1):
    print(f"\n=== EXECUTING STEP {idx}/{len(workflow_steps)} ===")
    print("Step text:", step)

    result = routing_agent.route(step)
    completed_steps.append(result)

    print("\n[RESULT]")
    print(result)


print("\n*** WORKFLOW COMPLETE ***")
print("Final structured output:\n")
print(completed_steps[-1])