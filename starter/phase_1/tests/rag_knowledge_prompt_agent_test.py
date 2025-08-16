import os, sys
import numpy as np
from dotenv import load_dotenv

TEST_DIR = os.path.dirname(__file__)
PHASE1_DIR = os.path.abspath(os.path.join(TEST_DIR, ".."))
if PHASE1_DIR not in sys.path:
    sys.path.insert(0, PHASE1_DIR)
load_dotenv(os.path.join(TEST_DIR, ".env"))

from workflow_agents.base_agents import RAGKnowledgePromptAgent
from openai import OpenAI

openai_api_key = os.getenv("OPENAI_API_KEY")
assert openai_api_key, "OPENAI_API_KEY missing in starter/phase_1/tests/.env"

persona = "You are a meticulous technical librarian. Use ONLY the provided text."

knowledge_corpus = (
    "The Email Router supports queues: Billing, Technical Support, Sales, and General Inquiry. "
    "It must log routing decisions and confidence scores. Supervisors can override routes."
)

agent = RAGKnowledgePromptAgent(
    openai_api_key=openai_api_key, persona=persona, chunk_size=5000, chunk_overlap=50
)

print("\n[1/3] Chunking knowledge...")
chunks = agent.chunk_text(knowledge_corpus)
print(f"  -> Created {len(chunks)} chunk(s)")

print("\n[2/3] Computing embeddings in memory...")
chunk_embeddings = [agent.get_embedding(c["text"]) for c in chunks]
prompt = "What queues does the Email Router support and what must it log?"
prompt_emb = agent.get_embedding(prompt)

def cos(a, b):
    a = np.array(a); b = np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

best_idx = int(np.argmax([cos(prompt_emb, e) for e in chunk_embeddings]))
best_chunk = chunks[best_idx]["text"]

print("\n[3/3] Answering using ONLY the best chunk...")
client = OpenAI(base_url="https://openai.vocareum.com/v1", api_key=openai_api_key)
resp = client.chat.completions.create(
    model="gpt-3.5-turbo",
    messages=[
        {"role": "system", "content": f"You are {persona}. Answer ONLY from this text: {best_chunk}"},
        {"role": "user", "content": prompt},
    ],
    temperature=0,
)

print("\n=== RAG IN-MEMORY TEST RESULT ===")
print("Prompt:", prompt)
print("\nAnswer:\n", resp.choices[0].message.content.strip())
