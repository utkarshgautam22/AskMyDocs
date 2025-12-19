import os
from typing import List
from huggingface_hub import InferenceClient

HF_TOKEN = os.getenv("HF_TOKEN")

if not HF_TOKEN:
    raise RuntimeError("Missing HF_TOKEN environment variable for generation API access")

client = InferenceClient(
    api_key=HF_TOKEN
)

MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct:novita"

def generate_answer(query: str, contexts: List[str]) -> str:
    context_text = "\n\n".join(contexts)

    prompt = f"""
You are a helpful assistant.
Answer the question using the context below.
If the answer is not present, say "I don't know".

Context:
{context_text}

Question:
{query}

Answer:
"""

    response = client.chat.completions.create(
    model=MODEL_NAME,
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ],
)
    
    return response.choices[0].message["content"].strip()
