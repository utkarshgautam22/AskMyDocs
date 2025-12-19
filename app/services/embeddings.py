import os
from typing import List
from huggingface_hub import InferenceClient

HF_TOKEN = os.getenv("HF_TOKEN")

if not HF_TOKEN:
    raise RuntimeError("Missing HF_TOKEN environment variable for embeddings API access")

client = InferenceClient(
    provider="auto",
    api_key=HF_TOKEN,
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def embed_text(text: str) -> List[float]:
    """Return a single vector embedding for the provided text."""
    embedding = client.feature_extraction(
        text,
        model=MODEL_NAME
    )
    return embedding
