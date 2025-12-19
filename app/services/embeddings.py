import os
from huggingface_hub import InferenceClient

client = InferenceClient(
    provider="auto",
    api_key=os.environ["HF_TOKEN"],
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def embed_text(text: str):
    """
    Returns a vector embedding (list[float])
    """
    embedding = client.feature_extraction(
        text,
        model=MODEL_NAME
    )
    return embedding
