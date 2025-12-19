from typing import List, Dict
from app.services.embeddings import embed_text

class VectorStore:
    def __init__(self):
        self._store = []

    def add_documents(self, documents: List[Dict]):
        for doc in documents:
            embedding = embed_text(doc["text"])
            self._store.append({
                "text": doc["text"],
                "embedding": embedding,
                "metadata": doc.get("metadata", {})
            })

    def search(self, query: str, top_k: int = 3):
        # placeholder (cosine similarity in next step)
        return []
