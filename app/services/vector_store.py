from typing import List, Dict
from app.services.embeddings import embed_text
from app.services.similarity import cosine_similarity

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
        query_embedding = embed_text(query)

        scored_results = []
        for doc in self._store:
            score = cosine_similarity(query_embedding, doc["embedding"])
            scored_results.append({
                "text": doc["text"],
                "score": score,
                "metadata": doc["metadata"]
            })

        scored_results.sort(key=lambda x: x["score"], reverse=True)
        return scored_results[:top_k]
