from typing import List, Dict
import chromadb
# from chromadb.config import Settings

from app.services.embeddings import embed_text

class VectorStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(path="./chroma_db"
        )
        self.collection = self.client.get_or_create_collection(
            name="documents"
        )

    def add_documents(self, documents: List[Dict]):
        current_count = len(self.collection.get()["ids"])

        for idx, doc in enumerate(documents):
            embedding = embed_text(doc["text"])

            self.collection.add(
                documents=[doc["text"]],
                embeddings=[embedding],
                metadatas=[doc.get("metadata", {})],
                ids=[f"doc_{current_count + idx}"]
            )
    def search(self, query: str, top_k: int = 3):
        if len(self.collection.get()["ids"]) == 0:
            return []

        query_embedding = embed_text(query)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )

        response = []
        for i in range(len(results["documents"][0])):
            response.append({
                "text": results["documents"][0][i],
                "score": results["distances"][0][i],
                "metadata": results["metadatas"][0][i],
            })

        return response
