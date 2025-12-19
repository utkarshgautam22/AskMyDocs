from typing import List, Dict

def chunk_text(
    documents: List[Dict],
    chunk_size: int = 500,
    overlap: int = 100
) -> List[Dict]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size to make progress")

    chunks = []

    for doc in documents:
        text = doc["text"]
        metadata = doc.get("metadata", {})

        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end]

            chunks.append({
                "text": chunk_text,
                "metadata": metadata
            })

            start += chunk_size - overlap

    return chunks
