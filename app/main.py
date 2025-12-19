from fastapi import FastAPI, UploadFile, File, Query
import tempfile

from app.services.vector_store import VectorStore
from app.services.document_loader import load_pdf
from app.services.chunking import chunk_text
from app.services.generator import generate_answer

app = FastAPI(title="Vector Search API")
vector_store = VectorStore()

MAX_FILE_SIZE_MB = 10
ALLOWED_MIME_TYPES = {"application/pdf"}


@app.post("/input")
async def upload_document(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_MIME_TYPES:
        return {"error": "Only PDF files are supported"}

    contents = await file.read()

    if len(contents) > MAX_FILE_SIZE_MB * 1024 * 1024:
        return {"error": "File too large (max 10MB)"}

    if len(contents) == 0:
        return {"error": "Empty PDF file"}
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(contents)
        tmp_path = tmp.name

    pages = load_pdf(tmp_path)
    chunks = chunk_text(pages)

    vector_store.add_documents(chunks)

    return {
        "filename": file.filename,
        "pages": len(pages),
        "chunks": len(chunks),
        "status": "embedded"
    }

@app.get("/search")
async def search(query: str):
    results = vector_store.search(query, top_k=3)

    contexts = [r["text"] for r in results]
    answer = generate_answer(query, contexts)

    return {
        "query": query,
        "answer": answer,
        "sources": results
    }

