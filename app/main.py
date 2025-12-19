from fastapi import FastAPI, UploadFile, File, Query
import tempfile

from app.services.vector_store import VectorStore
from app.services.document_loader import load_pdf
from app.services.chunking import chunk_text

app = FastAPI(title="Vector Search API")
vector_store = VectorStore()

@app.post("/input")
async def upload_document(file: UploadFile = File(...)):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(await file.read())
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
async def search(query: str = Query(...)):
    results = vector_store.search(query)

    return {
        "query": query,
        "top_k": len(results),
        "results": results
    }
