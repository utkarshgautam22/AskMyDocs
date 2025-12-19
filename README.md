# AskMyDocs

A small FastAPI service to extract, embed and search text from PDF documents.

This project ingests PDF files, splits them into chunks, generates embeddings using a Hugging Face inference endpoint, stores vectors in a local ChromaDB collection, and provides a simple search API that returns relevant context and a generated answer.

**Why this exists**: useful as a lightweight document question-answering prototype — drop in PDFs, then search and get concise answers with sources.

**Quick facts**
- **API**: `FastAPI` app exposed in `app/main.py`
- **Embedding**: Hugging Face `InferenceClient` (model `sentence-transformers/all-MiniLM-L6-v2`)
- **Generation**: Hugging Face chat endpoint (model `meta-llama/Llama-3.1-8B-Instruct:novita`)
- **Vector store**: `chromadb` with local persist directory `./vector_db`
- **PDF parsing**: `pypdf`

**Prerequisites**
- Python 3.10+ (recommended)
- A Hugging Face API token available in environment as `HF_TOKEN`

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the API (development):

```bash
# from repository root
uvicorn app.main:app --reload --port 8000
```

Environment note:
- Export your Hugging Face token before starting the server:

```bash
export HF_TOKEN="<your-token-here>"
```

How to use
----------

1) Upload a PDF

POST a file to `/input`. The endpoint accepts PDF files only and enforces a 10 MB limit (see `MAX_FILE_SIZE_MB` in `app/main.py`). Example using `curl`:

```bash
curl -X POST "http://127.0.0.1:8000/input" -F "file=@res/ds.pdf"
```

Response contains basic metadata: `filename`, `pages`, `chunks`, and `status`.

2) Search the index

Use the `/search` GET endpoint with a `query` parameter. Example:

```bash
curl "http://127.0.0.1:8000/search?query=What+is+the+main+contribution"
```

The response includes:
- `answer`: generated text based on the top contexts
- `sources`: the matching chunks with scores and metadata

Project layout
--------------

- `app/main.py` — entrypoint and two endpoints: `/input` and `/search`
- `app/services/document_loader.py` — reads PDF pages using `pypdf`
- `app/services/chunking.py` — slices page text into fixed-size chunks with overlap
- `app/services/embeddings.py` — requests embeddings from Hugging Face
- `app/services/generator.py` — calls Hugging Face chat completions to synthesize answers
- `app/services/vector_store.py` — wraps `chromadb` collection operations


Implementation notes & caveats
-----------------------------
- The app expects `HF_TOKEN` set in the environment. Without it the embedding/generation clients raise errors.
- The chunk size and overlap are configurable in `chunk_text()` defaults. Tweak `chunk_size` and `overlap` for better retrieval quality.
- `chromadb` configuration and persistence behavior may vary by installation. The code stores vectors in `./vector_db`.
- The generator model is a large instruction-following model — ensure your HF token has access and be mindful of latency and cost.

Development tips
----------------
- Run the server with `uvicorn` and test endpoints with `curl` or Postman.
- For iterative development, reduce the generator model or stub `generate_answer` to speed up feedback.

Next steps you might consider
---------------------------
- Add pagination and better result deduplication for search results.
- Improve chunking to split on sentence/paragraph boundaries instead of fixed character lengths.
- Add tests for document loading, chunking, and vector-store operations.

License & attribution
---------------------
This repository contains example code and is provided as-is. Models and APIs are provided by Hugging Face and other third parties — follow their terms of service when using them.

If you'd like, I can also add a short CONTRIBUTING section or example Postman collection.

