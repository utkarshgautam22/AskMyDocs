from typing import List, Dict
from pypdf import PdfReader

def load_pdf(file_path: str) -> List[Dict]:
    reader = PdfReader(file_path)
    documents = []

    for page_num, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and text.strip():
            documents.append({
                "text": text,
                "metadata": {
                    "page": page_num + 1
                }
            })

    return documents
