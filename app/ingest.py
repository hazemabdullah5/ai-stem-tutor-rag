import hashlib
from pathlib import Path

import chromadb
from pypdf import PdfReader

from .config import RAW_DOCS_DIR, CHROMA_DIR, COLLECTION_NAME, CHUNK_SIZE, CHUNK_OVERLAP
from .gemini_client import embed_text


def clean_text(text: str) -> str:
    return " ".join((text or "").split())


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks = []
    start = 0
    text = clean_text(text)

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


def load_pdf_chunks(pdf_path: Path) -> list[dict]:
    reader = PdfReader(str(pdf_path))
    records = []

    for page_index, page in enumerate(reader.pages, start=1):
        page_text = clean_text(page.extract_text())
        if not page_text:
            continue

        chunks = chunk_text(page_text)
        for chunk_index, chunk in enumerate(chunks):
            records.append(
                {
                    "text": chunk,
                    "metadata": {
                        "source": pdf_path.name,
                        "page": page_index,
                        "chunk_index": chunk_index,
                    },
                }
            )

    return records


def make_id(source: str, page: int, chunk_index: int, text: str) -> str:
    raw = f"{source}-{page}-{chunk_index}-{text[:80]}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def main():
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Reset collection so re-ingesting updates the database cleanly.
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    pdf_files = sorted(RAW_DOCS_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDFs found in {RAW_DOCS_DIR}")
        return

    all_records = []
    for pdf_path in pdf_files:
        print(f"Reading: {pdf_path.name}")
        all_records.extend(load_pdf_chunks(pdf_path))

    print(f"Total chunks: {len(all_records)}")

    ids, documents, metadatas, embeddings = [], [], [], []

    for i, record in enumerate(all_records, start=1):
        text = record["text"]
        metadata = record["metadata"]
        vector = embed_text(text)

        doc_id = make_id(metadata["source"], metadata["page"], metadata["chunk_index"], text)
        ids.append(doc_id)
        documents.append(text)
        metadatas.append(metadata)
        embeddings.append(vector)

        print(f"Embedded chunk {i}/{len(all_records)}")

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings,
    )

    print("Done. ChromaDB saved in data/chroma_db")


if __name__ == "__main__":
    main()
