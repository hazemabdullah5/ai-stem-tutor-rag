import time
import chromadb

from .config import CHROMA_DIR, COLLECTION_NAME, TOP_K
from .gemini_client import embed_text, generate_answer


def get_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(name=COLLECTION_NAME)


def retrieve(question: str, top_k: int = TOP_K) -> list[dict]:
    collection = get_collection()
    query_embedding = embed_text(question)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for document, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append(
            {
                "text": document,
                "source": metadata.get("source"),
                "page": metadata.get("page"),
                "chunk_index": metadata.get("chunk_index"),
                "distance": distance,
            }
        )
    return chunks


def build_prompt(question: str, chunks: list[dict], grade_level: str = "Grade 8") -> str:
    context_blocks = []
    for i, chunk in enumerate(chunks, start=1):
        context_blocks.append(
            f"[Source {i}: {chunk['source']}, page {chunk['page']}]\n{chunk['text']}"
        )

    context = "\n\n".join(context_blocks)

    return f"""
You are an Offline AI STEM Tutor for school students.

Important rules:
1. Answer using only the provided context.
2. If the answer is not found in the context, say: "I don't know based on the uploaded documents."
3. Explain clearly for a {grade_level} student.
4. Use practical robotics, Arduino, ESP32, or Python examples when useful.
5. At the end, mention the source file and page number.

Context:
{context}

Student question:
{question}

Answer:
""".strip()


def ask(question: str, grade_level: str = "Grade 8") -> dict:
    start = time.time()
    chunks = retrieve(question)
    prompt = build_prompt(question, chunks, grade_level)
    answer = generate_answer(prompt)

    sources = [
        {
            "source": chunk["source"],
            "page": chunk["page"],
            "chunk_index": chunk["chunk_index"],
            "distance": chunk["distance"],
        }
        for chunk in chunks
    ]

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "response_time_seconds": round(time.time() - start, 2),
    }
