from google import genai
from .config import GEMINI_API_KEY, GEMINI_CHAT_MODEL, GEMINI_EMBEDDING_MODEL


def get_client():
    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Create a .env file and add GEMINI_API_KEY=your_key"
        )
    return genai.Client(api_key=GEMINI_API_KEY)


def embed_text(text: str) -> list[float]:
    """Create one embedding vector for one text chunk using Gemini."""
    client = get_client()
    result = client.models.embed_content(
        model=GEMINI_EMBEDDING_MODEL,
        contents=text,
    )
    embedding = result.embeddings[0]
    return list(embedding.values)


def generate_answer(prompt: str) -> str:
    """Generate an answer using Gemini."""
    client = get_client()
    response = client.models.generate_content(
        model=GEMINI_CHAT_MODEL,
        contents=prompt,
    )
    return response.text or "No response generated."
