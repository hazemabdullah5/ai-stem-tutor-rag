from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DOCS_DIR = ROOT_DIR / "data" / "raw_docs"
CHROMA_DIR = ROOT_DIR / "data" / "chroma_db"
LOGS_DIR = ROOT_DIR / "data" / "logs"
COLLECTION_NAME = "stem_robotics_kb"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash")
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2")

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
TOP_K = 5
