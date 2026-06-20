from fastapi import FastAPI
from pydantic import BaseModel

from .rag import ask

app = FastAPI(title="Offline AI STEM Tutor - Gemini RAG")


class AskRequest(BaseModel):
    question: str
    grade_level: str = "Grade 8"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask_question(request: AskRequest):
    return ask(request.question, request.grade_level)
