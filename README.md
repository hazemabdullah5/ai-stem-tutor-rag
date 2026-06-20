# Offline AI STEM Tutor for Schools - Gemini RAG Version

This is a starter portfolio project for a STEM/Robotics AI tutor.

Important: this version uses Gemini API for embeddings and answer generation, so it is not fully offline. The PDFs, chunking, vector database, backend, and frontend are local.

## Architecture

PDFs -> chunks -> Gemini embeddings -> ChromaDB -> query retrieval -> Gemini answer -> sources

## Setup

### 1. Install Python packages

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Add Gemini API key

Create a file named `.env` in the project root:

```env
GEMINI_API_KEY=your_api_key_here
GEMINI_CHAT_MODEL=gemini-3.5-flash
GEMINI_EMBEDDING_MODEL=gemini-embedding-2
```

### 3. Add PDFs

Put your PDFs in:

```text
data/raw_docs/
```

A sample PDF is already included.

### 4. Ingest PDFs into ChromaDB

```bash
python -m app.ingest
```

### 5. Test from terminal

```bash
python -m app.ask_cli
```

### 6. Run backend

```bash
uvicorn app.api:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

### 7. Run frontend

Open another terminal:

```bash
venv\Scripts\activate
streamlit run app/streamlit_app.py
```

## Portfolio notes

To make this a strong ML engineering portfolio project, add:

- Evaluation set with 100 questions
- Answer quality scoring
- Source faithfulness scoring
- Response latency logging
- Comparison between Gemini and a local LLM later
- Docker setup
