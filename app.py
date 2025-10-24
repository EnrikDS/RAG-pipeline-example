# app.py
from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel
from rag_pipeline import build_settings, rag_query

class QueryIn(BaseModel):
    question: str

@asynccontextmanager
async def lifespan(app: FastAPI):
    # ---- startup ----
    build_settings()          # init LLM, embedding model, splitter, etc.
    # (optional) warm-ups: ping Ollama, check Qdrant collection, etc.
    # e.g., from rag_pipeline import get_qdrant_vector_store; get_qdrant_vector_store()
    yield
    # ---- shutdown ----
    # (optional) close clients, flush logs, etc.

app = FastAPI(title="RAG for Thesis", lifespan=lifespan)

@app.post("/query")
def query(q: QueryIn):
    return rag_query(q.question)