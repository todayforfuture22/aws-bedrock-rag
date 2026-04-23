from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.core.rag_service import RAGService

app = FastAPI(title="AWS Bedrock RAG with OpenSearch Serverless")
service = RAGService()


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(request: AskRequest):
    return service.ask(request.question)
