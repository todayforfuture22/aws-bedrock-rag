from __future__ import annotations

import time
from typing import Any, Dict

from src.aws.chat import BedrockChatGenerator
from src.aws.embeddings import BedrockEmbedder
from src.aws.opensearch_store import OpenSearchVectorStore
from src.core.config import settings
from src.core.logging_utils import get_logger

logger = get_logger(__name__)


class RAGService:
    def __init__(self) -> None:
        self.embedder = BedrockEmbedder()
        self.store = OpenSearchVectorStore()
        self.generator = BedrockChatGenerator()

    def ask(self, question: str) -> Dict[str, Any]:
        retrieval_start = time.perf_counter()
        question_embedding = self.embedder.embed_text(question)
        retrieved = self.store.semantic_search(question_embedding, settings.top_k)
        retrieval_latency = round(time.perf_counter() - retrieval_start, 3)

        filtered = [r for r in retrieved if r["score"] >= settings.retrieval_min_score]
        generation_result = self.generator.generate(question, filtered)

        payload = {
            "question": question,
            "answer": generation_result["answer"],
            "retrieval": {
                "requested_top_k": settings.top_k,
                "returned_chunks": len(filtered),
                "latency_seconds": retrieval_latency,
                "results": filtered,
            },
            "generation": {
                "latency_seconds": generation_result["latency_seconds"],
                "usage": generation_result["raw_usage"],
                "stop_reason": generation_result["stop_reason"],
            },
        }

        logger.info(
            "RAG request completed | question=%s | chunks=%s | retrieval_s=%s | generation_s=%s",
            question,
            len(filtered),
            retrieval_latency,
            generation_result["latency_seconds"],
        )
        return payload
