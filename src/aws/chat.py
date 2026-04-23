from __future__ import annotations

import time
from typing import Any, Dict, List

from src.aws.bedrock_client import get_bedrock_runtime_client
from src.core.config import settings


class BedrockChatGenerator:
    def __init__(self) -> None:
        self.client = get_bedrock_runtime_client()

    def generate(self, question: str, contexts: List[Dict[str, Any]]) -> Dict[str, Any]:
        context_block = "\n\n".join(
            f"[Source: {c['metadata']['source']} | Chunk: {c['metadata']['chunk_id']}]\n{c['text']}"
            for c in contexts
        )

        system_prompt = (
            "You are a retrieval-augmented enterprise assistant. "
            "Answer only from the retrieved context. "
            "If the context is insufficient, say so clearly. "
            "Cite the source names you used in a short Sources section."
        )

        user_prompt = (
            f"Question:\n{question}\n\n"
            f"Retrieved context:\n{context_block}\n\n"
            "Return a concise but complete answer."
        )

        start = time.perf_counter()
        response = self.client.converse(
            modelId=settings.bedrock_chat_model_id,
            system=[{"text": system_prompt}],
            messages=[
                {
                    "role": "user",
                    "content": [{"text": user_prompt}],
                }
            ],
            inferenceConfig={
                "maxTokens": settings.bedrock_max_output_tokens,
                "temperature": 0.2,
                "topP": 0.9,
            },
        )
        latency_seconds = round(time.perf_counter() - start, 3)

        output_message = response["output"]["message"]["content"]
        text_parts = [item["text"] for item in output_message if "text" in item]
        return {
            "answer": "\n".join(text_parts).strip(),
            "latency_seconds": latency_seconds,
            "raw_usage": response.get("usage", {}),
            "stop_reason": response.get("stopReason"),
        }
