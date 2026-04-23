from __future__ import annotations

import json
from typing import List

from src.aws.bedrock_client import get_bedrock_runtime_client
from src.core.config import settings


class BedrockEmbedder:
    def __init__(self) -> None:
        self.client = get_bedrock_runtime_client()

    def embed_text(self, text: str) -> List[float]:
        payload = {
            "inputText": text,
            "dimensions": settings.embedding_dimensions,
            "normalize": True,
        }
        response = self.client.invoke_model(
            modelId=settings.bedrock_embed_model_id,
            body=json.dumps(payload),
        )
        result = json.loads(response["body"].read())
        return result["embedding"]
