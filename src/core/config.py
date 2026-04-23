from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    aws_region: str = os.getenv("AWS_REGION", "us-east-1")
    bedrock_embed_model_id: str = os.getenv("BEDROCK_EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0")
    bedrock_chat_model_id: str = os.getenv("BEDROCK_CHAT_MODEL_ID", "amazon.nova-micro-v1:0")

    aoss_host: str = os.getenv("AOSS_HOST", "")
    aoss_index_name: str = os.getenv("AOSS_INDEX_NAME", "bedrock-rag-docs")
    aoss_vector_field: str = os.getenv("AOSS_VECTOR_FIELD", "embedding")
    aoss_text_field: str = os.getenv("AOSS_TEXT_FIELD", "text")
    aoss_metadata_field: str = os.getenv("AOSS_METADATA_FIELD", "metadata")

    embedding_dimensions: int = int(os.getenv("EMBEDDING_DIMENSIONS", "1024"))
    bedrock_max_output_tokens: int = int(os.getenv("BEDROCK_MAX_OUTPUT_TOKENS", "700"))
    top_k: int = int(os.getenv("TOP_K", "5"))
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1200"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    retrieval_min_score: float = float(os.getenv("RETRIEVAL_MIN_SCORE", "0.0"))
    log_level: str = os.getenv("LOG_LEVEL", "INFO")


settings = Settings()
