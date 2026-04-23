from __future__ import annotations

import argparse
import hashlib
from typing import Dict, List

from tqdm import tqdm

from src.aws.embeddings import BedrockEmbedder
from src.aws.opensearch_store import OpenSearchVectorStore
from src.core.chunking import chunk_text
from src.core.config import settings
from src.core.loaders import iter_document_chunks, load_documents
from src.core.logging_utils import get_logger

logger = get_logger(__name__)


def build_doc_id(source: str, chunk_id: int, text: str) -> str:
    raw = f"{source}:{chunk_id}:{text}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def prepare_documents(data_dir: str) -> List[Dict]:
    docs = load_documents(data_dir)
    logger.info("Loaded %s source documents from %s", len(docs), data_dir)

    prepared: List[Dict] = []
    for item in iter_document_chunks(docs, chunk_text, settings.chunk_size, settings.chunk_overlap):
        prepared.append(item)
    logger.info("Prepared %s chunks for embedding", len(prepared))
    return prepared


def main(data_dir: str) -> None:
    embedder = BedrockEmbedder()
    store = OpenSearchVectorStore()
    store.ensure_index()

    prepared = prepare_documents(data_dir)
    upserts = []
    for item in tqdm(prepared, desc="Embedding chunks"):
        embedding = embedder.embed_text(item["text"])
        upserts.append(
            {
                "id": build_doc_id(item["source"], item["chunk_id"], item["text"]),
                "text": item["text"],
                "embedding": embedding,
                "metadata": {
                    "source": item["source"],
                    "path": item["path"],
                    "chunk_id": item["chunk_id"],
                },
            }
        )

    store.bulk_upsert(upserts)
    logger.info("Indexed %s chunks into OpenSearch Serverless", len(upserts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()
    main(args.data_dir)
