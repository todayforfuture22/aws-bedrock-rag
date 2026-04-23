from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from src.aws.embeddings import BedrockEmbedder
from src.aws.opensearch_store import OpenSearchVectorStore
from src.core.config import settings


"""
Minimal evaluation file format:
[
  {
    "question": "How do I request VPN access?",
    "expected_source": "vpn_access.md"
  }
]
"""


def evaluate(dataset_path: str) -> Dict[str, float]:
    data = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    embedder = BedrockEmbedder()
    store = OpenSearchVectorStore()

    correct_at_k = 0
    for row in data:
        emb = embedder.embed_text(row["question"])
        results = store.semantic_search(emb, settings.top_k)
        returned_sources = {r["metadata"].get("source") for r in results}
        if row["expected_source"] in returned_sources:
            correct_at_k += 1

    total = len(data)
    return {
        "total_questions": total,
        "hit_rate_at_k": round(correct_at_k / total, 4) if total else 0.0,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.dataset), indent=2))
