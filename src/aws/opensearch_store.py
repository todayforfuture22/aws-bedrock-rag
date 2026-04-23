from __future__ import annotations

from typing import Any, Dict, Iterable, List

import boto3
from opensearchpy import AWSV4SignerAuth, OpenSearch, RequestsHttpConnection, helpers

from src.core.config import settings


class OpenSearchVectorStore:
    def __init__(self) -> None:
        if not settings.aoss_host:
            raise ValueError("AOSS_HOST must be set.")

        credentials = boto3.Session().get_credentials()
        auth = AWSV4SignerAuth(credentials, settings.aws_region, "aoss")

        self.client = OpenSearch(
            hosts=[{"host": settings.aoss_host, "port": 443}],
            http_auth=auth,
            use_ssl=True,
            verify_certs=True,
            connection_class=RequestsHttpConnection,
            timeout=60,
        )
        self.index_name = settings.aoss_index_name

    def ensure_index(self) -> None:
        if self.client.indices.exists(index=self.index_name):
            return

        body = {
            "settings": {"index": {"knn": True}},
            "mappings": {
                "properties": {
                    settings.aoss_vector_field: {
                        "type": "knn_vector",
                        "dimension": settings.embedding_dimensions,
                        "method": {
                            "name": "hnsw",
                            "space_type": "cosinesimil",
                            "engine": "faiss",
                        },
                    },
                    settings.aoss_text_field: {"type": "text"},
                    settings.aoss_metadata_field: {"type": "object", "enabled": True},
                }
            },
        }
        self.client.indices.create(index=self.index_name, body=body)

    def bulk_upsert(self, docs: Iterable[Dict[str, Any]]) -> None:
        actions = []
        for doc in docs:
            actions.append(
                {
                    "_index": self.index_name,
                    "_id": doc["id"],
                    "_source": {
                        settings.aoss_vector_field: doc["embedding"],
                        settings.aoss_text_field: doc["text"],
                        settings.aoss_metadata_field: doc["metadata"],
                    },
                }
            )

        if actions:
            helpers.bulk(self.client, actions)
            self.client.indices.refresh(index=self.index_name)

    def semantic_search(self, query_embedding: List[float], k: int) -> List[Dict[str, Any]]:
        query = {
            "size": k,
            "query": {
                "knn": {
                    settings.aoss_vector_field: {
                        "vector": query_embedding,
                        "k": k,
                    }
                }
            },
            "_source": [settings.aoss_text_field, settings.aoss_metadata_field],
        }
        response = self.client.search(index=self.index_name, body=query)
        hits = response.get("hits", {}).get("hits", [])

        results: List[Dict[str, Any]] = []
        for hit in hits:
            source = hit.get("_source", {})
            results.append(
                {
                    "score": hit.get("_score", 0.0),
                    "text": source.get(settings.aoss_text_field, ""),
                    "metadata": source.get(settings.aoss_metadata_field, {}),
                }
            )
        return results
