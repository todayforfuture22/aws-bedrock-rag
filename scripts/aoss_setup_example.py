"""
Illustrative helper for creating an OpenSearch Serverless vector collection.
Review and adapt the JSON policies before using in a real AWS account.
"""
from __future__ import annotations

import json
import time
import boto3

REGION = "us-east-1"
COLLECTION_NAME = "bedrock-rag-demo"
INDEX_NAME = "bedrock-rag-docs"

client = boto3.client("opensearchserverless", region_name=REGION)


def ensure_security_policies() -> None:
    encryption_policy = [{
        "Rules": [{"ResourceType": "collection", "Resource": [f"collection/{COLLECTION_NAME}"]}],
        "AWSOwnedKey": True,
    }]
    network_policy = [{
        "Rules": [
            {"ResourceType": "collection", "Resource": [f"collection/{COLLECTION_NAME}"]},
            {"ResourceType": "dashboard", "Resource": [f"collection/{COLLECTION_NAME}"]},
        ],
        "AllowFromPublic": True,
    }]

    for name, ptype, doc in [
        (f"{COLLECTION_NAME}-encryption", "encryption", encryption_policy),
        (f"{COLLECTION_NAME}-network", "network", network_policy),
    ]:
        try:
            client.create_security_policy(name=name, type=ptype, policy=json.dumps(doc))
            print(f"Created {ptype} policy: {name}")
        except client.exceptions.ConflictException:
            print(f"{ptype} policy already exists: {name}")


def create_collection() -> None:
    try:
        response = client.create_collection(name=COLLECTION_NAME, type="VECTORSEARCH")
        collection_id = response["createCollectionDetail"]["id"]
        print("Creating collection", collection_id)
    except client.exceptions.ConflictException:
        print("Collection already exists")


def wait_for_collection() -> None:
    while True:
        response = client.list_collections(collectionFilters={"name": COLLECTION_NAME})
        details = response.get("collectionSummaries", [])
        if details and details[0].get("status") == "ACTIVE":
            print("Collection is ACTIVE")
            print("Collection endpoint:", details[0].get("collectionEndpoint"))
            return
        print("Waiting for collection to become ACTIVE...")
        time.sleep(15)


if __name__ == "__main__":
    ensure_security_policies()
    create_collection()
    wait_for_collection()
