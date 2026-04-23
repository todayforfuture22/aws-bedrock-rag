# AWS Bedrock RAG Project with OpenSearch Serverless

This project implements a fuller Retrieval-Augmented Generation (RAG) application on AWS using:

- **Amazon Bedrock** for embeddings and LLM inference
- **Amazon OpenSearch Serverless** for AWS-native semantic search
- **Python + FastAPI** for the application layer
- **Evaluation and logging hooks** for quality, latency, and cost awareness

It is designed as a portfolio-grade learning project rather than a toy script.

---

## What this project demonstrates

### 1. Build and deploy RAG AI applications using AWS Bedrock and Python
You will ingest documents, generate embeddings with Bedrock, search them semantically through OpenSearch Serverless, and generate answers with a Bedrock chat model.

### 2. Design and configure semantic search and retrieval workflows
The project uses chunking, embedding generation, vector indexing, and `k`-nearest-neighbor retrieval in OpenSearch Serverless.

### 3. Integrate LLMs for generation
The generator layer uses the Bedrock **Converse API**, so you can switch models such as:
- `amazon.nova-micro-v1:0`
- `amazon.nova-pro-v1:0`
- Anthropic Claude models that support the Converse interface

### 4. Optimize and monitor retrieval/generation for efficiency and cost
The project includes:
- configurable chunk size and overlap
- configurable top-k retrieval
- explicit prompt grounding
- structured logging
- basic retrieval evaluation
- generation usage capture from Bedrock responses

---

## Architecture

```text
Documents (.md/.txt)
        |
        v
Chunking
        |
        v
Bedrock Titan Embeddings V2
        |
        v
OpenSearch Serverless vector index
        |
        v
Semantic retrieval (top-k)
        |
        v
Bedrock Converse API (Nova / Claude)
        |
        v
Answer + citations + metrics
```

---

## Project structure

```text
bedrock_rag_aws_project/
├── data/
│   ├── leave_policy.md
│   ├── onboarding.md
│   └── vpn_access.md
├── scripts/
│   ├── aoss_setup_example.py
│   └── run_local.sh
├── src/
│   ├── api/
│   │   └── app.py
│   ├── aws/
│   │   ├── bedrock_client.py
│   │   ├── chat.py
│   │   ├── embeddings.py
│   │   └── opensearch_store.py
│   ├── core/
│   │   ├── chunking.py
│   │   ├── config.py
│   │   ├── loaders.py
│   │   ├── logging_utils.py
│   │   └── rag_service.py
│   └── scripts/
│       ├── bootstrap_index.py
│       ├── evaluate_retrieval.py
│       ├── ingest_documents.py
│       └── query_rag.py
├── tests/
│   └── retrieval_eval_sample.json
├── .env.example
├── README.md
└── requirements.txt
```

---

## Why OpenSearch Serverless is included

A lot of beginner RAG projects use FAISS locally. That is useful for learning, but your request specifically asked to include **AWS semantic search**. This project therefore uses **Amazon OpenSearch Serverless vector search** as the retrieval layer.

That gives you exposure to:
- AWS-native vector search
- serverless scaling model
- semantic search for enterprise retrieval use cases
- a retrieval backend commonly used with RAG systems

---

## AWS services involved

### Amazon Bedrock
Used for:
- text embeddings
- text generation

### Amazon OpenSearch Serverless
Used for:
- vector index creation
- semantic nearest-neighbor retrieval

### FastAPI
Used for:
- application API layer
- local testing and deployment entry point

---

## Recommended models

### Embeddings
Default:
- `amazon.titan-embed-text-v2:0`

This model is a strong default for text retrieval use cases.

### Generation
Default:
- `amazon.nova-micro-v1:0`

You can switch to:
- `amazon.nova-pro-v1:0`
- a supported Claude model via Bedrock Converse

Use Nova Micro for lower cost and fast iteration.
Use Nova Pro or Claude when you need stronger reasoning or answer quality.

---

## Setup prerequisites

Before running the project, make sure you have:

1. An AWS account
2. Bedrock model access enabled in your selected region
3. An OpenSearch Serverless vector collection
4. AWS credentials configured locally
5. Python 3.11+

---

## Step 1: Install dependencies

```bash
pip install -r requirements.txt
```

---

## Step 2: Configure environment variables

Copy `.env.example` to `.env` and update values.

Example:

```bash
cp .env.example .env
```

Important variables:

- `AWS_REGION`: AWS region for Bedrock and AOSS
- `BEDROCK_EMBED_MODEL_ID`: embedding model
- `BEDROCK_CHAT_MODEL_ID`: chat/generation model
- `AOSS_HOST`: OpenSearch Serverless collection endpoint without `https://`
- `AOSS_INDEX_NAME`: vector index name
- `EMBEDDING_DIMENSIONS`: must match the embedding model output

---

## Step 3: Create the OpenSearch Serverless collection

This project includes `scripts/aoss_setup_example.py` as an **illustrative starter**.

Important note:
- OpenSearch Serverless setup usually requires account-specific security, network, and access policies.
- In many teams, the collection is created once by a platform or cloud engineer, and the application only needs the endpoint and permissions.

A typical workflow is:
1. Create encryption policy
2. Create network policy
3. Create vector collection
4. Attach data access policy
5. Capture the collection endpoint

After the collection exists, set `AOSS_HOST` in `.env`.

---

## Step 4: Create the vector index mapping

Run:

```bash
python -m src.scripts.bootstrap_index
```

This creates an index with:
- `knn_vector` field
- cosine similarity
- FAISS engine behind OpenSearch vector search

---

## Step 5: Add documents for ingestion

Place `.md` or `.txt` files in the `data/` folder.

The project includes sample files:
- leave policy
- VPN access
- onboarding instructions

---

## Step 6: Ingest and index the documents

```bash
python -m src.scripts.ingest_documents --data-dir data
```

What this does:
1. Loads documents
2. Chunks each document
3. Generates an embedding for each chunk using Bedrock
4. Writes chunks + vectors + metadata to OpenSearch Serverless

---

## Step 7: Query from CLI

```bash
python -m src.scripts.query_rag "How do I request VPN access?"
```

The response includes:
- generated answer
- retrieved chunks
- retrieval latency
- generation latency
- model usage information when returned by Bedrock

---

## Step 8: Run the API

```bash
uvicorn src.api.app:app --reload --host 0.0.0.0 --port 8000
```

Then call:

```bash
curl -X POST "http://127.0.0.1:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{"question":"How do I request VPN access?"}'
```

---

## Core implementation details

## 1. Chunking
Chunking is handled in `src/core/chunking.py`.

Why chunking matters:
- whole documents are too large for efficient retrieval
- smaller chunks improve recall and relevance
- overlap helps preserve context at chunk boundaries

Current defaults:
- chunk size: `1200`
- chunk overlap: `200`

These are safe starter settings, but you should tune them per use case.

---

## 2. Embeddings
Embeddings are generated in `src/aws/embeddings.py`.

The code calls Bedrock directly with Titan Embeddings V2.
It requests normalized embeddings and configurable dimensions.

Why this matters:
- the embedding model converts text into a dense vector
- semantically similar text ends up close in vector space
- retrieval then becomes a nearest-neighbor search problem

---

## 3. Semantic search in OpenSearch Serverless
The vector store is implemented in `src/aws/opensearch_store.py`.

Key details:
- uses **SigV4 authentication** with service name `aoss`
- creates a `knn_vector` field
- uses `hnsw` + cosine similarity
- retrieves top-k nearest chunks

This is the AWS semantic search piece you explicitly requested.

---

## 4. Generation with Bedrock
Generation is implemented in `src/aws/chat.py`.

Why the code uses `converse()` instead of older model-specific payloads:
- more consistent interface across supported models
- easier switching between Nova and Anthropic models
- simpler production maintenance

The prompt design is intentionally grounded:
- only answer from retrieved context
- say when context is insufficient
- include source names

This helps reduce hallucination.

---

## 5. End-to-end RAG orchestration
`src/core/rag_service.py` coordinates:
1. question embedding
2. semantic retrieval
3. grounded generation
4. structured response with metrics

This is the actual RAG control plane in the project.

---

## Monitoring and cost optimization

This project includes the foundation for operational discipline.

### Monitoring signals captured now
- retrieval latency
- generation latency
- returned chunk count
- Bedrock usage block when available
- question-level structured logs

### Practical cost controls you can add next
1. reduce `TOP_K` from 5 to 3 if retrieval quality stays good
2. use `amazon.nova-micro-v1:0` for general traffic
3. send only the retrieved chunk text, not raw full documents
4. keep chunk sizes moderate
5. skip re-embedding unchanged files with checksum tracking
6. cache frequent answers if the domain is static

---

## Retrieval evaluation

The project includes a small evaluation script:

```bash
python -m src.scripts.evaluate_retrieval --dataset tests/retrieval_eval_sample.json
```

This gives you a basic **hit-rate@k** check.

Why it matters:
- many RAG failures are retrieval failures, not LLM failures
- you should validate whether the correct source appears in top-k
- this gives you a measurable quality baseline

---

## Security considerations

For a more realistic cloud deployment, consider:
- private network policies for AOSS instead of public access
- IAM roles instead of static local credentials
- model access restrictions in Bedrock
- request logging with PII redaction
- encryption at rest and in transit
- source filtering based on tenant or department

---

## Suggested production upgrades

If you want to evolve this into a stronger enterprise project, add:

### Retrieval improvements
- hybrid search (keyword + vector)
- metadata filters
- reranking with a reranker model
- document versioning
- source freshness weighting

### Ingestion improvements
- PDF parsing
- DOCX support
- S3 ingestion pipeline
- deduplication
- change detection and incremental indexing

### Generation improvements
- structured JSON output mode
- answer confidence score
- source quote extraction
- conversation memory

### Observability improvements
- CloudWatch dashboards
- token/cost tracking per request
- bad-answer review logs
- latency percentiles

---

## Resume/project description you can use

Built an end-to-end Retrieval-Augmented Generation (RAG) application using **Python, FastAPI, Amazon Bedrock, and Amazon OpenSearch Serverless**, implementing document chunking, Bedrock-based embeddings, AWS-native semantic search, grounded answer generation, retrieval evaluation, and latency/usage monitoring for production-style enterprise AI workflows.

---

## Notes

- This repository is intentionally implementation-oriented.
- The included OpenSearch collection setup helper is illustrative, because real AOSS policies vary by account and environment.
- If you already have an OpenSearch Serverless collection endpoint, the application code is ready to use once `.env` is filled in.

