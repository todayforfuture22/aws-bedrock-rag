#!/usr/bin/env bash
set -euo pipefail

python -m src.scripts.bootstrap_index
python -m src.scripts.ingest_documents --data-dir data
uvicorn src.api.app:app --reload --host 0.0.0.0 --port 8000
