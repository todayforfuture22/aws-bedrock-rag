from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List


def load_documents(data_dir: str) -> List[Dict[str, str]]:
    docs: List[Dict[str, str]] = []
    for path in sorted(Path(data_dir).glob("**/*")):
        if path.is_dir():
            continue
        if path.suffix.lower() not in {".txt", ".md"}:
            continue
        docs.append(
            {
                "source": str(path.name),
                "path": str(path),
                "text": path.read_text(encoding="utf-8"),
            }
        )
    return docs


def iter_document_chunks(docs: Iterable[Dict[str, str]], chunker, chunk_size: int, overlap: int):
    for doc in docs:
        for chunk_id, chunk in enumerate(chunker(doc["text"], chunk_size, overlap)):
            yield {
                "source": doc["source"],
                "path": doc["path"],
                "chunk_id": chunk_id,
                "text": chunk,
            }
