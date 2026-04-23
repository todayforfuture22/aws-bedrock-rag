from __future__ import annotations

import argparse
import json

from src.core.rag_service import RAGService


def main(question: str) -> None:
    service = RAGService()
    result = service.ask(question)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    args = parser.parse_args()
    main(args.question)
