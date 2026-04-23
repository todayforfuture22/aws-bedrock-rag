from src.aws.opensearch_store import OpenSearchVectorStore
from src.core.logging_utils import get_logger

logger = get_logger(__name__)


def main() -> None:
    store = OpenSearchVectorStore()
    store.ensure_index()
    logger.info("Index is ready.")


if __name__ == "__main__":
    main()
