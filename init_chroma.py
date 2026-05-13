from __future__ import annotations

from pathlib import Path


CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "resumes"


def main() -> int:
    try:
        import chromadb
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
    except ImportError:
        print(
            "Missing dependency: chromadb. Install project dependencies first, "
            "then rerun this script."
        )
        return 1

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=DefaultEmbeddingFunction(),
    )

    print(f"Chroma client started at: {CHROMA_DIR.resolve()}")
    print(f"Collection created successfully: {collection.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
