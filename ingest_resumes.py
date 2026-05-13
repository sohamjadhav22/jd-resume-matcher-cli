from __future__ import annotations

import json
import re
from pathlib import Path

from main import DEFAULT_RESUME_DIR, extract_metadata, extract_text_from_file


CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "resumes"
SUPPORTED_SUFFIXES = {".pdf", ".txt", ".docx"}
OUTPUT_DIR = Path("output")


def build_resume_id(file_path: Path) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "-", file_path.stem.lower()).strip("-")
    return normalized or "resume"


def extract_city(location: str) -> str:
    known_cities = (
        "pune",
        "mumbai",
        "bangalore",
        "bengaluru",
        "hyderabad",
        "chennai",
        "delhi",
        "remote",
    )
    lowered = location.lower()
    for city in known_cities:
        if city in lowered:
            return city.title()
    return "Not clearly stated"


def chunked(items: list[tuple[str, str, dict[str, str]]], size: int) -> list[list[tuple[str, str, dict[str, str]]]]:
    return [items[index : index + size] for index in range(0, len(items), size)]


def save_results(
    stored_count: int,
    records: list[tuple[str, str, dict[str, str]]],
    skipped_files: list[dict[str, str]],
) -> Path:
    OUTPUT_DIR.mkdir(exist_ok=True)
    output_path = OUTPUT_DIR / "ingest_resumes_results.json"
    sample_id, sample_document, sample_metadata = records[0]
    payload = {
        "collection": COLLECTION_NAME,
        "stored_records": stored_count,
        "processed_records": len(records),
        "skipped_files": skipped_files,
        "sample_record": {
            "id": sample_id,
            "metadata": sample_metadata,
            "document_preview": sample_document[:120].replace("\n", " "),
        },
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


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

    if not DEFAULT_RESUME_DIR.exists():
        print(f"Resume directory not found: {DEFAULT_RESUME_DIR.resolve()}")
        return 1

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=DefaultEmbeddingFunction(),
    )

    records: list[tuple[str, str, dict[str, str]]] = []
    skipped_files: list[dict[str, str]] = []

    for file_path in sorted(DEFAULT_RESUME_DIR.iterdir()):
        if not file_path.is_file() or file_path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue

        try:
            resume_text = extract_text_from_file(file_path)
        except Exception as exc:
            print(f"Skipped {file_path.name}: {exc}")
            skipped_files.append({"file_name": file_path.name, "reason": str(exc)})
            continue

        metadata = extract_metadata(resume_text, file_path)
        metadata["city"] = extract_city(metadata.get("location", ""))
        metadata["file_name"] = file_path.name
        metadata["source_path"] = str(file_path.resolve())

        records.append((build_resume_id(file_path), resume_text, metadata))

    if not records:
        print("No resumes were loaded, so nothing was stored in Chroma.")
        return 1

    for batch in chunked(records, size=64):
        ids = [record_id for record_id, _, _ in batch]
        documents = [document for _, document, _ in batch]
        metadatas = [metadata for _, _, metadata in batch]
        collection.upsert(
            documents=documents,
            ids=ids,
            metadatas=metadatas,
        )

    stored_count = collection.count()
    print(f"Stored {len(records)} resumes in Chroma collection '{collection.name}'.")
    print(f"Verified records stored: {stored_count}")
    sample_id, sample_document, sample_metadata = records[0]
    print("Example record:")
    print(f"  id: {sample_id}")
    print(f"  metadata: {sample_metadata}")
    print(f"  document preview: {sample_document[:120].replace(chr(10), ' ')}...")
    output_path = save_results(stored_count, records, skipped_files)
    print(f"Saved output to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
