from __future__ import annotations

import argparse
import json
from pathlib import Path


CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "resumes"
OUTPUT_DIR = Path("output")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search the most relevant resumes for a job description query.")
    parser.add_argument(
        "query_text",
        nargs="+",
        help="Job description text to search against the resume collection.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top matching resumes to return. Defaults to 3.",
    )
    parser.add_argument(
        "--location",
        help="Optional city filter, for example Pune.",
    )
    return parser.parse_args()


def distance_to_score(distance: float) -> float:
    return 1.0 / (1.0 + max(distance, 0.0))


def score_to_percentage(score: float) -> float:
    return round(score * 100, 2)


def format_score_percentage(match: dict[str, str | float]) -> str:
    score = float(match["score"])
    return f"{score_to_percentage(score):.2f}%"


def save_results(query_text: str, location: str | None, matches: list[dict[str, str | float]]) -> Path:
    OUTPUT_DIR.mkdir(exist_ok=True)
    output_path = OUTPUT_DIR / "search_results.json"
    payload = {
        "query": query_text,
        "location": location,
        "matches": matches,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def get_collection():
    import chromadb
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=DefaultEmbeddingFunction(),
    )


def search_collection(query_text: str, top_k: int, location: str | None = None) -> list[dict[str, str | float]]:
    collection = get_collection()

    if collection.count() == 0:
        raise RuntimeError("Resume collection is empty. Run python ingest_resumes.py first.")

    where = {"city": location.title()} if location else None

    results = collection.query(
        query_texts=[query_text],
        n_results=top_k,
        where=where,
        include=["metadatas", "distances"],
    )

    ids = results.get("ids", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    if not ids:
        return []

    matches: list[dict[str, str | float]] = []
    for resume_id, metadata, distance in zip(ids, metadatas, distances):
        score = distance_to_score(float(distance))
        resolved_metadata = metadata or {}
        matches.append(
            {
                "id": resume_id,
                "name": resolved_metadata.get("name", resume_id),
                "score": score,
                "score_percentage": score_to_percentage(score),
                "city": resolved_metadata.get("city", "Not clearly stated"),
            }
        )
    return matches


def main() -> int:
    args = parse_args()
    query_text = " ".join(args.query_text).strip()

    try:
        matches = search_collection(
            query_text=query_text,
            top_k=args.top_k,
            location=args.location,
        )
    except ImportError:
        print(
            "Missing dependency: chromadb. Install project dependencies first, "
            "then rerun this script."
        )
        return 1
    except RuntimeError as exc:
        print(str(exc))
        return 1

    if not matches:
        if args.location:
            print(f"No matching resumes found for location '{args.location.title()}'.")
        else:
            print("No matching resumes found.")
        return 1

    print(f"Query: {query_text}")
    if args.location:
        print(f"Filtered candidates ({args.location.title()} only):")
    else:
        print("Top matching resumes:")
    for index, match in enumerate(matches, start=1):
        print(f"{index}. {match['id']} - match: {format_score_percentage(match)} - {match['name']}")
    output_path = save_results(query_text, args.location, matches)
    print(f"Saved output to: {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
