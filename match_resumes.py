from __future__ import annotations

import json
from pathlib import Path

from search_resumes import search_collection


OUTPUT_DIR = Path("output")


def save_results(query_text: str, location: str | None, matches: list[dict[str, str | float]]) -> Path:
    OUTPUT_DIR.mkdir(exist_ok=True)
    output_path = OUTPUT_DIR / "match_results.json"
    payload = {
        "query": query_text,
        "location": location,
        "matches": matches,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def main() -> int:
    try:
        query_text = input("Enter job description: ").strip()
    except EOFError:
        print("No job description provided.")
        return 1

    if not query_text:
        print("No job description provided.")
        return 1

    try:
        location = input("Filter by location (optional): ").strip()
    except EOFError:
        location = ""

    try:
        matches = search_collection(
            query_text=query_text,
            top_k=5,
            location=location or None,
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
        if location:
            print(f"No matching resumes found for location '{location.title()}'.")
        else:
            print("No matching resumes found.")
        return 1

    print("Top 5 candidates")
    for index, match in enumerate(matches, start=1):
        print(f"{index}. {match['id']} - score: {match['score']:.2f} - {match['name']}")
    output_path = save_results(query_text, location or None, matches)
    print(f"Saved output to: {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
