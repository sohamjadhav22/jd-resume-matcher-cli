from __future__ import annotations

import os
import argparse
import sys
import re
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "meta-llama/llama-3-8b-instruct"
APP_TITLE = "jd-resume-matcher-cli"
DEFAULT_RESUME_DIR = Path("data/resumes")
SKILL_KEYWORDS = (
    "python",
    "java",
    "javascript",
    "typescript",
    "sql",
    "mysql",
    "postgresql",
    "mongodb",
    "aws",
    "azure",
    "docker",
    "kubernetes",
    "git",
    "linux",
    "react",
    "angular",
    "node.js",
    "spring boot",
    "selenium",
    "pytest",
    "jira",
    "rest api",
    "html",
    "css",
)
SYSTEM_PROMPT = """You are a resume summarization assistant.

Your job is to read resume text and produce a concise factual summary.
Use only information grounded in the provided resume text.
Do not invent missing facts.
If a field is unclear or absent, say "Not clearly stated".
For Total Experience, estimate only when date ranges or explicit durations are present in the resume. Otherwise say "Not clearly stated".
Return the answer in exactly this format and keep the same labels:
Name :
Total Experience:
Key Skills:
Education:
Top 3 Achievements:
"""

USER_PROMPT_TEMPLATE = """Summarize the following resume.

Requirements:
- Keep the output short and readable.
- Use only facts present in the resume.
- For Key Skills, provide a comma-separated list.
- For Education, provide the highest relevant education details available.
- For Top 3 Achievements, provide exactly three short bullet-style items in one line separated by semicolons.
- Preserve the exact output labels below.

Required output format:
Name :
Total Experience:
Key Skills:
Education:
Top 3 Achievements:

Resume text:
{resume_text}
"""

REQUIRED_LABELS = (
    "Name :",
    "Total Experience:",
    "Key Skills:",
    "Education:",
    "Top 3 Achievements:",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract resume text and metadata from data/resumes by default, "
            "or summarize a single PDF with OpenRouter."
        )
    )
    parser.add_argument(
        "pdf_path",
        nargs="?",
        help="Optional path to a single resume PDF file.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Single model to use for summarization. Defaults to {DEFAULT_MODEL}.",
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("MODEL_A", "MODEL_B"),
        help="Run the same resume and prompt against two models for comparison.",
    )
    parser.add_argument(
        "--load-resumes",
        action="store_true",
        help="Load all resumes from data/resumes, print their text, and extract simple metadata.",
    )
    return parser.parse_args()


def extract_resume_text(pdf_path: Path) -> str:
    try:
        import pdfplumber
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency: pdfplumber. Install project dependencies first."
        ) from exc

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF file, got: {pdf_path.name}")

    try:
        with pdfplumber.open(pdf_path) as pdf:
            pages = [(page.extract_text() or "").strip() for page in pdf.pages]
    except Exception as exc:
        raise RuntimeError(f"Failed to read PDF '{pdf_path}': {exc}") from exc

    text = "\n\n".join(page for page in pages if page)
    if not text.strip():
        raise RuntimeError(f"No readable text found in PDF: {pdf_path}")
    return text


def extract_docx_text(docx_path: Path) -> str:
    try:
        with ZipFile(docx_path) as archive:
            xml_bytes = archive.read("word/document.xml")
    except Exception as exc:
        raise RuntimeError(f"Failed to read DOCX '{docx_path}': {exc}") from exc

    root = ElementTree.fromstring(xml_bytes)
    namespace = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paragraphs: list[str] = []
    for paragraph in root.findall(".//w:p", namespace):
        texts = [node.text or "" for node in paragraph.findall(".//w:t", namespace)]
        joined = "".join(texts).strip()
        if joined:
            paragraphs.append(joined)

    text = "\n".join(paragraphs).strip()
    if not text:
        raise RuntimeError(f"No readable text found in DOCX: {docx_path}")
    return text


def extract_text_from_file(file_path: Path) -> str:
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return extract_resume_text(file_path)
    if suffix == ".txt":
        return file_path.read_text(encoding="utf-8").strip()
    if suffix == ".docx":
        return extract_docx_text(file_path)
    raise RuntimeError(f"Unsupported resume format: {file_path.name}")


def extract_metadata(resume_text: str, file_path: Path) -> dict[str, str]:
    lines = [line.strip() for line in resume_text.splitlines() if line.strip()]
    first_line = lines[0] if lines else file_path.stem

    email_match = re.search(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", resume_text)
    phone_match = re.search(r"(\+?\d[\d\s().-]{8,}\d)", resume_text)

    location = "Not clearly stated"
    for line in lines[:20]:
        if re.search(r"\b(?:pune|mumbai|bangalore|bengaluru|hyderabad|chennai|delhi|india|remote)\b", line, re.IGNORECASE):
            location = line
            break

    found_skills: list[str] = []
    lowered = resume_text.lower()
    for skill in SKILL_KEYWORDS:
        if skill in lowered:
            found_skills.append(skill)

    metadata = {
        "name": first_line,
        "skills": ", ".join(found_skills[:8]) if found_skills else "Not clearly stated",
        "location": location,
    }
    if email_match:
        metadata["email"] = email_match.group(0)
    if phone_match:
        metadata["phone"] = phone_match.group(1)
    return metadata


def load_resumes(resume_dir: Path) -> list[dict[str, object]]:
    if not resume_dir.exists():
        raise FileNotFoundError(f"Resume directory not found: {resume_dir}")

    loaded_resumes: list[dict[str, object]] = []
    supported_suffixes = {".pdf", ".txt", ".docx"}

    for file_path in sorted(resume_dir.iterdir()):
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in supported_suffixes:
            print(f"Skipped {file_path.name} (unsupported format)")
            continue

        try:
            text = extract_text_from_file(file_path)
        except Exception as exc:
            print(f"Skipped {file_path.name} ({exc})")
            continue

        metadata = extract_metadata(text, file_path)

        print(f"Loaded {file_path.name}")
        print("Metadata:")
        print(f"  name: {metadata['name']}")
        print(f"  skills: {metadata['skills']}")
        print(f"  location: {metadata['location']}")
        print()

        loaded_resumes.append({"file_name": file_path.name, "text": text, "metadata": metadata})

    return loaded_resumes


def build_messages(resume_text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": USER_PROMPT_TEMPLATE.format(resume_text=resume_text),
        },
    ]


def validate_summary_format(summary: str) -> str:
    cleaned = summary.strip()
    missing = [label for label in REQUIRED_LABELS if label not in cleaned]
    if missing:
        missing_list = ", ".join(missing)
        raise RuntimeError(
            "The model response did not match the required format. "
            f"Missing labels: {missing_list}"
        )
    return cleaned


def generate_summary(model: str, resume_text: str) -> str:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency: openai. Install project dependencies first."
        ) from exc

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set. Add it to your .env file.")

    client = OpenAI(
        api_key=api_key,
        base_url=OPENROUTER_BASE_URL,
        default_headers={"X-Title": APP_TITLE},
    )
    messages = build_messages(resume_text)

    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.2,
        )
    except Exception as exc:
        raise RuntimeError(f"OpenRouter request failed for model '{model}': {exc}") from exc

    content = response.choices[0].message.content
    if not content or not content.strip():
        raise RuntimeError(f"Model '{model}' returned an empty response.")
    return validate_summary_format(content)


def print_single_result(model: str, summary: str) -> None:
    print(f"Model: {model}")
    print(summary)


def print_comparison_result(model: str, summary: str) -> None:
    print(f"===== {model} =====")
    print(summary)
    print()


def main() -> int:
    args = parse_args()

    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        print(
            "Error: Missing dependency: python-dotenv. Install project dependencies first.",
            file=sys.stderr,
        )
        return 1

    load_dotenv()

    try:
        if args.load_resumes or not args.pdf_path:
            load_resumes(DEFAULT_RESUME_DIR)
            return 0

        pdf_path = Path(args.pdf_path).expanduser().resolve()
        models = list(args.compare) if args.compare else [args.model]
        resume_text = extract_resume_text(pdf_path)
        if len(models) == 1:
            summary = generate_summary(models[0], resume_text)
            print_single_result(models[0], summary)
        else:
            for model in models:
                summary = generate_summary(model, resume_text)
                print_comparison_result(model, summary)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
