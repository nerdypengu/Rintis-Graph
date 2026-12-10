"""Clean export_ITSRepository_JSON.json into a minimal JSON with TA title, abstract, creators, contributors, keywords, and URI."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT_DIR / "Raw" / "export_ITSRepository_JSON.json"
OUTPUT_PATH = ROOT_DIR / "cleaned_ITSRepository.json"


def format_person_name(person: dict) -> str:
    """Build a clean full name from an EPrints creator/contributor dict."""
    name = person.get("name") if isinstance(person, dict) else None
    if not isinstance(name, dict):
        return ""
    parts = [
        name.get("honourific"),
        name.get("given"),
        name.get("family"),
        name.get("lineage"),
    ]
    full = " ".join(str(p).strip() for p in parts if p and str(p).strip())
    return re.sub(r"\s+", " ", full).strip()


def extract_names(people: list | None) -> list[str]:
    """Extract non-empty, deduplicated (order-preserving) person names."""
    if not people:
        return []
    seen: set[str] = set()
    names: list[str] = []
    for person in people:
        full = format_person_name(person)
        key = full.casefold()
        if full and key not in seen:
            seen.add(key)
            names.append(full)
    return names


def clean_keywords(raw_kw: str | None) -> list[str]:
    """Parse raw keyword strings (including bilingual blocks) into a deduplicated list."""
    if not raw_kw or not isinstance(raw_kw, str):
        return []
    text = raw_kw.replace("\r\n", "\n").replace("\r", "\n")
    # Convert visual dividers and paragraph/sentence-end line breaks into delimiters
    text = re.sub(r"={3,}", ",", text)
    text = re.sub(r"\.\s*\n+", ",", text)
    text = re.sub(r"\n{2,}", ",", text)
    # Collapse single line wraps inside a keyword phrase
    text = re.sub(r"\s*\n\s*", " ", text)

    seen: set[str] = set()
    result: list[str] = []
    for part in re.split(r"[,;]+", text):
        kw = re.sub(r"^\s*(?:kata\s*kunci|keywords?)\s*:\s*", "", part, flags=re.I)
        kw = re.sub(r"\s+", " ", kw).strip(" .\t\n")
        key = kw.casefold()
        if kw and key not in seen:
            seen.add(key)
            result.append(kw)
    return result


def clean_abstract(raw_abs: str | None) -> str:
    """Normalize line endings and strip long decorative divider lines from abstracts."""
    if not raw_abs or not isinstance(raw_abs, str):
        return ""
    text = raw_abs.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"^[=\-_]{5,}\s*$", "", text, flags=re.M)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def clean_title(raw_title: str | None) -> str:
    if not raw_title or not isinstance(raw_title, str):
        return ""
    return re.sub(r"\s+", " ", raw_title).strip()


def clean_record(record: dict) -> dict[str, object]:
    return {
        "title": clean_title(record.get("title")),
        "abstract": clean_abstract(record.get("abstract")),
        "creators": extract_names(record.get("creators")),
        "contributors": extract_names(record.get("contributors")),
        "keywords": clean_keywords(record.get("keywords")),
        "uri": (record.get("uri") or "").strip(),
    }


def main() -> None:
    with INPUT_PATH.open("r", encoding="utf-8") as f:
        raw_data = json.load(f)

    cleaned = [clean_record(rec) for rec in raw_data]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(cleaned, f, ensure_ascii=False, indent=2)

    print(f"Cleaned {len(cleaned)} records.")
    print(f"Input size : {INPUT_PATH.stat().st_size / (1024 * 1024):.2f} MB")
    print(f"Output size: {OUTPUT_PATH.stat().st_size / (1024 * 1024):.2f} MB")
    print(f"Saved to   : {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

