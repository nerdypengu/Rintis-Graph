"""Parse 'Penawaran Judul Penelitian Dosen Untuk TA - Tesis - Disertasi (1).pdf' into JSON."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import pdfplumber
from rapidfuzz import fuzz

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from config import DATASET_DIR, DOSEN_PATH
from resolve_entities import build_dosen_index, resolve_contributor

PDF_PATH = DATASET_DIR / "Raw" / "Penawaran Judul Penelitian Dosen Untuk TA - Tesis - Disertasi (1).pdf"
OFFERED_OUT_PATH = DATASET_DIR / "dosen_offered_topics.json"


def clean_cell(val: str | None) -> str:
    """Collapse internal newlines/whitespace in a PDF table cell."""
    if not val:
        return ""
    return " ".join(val.replace("\r", " ").split())


def match_lab(text: str, lab_names: list[str]) -> str | None:
    """Match a 'Laboratorium ...' header to one of the 5 canonical lab names."""
    cleaned = re.sub(r"^laboratorium\s+", "", text.strip(), flags=re.IGNORECASE)
    best_lab = None
    best_score = 0.0
    for lab in lab_names:
        score = fuzz.token_set_ratio(cleaned.lower(), lab.lower())
        if score > best_score:
            best_score = score
            best_lab = lab
    return best_lab if best_score >= 75.0 else None


def split_numbered_titles(raw_judul: str) -> list[dict[str, str]]:
    """Split a cell containing '1. Title... 2. Title... Note: ...' into structured items."""
    if not raw_judul:
        return []
    lines = [ln.strip() for ln in raw_judul.splitlines() if ln.strip()]
    items: list[dict[str, str]] = []
    current_title_parts: list[str] = []
    current_note_parts: list[str] = []
    in_note = False

    def flush() -> None:
        nonlocal current_title_parts, current_note_parts, in_note
        title = " ".join(current_title_parts).strip()
        note = " ".join(current_note_parts).strip()
        if title:
            items.append({"title": title, "note": note})
        current_title_parts = []
        current_note_parts = []
        in_note = False

    for ln in lines:
        m = re.match(r"^(\d+)\.\s*(.+)$", ln)
        if m:
            flush()
            current_title_parts.append(m.group(2).strip())
        elif re.match(r"^note\s*:", ln, flags=re.IGNORECASE):
            in_note = True
            current_note_parts.append(re.sub(r"^note\s*:\s*", "", ln, flags=re.IGNORECASE).strip())
        else:
            if in_note:
                current_note_parts.append(ln)
            else:
                current_title_parts.append(ln)

    flush()
    if not items and raw_judul.strip():
        items.append({"title": clean_cell(raw_judul), "note": ""})
    return items


def is_header_row(cells: list[str | None]) -> bool:
    """Return True if the row is a table column header."""
    joined = " ".join(clean_cell(c).lower() for c in cells if c)
    return (
        ("nama dosen" in joined and "judul penelitian" in joined)
        or ("ta/pkm" in joined and "tesis" in joined)
        or joined.strip() in {"penelitian", ""}
    )


def parse_flags(tail_cells: list[str | None]) -> tuple[list[str], list[str], list[str]]:
    """Extract per-line checkmarks for TA/PKM, Tesis, Disertasi from trailing cells."""
    non_empty = [c for c in tail_cells if c is not None and c.strip() != ""]
    # Usually 3 columns: TA/PKM, Tesis, Disertasi
    cols = [[ln.strip() for ln in c.splitlines() if ln.strip()] for c in non_empty[:3]]
    while len(cols) < 3:
        cols.append([])
    return cols[0], cols[1], cols[2]


def main() -> None:
    with DOSEN_PATH.open(encoding="utf-8") as f:
        dosen_data = json.load(f)

    lab_names = [l["lab_name"] for l in dosen_data["labs"]]
    dosen_index = build_dosen_index(dosen_data["dosen"])
    dosen_by_name = {d["name"]: d for d in dosen_data["dosen"]}

    current_lab: str | None = None
    current_dosen: str | None = None
    current_topic: str = ""

    entries: list[dict[str, Any]] = []
    unmatched_dosen_raw: set[str] = set()

    with pdfplumber.open(PDF_PATH) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            for table in page.extract_tables():
                for row in table:
                    if not row:
                        continue
                    c0 = clean_cell(row[0]) if len(row) > 0 else ""

                    # Detect Lab section header
                    if c0.lower().startswith("laboratorium"):
                        matched_lab = match_lab(c0, lab_names)
                        if matched_lab:
                            current_lab = matched_lab
                        continue

                    if is_header_row(row):
                        continue

                    # Standard 7+ col layout: [No, Nama Dosen, Tema/Topik, Judul Penelitian, ...flags]
                    if len(row) < 4:
                        continue

                    raw_dosen = clean_cell(row[1])
                    raw_topic = clean_cell(row[2])
                    raw_judul = row[3] or ""

                    if raw_dosen:
                        # Strip inline email/WA/detail suffixes from Nama Dosen cell
                        cleaned_dosen = re.split(
                            r"\b(?:email\s*:|wa\s*:|detail\s*:|topik penelitian\b)|\S+@\S+",
                            raw_dosen,
                            maxsplit=1,
                            flags=re.IGNORECASE,
                        )[0].strip()
                        if not cleaned_dosen or cleaned_dosen.lower().startswith("nama dosen"):
                            raw_dosen = ""
                        elif "yogantara s. d." in cleaned_dosen.lower():
                            current_dosen = "Yogantara S Darmawan"
                            if not raw_topic:
                                current_topic = ""
                        else:
                            res = resolve_contributor(cleaned_dosen, dosen_index)
                            if not res["is_external"] and res["matched_dosen"]:
                                current_dosen = res["matched_dosen"]
                            else:
                                current_dosen = cleaned_dosen
                                unmatched_dosen_raw.add(cleaned_dosen)
                            # Reset topic when lecturer changes unless topic is provided on same row
                            if not raw_topic:
                                current_topic = ""

                    if raw_topic:
                        current_topic = raw_topic

                    if not raw_judul.strip() or not current_dosen:
                        continue

                    titles = split_numbered_titles(raw_judul)
                    ta_flags, tesis_flags, dis_flags = parse_flags(row[4:])

                    for idx, item in enumerate(titles):
                        ta = "√" in ta_flags[idx] if idx < len(ta_flags) else None
                        te = "√" in tesis_flags[idx] if idx < len(tesis_flags) else None
                        di = "√" in dis_flags[idx] if idx < len(dis_flags) else None

                        lab_aff = (
                            dosen_by_name[current_dosen]["lab_affiliation"]
                            if current_dosen in dosen_by_name
                            else current_lab
                        )
                        entries.append({
                            "page": page_num,
                            "lecturer": current_dosen,
                            "lab_affiliation": lab_aff,
                            "topic": current_topic,
                            "title": item["title"],
                            "note": item["note"],
                            "ta_pkm": ta,
                            "tesis": te,
                            "disertasi": di,
                        })

    # Group by lecturer
    by_lecturer: dict[str, dict[str, Any]] = {}
    for e in entries:
        lec = e["lecturer"]
        if lec not in by_lecturer:
            by_lecturer[lec] = {
                "name": lec,
                "lab_affiliation": e["lab_affiliation"],
                "offered_topics": [],
                "offered_titles": [],
            }
        if e["topic"] and e["topic"] not in by_lecturer[lec]["offered_topics"]:
            by_lecturer[lec]["offered_topics"].append(e["topic"])
        by_lecturer[lec]["offered_titles"].append({
            "topic": e["topic"],
            "title": e["title"],
            "note": e["note"],
            "ta_pkm": e["ta_pkm"],
            "tesis": e["tesis"],
            "disertasi": e["disertasi"],
        })

    payload = {
        "source_pdf": PDF_PATH.name,
        "stats": {
            "total_offered_titles": len(entries),
            "lecturers_with_offers": len(by_lecturer),
            "unmatched_lecturers": sorted(unmatched_dosen_raw),
            "unique_topics": len({e["topic"] for e in entries if e["topic"]}),
        },
        "by_lecturer": list(by_lecturer.values()),
    }

    with OFFERED_OUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print("Stats:", json.dumps(payload["stats"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
