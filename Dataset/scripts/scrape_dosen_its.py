"""Scrape lecturer (dosen) names, lab affiliations, and research topics from ITS Information Systems."""

from __future__ import annotations

import concurrent.futures
import csv
import html as htmllib
import json
import re
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

BASE_URL = "https://www.its.ac.id/si/daftar-dosen/"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; ITS-SI-Scraper/1.0)"}

ROOT_DIR = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT_DIR / "Raw" / "dosen_its_si.json"
OUT_CSV = ROOT_DIR / "Raw" / "dosen_its_si.csv"


class TableParser(HTMLParser):
    """Extract tables as lists of rows of cell strings, preserving line/zero-width breaks."""

    def __init__(self) -> None:
        super().__init__()
        self.tables: list[list[list[str]]] = []
        self._in_table = False
        self._in_row = False
        self._in_cell = False
        self._curr_table: list[list[str]] = []
        self._curr_row: list[str] = []
        self._curr_cell: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "table":
            self._in_table = True
            self._curr_table = []
        elif tag == "tr" and self._in_table:
            self._in_row = True
            self._curr_row = []
        elif tag in ("td", "th") and self._in_row:
            self._in_cell = True
            self._curr_cell = []
        elif tag in ("br", "p", "li", "div") and self._in_cell:
            self._curr_cell.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("p", "li", "div") and self._in_cell:
            self._curr_cell.append("\n")
        elif tag in ("td", "th") and self._in_cell:
            self._in_cell = False
            self._curr_row.append("".join(self._curr_cell))
        elif tag == "tr" and self._in_row:
            self._in_row = False
            if self._curr_row:
                self._curr_table.append(self._curr_row)
        elif tag == "table" and self._in_table:
            self._in_table = False
            self.tables.append(self._curr_table)

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._curr_cell.append(data)


def fetch_html(url: str) -> str:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=25) as resp:
        return resp.read().decode("utf-8", errors="replace")


def clean_inline(text: str) -> str:
    text = htmllib.unescape(text).replace("\u200b", " ").replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()


def split_topics(raw_text: str) -> list[str]:
    """Split a raw topic block into individual cleaned research topic strings."""
    text = htmllib.unescape(raw_text)
    # Zero-width spaces and multi-nbsp runs act as item separators in WP tables
    text = text.replace("\u200b", "\n")
    text = re.sub(r"\xa0{2,}", "\n", text)
    text = text.replace("\xa0", " ")
    # Separate inline numbered items like "Routines4) Data Governance" or "1. Foo 2. Bar"
    text = re.sub(r"(?<!\d)(\d+[.)]\s*)", r"\n\1", text)
    items: list[str] = []
    for line in text.splitlines():
        cleaned = re.sub(r"^\s*(?:\d+[.)]|[-•*])\s*", "", line)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" \t\r\n;,")
        if cleaned:
            items.append(cleaned)
    return items


def parse_directory(html: str) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Parse lab tabs, lab descriptions, and dosen directory links."""
    tab_labels = re.findall(
        r'<span class="its-tabs__trigger-label">(.*?)</span>', html, re.S
    )
    panels = re.split(r'<div role="tabpanel"', html)[1:]

    labs: list[dict[str, str]] = []
    entries: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    for idx, panel in enumerate(panels):
        lab_name = (
            clean_inline(re.sub(r"<[^>]+>", "", tab_labels[idx]))
            if idx < len(tab_labels)
            else f"Lab {idx + 1}"
        )
        if idx == len(panels) - 1:
            footer_idx = panel.find("<footer")
            if footer_idx != -1:
                panel = panel[:footer_idx]

        bq_match = re.search(r"<blockquote>(.*?)</blockquote>", panel, re.S)
        lab_focus = (
            clean_inline(re.sub(r"<[^>]+>", " ", bq_match.group(1)))
            if bq_match
            else ""
        )
        labs.append({"lab_name": lab_name, "lab_focus": lab_focus})

        panel_no_sidebar = re.sub(
            r'<div class="its-sidebar-menu.*?</div>', "", panel, flags=re.S
        )
        for m in re.finditer(
            r'<a href="(https://www\.its\.ac\.id/si/[^"]+)"[^>]*>(.*?)</a>',
            panel_no_sidebar,
            re.S,
        ):
            url = m.group(1).strip()
            if url.lower().endswith(".pdf"):
                continue
            name = clean_inline(re.sub(r"<[^>]+>", "", m.group(2)))
            if not name or url in seen_urls:
                continue
            seen_urls.add(url)
            entries.append(
                {
                    "name": name,
                    "lab_affiliation": lab_name,
                    "profile_url": url,
                }
            )

    return labs, entries


def extract_profile_fields(raw_html: str) -> dict[str, object]:
    """Extract structured fields from a dosen's profile table."""
    parser = TableParser()
    parser.feed(raw_html)

    fields: dict[str, list[str]] = {}
    for table in parser.tables:
        # Skip the publication index table
        if any("SCOPUS" in " ".join(row).upper() for row in table):
            continue
        current_key: str | None = None
        for row in table:
            if len(row) < 2:
                continue
            raw_key = clean_inline(row[0])
            raw_val = row[1]
            if raw_key:
                current_key = raw_key
                fields.setdefault(current_key, []).append(raw_val)
            elif current_key is not None and raw_val.strip():
                fields[current_key].append(raw_val)

    def first_val(keys: tuple[str, ...]) -> str:
        for k in keys:
            if k in fields:
                return clean_inline(" ".join(fields[k]))
        return ""

    raw_topics: list[str] = []
    for k in ("Topik Penelitian", "Bidang Penelitian"):
        if k in fields:
            raw_topics.extend(fields[k])

    research_topics: list[str] = []
    for chunk in raw_topics:
        research_topics.extend(split_topics(chunk))

    courses_raw = ""
    if "Mata Kuliah yang Diajarkan" in fields:
        courses_raw = "\n".join(fields["Mata Kuliah yang Diajarkan"])
    courses = [
        c
        for c in (
            re.sub(r"\s+", " ", part).strip(" ,;")
            for part in re.split(r"[\n,]+", clean_inline(courses_raw.replace("\n", ",")))
        )
        if c
    ]

    return {
        "full_name": first_val(("Nama Lengkap", "Nama Dosen")),
        "lab_profile": first_val(("Lab Afiliasi", "Lab", "LAB")),
        "jabatan": first_val(("Jabatan Fungsional", "Jabatan")),
        "email": first_val(("Email Address", "Email")).replace(" .", ".").replace(". ", "."),
        "research_topics": research_topics,
        "courses_taught": courses,
    }


def scrape_one(entry: dict[str, str]) -> dict[str, object]:
    html = fetch_html(entry["profile_url"])
    profile = extract_profile_fields(html)
    return {
        "name": entry["name"],
        "full_name": profile["full_name"] or entry["name"],
        "lab_affiliation": entry["lab_affiliation"],
        "lab_profile_label": profile["lab_profile"],
        "research_topics": profile["research_topics"],
        "has_explicit_topics": bool(profile["research_topics"]),
        "courses_taught": profile["courses_taught"],
        "jabatan": profile["jabatan"],
        "email": profile["email"],
        "profile_url": entry["profile_url"],
    }


def main() -> None:
    directory_html = fetch_html(BASE_URL)
    labs, entries = parse_directory(directory_html)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        dosen_list = list(executor.map(scrape_one, entries))

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source_url": BASE_URL,
        "total_labs": len(labs),
        "total_dosen": len(dosen_list),
        "dosen_with_explicit_topics": sum(1 for d in dosen_list if d["has_explicit_topics"]),
        "labs": labs,
        "dosen": dosen_list,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "name",
                "full_name",
                "lab_affiliation",
                "main_topics",
                "has_explicit_topics",
                "courses_taught",
                "jabatan",
                "email",
                "profile_url",
            ],
        )
        writer.writeheader()
        for d in dosen_list:
            writer.writerow(
                {
                    "name": d["name"],
                    "full_name": d["full_name"],
                    "lab_affiliation": d["lab_affiliation"],
                    "main_topics": "; ".join(d["research_topics"]),
                    "has_explicit_topics": d["has_explicit_topics"],
                    "courses_taught": "; ".join(d["courses_taught"]),
                    "jabatan": d["jabatan"],
                    "email": d["email"],
                    "profile_url": d["profile_url"],
                }
            )

    print(f"Scraped {len(dosen_list)} dosen across {len(labs)} labs.")
    print(f"Explicit topics found for {payload['dosen_with_explicit_topics']}/{len(dosen_list)} dosen.")
    print(f"Saved JSON -> {OUT_JSON}")
    print(f"Saved CSV  -> {OUT_CSV}")


if __name__ == "__main__":
    main()

