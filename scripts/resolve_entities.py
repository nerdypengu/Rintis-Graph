"""Entity resolution for thesis contributors (lecturers) and authors (students).

Produces:
- Dataset/contributor_mapping.json: Verified mapping table for all contributor strings
  (exact, dedup_exact, fuzzy via rapidfuzz, or flagged as external).
- Dataset/resolved_dataset.json: Enriched theses and author records with lab_affiliation
  tracked from the first matched lecturer contributor.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz

ROOT_DIR = Path(__file__).resolve().parent.parent
THESES_PATH = ROOT_DIR / "Dataset" / "cleaned_ITSRepository.json"
DOSEN_PATH = ROOT_DIR / "Dataset" / "dosen_its_si.json"
MAPPING_OUT_PATH = ROOT_DIR / "Dataset" / "contributor_mapping.json"
RESOLVED_OUT_PATH = ROOT_DIR / "Dataset" / "resolved_dataset.json"

FUZZY_THRESHOLD = 85.0
TOKEN_SET_THRESHOLD = 92.0

KNOWN_ALIASES = {
    "adityo prasetianto w radit": "Radityo Prasetianto Wibowo",
    "yoga setya dharmawan": "Yogantara S Darmawan",
}

TITLE_PATTERNS = [
    r"\bfnu\b",
    r"\bassoc\.?\s*prof\.?",
    r"\bass\.?\s*prof\.?",
    r"\bprof\.?",
    r"\bdr\.?",
    r"\beng\.?",
    r"\bir\.?",
    r"\bs\.?\s*kom\.?",
    r"\bs\.?\s*si\.?",
    r"\bs\.?\s*t\.?",
    r"\bm\.?\s*kom\.?",
    r"\bm\.?\s*sc\.?\s*eng\.?",
    r"\bm\.?\s*sc\.?",
    r"\bm\.?\s*eng\.?",
    r"\bm\.?\s*ba\.?",
    r"\bmba\b",
    r"\bm\.?\s*sa\.?",
    r"\bmbusprocessmgt\b",
    r"\bm\.?\s*t\.?",
    r"\bph\.?\s*d\.?",
]


def strip_titles_and_parens(text: str) -> str:
    """Remove parenthetical annotations and academic titles from a name string."""
    cleaned = re.sub(r"\([^)]*\)", " ", text)
    for pattern in TITLE_PATTERNS:
        cleaned = re.sub(pattern, " ", cleaned, flags=re.IGNORECASE)
    return cleaned


def normalize_name(text: str, strip_titles: bool = True) -> str:
    """Lowercase, remove punctuation, and collapse whitespace."""
    if strip_titles:
        text = strip_titles_and_parens(text)
    text = re.sub(r"[.,;:/\\|]+", " ", text.lower())
    return " ".join(text.split())


def deduplicate_tokens(normalized: str) -> str:
    """Collapse repeated consecutive tokens or duplicated full-name halves.

    Examples:
        'mudjahidin mudjahidin' -> 'mudjahidin'
        'raras tyasnurita tyasnurita' -> 'raras tyasnurita'
        'john doe john doe' -> 'john doe'
    """
    tokens = normalized.split()
    if not tokens:
        return ""
    if len(tokens) % 2 == 0:
        mid = len(tokens) // 2
        if tokens[:mid] == tokens[mid:]:
            return " ".join(tokens[:mid])
    deduped: list[str] = []
    for tok in tokens:
        if not deduped or deduped[-1] != tok:
            deduped.append(tok)
    return " ".join(deduped)


def build_dosen_index(dosen_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Precompute normalized candidate strings for each of the 40 dosen."""
    index = []
    for d in dosen_list:
        candidates = {
            normalize_name(d["name"], strip_titles=False),
            normalize_name(d["name"], strip_titles=True),
            normalize_name(d["full_name"], strip_titles=True),
        }
        candidates.discard("")
        index.append({
            "name": d["name"],
            "full_name": d["full_name"],
            "lab_affiliation": d["lab_affiliation"],
            "candidates": sorted(candidates),
        })
    return index


def resolve_contributor(
    raw_name: str,
    dosen_index: list[dict[str, Any]],
) -> dict[str, Any]:
    """Match a raw contributor string against the 40 dosen records."""
    norm = normalize_name(raw_name, strip_titles=True)
    dedup = deduplicate_tokens(norm)

    # 1. Exact normalized match
    for entry in dosen_index:
        if norm in entry["candidates"]:
            return {
                "raw_name": raw_name,
                "normalized_name": norm,
                "matched_dosen": entry["name"],
                "lab_affiliation": entry["lab_affiliation"],
                "match_type": "exact",
                "score": 100.0,
                "is_external": False,
            }

    # 2. Exact match after token deduplication
    if dedup != norm:
        for entry in dosen_index:
            if dedup in entry["candidates"]:
                return {
                    "raw_name": raw_name,
                    "normalized_name": dedup,
                    "matched_dosen": entry["name"],
                    "lab_affiliation": entry["lab_affiliation"],
                    "match_type": "dedup_exact",
                    "score": 100.0,
                    "is_external": False,
                }

    # 2b. Known repository typo aliases
    query = dedup or norm
    if query in KNOWN_ALIASES:
        target_name = KNOWN_ALIASES[query]
        for entry in dosen_index:
            if entry["name"] == target_name:
                return {
                    "raw_name": raw_name,
                    "normalized_name": query,
                    "matched_dosen": entry["name"],
                    "lab_affiliation": entry["lab_affiliation"],
                    "match_type": "alias",
                    "score": 100.0,
                    "is_external": False,
                }

    # 3. Fuzzy match with rapidfuzz
    best_score = -1.0
    best_entry: dict[str, Any] | None = None
    best_candidate = ""
    best_method = "fuzzy"

    for entry in dosen_index:
        for cand in entry["candidates"]:
            # Combine token_sort_ratio and ratio to avoid partial-substring false positives
            base_score = max(
                fuzz.token_sort_ratio(query, cand),
                fuzz.ratio(query, cand),
            )
            # Allow token_set_ratio when both strings have >= 2 tokens (handles middle/last name omissions)
            set_score = 0.0
            if len(query.split()) >= 2 and len(cand.split()) >= 2:
                set_score = fuzz.token_set_ratio(query, cand)

            score = base_score
            method = "fuzzy"
            if set_score >= TOKEN_SET_THRESHOLD and set_score > base_score:
                score = set_score
                method = "fuzzy_token_set"

            if score > best_score:
                best_score = score
                best_entry = entry
                best_candidate = cand
                best_method = method

    threshold = TOKEN_SET_THRESHOLD if best_method == "fuzzy_token_set" else FUZZY_THRESHOLD
    if best_entry is not None and best_score >= threshold:
        return {
            "raw_name": raw_name,
            "normalized_name": query,
            "matched_dosen": best_entry["name"],
            "lab_affiliation": best_entry["lab_affiliation"],
            "match_type": best_method,
            "matched_candidate": best_candidate,
            "score": round(best_score, 2),
            "is_external": False,
        }

    # 4. External / non-dosen contributor
    return {
        "raw_name": raw_name,
        "normalized_name": query,
        "matched_dosen": None,
        "lab_affiliation": None,
        "match_type": "external",
        "best_candidate_guess": best_entry["name"] if best_entry else None,
        "score": round(best_score, 2) if best_score >= 0 else 0.0,
        "is_external": True,
    }


def matches_thesis_creator(raw_contrib: str, creators: list[str]) -> bool:
    """Return True if an unmatched contributor string refers to one of the thesis's authors."""
    norm_c = normalize_name(raw_contrib, strip_titles=False)
    tokens_c = set(norm_c.split())
    for raw_creator in creators:
        norm_a = normalize_name(raw_creator, strip_titles=False)
        tokens_a = set(norm_a.split())
        if not tokens_c or not tokens_a:
            continue
        if norm_c == norm_a:
            return True
        if fuzz.token_set_ratio(norm_c, norm_a) >= 75.0:
            return True
        # Catch prefix-typo/initial cases like 'JDOS Pratiwi' vs 'Martina Cahya Pratiwi'
        # or 'tristann rachmadi' vs 'Tristanto Rachmadi Wibowo'
        shared = tokens_c & tokens_a
        if any(len(t) >= 5 for t in shared):
            return True
    return False


def main() -> None:
    with THESES_PATH.open(encoding="utf-8") as f:
        theses = json.load(f)
    with DOSEN_PATH.open(encoding="utf-8") as f:
        dosen_data = json.load(f)

    dosen_list = dosen_data["dosen"]
    dosen_index = build_dosen_index(dosen_list)

    # Count occurrences of each raw contributor string and track associated creators
    contrib_counts: Counter[str] = Counter()
    contrib_creators: dict[str, list[list[str]]] = {}
    for thesis in theses:
        creators = thesis.get("creators", [])
        for c in thesis.get("contributors", []):
            contrib_counts[c] += 1
            contrib_creators.setdefault(c, []).append(creators)

    # Resolve all unique contributors
    mapping: dict[str, dict[str, Any]] = {}
    for raw_name, count in sorted(contrib_counts.items()):
        res = resolve_contributor(raw_name, dosen_index)
        res["thesis_count"] = count
        if res["is_external"] and any(
            matches_thesis_creator(raw_name, creators)
            for creators in contrib_creators[raw_name]
        ):
            res["match_type"] = "author"
            res["is_external"] = False
            res["is_supervisor"] = False
        else:
            res["is_supervisor"] = True
        mapping[raw_name] = res

    # Remove external supervisors from the verified mapping table
    mapping_list = sorted(
        (m for m in mapping.values() if not m["is_external"]),
        key=lambda x: (not x["is_supervisor"], -x["score"], x["raw_name"]),
    )
    with MAPPING_OUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(mapping_list, f, indent=2, ensure_ascii=False)

    # Resolve theses and authors (creators) with lab_affiliation from first lecturer contributor
    authors_by_name: dict[str, dict[str, Any]] = {}
    resolved_theses: list[dict[str, Any]] = []
    dropped_theses = 0

    for thesis in theses:
        resolved_contribs = []
        first_lecturer: dict[str, Any] | None = None

        for raw_c in thesis.get("contributors", []):
            m = mapping[raw_c]
            # Exclude student authors and external supervisors
            if not m["is_supervisor"] or m["is_external"]:
                continue
            resolved_contribs.append({
                "raw_name": raw_c,
                "matched_dosen": m["matched_dosen"],
                "lab_affiliation": m["lab_affiliation"],
            })
            if first_lecturer is None:
                first_lecturer = m

        # Drop theses that have 0 matched department lecturers left
        if not resolved_contribs or first_lecturer is None:
            dropped_theses += 1
            continue

        lab_aff = first_lecturer["lab_affiliation"]
        first_dosen = first_lecturer["matched_dosen"]

        thesis_authors = []
        for raw_author in thesis.get("creators", []):
            author_name = " ".join(raw_author.split())
            thesis_authors.append(author_name)
            if author_name not in authors_by_name:
                authors_by_name[author_name] = {
                    "name": author_name,
                    "lab_affiliation": lab_aff,
                    "tracked_from_lecturer": first_dosen,
                    "thesis_uris": [thesis["uri"]],
                }
            else:
                authors_by_name[author_name]["thesis_uris"].append(thesis["uri"])
                if authors_by_name[author_name]["lab_affiliation"] is None and lab_aff is not None:
                    authors_by_name[author_name]["lab_affiliation"] = lab_aff
                    authors_by_name[author_name]["tracked_from_lecturer"] = first_dosen

        resolved_theses.append({
            "uri": thesis["uri"],
            "title": thesis["title"],
            "abstract": thesis["abstract"],
            "keywords": thesis.get("keywords", []),
            "authors": thesis_authors,
            "lab_affiliation": lab_aff,
            "contributors": resolved_contribs,
        })

    resolved_payload = {
        "stats": {
            "total_theses": len(resolved_theses),
            "dropped_theses_no_matched_lecturer": dropped_theses,
            "matched_lecturer_contributors": sum(1 for m in mapping.values() if m["is_supervisor"] and not m["is_external"]),
            "removed_external_supervisors": sum(1 for m in mapping.values() if m["is_supervisor"] and m["is_external"]),
            "author_moved_from_contributors": sum(1 for m in mapping.values() if not m["is_supervisor"]),
            "total_authors": len(authors_by_name),
            "authors_with_lab": sum(1 for a in authors_by_name.values() if a["lab_affiliation"] is not None),
            "authors_without_lab": sum(1 for a in authors_by_name.values() if a["lab_affiliation"] is None),
        },
        "authors": list(authors_by_name.values()),
        "theses": resolved_theses,
    }
    with RESOLVED_OUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(resolved_payload, f, indent=2, ensure_ascii=False)

    print("Stats:", json.dumps(resolved_payload["stats"], indent=2))


if __name__ == "__main__":
    main()
