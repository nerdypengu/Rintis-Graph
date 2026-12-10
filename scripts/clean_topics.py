"""Remove malformed/citation-fragment Topic nodes from Neo4j."""

from __future__ import annotations

import re
import sys
from pathlib import Path

from neo4j import GraphDatabase

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from config import NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER


def is_noisy_topic(name: str) -> bool:
    """Return True for citation fragments, URLs, numeric ranges, and single-char junk."""
    s = name.strip()
    if len(s) <= 1:
        return True
    if s[0] in "&=-+.,([":
        return True
    if re.fullmatch(r"[\d\W–—-]+", s):
        return True
    if re.match(r"^\d+\s*\(\d+\)$", s):
        return True
    if "http://" in s or "https://" in s:
        return True
    if re.search(r"\b\w+\.\s*\(\d{4}\)\.", s):
        return True
    return False


def main() -> None:
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    with driver.session() as session:
        all_topics = [
            r["name"]
            for r in session.run("MATCH (tp:Topic) RETURN tp.normalized_name AS name")
        ]
        noisy = [t for t in all_topics if is_noisy_topic(t)]
        if noisy:
            session.run(
                "UNWIND $names AS n MATCH (tp:Topic {normalized_name: n}) DETACH DELETE tp",
                names=noisy,
            )
        remaining = session.run("MATCH (tp:Topic) RETURN count(tp) AS c").single()["c"]
    driver.close()
    print(f"Removed {len(noisy)} noisy Topic nodes. Remaining topics: {remaining}")


if __name__ == "__main__":
    main()
