"""Backfill `year` and `date` properties onto Neo4j Thesis nodes from raw ITS Repository export."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from neo4j import GraphDatabase

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import DATASET_DIR, NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER

RAW_PATH = DATASET_DIR / "Raw" / "export_ITSRepository_JSON.json"


def main() -> None:
    with RAW_PATH.open(encoding="utf-8") as f:
        raw_items = json.load(f)

    rows = []
    year_counts: Counter[int] = Counter()
    for item in raw_items:
        uri = item.get("uri")
        raw_date = str(item.get("date", "")).strip()
        if not uri or len(raw_date) < 4 or not raw_date[:4].isdigit():
            continue
        yr = int(raw_date[:4])
        rows.append({"uri": uri, "year": yr, "date": raw_date})
        year_counts[yr] += 1

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    with driver.session() as session:
        session.run(
            """
            UNWIND $rows AS row
            MATCH (t:Thesis {uri: row.uri})
            SET t.year = row.year,
                t.date = row.date
            """,
            rows=rows,
        )
        res = session.run(
            """
            MATCH (t:Thesis)
            RETURN count(t) AS total,
                   count(t.year) AS with_year,
                   sum(CASE WHEN t.year <= 2024 THEN 1 ELSE 0 END) AS train_le_2024,
                   sum(CASE WHEN t.year >= 2025 THEN 1 ELSE 0 END) AS test_ge_2025
            """
        ).single()
        print("Backfill stats:", dict(res))
    driver.close()


if __name__ == "__main__":
    main()
