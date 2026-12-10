"""Ingest labs, lecturers, authors, theses, topics, and text embeddings into Neo4j."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from neo4j import GraphDatabase

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from config import (
    DOSEN_PATH,
    EMBEDDINGS_CACHE_PATH,
    EMBEDDINGS_INDEX_PATH,
    EMBED_DIM,
    NEO4J_PASSWORD,
    NEO4J_URI,
    NEO4J_USER,
    RESOLVED_DATASET_PATH,
)
from embed_dataset import normalize_topic


def load_embeddings() -> dict[str, list[float]]:
    """Load cached embeddings into a dict of key -> float list."""
    npz = np.load(EMBEDDINGS_CACHE_PATH)
    with EMBEDDINGS_INDEX_PATH.open(encoding="utf-8") as f:
        keys = json.load(f)["keys"]
    vectors = npz["vectors"]
    return {k: vectors[i].tolist() for i, k in enumerate(keys)}


def setup_schema(session: Any) -> None:
    """Create uniqueness constraints, property indexes, and vector indexes."""
    statements = [
        "CREATE CONSTRAINT lab_name_unique IF NOT EXISTS FOR (l:Lab) REQUIRE l.name IS UNIQUE",
        "CREATE CONSTRAINT lecturer_name_unique IF NOT EXISTS FOR (d:Lecturer) REQUIRE d.name IS UNIQUE",
        "CREATE CONSTRAINT author_name_unique IF NOT EXISTS FOR (a:Author) REQUIRE a.name IS UNIQUE",
        "CREATE CONSTRAINT thesis_uri_unique IF NOT EXISTS FOR (t:Thesis) REQUIRE t.uri IS UNIQUE",
        "CREATE CONSTRAINT topic_norm_unique IF NOT EXISTS FOR (tp:Topic) REQUIRE tp.normalized_name IS UNIQUE",
        (
            f"CREATE VECTOR INDEX thesis_embedding_idx IF NOT EXISTS "
            f"FOR (t:Thesis) ON (t.text_embedding) "
            f"OPTIONS {{indexConfig: {{`vector.dimensions`: {EMBED_DIM}, `vector.similarity_function`: 'cosine'}}}}"
        ),
        (
            f"CREATE VECTOR INDEX topic_embedding_idx IF NOT EXISTS "
            f"FOR (tp:Topic) ON (tp.text_embedding) "
            f"OPTIONS {{indexConfig: {{`vector.dimensions`: {EMBED_DIM}, `vector.similarity_function`: 'cosine'}}}}"
        ),
        (
            f"CREATE VECTOR INDEX lab_embedding_idx IF NOT EXISTS "
            f"FOR (l:Lab) ON (l.text_embedding) "
            f"OPTIONS {{indexConfig: {{`vector.dimensions`: {EMBED_DIM}, `vector.similarity_function`: 'cosine'}}}}"
        ),
    ]
    for stmt in statements:
        session.run(stmt)


def clear_graph(session: Any) -> None:
    """Remove existing nodes and relationships for a clean idempotent load."""
    session.run("MATCH (n) DETACH DELETE n")


def ingest_labs_and_lecturers(
    session: Any,
    dosen_data: dict[str, Any],
    embeddings: dict[str, list[float]],
) -> None:
    """Load Lab and Lecturer nodes plus AFFILIATED_WITH and EXPERT_IN edges."""
    lab_rows = [
        {
            "name": lab["lab_name"],
            "focus": lab["lab_focus"],
            "text_embedding": embeddings[f"lab::{lab['lab_name']}"],
        }
        for lab in dosen_data["labs"]
    ]
    session.run(
        """
        UNWIND $rows AS row
        MERGE (l:Lab {name: row.name})
        SET l.focus = row.focus,
            l.text_embedding = row.text_embedding
        """,
        rows=lab_rows,
    )

    lecturer_rows = []
    expert_rows = []
    for d in dosen_data["dosen"]:
        lecturer_rows.append({
            "name": d["name"],
            "full_name": d["full_name"],
            "lab_affiliation": d["lab_affiliation"],
            "jabatan": d.get("jabatan", ""),
            "email": d.get("email", ""),
            "profile_url": d.get("profile_url", ""),
            "has_explicit_topics": bool(d.get("has_explicit_topics", False)),
        })
        seen_topics: set[str] = set()
        for raw_topic in d.get("research_topics", []):
            norm = normalize_topic(raw_topic)
            if not norm or norm in seen_topics:
                continue
            seen_topics.add(norm)
            expert_rows.append({
                "lecturer_name": d["name"],
                "normalized_name": norm,
                "display_name": " ".join(raw_topic.strip().split()),
                "text_embedding": embeddings[f"topic::{norm}"],
            })

    session.run(
        """
        UNWIND $rows AS row
        MERGE (d:Lecturer {name: row.name})
        SET d.full_name = row.full_name,
            d.lab_affiliation = row.lab_affiliation,
            d.jabatan = row.jabatan,
            d.email = row.email,
            d.profile_url = row.profile_url,
            d.has_explicit_topics = row.has_explicit_topics
        WITH d, row
        MATCH (l:Lab {name: row.lab_affiliation})
        MERGE (d)-[:AFFILIATED_WITH]->(l)
        """,
        rows=lecturer_rows,
    )

    session.run(
        """
        UNWIND $rows AS row
        MERGE (tp:Topic {normalized_name: row.normalized_name})
        ON CREATE SET tp.name = row.display_name, tp.text_embedding = row.text_embedding
        WITH tp, row
        MATCH (d:Lecturer {name: row.lecturer_name})
        MERGE (d)-[:EXPERT_IN]->(tp)
        """,
        rows=expert_rows,
    )


def ingest_authors(session: Any, authors: list[dict[str, Any]]) -> None:
    """Load Author nodes with lab_affiliation tracked from first lecturer contributor."""
    batch_size = 200
    for start in range(0, len(authors), batch_size):
        batch = authors[start : start + batch_size]
        session.run(
            """
            UNWIND $rows AS row
            MERGE (a:Author {name: row.name})
            SET a.lab_affiliation = row.lab_affiliation,
                a.tracked_from_lecturer = row.tracked_from_lecturer
            """,
            rows=batch,
        )


def ingest_theses(
    session: Any,
    theses: list[dict[str, Any]],
    embeddings: dict[str, list[float]],
) -> None:
    """Load Thesis nodes, Topic nodes, and SUPERVISED / AUTHORED / HAS_TOPIC edges."""
    batch_size = 100
    for start in range(0, len(theses), batch_size):
        batch = theses[start : start + batch_size]
        thesis_rows = []
        sup_rows = []
        auth_rows = []
        topic_rows = []

        for t in batch:
            thesis_rows.append({
                "uri": t["uri"],
                "title": t["title"],
                "abstract": t["abstract"],
                "keywords": t.get("keywords", []),
                "lab_affiliation": t.get("lab_affiliation"),
                "text_embedding": embeddings[f"thesis::{t['uri']}"],
            })
            for idx, c in enumerate(t.get("contributors", [])):
                sup_rows.append({
                    "uri": t["uri"],
                    "lecturer_name": c["matched_dosen"],
                    "order": idx + 1,
                })
            for a_name in t.get("authors", []):
                auth_rows.append({
                    "uri": t["uri"],
                    "author_name": a_name,
                })
            seen_kw: set[str] = set()
            for kw in t.get("keywords", []):
                norm = normalize_topic(kw)
                if not norm or norm in seen_kw:
                    continue
                seen_kw.add(norm)
                topic_rows.append({
                    "uri": t["uri"],
                    "normalized_name": norm,
                    "display_name": " ".join(kw.strip().split()),
                    "text_embedding": embeddings[f"topic::{norm}"],
                })

        session.run(
            """
            UNWIND $rows AS row
            MERGE (t:Thesis {uri: row.uri})
            SET t.title = row.title,
                t.abstract = row.abstract,
                t.keywords = row.keywords,
                t.lab_affiliation = row.lab_affiliation,
                t.text_embedding = row.text_embedding
            """,
            rows=thesis_rows,
        )
        session.run(
            """
            UNWIND $rows AS row
            MATCH (d:Lecturer {name: row.lecturer_name}), (t:Thesis {uri: row.uri})
            MERGE (d)-[r:SUPERVISED]->(t)
            SET r.supervisor_order = row.order
            """,
            rows=sup_rows,
        )
        session.run(
            """
            UNWIND $rows AS row
            MATCH (a:Author {name: row.author_name}), (t:Thesis {uri: row.uri})
            MERGE (a)-[:AUTHORED]->(t)
            """,
            rows=auth_rows,
        )
        session.run(
            """
            UNWIND $rows AS row
            MERGE (tp:Topic {normalized_name: row.normalized_name})
            ON CREATE SET tp.name = row.display_name, tp.text_embedding = row.text_embedding
            WITH tp, row
            MATCH (t:Thesis {uri: row.uri})
            MERGE (t)-[:HAS_TOPIC]->(tp)
            """,
            rows=topic_rows,
        )


def main() -> None:
    with DOSEN_PATH.open(encoding="utf-8") as f:
        dosen_data = json.load(f)
    with RESOLVED_DATASET_PATH.open(encoding="utf-8") as f:
        resolved_data = json.load(f)

    embeddings = load_embeddings()
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    with driver.session() as session:
        print("Clearing existing graph and creating schema/indexes...")
        clear_graph(session)
        setup_schema(session)
        print("Ingesting labs and lecturers...")
        ingest_labs_and_lecturers(session, dosen_data, embeddings)
        print("Ingesting authors...")
        ingest_authors(session, resolved_data["authors"])
        print("Ingesting theses, topics, and relationships...")
        ingest_theses(session, resolved_data["theses"], embeddings)

        counts = session.run(
            """
            CALL { MATCH (n:Lab) RETURN count(n) AS labs }
            CALL { MATCH (n:Lecturer) RETURN count(n) AS lecturers }
            CALL { MATCH (n:Author) RETURN count(n) AS authors }
            CALL { MATCH (n:Thesis) RETURN count(n) AS theses }
            CALL { MATCH (n:Topic) RETURN count(n) AS topics }
            RETURN labs, lecturers, authors, theses, topics
            """
        ).single()
        print("Graph loaded:", dict(counts))

    driver.close()


if __name__ == "__main__":
    main()
