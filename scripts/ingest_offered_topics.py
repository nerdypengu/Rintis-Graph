"""Ingest parsed dosen_offered_topics.json into Neo4j with Qwen3 embeddings."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from neo4j import GraphDatabase

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from config import (
    DATASET_DIR,
    EMBEDDINGS_CACHE_PATH,
    EMBEDDINGS_INDEX_PATH,
    NEO4J_PASSWORD,
    NEO4J_URI,
    NEO4J_USER,
    OLLAMA_BASE_URL,
    OLLAMA_EMBED_MODEL,
)
from embed_dataset import embed_batch, normalize_topic

OFFERED_PATH = DATASET_DIR / "dosen_offered_topics.json"


def make_title_id(lecturer: str, title: str) -> str:
    """Create a deterministic ID for an OfferedTitle node."""
    digest = hashlib.sha1(f"{lecturer}::{title}".encode("utf-8")).hexdigest()[:16]
    return f"offered::{digest}"


def main() -> None:
    with OFFERED_PATH.open(encoding="utf-8") as f:
        offered_data = json.load(f)

    # Load existing embeddings cache so we can append new topics/titles
    npz = np.load(EMBEDDINGS_CACHE_PATH)
    with EMBEDDINGS_INDEX_PATH.open(encoding="utf-8") as f:
        old_keys = json.load(f)["keys"]
    old_vecs = npz["vectors"]
    cached_vectors: dict[str, np.ndarray] = {
        k: old_vecs[i] for i, k in enumerate(old_keys)
    }

    items_to_embed: list[tuple[str, str]] = []
    topic_display_map: dict[str, str] = {}
    offered_rows: list[dict[str, Any]] = []
    expert_rows: list[dict[str, str]] = []

    for lec_entry in offered_data["by_lecturer"]:
        lec_name = lec_entry["name"]
        for raw_topic in lec_entry["offered_topics"]:
            norm = normalize_topic(raw_topic)
            if not norm:
                continue
            topic_display_map.setdefault(norm, " ".join(raw_topic.split()))
            key = f"topic::{norm}"
            if key not in cached_vectors:
                items_to_embed.append((key, topic_display_map[norm]))
            expert_rows.append({
                "lecturer": lec_name,
                "normalized_name": norm,
            })

        for item in lec_entry["offered_titles"]:
            oid = make_title_id(lec_name, item["title"])
            okey = f"offered::{oid}"
            norm_topic = normalize_topic(item["topic"]) if item["topic"] else ""
            if okey not in cached_vectors:
                text = f"Topic: {item['topic']}\nTitle: {item['title']}\nNote: {item['note']}"
                items_to_embed.append((okey, text))
            offered_rows.append({
                "id": oid,
                "key": okey,
                "lecturer": lec_name,
                "lab_affiliation": lec_entry["lab_affiliation"],
                "topic": item["topic"],
                "topic_norm": norm_topic,
                "title": item["title"],
                "note": item["note"],
                "ta_pkm": item["ta_pkm"],
                "tesis": item["tesis"],
                "disertasi": item["disertasi"],
            })

    # Deduplicate items_to_embed by key
    dedup_embed: dict[str, str] = dict(items_to_embed)
    embed_list = list(dedup_embed.items())
    print(f"New items to embed via Ollama: {len(embed_list)}")

    if embed_list:
        batch_size = 16
        with httpx.Client() as client:
            for start in range(0, len(embed_list), batch_size):
                batch = embed_list[start : start + batch_size]
                keys = [k for k, _ in batch]
                texts = [t for _, t in batch]
                vecs = embed_batch(client, texts)
                for k, v in zip(keys, vecs):
                    cached_vectors[k] = np.asarray(v, dtype=np.float32)

        ordered_keys = list(cached_vectors.keys())
        matrix = np.stack([cached_vectors[k] for k in ordered_keys], axis=0)
        np.savez_compressed(EMBEDDINGS_CACHE_PATH, vectors=matrix)
        with EMBEDDINGS_INDEX_PATH.open("w", encoding="utf-8") as f:
            json.dump({"model": OLLAMA_EMBED_MODEL, "keys": ordered_keys}, f)
        print(f"Updated embeddings cache: total={len(ordered_keys)}")

    # Prepare Neo4j payload
    topic_rows = [
        {
            "normalized_name": norm,
            "name": display,
            "text_embedding": cached_vectors[f"topic::{norm}"].tolist(),
        }
        for norm, display in topic_display_map.items()
    ]
    for r in offered_rows:
        r["text_embedding"] = cached_vectors[r["key"]].tolist()

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    with driver.session() as session:
        session.run(
            "CREATE CONSTRAINT offered_id_unique IF NOT EXISTS FOR (o:OfferedTitle) REQUIRE o.id IS UNIQUE"
        )
        session.run(
            """
            UNWIND $rows AS row
            MERGE (tp:Topic {normalized_name: row.normalized_name})
            ON CREATE SET tp.name = row.name, tp.text_embedding = row.text_embedding
            """,
            rows=topic_rows,
        )
        session.run(
            """
            UNWIND $rows AS row
            MATCH (d:Lecturer {name: row.lecturer}), (tp:Topic {normalized_name: row.normalized_name})
            MERGE (d)-[r:EXPERT_IN]->(tp)
            ON CREATE SET r.source = 'offered_pdf'
            SET d.has_explicit_topics = true
            """,
            rows=expert_rows,
        )
        session.run(
            """
            UNWIND $rows AS row
            MERGE (o:OfferedTitle {id: row.id})
            SET o.title = row.title,
                o.topic = row.topic,
                o.note = row.note,
                o.ta_pkm = row.ta_pkm,
                o.tesis = row.tesis,
                o.disertasi = row.disertasi,
                o.lab_affiliation = row.lab_affiliation,
                o.text_embedding = row.text_embedding
            WITH o, row
            MATCH (d:Lecturer {name: row.lecturer})
            MERGE (d)-[:OFFERS_RESEARCH]->(o)
            WITH o, row
            WHERE row.topic_norm <> ''
            MATCH (tp:Topic {normalized_name: row.topic_norm})
            MERGE (o)-[:HAS_TOPIC]->(tp)
            """,
            rows=offered_rows,
        )
        res = session.run(
            """
            MATCH (d:Lecturer)
            WHERE EXISTS { (d)-[:EXPERT_IN]->(:Topic) }
            RETURN count(d) AS lecturers_with_topics
            """
        ).single()
        print(
            f"Ingested {len(offered_rows)} OfferedTitle nodes and {len(expert_rows)} EXPERT_IN links. "
            f"Lecturers with topics now: {res['lecturers_with_topics']}/40"
        )
    driver.close()


if __name__ == "__main__":
    main()
