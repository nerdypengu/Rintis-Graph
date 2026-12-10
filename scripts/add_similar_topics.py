"""Connect semantically close Topic nodes in Neo4j using cached Qwen3 embeddings."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from neo4j import GraphDatabase

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from config import (
    EMBEDDINGS_CACHE_PATH,
    EMBEDDINGS_INDEX_PATH,
    NEO4J_PASSWORD,
    NEO4J_URI,
    NEO4J_USER,
)

SIM_THRESHOLD = 0.82
TOP_K_NEIGHBORS = 5


def main() -> None:
    with EMBEDDINGS_INDEX_PATH.open(encoding="utf-8") as f:
        keys = json.load(f)["keys"]
    vectors = np.load(EMBEDDINGS_CACHE_PATH)["vectors"]

    topic_indices = [i for i, k in enumerate(keys) if k.startswith("topic::")]
    topic_names = [keys[i][len("topic::") :] for i in topic_indices]
    mat = vectors[topic_indices].astype(np.float32)
    mat = mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)

    sim_matrix = mat @ mat.T
    np.fill_diagonal(sim_matrix, -1.0)

    edges: dict[tuple[str, str], float] = {}
    for i, name_a in enumerate(topic_names):
        row = sim_matrix[i]
        top_idx = np.argpartition(-row, TOP_K_NEIGHBORS)[:TOP_K_NEIGHBORS]
        for j in top_idx:
            score = float(row[j])
            if score < SIM_THRESHOLD:
                continue
            name_b = topic_names[j]
            pair = (name_a, name_b) if name_a < name_b else (name_b, name_a)
            if pair not in edges or score > edges[pair]:
                edges[pair] = score

    edge_rows = [
        {"a": a, "b": b, "score": round(score, 4)}
        for (a, b), score in edges.items()
    ]
    print(f"Prepared {len(edge_rows)} SIMILAR_TOPIC edges (threshold={SIM_THRESHOLD}, top_k={TOP_K_NEIGHBORS}).")

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    with driver.session() as session:
        session.run("MATCH ()-[r:SIMILAR_TOPIC]-() DELETE r")
        batch_size = 500
        for start in range(0, len(edge_rows), batch_size):
            batch = edge_rows[start : start + batch_size]
            session.run(
                """
                UNWIND $rows AS row
                MATCH (a:Topic {normalized_name: row.a}), (b:Topic {normalized_name: row.b})
                MERGE (a)-[r:SIMILAR_TOPIC]->(b)
                SET r.score = row.score
                """,
                rows=batch,
            )
    driver.close()
    print("SIMILAR_TOPIC edges written to Neo4j.")


if __name__ == "__main__":
    main()
