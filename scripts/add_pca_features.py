"""Compress cached 2560-dim Qwen3 embeddings to 64-dim PCA vectors and write `text_pca` to Neo4j."""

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
    EMBED_DIM,
    NEO4J_PASSWORD,
    NEO4J_URI,
    NEO4J_USER,
    PCA_DIM,
)


def main() -> None:
    with EMBEDDINGS_INDEX_PATH.open(encoding="utf-8") as f:
        keys = json.load(f)["keys"]
    vectors = np.load(EMBEDDINGS_CACHE_PATH)["vectors"].astype(np.float32)

    # Center and compute top-64 PCA components via SVD
    mean = vectors.mean(axis=0, keepdims=True)
    centered = vectors - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    pca_mat = centered @ vt[:PCA_DIM].T
    pca_mat = pca_mat / np.maximum(np.linalg.norm(pca_mat, axis=1, keepdims=True), 1e-12)

    lab_rows = []
    topic_rows = []
    thesis_rows = []
    offered_rows = []
    for k, vec in zip(keys, pca_mat):
        vec_list = vec.tolist()
        if k.startswith("lab::"):
            lab_rows.append({"name": k[len("lab::") :], "vec": vec_list})
        elif k.startswith("topic::"):
            topic_rows.append({"name": k[len("topic::") :], "vec": vec_list})
        elif k.startswith("thesis::"):
            thesis_rows.append({"uri": k[len("thesis::") :], "vec": vec_list})
        elif k.startswith("offered::offered::"):
            offered_rows.append({"id": k[len("offered::") :], "vec": vec_list})

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    with driver.session() as session:
        session.run(
            f"CREATE VECTOR INDEX offered_title_embedding_idx IF NOT EXISTS "
            f"FOR (o:OfferedTitle) ON (o.text_embedding) "
            f"OPTIONS {{indexConfig: {{`vector.dimensions`: {EMBED_DIM}, `vector.similarity_function`: 'cosine'}}}}"
        )
        session.run(
            "UNWIND $rows AS r MATCH (l:Lab {name: r.name}) SET l.text_pca = r.vec",
            rows=lab_rows,
        )
        # Lecturers get zero vector so FastRP learns their representation from graph neighbors
        session.run(
            "MATCH (d:Lecturer) SET d.text_pca = $zeros",
            zeros=[0.0] * PCA_DIM,
        )
        batch_size = 500
        for start in range(0, len(topic_rows), batch_size):
            session.run(
                "UNWIND $rows AS r MATCH (tp:Topic {normalized_name: r.name}) SET tp.text_pca = r.vec",
                rows=topic_rows[start : start + batch_size],
            )
        for start in range(0, len(thesis_rows), batch_size):
            session.run(
                "UNWIND $rows AS r MATCH (t:Thesis {uri: r.uri}) SET t.text_pca = r.vec",
                rows=thesis_rows[start : start + batch_size],
            )
        for start in range(0, len(offered_rows), batch_size):
            session.run(
                "UNWIND $rows AS r MATCH (o:OfferedTitle {id: r.id}) SET o.text_pca = r.vec",
                rows=offered_rows[start : start + batch_size],
            )
    driver.close()
    print(
        f"Wrote {PCA_DIM}-dim text_pca to Neo4j: "
        f"labs={len(lab_rows)}, topics={len(topic_rows)}, theses={len(thesis_rows)}, offered={len(offered_rows)}"
    )


if __name__ == "__main__":
    main()
