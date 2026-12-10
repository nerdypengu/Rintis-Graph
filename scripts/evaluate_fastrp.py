"""Evaluate FastRP embeddings on held-out supervision link prediction (AUC-ROC, PR-AUC, Hit@K, MRR).

Runs on temporary in-memory GDS projections so the live `fastrp_embedding` property in Neo4j is untouched.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np
from graphdatascience import GraphDataScience
from neo4j import GraphDatabase

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from config import FASTRP_DIM, NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER, PCA_DIM, ROOT_DIR

EVAL_GRAPH = "rintis-kg-eval"
CSV_OUT_PATH = ROOT_DIR / "fastrp_evaluation_results.csv"


def roc_auc_numpy(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact ROC-AUC using rank statistics (Mann-Whitney U)."""
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    # Broadcast comparison: +1 if pos > neg, +0.5 if tie
    diff = pos[:, None] - neg[None, :]
    wins = (diff > 0).sum() + 0.5 * (diff == 0).sum()
    return float(wins / (len(pos) * len(neg)))


def average_precision_numpy(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute PR-AUC / Average Precision."""
    order = np.argsort(-y_score, kind="mergesort")
    sorted_labels = y_true[order]
    tp = np.cumsum(sorted_labels)
    ranks = np.arange(1, len(sorted_labels) + 1)
    precisions = tp / ranks
    total_pos = int(y_true.sum())
    if total_pos == 0:
        return 0.0
    return float((precisions * sorted_labels).sum() / total_pos)


def cosine_sim_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity between rows of A (N, D) and B (M, D)."""
    a_norm = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b_norm = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    return a_norm @ b_norm.T


def main() -> None:
    rng = np.random.default_rng(42)
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    gds = GraphDataScience(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    with driver.session() as session:
        theses = [r["uri"] for r in session.run("MATCH (t:Thesis) RETURN t.uri AS uri")]
        lecturers = [r["name"] for r in session.run("MATCH (d:Lecturer) RETURN d.name AS name")]
        supervised_edges = [
            (r["lecturer"], r["uri"])
            for r in session.run(
                "MATCH (d:Lecturer)-[:SUPERVISED]->(t:Thesis) RETURN d.name AS lecturer, t.uri AS uri"
            )
        ]

    # Hold out 20% of theses completely from SUPERVISED edges (cold-start thesis evaluation)
    theses_arr = np.array(theses)
    rng.shuffle(theses_arr)
    split_idx = int(0.8 * len(theses_arr))
    test_theses = set(theses_arr[split_idx:].tolist())

    train_sup = [(d, u) for d, u in supervised_edges if u not in test_theses]
    test_sup_by_thesis: dict[str, set[str]] = {}
    for d, u in supervised_edges:
        if u in test_theses:
            test_sup_by_thesis.setdefault(u, set()).add(d)

    # Mark train SUPERVISED edges temporarily? Better: use Cypher projection with filtered SUPERVISED!
    if gds.graph.exists(EVAL_GRAPH):
        gds.graph.drop(gds.graph.get(EVAL_GRAPH))

    # Project undirected graph excluding SUPERVISED edges of test_theses
    test_thesis_list = list(test_theses)
    project_res = gds.run_cypher(
        """
        MATCH (n)
        WHERE n:Lab OR n:Lecturer OR n:Thesis OR n:Topic
        OPTIONAL MATCH (n)-[r:AFFILIATED_WITH|EXPERT_IN|HAS_TOPIC]-(m)
        WHERE m:Lab OR m:Lecturer OR m:Thesis OR m:Topic
        WITH gds.graph.project(
            $graph_name,
            n,
            m,
            {
                sourceNodeLabels: labels(n),
                targetNodeLabels: labels(m),
                relationshipType: CASE WHEN r IS NULL THEN null ELSE type(r) END
            },
            {undirectedRelationshipTypes: ['*']}
        ) AS g
        RETURN g.graphName AS graphName, g.nodeCount AS nodeCount, g.relationshipCount AS relationshipCount
        """,
        {"graph_name": EVAL_GRAPH},
    )
    # Wait: the above didn't include train SUPERVISED edges yet. Let's use clean Cypher projection over all allowed edges!
    gds.graph.drop(gds.graph.get(EVAL_GRAPH))

    project_res = gds.run_cypher(
        """
        CALL () {
            MATCH (d:Lecturer)-[r:AFFILIATED_WITH]->(l:Lab)
            RETURN d AS source, l AS target, 'AFFILIATED_WITH' AS relType, coalesce(r.weight, 0.3) AS weight
            UNION ALL
            MATCH (d:Lecturer)-[r:EXPERT_IN]->(tp:Topic)
            RETURN d AS source, tp AS target, 'EXPERT_IN' AS relType, coalesce(r.weight, 1.3) AS weight
            UNION ALL
            MATCH (d:Lecturer)-[r:OFFERS_RESEARCH]->(o:OfferedTitle)
            RETURN d AS source, o AS target, 'OFFERS_RESEARCH' AS relType, coalesce(r.weight, 1.5) AS weight
            UNION ALL
            MATCH (o:OfferedTitle)-[r:HAS_TOPIC]->(tp:Topic)
            RETURN o AS source, tp AS target, 'HAS_TOPIC' AS relType, coalesce(r.weight, 1.0) AS weight
            UNION ALL
            MATCH (t:Thesis)-[r:HAS_TOPIC]->(tp:Topic)
            RETURN t AS source, tp AS target, 'HAS_TOPIC' AS relType, coalesce(r.weight, 1.0) AS weight
            UNION ALL
            MATCH (tp1:Topic)-[r:SIMILAR_TOPIC]->(tp2:Topic)
            RETURN tp1 AS source, tp2 AS target, 'SIMILAR_TOPIC' AS relType, coalesce(r.weight, 0.85) AS weight
            UNION ALL
            MATCH (t1:Thesis)-[r:SIMILAR_THESIS]->(t2:Thesis)
            RETURN t1 AS source, t2 AS target, 'SIMILAR_THESIS' AS relType, coalesce(r.weight, 0.75) AS weight
            UNION ALL
            MATCH (d:Lecturer)-[r:SUPERVISED]->(t:Thesis)
            WHERE NOT t.uri IN $test_theses
            RETURN d AS source, t AS target, 'SUPERVISED' AS relType, coalesce(r.weight, 1.5) AS weight
        }
        WITH gds.graph.project(
            $graph_name,
            source,
            target,
            {
                sourceNodeLabels: labels(source),
                targetNodeLabels: labels(target),
                sourceNodeProperties: {text_pca: source.text_pca},
                targetNodeProperties: {text_pca: target.text_pca},
                relationshipType: relType,
                relationshipProperties: {weight: weight}
            },
            {undirectedRelationshipTypes: ['AFFILIATED_WITH', 'EXPERT_IN', 'OFFERS_RESEARCH', 'HAS_TOPIC', 'SIMILAR_TOPIC', 'SIMILAR_THESIS', 'SUPERVISED']}
        ) AS g
        RETURN g.graphName AS graphName, g.nodeCount AS nodeCount, g.relationshipCount AS relationshipCount
        """,
        {"graph_name": EVAL_GRAPH, "test_theses": test_thesis_list},
    ).iloc[0]

    G = gds.graph.get(EVAL_GRAPH)
    emb_df = gds.fast_rp.stream(
        G,
        embedding_dimension=FASTRP_DIM,
        feature_properties=["text_pca"],
        property_ratio=0.7,
        relationship_weight_property="weight",
        iteration_weights=[0.0, 1.0, 0.7, 0.3],
        normalization_strength=-0.5,
        random_seed=42,
    )
    G.drop()

    # Map neo4j nodeId -> identifier (Lecturer.name or Thesis.uri)
    node_ids = emb_df["nodeId"].tolist()
    with driver.session() as session:
        id_map_rows = session.run(
            """
            UNWIND $ids AS nid
            MATCH (n) WHERE id(n) = nid
            RETURN nid, labels(n) AS labels, coalesce(n.name, n.uri) AS key
            """,
            ids=node_ids,
        )
        id_to_info = {r["nid"]: (r["labels"], r["key"]) for r in id_map_rows}

    lec_vecs: dict[str, np.ndarray] = {}
    thesis_vecs: dict[str, np.ndarray] = {}
    for _, row in emb_df.iterrows():
        labels, key = id_to_info[int(row["nodeId"])]
        vec = np.asarray(row["embedding"], dtype=np.float32)
        if "Lecturer" in labels:
            lec_vecs[key] = vec
        elif "Thesis" in labels:
            thesis_vecs[key] = vec

    lec_names = sorted(lec_vecs.keys())
    lec_mat = np.stack([lec_vecs[n] for n in lec_names], axis=0)

    eval_uris = [u for u in test_theses if u in thesis_vecs and u in test_sup_by_thesis]
    thesis_mat = np.stack([thesis_vecs[u] for u in eval_uris], axis=0)

    sim_mat = cosine_sim_matrix(thesis_mat, lec_mat)  # (N_test_theses, N_lecturers)

    all_labels: list[int] = []
    all_scores: list[float] = []
    hits_at_1 = 0
    hits_at_3 = 0
    hits_at_5 = 0
    mrr_sum = 0.0

    for i, uri in enumerate(eval_uris):
        true_lecs = test_sup_by_thesis[uri]
        scores = sim_mat[i]
        for j, lname in enumerate(lec_names):
            all_labels.append(1 if lname in true_lecs else 0)
            all_scores.append(float(scores[j]))

        ranked_indices = np.argsort(-scores)
        ranked_lecs = [lec_names[idx] for idx in ranked_indices]
        if ranked_lecs[0] in true_lecs:
            hits_at_1 += 1
        if any(l in true_lecs for l in ranked_lecs[:3]):
            hits_at_3 += 1
        if any(l in true_lecs for l in ranked_lecs[:5]):
            hits_at_5 += 1
        for rank, l in enumerate(ranked_lecs, start=1):
            if l in true_lecs:
                mrr_sum += 1.0 / rank
                break

    y_true = np.asarray(all_labels, dtype=np.int32)
    y_score = np.asarray(all_scores, dtype=np.float64)

    n_eval = len(eval_uris)
    auc_roc = roc_auc_numpy(y_true, y_score)
    pr_auc = average_precision_numpy(y_true, y_score)

    print("=== FastRP Link Prediction Evaluation (20% Held-Out Theses) ===")
    print(f"Train graph: nodes={project_res['nodeCount']}, rels={project_res['relationshipCount']}, dim={FASTRP_DIM}")
    print(f"Held-out theses evaluated: {n_eval} (candidates per thesis: {len(lec_names)} lecturers)")
    print(f"AUC-ROC: {auc_roc:.4f}")
    print(f"PR-AUC:  {pr_auc:.4f}")
    print(f"Hit@1:   {hits_at_1 / n_eval:.4f} ({hits_at_1}/{n_eval})")
    print(f"Hit@3:   {hits_at_3 / n_eval:.4f} ({hits_at_3}/{n_eval})")
    print(f"Hit@5:   {hits_at_5 / n_eval:.4f} ({hits_at_5}/{n_eval})")
    print(f"MRR:     {mrr_sum / n_eval:.4f}")

    row = {
        "pca_dim": PCA_DIM,
        "fastrp_dim": FASTRP_DIM,
        "property_ratio": 0.7,
        "iteration_weights": "[0.0, 1.0, 0.7, 0.3]",
        "train_nodes": int(project_res["nodeCount"]),
        "train_rels": int(project_res["relationshipCount"]),
        "held_out_theses": n_eval,
        "candidate_lecturers": len(lec_names),
        "auc_roc": round(auc_roc, 4),
        "pr_auc": round(pr_auc, 4),
        "hit_at_1": round(hits_at_1 / n_eval, 4),
        "hit_at_1_count": f"{hits_at_1}/{n_eval}",
        "hit_at_3": round(hits_at_3 / n_eval, 4),
        "hit_at_3_count": f"{hits_at_3}/{n_eval}",
        "hit_at_5": round(hits_at_5 / n_eval, 4),
        "hit_at_5_count": f"{hits_at_5}/{n_eval}",
        "mrr": round(mrr_sum / n_eval, 4),
    }
    with CSV_OUT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)
    print(f"Saved evaluation CSV to {CSV_OUT_PATH}")

    gds.close()
    driver.close()


if __name__ == "__main__":
    main()
