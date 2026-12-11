"""Temporal backtest for Research Gap / Structural-Hole Detection.

Splits the knowledge graph temporally:
- Train graph: Thesis nodes with year <= 2024 (plus Lab, Lecturer, Topic, OfferedTitle)
- Future test:   Thesis nodes with year >= 2025

Evaluates how accurately each method ranks zero-co-occurrence active topic pairs (tp_a, tp_b)
from <= 2024 that actually co-occur on a thesis in 2025-2026.

Exports:
- gap_evaluation_results.csv  (comparison table across all baselines)
- gap_top_predictions.csv     (top 30 predicted gaps and whether they materialized in >= 2025)
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from graphdatascience import GraphDataScience
from neo4j import GraphDatabase

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import (
    EMBEDDINGS_CACHE_PATH,
    EMBEDDINGS_INDEX_PATH,
    FASTRP_DIM,
    NEO4J_PASSWORD,
    NEO4J_URI,
    NEO4J_USER,
    PCA_DIM,
    ROOT_DIR,
)

TRAIN_CUTOFF_YEAR = 2024
MIN_TRAIN_SUPPORT = 2
SYNONYM_SIM_THRESHOLD = 0.70
GAP_GRAPH = "rintis-gap-eval"
GAP_RESULTS_CSV = ROOT_DIR / "gap_evaluation_results.csv"
GAP_TOP_PRED_CSV = ROOT_DIR / "gap_top_predictions.csv"


def roc_auc_fast(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact ROC-AUC in O(N log N) via ranks (handles 128k+ candidate pairs fast)."""
    order = np.argsort(y_score, kind="mergesort")
    sorted_y = y_true[order]
    n_pos = int(sorted_y.sum())
    n_neg = len(sorted_y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0
    ranks = np.arange(1, len(sorted_y) + 1, dtype=np.float64)
    # Average ranks for exact ties
    sorted_s = y_score[order]
    i = 0
    n = len(sorted_s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        if j - i > 1:
            ranks[i:j] = ranks[i:j].mean()
        i = j
    pos_rank_sum = ranks[sorted_y == 1].sum()
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute PR-AUC / Average Precision."""
    order = np.argsort(-y_score, kind="mergesort")
    sorted_y = y_true[order]
    total_pos = int(sorted_y.sum())
    if total_pos == 0:
        return 0.0
    tp = np.cumsum(sorted_y)
    precisions = tp / np.arange(1, len(sorted_y) + 1)
    return float((precisions * sorted_y).sum() / total_pos)


def cosine_sim_matrix(mat: np.ndarray) -> np.ndarray:
    """Symmetric pairwise cosine similarity matrix for rows of mat."""
    norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)
    normed = mat / norms
    return normed @ normed.T


def zscore_vec(arr: np.ndarray) -> np.ndarray:
    """Z-score normalize a 1D array."""
    std = float(arr.std())
    if std < 1e-12:
        return np.zeros_like(arr)
    return (arr - float(arr.mean())) / std


def run_temporal_fastrp(
    gds: GraphDataScience,
    driver: Any,
    active_norms: list[str],
    use_text_features: bool,
    prop_ratio: float,
) -> np.ndarray:
    """Run FastRP strictly on the year <= TRAIN_CUTOFF_YEAR subgraph (zero future leakage)."""
    if gds.graph.exists(GAP_GRAPH):
        gds.graph.drop(gds.graph.get(GAP_GRAPH))

    node_props = (
        "sourceNodeProperties: {text_pca: source.text_pca}, targetNodeProperties: {text_pca: target.text_pca},"
        if use_text_features
        else ""
    )

    gds.run_cypher(
        f"""
        CALL () {{
            MATCH (d:Lecturer)-[r:AFFILIATED_WITH]->(l:Lab)
            RETURN d AS source, l AS target, 'AFFILIATED_WITH' AS relType, coalesce(r.weight, 0.3) AS weight
            UNION ALL
            MATCH (d:Lecturer)-[r:EXPERT_IN]->(tp:Topic)
            RETURN d AS source, tp AS target, 'EXPERT_IN' AS relType, coalesce(r.weight, 2.5) AS weight
            UNION ALL
            MATCH (d:Lecturer)-[r:OFFERS_RESEARCH]->(o:OfferedTitle)
            RETURN d AS source, o AS target, 'OFFERS_RESEARCH' AS relType, coalesce(r.weight, 2.2) AS weight
            UNION ALL
            MATCH (o:OfferedTitle)-[r:HAS_TOPIC]->(tp:Topic)
            RETURN o AS source, tp AS target, 'HAS_TOPIC' AS relType, coalesce(r.weight, 1.0) AS weight
            UNION ALL
            MATCH (d:Lecturer)-[r:SUPERVISED]->(t:Thesis)
            WHERE t.year <= $cutoff
            RETURN d AS source, t AS target, 'SUPERVISED' AS relType, coalesce(r.weight, 1.2) AS weight
            UNION ALL
            MATCH (t:Thesis)-[r:HAS_TOPIC]->(tp:Topic)
            WHERE t.year <= $cutoff
            RETURN t AS source, tp AS target, 'HAS_TOPIC' AS relType, coalesce(r.weight, 1.0) AS weight
            UNION ALL
            MATCH (tp1:Topic)-[r:SIMILAR_TOPIC]->(tp2:Topic)
            RETURN tp1 AS source, tp2 AS target, 'SIMILAR_TOPIC' AS relType, coalesce(r.weight, 0.85) AS weight
        }}
        WITH gds.graph.project(
            $graph_name,
            source,
            target,
            {{
                sourceNodeLabels: labels(source),
                targetNodeLabels: labels(target),
                {node_props}
                relationshipType: relType,
                relationshipProperties: {{weight: weight}}
            }},
            {{undirectedRelationshipTypes: ['AFFILIATED_WITH', 'EXPERT_IN', 'OFFERS_RESEARCH', 'SUPERVISED', 'HAS_TOPIC', 'SIMILAR_TOPIC']}}
        ) AS g
        RETURN g.graphName AS graphName
        """,
        {"graph_name": GAP_GRAPH, "cutoff": TRAIN_CUTOFF_YEAR},
    )

    G = gds.graph.get(GAP_GRAPH)
    kwargs: dict[str, Any] = {
        "embedding_dimension": FASTRP_DIM,
        "relationship_weight_property": "weight",
        "iteration_weights": [0.0, 1.0, 0.7, 0.3],
        "normalization_strength": -0.5,
        "random_seed": 42,
    }
    if use_text_features:
        kwargs["feature_properties"] = ["text_pca"]
        kwargs["property_ratio"] = prop_ratio

    emb_df = gds.fast_rp.stream(G, **kwargs)
    G.drop()

    with driver.session() as session:
        id_to_norm = {
            r["nid"]: r["norm"]
            for r in session.run(
                "UNWIND $ids AS nid MATCH (tp:Topic) WHERE id(tp) = nid RETURN nid, tp.normalized_name AS norm",
                ids=emb_df["nodeId"].tolist(),
            )
        }

    topic_vecs: dict[str, np.ndarray] = {}
    for _, row in emb_df.iterrows():
        nid = int(row["nodeId"])
        if nid in id_to_norm:
            topic_vecs[id_to_norm[nid]] = np.asarray(row["embedding"], dtype=np.float32)

    zeros = np.zeros(FASTRP_DIM, dtype=np.float32)
    mat = np.stack([topic_vecs.get(n, zeros) for n in active_norms], axis=0)
    return cosine_sim_matrix(mat)


def evaluate_scores(name: str, y_true: np.ndarray, y_score: np.ndarray) -> dict[str, Any]:
    """Compute ranking and classification metrics for candidate gap pairs."""
    order = np.argsort(-y_score, kind="mergesort")
    sorted_y = y_true[order]
    total_pos = int(y_true.sum())

    hits_10 = int(sorted_y[:10].sum())
    hits_25 = int(sorted_y[:25].sum())
    hits_50 = int(sorted_y[:50].sum())
    hits_100 = int(sorted_y[:100].sum())

    return {
        "method": name,
        "train_cutoff_year": TRAIN_CUTOFF_YEAR,
        "candidate_zero_pairs": len(y_true),
        "future_emerging_positives": total_pos,
        "positive_rate": round(total_pos / len(y_true), 6),
        "auc_roc": round(roc_auc_fast(y_true, y_score), 4),
        "pr_auc": round(average_precision(y_true, y_score), 4),
        "precision_at_10": round(hits_10 / 10, 4),
        "precision_at_25": round(hits_25 / 25, 4),
        "precision_at_50": round(hits_50 / 50, 4),
        "precision_at_100": round(hits_100 / 100, 4),
        "recall_at_50": round(hits_50 / total_pos, 4) if total_pos else 0.0,
        "recall_at_100": round(hits_100 / total_pos, 4) if total_pos else 0.0,
        "hits_at_25": hits_25,
        "hits_at_50": hits_50,
        "hits_at_100": hits_100,
    }


def main() -> None:
    rng = np.random.default_rng(42)

    with EMBEDDINGS_INDEX_PATH.open(encoding="utf-8") as f:
        keys = json.load(f)["keys"]
    raw_vecs = np.load(EMBEDDINGS_CACHE_PATH)["vectors"].astype(np.float32)
    cached_vecs = {k: raw_vecs[i] for i, k in enumerate(keys)}

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    gds = GraphDataScience(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    with driver.session() as session:
        # Active topics with >= MIN_TRAIN_SUPPORT theses up to TRAIN_CUTOFF_YEAR
        active_rows = list(
            session.run(
                """
                MATCH (t:Thesis)-[:HAS_TOPIC]->(tp:Topic)
                WHERE t.year <= $cutoff
                WITH tp, count(DISTINCT t) AS tr_count
                WHERE tr_count >= $min_sup
                RETURN tp.normalized_name AS norm, tp.name AS name, tr_count
                ORDER BY norm
                """,
                cutoff=TRAIN_CUTOFF_YEAR,
                min_sup=MIN_TRAIN_SUPPORT,
            )
        )
        active_norms = [r["norm"] for r in active_rows]
        display_by_norm = {r["norm"]: r["name"] for r in active_rows}
        train_counts = {r["norm"]: int(r["tr_count"]) for r in active_rows}

        # Historical co-occurrences & SIMILAR_TOPIC synonym links among active topics
        seen_train_pairs: set[tuple[str, str]] = set()
        future_new_pairs: set[tuple[str, str]] = set()
        synonym_pairs: set[tuple[str, str]] = set()
        for r in session.run(
            """
            MATCH (tp1:Topic)-[:SIMILAR_TOPIC]-(tp2:Topic)
            WHERE tp1.normalized_name IN $active
              AND tp2.normalized_name IN $active
              AND tp1.normalized_name < tp2.normalized_name
            RETURN DISTINCT tp1.normalized_name AS a, tp2.normalized_name AS b
            """,
            active=active_norms,
        ):
            synonym_pairs.add((r["a"], r["b"]))

        for r in session.run(
            """
            MATCH (t:Thesis)-[:HAS_TOPIC]->(tp1:Topic), (t)-[:HAS_TOPIC]->(tp2:Topic)
            WHERE tp1.normalized_name IN $active
              AND tp2.normalized_name IN $active
              AND tp1.normalized_name < tp2.normalized_name
            WITH tp1.normalized_name AS a, tp2.normalized_name AS b,
                 sum(CASE WHEN t.year <= $cutoff THEN 1 ELSE 0 END) AS tr_co,
                 sum(CASE WHEN t.year > $cutoff THEN 1 ELSE 0 END) AS te_co
            RETURN a, b, tr_co, te_co
            """,
            active=active_norms,
            cutoff=TRAIN_CUTOFF_YEAR,
        ):
            pair = (r["a"], r["b"])
            if r["tr_co"] > 0:
                seen_train_pairs.add(pair)
            elif r["te_co"] > 0:
                future_new_pairs.add(pair)

    n_topics = len(active_norms)
    norm_to_idx = {n: i for i, n in enumerate(active_norms)}

    # Build train co-occurrence adjacency for Common Neighbors heuristic
    adj = np.zeros((n_topics, n_topics), dtype=np.float32)
    for a, b in seen_train_pairs:
        i, j = norm_to_idx[a], norm_to_idx[b]
        adj[i, j] = 1.0
        adj[j, i] = 1.0
    common_neighbors_mat = adj @ adj

    # Compute Qwen3 similarity early so we can exclude synonym / bilingual-duplicate pairs
    qwen_mat = np.stack([cached_vecs[f"topic::{n}"] for n in active_norms], axis=0)
    qwen_sim_mat = cosine_sim_matrix(qwen_mat)

    # Candidate distinct zero-co-occurrence upper-triangle pairs (excluding synonyms)
    tri_i, tri_j = np.triu_indices(n_topics, k=1)
    keep_mask = np.ones(len(tri_i), dtype=bool)
    labels = np.zeros(len(tri_i), dtype=bool)

    for idx in range(len(tri_i)):
        i, j = tri_i[idx], tri_j[idx]
        pair = (active_norms[i], active_norms[j])
        if (
            pair in seen_train_pairs
            or pair in synonym_pairs
            or qwen_sim_mat[i, j] >= SYNONYM_SIM_THRESHOLD
        ):
            keep_mask[idx] = False
        elif pair in future_new_pairs:
            labels[idx] = True

    cand_i = tri_i[keep_mask]
    cand_j = tri_j[keep_mask]
    y_true = labels[keep_mask].astype(np.int32)
    print(
        f"Active topics (train <= {TRAIN_CUTOFF_YEAR}, support >= {MIN_TRAIN_SUPPORT}): {n_topics} | "
        f"Non-synonym zero-co-occurrence candidates: {len(y_true)} | Future emerging positives (>= {TRAIN_CUTOFF_YEAR + 1}): {int(y_true.sum())}"
    )

    graph_fastrp_mat = run_temporal_fastrp(
        gds, driver, active_norms, use_text_features=False, prop_ratio=0.0
    )
    hybrid_fastrp_mat = run_temporal_fastrp(
        gds, driver, active_norms, use_text_features=True, prop_ratio=0.85
    )

    counts_arr = np.asarray([train_counts[n] for n in active_norms], dtype=np.float64)

    # Extract candidate pair score vectors
    s_random = rng.random(len(y_true))
    s_pop = counts_arr[cand_i] * counts_arr[cand_j]
    s_cn = common_neighbors_mat[cand_i, cand_j].astype(np.float64)
    s_qwen = qwen_sim_mat[cand_i, cand_j].astype(np.float64)
    s_graph_frp = graph_fastrp_mat[cand_i, cand_j].astype(np.float64)
    s_hybrid_frp = hybrid_fastrp_mat[cand_i, cand_j].astype(np.float64)

    z_cn = zscore_vec(s_cn)
    z_qwen = zscore_vec(s_qwen)
    z_hybrid_frp = zscore_vec(s_hybrid_frp)
    s_ens_50_50 = 0.50 * z_qwen + 0.50 * z_hybrid_frp
    s_ens_20_80 = 0.20 * z_qwen + 0.80 * z_hybrid_frp
    s_blend_cn_frp = 0.50 * z_cn + 0.50 * z_hybrid_frp

    methods = [
        ("random", s_random),
        ("popularity_product", s_pop),
        ("common_neighbors", s_cn),
        ("text_only_qwen3", s_qwen),
        ("graph_only_fastrp", s_graph_frp),
        ("hybrid_fastrp", s_hybrid_frp),
        ("ensemble_50_qwen3_50_fastrp", s_ens_50_50),
        ("ensemble_20_qwen3_80_fastrp", s_ens_20_80),
        ("blend_cn_plus_hybrid_fastrp", s_blend_cn_frp),
    ]

    results = [evaluate_scores(name, y_true, scores) for name, scores in methods]

    print("\n=== TEMPORAL GAP BACKTEST RESULTS (Train <= 2024 -> Test >= 2025) ===")
    for r in results:
        print(
            f"  {r['method']:28s} | AUC={r['auc_roc']:.4f} PR={r['pr_auc']:.4f} "
            f"P@10={r['precision_at_10']:.2f} P@25={r['precision_at_25']:.2f} "
            f"P@50={r['precision_at_50']:.2f} P@100={r['precision_at_100']:.2f} "
            f"Hits@100={r['hits_at_100']} (R@100={r['recall_at_100']:.4f})"
        )

    with GAP_RESULTS_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    # Export top 30 predicted gaps from the best hybrid/ensemble method for inspection
    best_name, best_scores = max(
        methods[3:], key=lambda item: results[[m[0] for m in methods].index(item[0])]["pr_auc"]
    )
    top_order = np.argsort(-best_scores)[:30]
    top_rows = []
    for rank, idx in enumerate(top_order, start=1):
        a = active_norms[cand_i[idx]]
        b = active_norms[cand_j[idx]]
        top_rows.append({
            "rank": rank,
            "model": best_name,
            "topic_a": display_by_norm[a],
            "topic_b": display_by_norm[b],
            "train_theses_a": train_counts[a],
            "train_theses_b": train_counts[b],
            "common_neighbors": int(s_cn[idx]),
            "qwen3_similarity": round(float(s_qwen[idx]), 4),
            "fastrp_similarity": round(float(s_hybrid_frp[idx]), 4),
            "materialized_in_2025_2026": bool(y_true[idx] == 1),
        })

    with GAP_TOP_PRED_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(top_rows[0].keys()))
        writer.writeheader()
        writer.writerows(top_rows)

    print(f"\nSaved gap evaluation CSV to {GAP_RESULTS_CSV}")
    print(f"Saved top 30 gap predictions to {GAP_TOP_PRED_CSV}")

    gds.close()
    driver.close()


if __name__ == "__main__":
    main()
