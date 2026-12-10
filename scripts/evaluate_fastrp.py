"""5-fold cross-validation & ablation benchmark for FastRP lecturer recommendation.

Compares:
1. random              - Random baseline across 40 lecturers
2. popularity          - Most active supervisor in each fold's 80% training split
3. graph_only_fastrp   - Pure topology FastRP (no text_pca, no SIMILAR_THESIS)
4. text_pca_128_only   - Direct 128-dim PCA text centroid similarity (no graph)
5. text_only_qwen3     - Direct 2,560-dim Qwen3 centroid similarity (no graph)
6. hybrid_fastrp_no_sim_thesis - Tuned FastRP (text_pca + weighted graph, no SIMILAR_THESIS)
7. hybrid_fastrp_full  - Tuned FastRP (text_pca + weighted graph + SIMILAR_THESIS)
8. ensemble_qwen3_plus_fastrp  - Blend of Qwen3 text + FastRP graph

Exports:
- fastrp_evaluation_results.csv (5-fold mean ± std comparison table)
- fastrp_evaluation_folds.csv   (per-fold breakdown for all methods)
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

EVAL_GRAPH = "rintis-kg-eval"
SUMMARY_CSV_PATH = ROOT_DIR / "fastrp_evaluation_results.csv"
FOLDS_CSV_PATH = ROOT_DIR / "fastrp_evaluation_folds.csv"
N_FOLDS = 5


def roc_auc_numpy(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact global ROC-AUC using Mann-Whitney U rank statistics."""
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    diff = pos[:, None] - neg[None, :]
    wins = (diff > 0).sum() + 0.5 * (diff == 0).sum()
    return float(wins / (len(pos) * len(neg)))


def average_precision_numpy(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute Average Precision (PR-AUC)."""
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


def score_ranking_matrix(
    sim_mat: np.ndarray,
    eval_uris: list[str],
    lec_names: list[str],
    test_sup_by_thesis: dict[str, set[str]],
) -> dict[str, float]:
    """Compute global AUC-ROC, global PR-AUC, per-thesis MAP, Hit@1/3/5, and MRR."""
    all_labels: list[int] = []
    all_scores: list[float] = []
    per_thesis_aps: list[float] = []
    hits_1 = hits_3 = hits_5 = 0
    mrr_sum = 0.0

    for i, uri in enumerate(eval_uris):
        true_lecs = test_sup_by_thesis[uri]
        scores = sim_mat[i]
        row_labels = np.asarray([1 if lname in true_lecs else 0 for lname in lec_names], dtype=np.int32)
        all_labels.extend(row_labels.tolist())
        all_scores.extend(scores.tolist())
        per_thesis_aps.append(average_precision_numpy(row_labels, scores))

        ranked_lecs = [lec_names[idx] for idx in np.argsort(-scores, kind="mergesort")]
        if ranked_lecs[0] in true_lecs:
            hits_1 += 1
        if any(l in true_lecs for l in ranked_lecs[:3]):
            hits_3 += 1
        if any(l in true_lecs for l in ranked_lecs[:5]):
            hits_5 += 1
        for rank, l in enumerate(ranked_lecs, start=1):
            if l in true_lecs:
                mrr_sum += 1.0 / rank
                break

    n = len(eval_uris)
    y_true = np.asarray(all_labels, dtype=np.int32)
    y_score = np.asarray(all_scores, dtype=np.float64)

    # Per-thesis z-score normalization before pooling removes cross-thesis scale bias
    row_means = sim_mat.mean(axis=1, keepdims=True)
    row_stds = np.maximum(sim_mat.std(axis=1, keepdims=True), 1e-8)
    z_mat = (sim_mat - row_means) / row_stds
    z_score_flat = z_mat.reshape(-1).astype(np.float64)

    return {
        "auc_roc": roc_auc_numpy(y_true, y_score),
        "pr_auc": average_precision_numpy(y_true, y_score),
        "pr_auc_zscored": average_precision_numpy(y_true, z_score_flat),
        "map": float(np.mean(per_thesis_aps)),
        "hit_at_1": hits_1 / n,
        "hit_at_3": hits_3 / n,
        "hit_at_5": hits_5 / n,
        "mrr": mrr_sum / n,
    }


def run_fastrp_fold(
    gds: GraphDataScience,
    driver: Any,
    test_theses: set[str],
    eval_uris: list[str],
    lec_names: list[str],
    use_text_features: bool,
    include_similar_thesis: bool,
    emb_dim: int,
    prop_ratio: float,
    iter_weights: list[float],
) -> np.ndarray:
    """Project a fold-specific graph, stream FastRP, and return (N_eval, N_lec) cosine matrix."""
    if gds.graph.exists(EVAL_GRAPH):
        gds.graph.drop(gds.graph.get(EVAL_GRAPH))

    sim_thesis_clause = (
        """
        UNION ALL
        MATCH (t1:Thesis)-[r:SIMILAR_THESIS]->(t2:Thesis)
        RETURN t1 AS source, t2 AS target, 'SIMILAR_THESIS' AS relType, coalesce(r.weight, 0.75) AS weight
        """
        if include_similar_thesis
        else ""
    )
    rel_types = [
        "AFFILIATED_WITH",
        "EXPERT_IN",
        "OFFERS_RESEARCH",
        "HAS_TOPIC",
        "SIMILAR_TOPIC",
        "SUPERVISED",
    ]
    if include_similar_thesis:
        rel_types.append("SIMILAR_THESIS")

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
            MATCH (t:Thesis)-[r:HAS_TOPIC]->(tp:Topic)
            RETURN t AS source, tp AS target, 'HAS_TOPIC' AS relType, coalesce(r.weight, 1.0) AS weight
            UNION ALL
            MATCH (tp1:Topic)-[r:SIMILAR_TOPIC]->(tp2:Topic)
            RETURN tp1 AS source, tp2 AS target, 'SIMILAR_TOPIC' AS relType, coalesce(r.weight, 0.85) AS weight
            {sim_thesis_clause}
            UNION ALL
            MATCH (d:Lecturer)-[r:SUPERVISED]->(t:Thesis)
            WHERE NOT t.uri IN $test_theses
            RETURN d AS source, t AS target, 'SUPERVISED' AS relType, coalesce(r.weight, 1.2) AS weight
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
            {{undirectedRelationshipTypes: $rel_types}}
        ) AS g
        RETURN g.graphName AS graphName
        """,
        {"graph_name": EVAL_GRAPH, "test_theses": list(test_theses), "rel_types": rel_types},
    )

    G = gds.graph.get(EVAL_GRAPH)
    stream_kwargs: dict[str, Any] = {
        "embedding_dimension": emb_dim,
        "relationship_weight_property": "weight",
        "iteration_weights": iter_weights,
        "normalization_strength": -0.5,
        "random_seed": 42,
    }
    if use_text_features:
        stream_kwargs["feature_properties"] = ["text_pca"]
        stream_kwargs["property_ratio"] = prop_ratio

    emb_df = gds.fast_rp.stream(G, **stream_kwargs)
    G.drop()

    with driver.session() as session:
        id_to_info = {
            r["nid"]: (r["labels"], r["key"])
            for r in session.run(
                "UNWIND $ids AS nid MATCH (n) WHERE id(n) = nid RETURN nid, labels(n) AS labels, coalesce(n.name, n.uri) AS key",
                ids=emb_df["nodeId"].tolist(),
            )
        }

    lec_vecs: dict[str, np.ndarray] = {}
    thesis_vecs: dict[str, np.ndarray] = {}
    for _, row in emb_df.iterrows():
        labels, key = id_to_info[int(row["nodeId"])]
        vec = np.asarray(row["embedding"], dtype=np.float32)
        if "Lecturer" in labels:
            lec_vecs[key] = vec
        elif "Thesis" in labels and key in test_theses:
            thesis_vecs[key] = vec

    zeros = np.zeros(emb_dim, dtype=np.float32)
    lec_mat = np.stack([lec_vecs.get(n, zeros) for n in lec_names], axis=0)
    thesis_mat = np.stack([thesis_vecs.get(u, zeros) for u in eval_uris], axis=0)
    return cosine_sim_matrix(thesis_mat, lec_mat)


def run_text_only_fold(
    eval_uris: list[str],
    lec_names: list[str],
    train_supervised: list[tuple[str, str]],
    lec_topics: dict[str, list[str]],
    lec_offered: dict[str, list[str]],
    cached_vecs: dict[str, np.ndarray],
) -> np.ndarray:
    """Score held-out theses against each lecturer's Qwen3 centroid (train theses + topics + offered)."""
    by_lec: dict[str, list[np.ndarray]] = {n: [] for n in lec_names}
    for lec, uri in train_supervised:
        key = f"thesis::{uri}"
        if key in cached_vecs and lec in by_lec:
            by_lec[lec].append(cached_vecs[key])
    for lec, topics in lec_topics.items():
        for tp in topics:
            key = f"topic::{tp}"
            if key in cached_vecs and lec in by_lec:
                by_lec[lec].append(cached_vecs[key])
    for lec, oids in lec_offered.items():
        for oid in oids:
            key = f"offered::{oid}"
            if key in cached_vecs and lec in by_lec:
                by_lec[lec].append(cached_vecs[key])

    dim = len(next(iter(cached_vecs.values())))
    lec_centroids = []
    for n in lec_names:
        vecs = by_lec[n]
        if vecs:
            c = np.mean(np.stack(vecs, axis=0), axis=0)
        else:
            c = np.zeros(dim, dtype=np.float32)
        lec_centroids.append(c)

    lec_mat = np.stack(lec_centroids, axis=0)
    thesis_mat = np.stack([cached_vecs[f"thesis::{u}"] for u in eval_uris], axis=0)
    return cosine_sim_matrix(thesis_mat, lec_mat)


def main() -> None:
    rng = np.random.default_rng(42)

    with EMBEDDINGS_INDEX_PATH.open(encoding="utf-8") as f:
        keys = json.load(f)["keys"]
    raw_vecs = np.load(EMBEDDINGS_CACHE_PATH)["vectors"].astype(np.float32)
    cached_vecs = {k: raw_vecs[i] for i, k in enumerate(keys)}

    # Compute exact 128-dim PCA vectors matching FastRP's text_pca input
    centered = raw_vecs - raw_vecs.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    pca_mat = centered @ vt[:PCA_DIM].T
    pca_mat = pca_mat / np.maximum(np.linalg.norm(pca_mat, axis=1, keepdims=True), 1e-12)
    pca_vecs = {k: pca_mat[i] for i, k in enumerate(keys)}

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    gds = GraphDataScience(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    with driver.session() as session:
        theses = sorted(r["uri"] for r in session.run("MATCH (t:Thesis) RETURN t.uri AS uri"))
        lec_names = sorted(r["name"] for r in session.run("MATCH (d:Lecturer) RETURN d.name AS name"))
        supervised_edges = [
            (r["lecturer"], r["uri"])
            for r in session.run(
                "MATCH (d:Lecturer)-[:SUPERVISED]->(t:Thesis) RETURN d.name AS lecturer, t.uri AS uri"
            )
        ]
        lec_topics: dict[str, list[str]] = {}
        for r in session.run(
            "MATCH (d:Lecturer)-[:EXPERT_IN]->(tp:Topic) RETURN d.name AS lec, tp.normalized_name AS tp"
        ):
            lec_topics.setdefault(r["lec"], []).append(r["tp"])
        lec_offered: dict[str, list[str]] = {}
        for r in session.run(
            "MATCH (d:Lecturer)-[:OFFERS_RESEARCH]->(o:OfferedTitle) RETURN d.name AS lec, o.id AS oid"
        ):
            lec_offered.setdefault(r["lec"], []).append(r["oid"])

    theses_arr = np.array(theses)
    rng.shuffle(theses_arr)
    folds = np.array_split(theses_arr, N_FOLDS)

    sup_by_thesis: dict[str, set[str]] = {}
    for d, u in supervised_edges:
        sup_by_thesis.setdefault(u, set()).add(d)

    fold_rows: list[dict[str, Any]] = []
    methods = [
        "random",
        "popularity",
        "graph_only_fastrp",
        "text_pca_128_only",
        "text_only_qwen3",
        "hybrid_fastrp_no_sim_thesis",
        "hybrid_fastrp_full",
        "ensemble_qwen3_plus_fastrp",
    ]
    metrics_by_method: dict[str, list[dict[str, float]]] = {m: [] for m in methods}

    for fold_idx, test_arr in enumerate(folds, start=1):
        test_theses = set(test_arr.tolist())
        eval_uris = [u for u in test_theses if u in sup_by_thesis]
        train_supervised = [(d, u) for d, u in supervised_edges if u not in test_theses]
        test_sup_by_thesis = {u: sup_by_thesis[u] for u in eval_uris}

        # 1. Random baseline
        rand_scores = rng.random((len(eval_uris), len(lec_names)))
        # 2. Popularity baseline (train supervision count)
        counts = Counter(d for d, _ in train_supervised)
        pop_vec = np.asarray([counts.get(n, 0) for n in lec_names], dtype=np.float64)
        pop_scores = np.tile(pop_vec, (len(eval_uris), 1))
        # 3. Pure topology FastRP (no text_pca, no SIMILAR_THESIS)
        graph_only_scores = run_fastrp_fold(
            gds, driver, test_theses, eval_uris, lec_names,
            use_text_features=False, include_similar_thesis=False,
            emb_dim=FASTRP_DIM, prop_ratio=0.0, iter_weights=[0.0, 1.0, 0.7, 0.3],
        )
        # 4. Direct 128-dim text_pca baseline (same feature space as FastRP, no graph)
        text_pca_scores = run_text_only_fold(
            eval_uris, lec_names, train_supervised, lec_topics, lec_offered, pca_vecs
        )
        # 5. Direct Qwen3 text-only baseline (2560-dim)
        text_only_scores = run_text_only_fold(
            eval_uris, lec_names, train_supervised, lec_topics, lec_offered, cached_vecs
        )
        # 6. Hybrid FastRP (text_pca + graph, without SIMILAR_THESIS)
        hybrid_no_sim_scores = run_fastrp_fold(
            gds, driver, test_theses, eval_uris, lec_names,
            use_text_features=True, include_similar_thesis=False,
            emb_dim=FASTRP_DIM, prop_ratio=0.85, iter_weights=[0.0, 1.0, 0.7, 0.3],
        )
        # 7. Full Hybrid FastRP (text_pca + weighted graph + SIMILAR_THESIS)
        hybrid_full_scores = run_fastrp_fold(
            gds, driver, test_theses, eval_uris, lec_names,
            use_text_features=True, include_similar_thesis=True,
            emb_dim=FASTRP_DIM, prop_ratio=0.85, iter_weights=[0.0, 1.0, 0.7, 0.3],
        )
        # 8. Calibrated Ensemble: 0.80 * z(Qwen3 Text) + 0.20 * z(FastRP Graph)
        z_text = (text_only_scores - text_only_scores.mean(axis=1, keepdims=True)) / np.maximum(
            text_only_scores.std(axis=1, keepdims=True), 1e-8
        )
        z_fastrp = (hybrid_full_scores - hybrid_full_scores.mean(axis=1, keepdims=True)) / np.maximum(
            hybrid_full_scores.std(axis=1, keepdims=True), 1e-8
        )
        ensemble_scores = 0.80 * z_text + 0.20 * z_fastrp

        score_matrices = {
            "random": rand_scores,
            "popularity": pop_scores,
            "graph_only_fastrp": graph_only_scores,
            "text_pca_128_only": text_pca_scores,
            "text_only_qwen3": text_only_scores,
            "hybrid_fastrp_no_sim_thesis": hybrid_no_sim_scores,
            "hybrid_fastrp_full": hybrid_full_scores,
            "ensemble_qwen3_plus_fastrp": ensemble_scores,
        }

        print(f"--- Fold {fold_idx}/{N_FOLDS} ({len(eval_uris)} theses) ---")
        for m in methods:
            res = score_ranking_matrix(score_matrices[m], eval_uris, lec_names, test_sup_by_thesis)
            metrics_by_method[m].append(res)
            fold_rows.append({"fold": fold_idx, "method": m, **{k: round(v, 4) for k, v in res.items()}})
            print(
                f"  {m:28s} | AUC={res['auc_roc']:.4f} PR={res['pr_auc']:.4f} "
                f"PRz={res['pr_auc_zscored']:.4f} MAP={res['map']:.4f} "
                f"H@1={res['hit_at_1']:.4f} H@5={res['hit_at_5']:.4f} MRR={res['mrr']:.4f}"
            )

    summary_rows: list[dict[str, Any]] = []
    metric_keys = ["auc_roc", "pr_auc", "pr_auc_zscored", "map", "hit_at_1", "hit_at_3", "hit_at_5", "mrr"]
    print("\n=== 5-FOLD CROSS-VALIDATION SUMMARY (mean ± std) ===")
    for m in methods:
        row: dict[str, Any] = {
            "method": m,
            "folds": N_FOLDS,
            "total_theses_evaluated": len(theses),
            "pca_dim": PCA_DIM if ("hybrid" in m or "pca" in m or "ensemble" in m) else 0,
            "fastrp_dim": FASTRP_DIM if ("fastrp" in m) else 0,
        }
        parts = []
        for k in metric_keys:
            vals = np.asarray([r[k] for r in metrics_by_method[m]], dtype=np.float64)
            mean_v = float(vals.mean())
            std_v = float(vals.std(ddof=1))
            row[f"{k}_mean"] = round(mean_v, 4)
            row[f"{k}_std"] = round(std_v, 4)
            parts.append(f"{k}={mean_v:.4f}±{std_v:.4f}")
        summary_rows.append(row)
        print(f"{m:28s} | " + " | ".join(parts))

    with SUMMARY_CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    with FOLDS_CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fold_rows[0].keys()))
        writer.writeheader()
        writer.writerows(fold_rows)

    print(f"\nSaved summary CSV to {SUMMARY_CSV_PATH}")
    print(f"Saved per-fold CSV to {FOLDS_CSV_PATH}")

    gds.close()
    driver.close()


if __name__ == "__main__":
    main()
