"""Hybrid Semantic (Qwen3-Embedding) + Graph (FastRP) recommender over Neo4j."""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from neo4j import GraphDatabase

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    NEO4J_PASSWORD,
    NEO4J_URI,
    NEO4J_USER,
    OLLAMA_BASE_URL,
    OLLAMA_EMBED_MODEL,
)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D numpy arrays."""
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def _diversify_by_lecturer(
    items: list[dict[str, Any]],
    limit: int = 6,
    max_per_lecturer: int = 2,
) -> list[dict[str, Any]]:
    """Select top unique titles in similarity order while capping repeats from one lecturer."""
    selected: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    seen_titles: set[str] = set()
    for item in items:
        title_key = str(item.get("title", "")).strip().lower()
        if not title_key or title_key in seen_titles:
            continue
        lecturer = str(item.get("lecturer") or "")
        if counts.get(lecturer, 0) >= max_per_lecturer:
            continue
        counts[lecturer] = counts.get(lecturer, 0) + 1
        seen_titles.add(title_key)
        selected.append(item)
        if len(selected) >= limit:
            break
    return selected


LAB_ALIASES = {
    "ikti": "Infrastruktur dan Keamanan Teknologi Informasi",
    "msi": "Manajemen Sistem Informasi",
    "rdib": "Rekayasa Data dan Inteligensi Bisnis",
    "addi": "Akuisisi Data dan Diseminasi Informasi",
    "se": "Sistem Enterprise",
}


def resolve_lab_filter(lab: str | None) -> str | None:
    """Expand common lab abbreviations (IKTI, MSI, RDIB, ADDI, SE) to full names."""
    if not lab:
        return None
    cleaned = lab.strip()
    if not cleaned:
        return None
    return LAB_ALIASES.get(cleaned.lower(), cleaned)


def sanitize_fulltext_query(text: str) -> str:
    """Build a safe Lucene query for exact/acronym matching (only for short 1-3 word queries)."""
    tokens = re.findall(r"[0-9A-Za-zÀ-ÖØ-öø-ÿ_-]+", text)
    if not tokens or len(tokens) > 3:
        return ""
    return " AND ".join(tokens)


class RintisRecommender:
    """Queries Neo4j Vector Indexes + FastRP embeddings for thesis & lecturer recommendations."""

    def __init__(self) -> None:
        self.driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        self.http = httpx.Client(timeout=60.0)

    def close(self) -> None:
        self.driver.close()
        self.http.close()

    def embed_query(self, text: str) -> list[float]:
        """Generate a 2560-dim query embedding via local Ollama."""
        resp = self.http.post(
            f"{OLLAMA_BASE_URL}/api/embed",
            json={"model": OLLAMA_EMBED_MODEL, "input": text},
        )
        resp.raise_for_status()
        return resp.json()["embeddings"][0]

    def find_related_theses(
        self,
        query_text: str,
        lecturer_name: str | None = None,
        lab_name: str | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k semantically similar theses, optionally filtered by lecturer or lab."""
        query_vec = self.embed_query(query_text)
        lab_name = resolve_lab_filter(lab_name)
        fetch_k = max(top_k * 6, 40) if (lecturer_name or lab_name) else top_k

        cypher = """
        CALL db.index.vector.queryNodes('thesis_embedding_idx', $fetch_k, $query_vec)
        YIELD node AS t, score
        OPTIONAL MATCH (d:Lecturer)-[:SUPERVISED]->(t)
        OPTIONAL MATCH (a:Author)-[:AUTHORED]->(t)
        WITH t, score,
             collect(DISTINCT d.name) AS supervisors,
             collect(DISTINCT a.name) AS authors
        WHERE ($lecturer_name IS NULL OR any(s IN supervisors WHERE toLower(s) CONTAINS toLower($lecturer_name)))
          AND ($lab_name IS NULL OR toLower(coalesce(t.lab_affiliation, '')) CONTAINS toLower($lab_name))
        RETURN t.uri AS uri,
               t.title AS title,
               t.abstract AS abstract,
               t.keywords AS keywords,
               t.lab_affiliation AS lab_affiliation,
               t.year AS year,
               supervisors,
               authors,
               score AS similarity_score
        ORDER BY similarity_score DESC
        LIMIT $top_k
        """
        with self.driver.session() as session:
            rows = session.run(
                cypher,
                fetch_k=fetch_k,
                query_vec=query_vec,
                lecturer_name=lecturer_name,
                lab_name=lab_name,
                top_k=top_k,
            )
            return [dict(r) for r in rows]

    def recommend_lecturers(
        self,
        query_text: str,
        lab_filter: str | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Recommend lecturers using Hybrid Semantic (Vector Index) + FastRP graph embeddings."""
        query_vec = self.embed_query(query_text)
        lab_filter = resolve_lab_filter(lab_filter)

        with self.driver.session() as session:
            # Stage 1: Semantic seed theses + exact/full-text matches (crucial for acronyms like BISINDO/COBIT)
            vector_seeds = [
                dict(r)
                for r in session.run(
                    """
                    CALL db.index.vector.queryNodes('thesis_embedding_idx', 12, $query_vec)
                    YIELD node AS t, score
                    OPTIONAL MATCH (d:Lecturer)-[:SUPERVISED]->(t)
                    RETURN t.uri AS uri,
                           t.title AS title,
                           t.lab_affiliation AS lab_affiliation,
                           t.fastrp_embedding AS fastrp,
                           score,
                           collect(DISTINCT d.name) AS supervisors
                    ORDER BY score DESC
                    """,
                    query_vec=query_vec,
                )
            ]

            ft_query = sanitize_fulltext_query(query_text)
            lexical_seeds = (
                [
                    dict(r)
                    for r in session.run(
                        """
                        CALL db.index.fulltext.queryNodes('thesis_fulltext_idx', $ft_query)
                        YIELD node AS t, score AS ft_score
                        WITH t, ft_score LIMIT 6
                        OPTIONAL MATCH (d:Lecturer)-[:SUPERVISED]->(t)
                        RETURN t.uri AS uri,
                               t.title AS title,
                               t.lab_affiliation AS lab_affiliation,
                               t.fastrp_embedding AS fastrp,
                               1.0 AS score,
                               collect(DISTINCT d.name) AS supervisors
                        """,
                        ft_query=ft_query,
                    )
                ]
                if ft_query
                else []
            )

            # Merge lexical + vector seeds (deduplicated by URI, keeping higher score)
            merged_seeds: dict[str, dict[str, Any]] = {}
            for row in lexical_seeds:
                merged_seeds[row["uri"]] = row
            # If lexical matches exist, only keep top vector seeds so generic 0.74 matches don't drown exact hits
            vec_limit = 5 if lexical_seeds else 12
            for row in vector_seeds[:vec_limit]:
                uri = row["uri"]
                if uri not in merged_seeds or row["score"] > merged_seeds[uri]["score"]:
                    merged_seeds[uri] = row
            seed_theses = sorted(merged_seeds.values(), key=lambda x: x["score"], reverse=True)[:12]

            seed_topics = [
                dict(r)
                for r in session.run(
                    """
                    CALL db.index.vector.queryNodes('topic_embedding_idx', 6, $query_vec)
                    YIELD node AS tp, score
                    RETURN tp.normalized_name AS normalized_name,
                           tp.name AS name,
                           score
                    ORDER BY score DESC
                    """,
                    query_vec=query_vec,
                )
            ]
            seed_topic_norms = {tp["normalized_name"] for tp in seed_topics}

            seed_offered = [
                dict(r)
                for r in session.run(
                    """
                    CALL db.index.vector.queryNodes('offered_title_embedding_idx', 8, $query_vec)
                    YIELD node AS o, score
                    MATCH (d:Lecturer)-[:OFFERS_RESEARCH]->(o)
                    RETURN o.title AS title,
                           o.topic AS topic,
                           o.note AS note,
                           d.name AS lecturer,
                           score
                    ORDER BY score DESC
                    """,
                    query_vec=query_vec,
                )
            ]

            # Stage 2: Virtual FastRP vector = weighted average of seed theses' FastRP vectors
            weighted_sum: np.ndarray | None = None
            total_w = 0.0
            for st in seed_theses:
                fp = st.get("fastrp")
                if not fp:
                    continue
                w = max(float(st["score"]) - 0.5, 0.01) ** 3
                vec = np.asarray(fp, dtype=np.float32)
                weighted_sum = vec * w if weighted_sum is None else weighted_sum + vec * w
                total_w += w

            virtual_fastrp = (weighted_sum / total_w) if (weighted_sum is not None and total_w > 0) else None

            # Stage 3: Score all candidate lecturers
            lecturers = [
                dict(r)
                for r in session.run(
                    """
                    MATCH (d:Lecturer)-[:AFFILIATED_WITH]->(l:Lab)
                    WHERE $lab_filter IS NULL OR toLower(l.name) CONTAINS toLower($lab_filter)
                    OPTIONAL MATCH (d)-[:EXPERT_IN]->(tp:Topic)
                    RETURN d.name AS name,
                           d.full_name AS full_name,
                           d.lab_affiliation AS lab_affiliation,
                           d.jabatan AS jabatan,
                           d.email AS email,
                           d.profile_url AS profile_url,
                           d.has_explicit_topics AS has_explicit_topics,
                           d.fastrp_embedding AS fastrp,
                           l.text_embedding AS lab_vec,
                           collect(DISTINCT tp.normalized_name) AS topic_norms,
                           collect(DISTINCT tp.name) AS research_topics,
                           collect(DISTINCT tp.text_embedding) AS topic_vecs
                    """,
                    lab_filter=lab_filter,
                )
            ]

        query_np = np.asarray(query_vec, dtype=np.float32)
        seed_by_lecturer: dict[str, list[dict[str, Any]]] = {}
        for st in seed_theses:
            for sup in st["supervisors"]:
                seed_by_lecturer.setdefault(sup, []).append({
                    "title": st["title"],
                    "uri": st["uri"],
                    "similarity_score": round(float(st["score"]), 4),
                })

        offered_by_lecturer: dict[str, list[dict[str, Any]]] = {}
        for so in seed_offered:
            offered_by_lecturer.setdefault(so["lecturer"], []).append({
                "title": so["title"],
                "topic": so["topic"],
                "note": so["note"],
                "similarity_score": round(float(so["score"]), 4),
            })

        ranked: list[dict[str, Any]] = []
        raw_fastrp_list: list[float] = []
        raw_semantic_list: list[float] = []

        for lec in lecturers:
            fastrp_score = 0.0
            if virtual_fastrp is not None and lec.get("fastrp"):
                fastrp_score = max(
                    cosine_similarity(virtual_fastrp, np.asarray(lec["fastrp"], dtype=np.float32)),
                    0.0,
                )

            lab_sim = 0.0
            if lec.get("lab_vec"):
                lab_sim = max(
                    cosine_similarity(query_np, np.asarray(lec["lab_vec"], dtype=np.float32)),
                    0.0,
                )

            evidence_theses = seed_by_lecturer.get(lec["name"], [])
            matching_offered = offered_by_lecturer.get(lec["name"], [])
            seed_hit_score = min(len(evidence_theses) / 3.0, 1.0)
            matching_topics = [
                t for t in lec["topic_norms"] if t in seed_topic_norms
            ]

            # Semantic similarity against the lecturer's explicit EXPERT_IN topics (top-2 mean)
            topic_sims = sorted(
                (
                    max(cosine_similarity(query_np, np.asarray(tv, dtype=np.float32)), 0.0)
                    for tv in lec.get("topic_vecs", [])
                    if tv
                ),
                reverse=True,
            )
            topic_alignment = float(np.mean(topic_sims[:2])) if topic_sims else 0.0

            offered_score = (
                max(float(o["similarity_score"]) for o in matching_offered)
                if matching_offered
                else 0.0
            )

            semantic_score = (
                0.45 * topic_alignment
                + 0.30 * seed_hit_score
                + 0.15 * offered_score
                + 0.10 * lab_sim
            )

            raw_fastrp_list.append(fastrp_score)
            raw_semantic_list.append(semantic_score)

            ranked.append({
                "name": lec["name"],
                "full_name": lec["full_name"],
                "lab_affiliation": lec["lab_affiliation"],
                "jabatan": lec["jabatan"],
                "email": lec["email"],
                "profile_url": lec["profile_url"],
                "has_explicit_topics": lec["has_explicit_topics"],
                "research_topics": lec["research_topics"],
                "score": 0.0,
                "score_breakdown": {
                    "fastrp_similarity": round(fastrp_score, 4),
                    "semantic_composite": round(semantic_score, 4),
                    "topic_alignment": round(topic_alignment, 4),
                    "seed_thesis_hits": len(evidence_theses),
                    "exact_topic_hits": len(matching_topics),
                    "offered_title_hits": len(matching_offered),
                    "lab_alignment": round(lab_sim, 4),
                },
                "evidence_theses": evidence_theses[:4],
                "matching_offered_titles": matching_offered[:3],
            })

        # Z-score normalize semantic and FastRP signals across candidates before 80/20 blending
        if ranked:
            sem_arr = np.asarray(raw_semantic_list, dtype=np.float64)
            frp_arr = np.asarray(raw_fastrp_list, dtype=np.float64)
            sem_std = float(sem_arr.std())
            frp_std = float(frp_arr.std())
            z_sem = (sem_arr - float(sem_arr.mean())) / sem_std if sem_std > 1e-8 else np.zeros_like(sem_arr)
            z_frp = (frp_arr - float(frp_arr.mean())) / frp_std if frp_std > 1e-8 else np.zeros_like(frp_arr)
            blended_z = 0.80 * z_sem + 0.20 * z_frp
            for idx, item in enumerate(ranked):
                z_val = float(blended_z[idx])
                item["score"] = round(1.0 / (1.0 + math.exp(-z_val)), 4)

        ranked.sort(key=lambda x: x["score"], reverse=True)
        return {
            "recommended_lecturers": ranked[:top_k],
            "seed_theses_used": [
                {"title": s["title"], "uri": s["uri"], "score": round(float(s["score"]), 4)}
                for s in seed_theses[:5]
            ],
            "matched_topics": [tp["name"] for tp in seed_topics],
        }

    def explore_research_gaps(
        self,
        topic_or_abstract: str,
        lab_name: str | None = None,
        top_k_theses: int = 8,
    ) -> dict[str, Any]:
        """Gather related theses, topic clusters, and lab focus for grounded idea generation."""
        query_vec = self.embed_query(topic_or_abstract)
        lab_name = resolve_lab_filter(lab_name)
        related_theses = self.find_related_theses(
            topic_or_abstract,
            lab_name=lab_name,
            top_k=top_k_theses,
        )

        with self.driver.session() as session:
            matching_labs = [
                dict(r)
                for r in session.run(
                    """
                    CALL db.index.vector.queryNodes('lab_embedding_idx', 5, $query_vec)
                    YIELD node AS l, score
                    WHERE $lab_name IS NULL OR toLower(l.name) CONTAINS toLower($lab_name)
                    RETURN l.name AS lab_name, l.focus AS lab_focus, round(score, 4) AS similarity
                    ORDER BY similarity DESC
                    LIMIT 3
                    """,
                    query_vec=query_vec,
                    lab_name=lab_name,
                )
            ]

            if lab_name:
                # Scope topics, lecturers, and offered demand strictly to the requested lab
                semantic_topics_raw = [
                    dict(r)
                    for r in session.run(
                        """
                        MATCH (tp:Topic)
                        WHERE tp.text_embedding IS NOT NULL
                          AND NOT tp.normalized_name =~ '^topik\\s*\\d+$'
                          AND (
                            EXISTS {
                                MATCH (dl:Lecturer)-[:EXPERT_IN]->(tp)
                                WHERE toLower(coalesce(dl.lab_affiliation, '')) CONTAINS toLower($lab_name)
                            }
                            OR EXISTS {
                                MATCH (tl:Thesis)-[:HAS_TOPIC]->(tp)
                                WHERE toLower(coalesce(tl.lab_affiliation, '')) CONTAINS toLower($lab_name)
                            }
                            OR EXISTS {
                                MATCH (dl2:Lecturer)-[:OFFERS_RESEARCH]->(ol:OfferedTitle)-[:HAS_TOPIC]->(tp)
                                WHERE toLower(coalesce(ol.lab_affiliation, dl2.lab_affiliation, '')) CONTAINS toLower($lab_name)
                            }
                          )
                        WITH tp, vector.similarity.cosine(tp.text_embedding, $query_vec) AS score
                        OPTIONAL MATCH (t:Thesis)-[:HAS_TOPIC]->(tp)
                        OPTIONAL MATCH (d:Lecturer)-[:EXPERT_IN]->(tp)
                        WHERE toLower(coalesce(d.lab_affiliation, '')) CONTAINS toLower($lab_name)
                        OPTIONAL MATCH (d2:Lecturer)-[:OFFERS_RESEARCH]->(o2:OfferedTitle)-[:HAS_TOPIC]->(tp)
                        WHERE toLower(coalesce(o2.lab_affiliation, d2.lab_affiliation, '')) CONTAINS toLower($lab_name)
                        WITH tp, score,
                             collect(DISTINCT t) AS theses,
                             [x IN (collect(DISTINCT d.name) + collect(DISTINCT d2.name)) WHERE x IS NOT NULL] AS raw_experts
                        WITH tp, score, theses,
                             reduce(acc = [], x IN raw_experts | CASE WHEN x IN acc THEN acc ELSE acc + x END) AS expert_lecturers
                        RETURN tp.normalized_name AS normalized_name,
                               tp.name AS topic,
                               tp.fastrp_embedding AS fastrp,
                               tp.text_embedding AS text_vec,
                               size(theses) AS thesis_count,
                               size([x IN theses WHERE toLower(coalesce(x.lab_affiliation, '')) CONTAINS toLower($lab_name)]) AS lab_thesis_count,
                               size([x IN theses WHERE x.year >= 2024]) AS recent_thesis_count,
                               reduce(mx = 0, x IN theses | CASE WHEN coalesce(x.year, 0) > mx THEN x.year ELSE mx END) AS latest_year,
                               expert_lecturers,
                               round(score, 4) AS similarity
                        ORDER BY similarity DESC
                        LIMIT 40
                        """,
                        query_vec=query_vec,
                        lab_name=lab_name,
                    )
                ]
                # Ensure lab lecturer-backed under-explored topics are surfaced even on generic lab queries
                seen_norms = {tp["normalized_name"] for tp in semantic_topics_raw}
                lab_expert_topics = [
                    dict(r)
                    for r in session.run(
                        """
                        MATCH (tp:Topic)
                        WHERE tp.text_embedding IS NOT NULL
                          AND NOT tp.normalized_name =~ '^topik\\s*\\d+$'
                          AND (
                            EXISTS {
                                MATCH (dl:Lecturer)-[:EXPERT_IN]->(tp)
                                WHERE toLower(coalesce(dl.lab_affiliation, '')) CONTAINS toLower($lab_name)
                            }
                            OR EXISTS {
                                MATCH (dl2:Lecturer)-[:OFFERS_RESEARCH]->(ol:OfferedTitle)-[:HAS_TOPIC]->(tp)
                                WHERE toLower(coalesce(ol.lab_affiliation, dl2.lab_affiliation, '')) CONTAINS toLower($lab_name)
                            }
                          )
                        WITH tp, vector.similarity.cosine(tp.text_embedding, $query_vec) AS score
                        OPTIONAL MATCH (t:Thesis)-[:HAS_TOPIC]->(tp)
                        OPTIONAL MATCH (d:Lecturer)-[:EXPERT_IN]->(tp)
                        WHERE toLower(coalesce(d.lab_affiliation, '')) CONTAINS toLower($lab_name)
                        OPTIONAL MATCH (d2:Lecturer)-[:OFFERS_RESEARCH]->(o2:OfferedTitle)-[:HAS_TOPIC]->(tp)
                        WHERE toLower(coalesce(o2.lab_affiliation, d2.lab_affiliation, '')) CONTAINS toLower($lab_name)
                        WITH tp, score,
                             collect(DISTINCT t) AS theses,
                             [x IN (collect(DISTINCT d.name) + collect(DISTINCT d2.name)) WHERE x IS NOT NULL] AS raw_experts
                        WITH tp, score, theses,
                             reduce(acc = [], x IN raw_experts | CASE WHEN x IN acc THEN acc ELSE acc + x END) AS expert_lecturers
                        WHERE size(theses) <= 2 AND size(expert_lecturers) > 0
                        RETURN tp.normalized_name AS normalized_name,
                               tp.name AS topic,
                               tp.fastrp_embedding AS fastrp,
                               tp.text_embedding AS text_vec,
                               size(theses) AS thesis_count,
                               size([x IN theses WHERE toLower(coalesce(x.lab_affiliation, '')) CONTAINS toLower($lab_name)]) AS lab_thesis_count,
                               size([x IN theses WHERE x.year >= 2024]) AS recent_thesis_count,
                               reduce(mx = 0, x IN theses | CASE WHEN coalesce(x.year, 0) > mx THEN x.year ELSE mx END) AS latest_year,
                               expert_lecturers,
                               round(score, 4) AS similarity
                        ORDER BY similarity DESC
                        LIMIT 15
                        """,
                        query_vec=query_vec,
                        lab_name=lab_name,
                    )
                ]
                for extra in lab_expert_topics:
                    if extra["normalized_name"] not in seen_norms:
                        semantic_topics_raw.append(extra)
                        seen_norms.add(extra["normalized_name"])
            else:
                semantic_topics_raw = [
                    dict(r)
                    for r in session.run(
                        """
                        CALL db.index.vector.queryNodes('topic_embedding_idx', 25, $query_vec)
                        YIELD node AS tp, score
                        WHERE NOT tp.normalized_name =~ '^topik\\s*\\d+$'
                        OPTIONAL MATCH (t:Thesis)-[:HAS_TOPIC]->(tp)
                        OPTIONAL MATCH (d:Lecturer)-[:EXPERT_IN]->(tp)
                        OPTIONAL MATCH (d2:Lecturer)-[:OFFERS_RESEARCH]->(:OfferedTitle)-[:HAS_TOPIC]->(tp)
                        WITH tp, score,
                             collect(DISTINCT t) AS theses,
                             [x IN (collect(DISTINCT d.name) + collect(DISTINCT d2.name)) WHERE x IS NOT NULL] AS raw_experts
                        WITH tp, score, theses,
                             reduce(acc = [], x IN raw_experts | CASE WHEN x IN acc THEN acc ELSE acc + x END) AS expert_lecturers
                        RETURN tp.normalized_name AS normalized_name,
                               tp.name AS topic,
                               tp.fastrp_embedding AS fastrp,
                               tp.text_embedding AS text_vec,
                               size(theses) AS thesis_count,
                               size(theses) AS lab_thesis_count,
                               size([x IN theses WHERE x.year >= 2024]) AS recent_thesis_count,
                               reduce(mx = 0, x IN theses | CASE WHEN coalesce(x.year, 0) > mx THEN x.year ELSE mx END) AS latest_year,
                               expert_lecturers,
                               round(score, 4) AS similarity
                        ORDER BY similarity DESC
                        LIMIT 20
                        """,
                        query_vec=query_vec,
                    )
                ]

            # Structural holes: active topic pairs in this semantic area with 0 shared theses (excluding synonyms)
            active_norms = [
                tp["normalized_name"]
                for tp in semantic_topics_raw
                if tp["thesis_count"] >= 2 or len(tp["expert_lecturers"]) >= 1
            ]
            seen_pairs: set[tuple[str, str]] = set()
            cn_counts: dict[tuple[str, str], int] = {}
            if len(active_norms) >= 2:
                for row in session.run(
                    """
                    MATCH (t:Thesis)-[:HAS_TOPIC]->(tp1:Topic), (t)-[:HAS_TOPIC]->(tp2:Topic)
                    WHERE tp1.normalized_name IN $norms
                      AND tp2.normalized_name IN $norms
                      AND tp1.normalized_name < tp2.normalized_name
                    RETURN DISTINCT tp1.normalized_name AS a, tp2.normalized_name AS b
                    """,
                    norms=active_norms,
                ):
                    seen_pairs.add((row["a"], row["b"]))
                for row in session.run(
                    """
                    MATCH (tp1:Topic)-[:SIMILAR_TOPIC]-(tp2:Topic)
                    WHERE tp1.normalized_name IN $norms
                      AND tp2.normalized_name IN $norms
                      AND tp1.normalized_name < tp2.normalized_name
                    RETURN DISTINCT tp1.normalized_name AS a, tp2.normalized_name AS b
                    """,
                    norms=active_norms,
                ):
                    seen_pairs.add((row["a"], row["b"]))
                for row in session.run(
                    """
                    MATCH (tp1:Topic)<-[:HAS_TOPIC]-(:Thesis)-[:HAS_TOPIC]->(mid:Topic)<-[:HAS_TOPIC]-(:Thesis)-[:HAS_TOPIC]->(tp2:Topic)
                    WHERE tp1.normalized_name IN $norms
                      AND tp2.normalized_name IN $norms
                      AND tp1.normalized_name < tp2.normalized_name
                      AND mid <> tp1 AND mid <> tp2
                    RETURN tp1.normalized_name AS a, tp2.normalized_name AS b, count(DISTINCT mid) AS cn
                    """,
                    norms=active_norms,
                ):
                    cn_counts[(row["a"], row["b"])] = int(row["cn"])

            if lab_name:
                raw_offered_titles = [
                    dict(r)
                    for r in session.run(
                        """
                        MATCH (d:Lecturer)-[:OFFERS_RESEARCH]->(o:OfferedTitle)
                        WHERE o.text_embedding IS NOT NULL
                          AND size(trim(coalesce(o.title, ''))) >= 5
                          AND NOT trim(o.title) =~ '^(?:\\d+\\.?|Judul\\s*\\d+|Dll\\.?|\\(.*\\))$'
                          AND toLower(coalesce(o.lab_affiliation, d.lab_affiliation, '')) CONTAINS toLower($lab_name)
                        WITH o, d, vector.similarity.cosine(o.text_embedding, $query_vec) AS score
                        RETURN o.title AS title,
                               o.topic AS topic,
                               o.note AS note,
                               coalesce(o.lab_affiliation, d.lab_affiliation) AS lab_affiliation,
                               d.name AS lecturer,
                               o.ta_pkm AS ta_pkm,
                               o.tesis AS tesis,
                               round(score, 4) AS similarity
                        ORDER BY similarity DESC
                        LIMIT 60
                        """,
                        query_vec=query_vec,
                        lab_name=lab_name,
                    )
                ]
            else:
                raw_offered_titles = [
                    dict(r)
                    for r in session.run(
                        """
                        CALL db.index.vector.queryNodes('offered_title_embedding_idx', 18, $query_vec)
                        YIELD node AS o, score
                        MATCH (d:Lecturer)-[:OFFERS_RESEARCH]->(o)
                        WHERE size(trim(coalesce(o.title, ''))) >= 5
                          AND NOT trim(o.title) =~ '^(?:\\d+\\.?|Judul\\s*\\d+|Dll\\.?|\\(.*\\))$'
                        RETURN o.title AS title,
                               o.topic AS topic,
                               o.note AS note,
                               coalesce(o.lab_affiliation, d.lab_affiliation) AS lab_affiliation,
                               d.name AS lecturer,
                               o.ta_pkm AS ta_pkm,
                               o.tesis AS tesis,
                               round(score, 4) AS similarity
                        ORDER BY similarity DESC
                        LIMIT 18
                        """,
                        query_vec=query_vec,
                    )
                ]
            matching_offered_titles = _diversify_by_lecturer(
                raw_offered_titles,
                limit=6,
                max_per_lecturer=2,
            )

        semantic_topics = [
            {
                "topic": tp["topic"],
                "thesis_count": tp["thesis_count"],
                "lab_thesis_count": tp["lab_thesis_count"],
                "recent_thesis_count": tp["recent_thesis_count"],
                "latest_year": tp["latest_year"] or None,
                "expert_lecturers": tp["expert_lecturers"],
                "similarity": tp["similarity"],
            }
            for tp in semantic_topics_raw
        ]

        # Prioritize under-explored topics backed by lecturers or recent work over 1-off legacy noise
        underexplored_topics = sorted(
            (tp for tp in semantic_topics if tp["thesis_count"] <= 2),
            key=lambda tp: (
                1 if tp["expert_lecturers"] else 0,
                1 if tp["recent_thesis_count"] > 0 else 0,
                tp["similarity"],
            ),
            reverse=True,
        )[:6]

        # Score zero-co-occurrence structural holes using FastRP bridge proximity + query relevance
        active_by_norm = {
            tp["normalized_name"]: tp
            for tp in semantic_topics_raw
            if tp["thesis_count"] >= 2 or len(tp["expert_lecturers"]) >= 1
        }
        active_list = list(active_by_norm.values())
        structural_holes: list[dict[str, Any]] = []
        for i in range(len(active_list)):
            for j in range(i + 1, len(active_list)):
                a, b = active_list[i], active_list[j]
                pair_key = (
                    (a["normalized_name"], b["normalized_name"])
                    if a["normalized_name"] < b["normalized_name"]
                    else (b["normalized_name"], a["normalized_name"])
                )
                if pair_key in seen_pairs:
                    continue
                if a.get("text_vec") and b.get("text_vec"):
                    pair_text_sim = cosine_similarity(
                        np.asarray(a["text_vec"], dtype=np.float32),
                        np.asarray(b["text_vec"], dtype=np.float32),
                    )
                    # Skip synonym / bilingual-duplicate topic phrases so structural holes are genuinely distinct concepts
                    if pair_text_sim >= 0.70:
                        continue
                fastrp_bridge = 0.0
                if a.get("fastrp") and b.get("fastrp"):
                    fastrp_bridge = max(
                        cosine_similarity(
                            np.asarray(a["fastrp"], dtype=np.float32),
                            np.asarray(b["fastrp"], dtype=np.float32),
                        ),
                        0.0,
                    )
                cn = cn_counts.get(pair_key, 0)
                cn_signal = min(math.log1p(cn) / math.log1p(10.0), 1.0)
                avg_query_sim = 0.5 * (float(a["similarity"]) + float(b["similarity"]))
                gap_score = 0.40 * fastrp_bridge + 0.25 * cn_signal + 0.35 * avg_query_sim
                combined_experts = sorted(set(a["expert_lecturers"]) | set(b["expert_lecturers"]))
                structural_holes.append({
                    "topic_a": a["topic"],
                    "topic_b": b["topic"],
                    "topic_a_theses": a["thesis_count"],
                    "topic_b_theses": b["thesis_count"],
                    "co_occurrence_count": 0,
                    "common_neighbors": cn,
                    "fastrp_bridge_score": round(fastrp_bridge, 4),
                    "gap_score": round(gap_score, 4),
                    "potential_supervisors": combined_experts[:5],
                })
        structural_holes.sort(key=lambda x: x["gap_score"], reverse=True)

        return {
            "matching_labs": matching_labs,
            "matching_offered_titles": matching_offered_titles,
            "existing_related_theses": [
                {
                    "title": t["title"],
                    "uri": t["uri"],
                    "year": t.get("year"),
                    "lab_affiliation": t["lab_affiliation"],
                    "supervisors": t["supervisors"],
                    "keywords": t["keywords"],
                    "abstract_snippet": (t["abstract"][:600] + "...") if len(t["abstract"]) > 600 else t["abstract"],
                    "similarity_score": round(float(t["similarity_score"]), 4),
                }
                for t in related_theses
            ],
            "semantically_related_topics": semantic_topics[:15],
            "underexplored_topics_in_area": underexplored_topics,
            "structural_hole_pairs": structural_holes[:5],
        }

    def get_department_overview(self, lab_name: str | None = None) -> list[dict[str, Any]]:
        """Return department labs (or a single filtered lab), their research focus, thesis counts, and active lecturers."""
        resolved_lab = resolve_lab_filter(lab_name)
        with self.driver.session() as session:
            rows = session.run(
                """
                MATCH (l:Lab)
                WHERE $lab_name IS NULL OR toLower(l.name) CONTAINS toLower($lab_name)
                OPTIONAL MATCH (d:Lecturer)-[:AFFILIATED_WITH]->(l)
                OPTIONAL MATCH (d)-[:EXPERT_IN]->(tp:Topic)
                WITH l, d, collect(DISTINCT tp.name) AS topics
                ORDER BY l.name, d.name
                WITH l, collect({
                    name: d.name,
                    full_name: d.full_name,
                    jabatan: d.jabatan,
                    email: d.email,
                    research_topics: topics
                }) AS lecturers
                OPTIONAL MATCH (t:Thesis {lab_affiliation: l.name})
                RETURN l.name AS lab_name,
                       l.focus AS lab_focus,
                       count(DISTINCT t) AS thesis_count,
                       lecturers
                ORDER BY l.name
                """,
                lab_name=resolved_lab,
            )
            return [dict(r) for r in rows]
