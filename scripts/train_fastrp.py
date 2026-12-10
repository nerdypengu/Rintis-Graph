"""Project the weighted Neo4j graph into GDS and compute FastRP node embeddings."""

from __future__ import annotations

import sys
from pathlib import Path

from graphdatascience import GraphDataScience

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from config import FASTRP_DIM, NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER

GRAPH_NAME = "rintis-kg"


def apply_relationship_weights(gds: GraphDataScience) -> None:
    """Assign explicit domain weights to graph relationships before FastRP projection."""
    queries = [
        "MATCH ()-[r:SUPERVISED]->() SET r.weight = CASE WHEN coalesce(r.supervisor_order, 1) = 1 THEN 1.2 ELSE 0.8 END",
        "MATCH ()-[r:OFFERS_RESEARCH]->() SET r.weight = 2.2",
        "MATCH ()-[r:EXPERT_IN]->() SET r.weight = 2.5",
        "MATCH ()-[r:HAS_TOPIC]->() SET r.weight = 1.0",
        "MATCH ()-[r:SIMILAR_TOPIC]->() SET r.weight = coalesce(r.score, 0.85)",
        "MATCH ()-[r:SIMILAR_THESIS]->() SET r.weight = coalesce(r.score, 0.75)",
        "MATCH ()-[r:AFFILIATED_WITH]->() SET r.weight = 0.3",
    ]
    for q in queries:
        gds.run_cypher(q)


def main() -> None:
    gds = GraphDataScience(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    apply_relationship_weights(gds)

    if gds.graph.exists(GRAPH_NAME):
        gds.graph.drop(gds.graph.get(GRAPH_NAME))

    project_res = gds.run_cypher(
        """
        CALL gds.graph.project(
            $graph_name,
            {
                Lab: {properties: ['text_pca']},
                Lecturer: {properties: ['text_pca']},
                Thesis: {properties: ['text_pca']},
                OfferedTitle: {properties: ['text_pca']},
                Topic: {properties: ['text_pca']}
            },
            {
                AFFILIATED_WITH: {orientation: 'UNDIRECTED', properties: ['weight']},
                EXPERT_IN: {orientation: 'UNDIRECTED', properties: ['weight']},
                SUPERVISED: {orientation: 'UNDIRECTED', properties: ['weight']},
                OFFERS_RESEARCH: {orientation: 'UNDIRECTED', properties: ['weight']},
                HAS_TOPIC: {orientation: 'UNDIRECTED', properties: ['weight']},
                SIMILAR_TOPIC: {orientation: 'UNDIRECTED', properties: ['weight']},
                SIMILAR_THESIS: {orientation: 'UNDIRECTED', properties: ['weight']}
            }
        )
        YIELD graphName, nodeCount, relationshipCount
        RETURN graphName, nodeCount, relationshipCount
        """,
        {"graph_name": GRAPH_NAME},
    ).iloc[0]
    G = gds.graph.get(GRAPH_NAME)
    print(f"Projected graph '{GRAPH_NAME}': nodes={project_res['nodeCount']}, rels={project_res['relationshipCount']}")

    write_res = gds.fast_rp.write(
        G,
        write_property="fastrp_embedding",
        embedding_dimension=FASTRP_DIM,
        feature_properties=["text_pca"],
        property_ratio=0.85,
        relationship_weight_property="weight",
        iteration_weights=[0.0, 1.0, 0.7, 0.3],
        normalization_strength=-0.5,
        random_seed=42,
    )
    print(f"FastRP write complete: node_properties_written={write_res.node_properties_written}, dim={FASTRP_DIM}")

    G.drop()
    gds.close()


if __name__ == "__main__":
    main()
