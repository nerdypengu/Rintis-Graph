"""Shared configuration for Neo4j and Ollama connections."""

from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "Dataset"

DOSEN_PATH = DATASET_DIR / "dosen_its_si.json"
RESOLVED_DATASET_PATH = DATASET_DIR / "resolved_dataset.json"
EMBEDDINGS_CACHE_PATH = DATASET_DIR / "embeddings_cache.npz"
EMBEDDINGS_INDEX_PATH = DATASET_DIR / "embeddings_index.json"

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password123")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "qwen3-embedding:4b")
EMBED_DIM = 2560
FASTRP_DIM = 512
PCA_DIM = 128
