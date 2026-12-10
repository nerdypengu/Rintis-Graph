"""Generate and cache Qwen3 embeddings via local Ollama for theses, labs, and topics."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from config import (
    DOSEN_PATH,
    EMBEDDINGS_CACHE_PATH,
    EMBEDDINGS_INDEX_PATH,
    OLLAMA_BASE_URL,
    OLLAMA_EMBED_MODEL,
    RESOLVED_DATASET_PATH,
)


def normalize_topic(text: str) -> str:
    """Normalize a topic or keyword string for deduplication."""
    return " ".join(text.strip().lower().split())


def format_thesis_text(thesis: dict[str, Any]) -> str:
    """Combine title, keywords, and abstract into a single embedding input."""
    keywords = ", ".join(thesis.get("keywords", []))
    abstract = thesis.get("abstract", "").strip()
    # Keep within reasonable context length while preserving both ID and EN sections
    if len(abstract) > 6000:
        abstract = abstract[:6000]
    return f"Title: {thesis['title']}\nKeywords: {keywords}\nAbstract: {abstract}"


def embed_batch(client: httpx.Client, texts: list[str]) -> list[list[float]]:
    """Call Ollama /api/embed for a batch of texts."""
    resp = client.post(
        f"{OLLAMA_BASE_URL}/api/embed",
        json={"model": OLLAMA_EMBED_MODEL, "input": texts},
        timeout=120.0,
    )
    resp.raise_for_status()
    return resp.json()["embeddings"]


def collect_unique_topics(
    dosen_data: dict[str, Any],
    theses: list[dict[str, Any]],
) -> dict[str, str]:
    """Return mapping of normalized_name -> display_name for all topics & keywords."""
    topics: dict[str, str] = {}
    for d in dosen_data["dosen"]:
        for t in d.get("research_topics", []):
            norm = normalize_topic(t)
            if norm and norm not in topics:
                topics[norm] = " ".join(t.strip().split())
    for thesis in theses:
        for kw in thesis.get("keywords", []):
            norm = normalize_topic(kw)
            if norm and norm not in topics:
                topics[norm] = " ".join(kw.strip().split())
    return topics


def main() -> None:
    with DOSEN_PATH.open(encoding="utf-8") as f:
        dosen_data = json.load(f)
    with RESOLVED_DATASET_PATH.open(encoding="utf-8") as f:
        resolved_data = json.load(f)

    theses = resolved_data["theses"]
    labs = dosen_data["labs"]
    topics = collect_unique_topics(dosen_data, theses)

    # Load existing cache if present to allow resuming
    cached_vectors: dict[str, np.ndarray] = {}
    if EMBEDDINGS_CACHE_PATH.exists() and EMBEDDINGS_INDEX_PATH.exists():
        npz = np.load(EMBEDDINGS_CACHE_PATH)
        with EMBEDDINGS_INDEX_PATH.open(encoding="utf-8") as f:
            old_keys = json.load(f)["keys"]
        arr = npz["vectors"]
        for i, k in enumerate(old_keys):
            cached_vectors[k] = arr[i]
        print(f"Loaded {len(cached_vectors)} cached embeddings.")

    items: list[tuple[str, str]] = []
    for lab in labs:
        key = f"lab::{lab['lab_name']}"
        text = f"Laboratory: {lab['lab_name']}\nFocus: {lab['lab_focus']}"
        items.append((key, text))
    for norm, display in sorted(topics.items()):
        key = f"topic::{norm}"
        items.append((key, display))
    for thesis in theses:
        key = f"thesis::{thesis['uri']}"
        items.append((key, format_thesis_text(thesis)))

    missing = [(k, t) for k, t in items if k not in cached_vectors]
    print(f"Total items: {len(items)} (labs={len(labs)}, topics={len(topics)}, theses={len(theses)}), to embed: {len(missing)}")

    batch_size = 16
    with httpx.Client() as client:
        for start in range(0, len(missing), batch_size):
            batch = missing[start : start + batch_size]
            keys = [k for k, _ in batch]
            texts = [t for _, t in batch]
            embeddings = embed_batch(client, texts)
            for k, vec in zip(keys, embeddings):
                cached_vectors[k] = np.asarray(vec, dtype=np.float32)

            done = min(start + batch_size, len(missing))
            if done % 160 == 0 or done == len(missing):
                print(f"Embedded {done}/{len(missing)} items...")
                # Periodic checkpoint
                ordered_keys = list(cached_vectors.keys())
                matrix = np.stack([cached_vectors[k] for k in ordered_keys], axis=0)
                np.savez_compressed(EMBEDDINGS_CACHE_PATH, vectors=matrix)
                with EMBEDDINGS_INDEX_PATH.open("w", encoding="utf-8") as f:
                    json.dump({"model": OLLAMA_EMBED_MODEL, "keys": ordered_keys}, f)

    print(f"Saved {len(cached_vectors)} embeddings to {EMBEDDINGS_CACHE_PATH}")


if __name__ == "__main__":
    main()
