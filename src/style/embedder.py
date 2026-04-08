"""Stage 2: Style Profiling & FAISS Vector Indexing."""

import json
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np


def load_raw_chunks(data_dir: str) -> List[Dict[str, Any]]:
    """Load raw text chunks from chunks_raw.jsonl."""
    raw_file = Path(data_dir) / "chunks_raw.jsonl"
    chunks = []
    with open(raw_file, "r", encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))
    return chunks


def compute_embeddings(
    texts: List[str],
    model_name: str = "BAAI/bge-m3",
    batch_size: int = 32,
) -> np.ndarray:
    """Encode texts into embeddings using sentence-transformers."""
    from sentence_transformers import SentenceTransformer

    print(f"  Loading embedding model: {model_name}")
    model = SentenceTransformer(model_name)

    print(f"  Encoding {len(texts)} chunks...")
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,  # L2 normalize for cosine similarity via inner product
    )
    return np.array(embeddings, dtype=np.float32)


def compute_style_centroid(embeddings: np.ndarray) -> np.ndarray:
    """Compute style centroid as mean of all embeddings, then normalize."""
    centroid = embeddings.mean(axis=0)
    centroid = centroid / np.linalg.norm(centroid)
    return centroid


def remove_outliers(
    embeddings: np.ndarray,
    centroid: np.ndarray,
    chunks: List[Dict[str, Any]],
    sigma_threshold: float = 2.0,
) -> Tuple[np.ndarray, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Remove statistical outliers based on cosine distance to centroid.

    Returns:
        (filtered_embeddings, kept_chunks, removed_chunks)
    """
    # Cosine similarity (embeddings are already normalized)
    similarities = embeddings @ centroid
    distances = 1 - similarities

    mean_dist = distances.mean()
    std_dist = distances.std()
    threshold = mean_dist + sigma_threshold * std_dist

    keep_mask = distances <= threshold
    kept_indices = np.where(keep_mask)[0]
    removed_indices = np.where(~keep_mask)[0]

    kept_embeddings = embeddings[kept_indices]
    kept_chunks = [chunks[i] for i in kept_indices]
    removed_chunks = [
        {**chunks[i], "distance": float(distances[i]), "reason": "outlier"}
        for i in removed_indices
    ]

    print(f"  Outlier removal: kept {len(kept_chunks)}, removed {len(removed_chunks)}")
    print(f"  Distance stats: mean={mean_dist:.4f}, std={std_dist:.4f}, threshold={threshold:.4f}")

    return kept_embeddings, kept_chunks, removed_chunks


def build_faiss_index(embeddings: np.ndarray) -> Any:
    """Build FAISS inner product index (cosine with normalized vectors)."""
    import faiss

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    print(f"  FAISS index built: {index.ntotal} vectors, dim={dim}")
    return index


def run_style_profiling(
    data_dir: str,
    embedding_model: str = "BAAI/bge-m3",
) -> Dict[str, Any]:
    """
    Full Stage 2 pipeline:
    1. Load raw chunks
    2. Compute embeddings
    3. Compute style centroid
    4. Remove outliers
    5. Build FAISS index
    6. Save all artifacts
    """
    import faiss

    output_path = Path(data_dir)

    # Load chunks
    chunks = load_raw_chunks(data_dir)
    texts = [c["raw_text"] for c in chunks]
    print(f"  Loaded {len(texts)} chunks for embedding")

    # Compute embeddings
    embeddings = compute_embeddings(texts, model_name=embedding_model)

    # Style centroid
    centroid = compute_style_centroid(embeddings)

    # Outlier removal
    filtered_embeddings, kept_chunks, removed_chunks = remove_outliers(
        embeddings, centroid, chunks
    )

    # Recompute centroid after outlier removal
    centroid = compute_style_centroid(filtered_embeddings)

    # Build FAISS index
    index = build_faiss_index(filtered_embeddings)

    # Save artifacts
    faiss.write_index(index, str(output_path / "style_index.faiss"))
    np.save(str(output_path / "chunk_embeddings.npy"), filtered_embeddings)
    np.save(str(output_path / "style_centroid.npy"), centroid)

    outlier_report = {
        "total_before": len(chunks),
        "total_after": len(kept_chunks),
        "removed_count": len(removed_chunks),
        "removed_chunks": removed_chunks,
    }
    with open(output_path / "outlier_report.json", "w", encoding="utf-8") as f:
        json.dump(outlier_report, f, ensure_ascii=False, indent=2)

    # Save kept chunk mapping (chunk_id -> index in FAISS)
    chunk_map = [{"chunk_id": c["chunk_id"], "book_id": c["book_id"]} for c in kept_chunks]
    with open(output_path / "chunk_map.json", "w", encoding="utf-8") as f:
        json.dump(chunk_map, f, ensure_ascii=False, indent=2)

    print(f"  Stage 2 complete. {len(kept_chunks)} vectors indexed.")
    return {
        "vectors_indexed": len(kept_chunks),
        "embedding_dim": filtered_embeddings.shape[1],
        "outliers_removed": len(removed_chunks),
    }
