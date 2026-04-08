"""RAG retrieval for style exemplars."""

import json
from pathlib import Path
from typing import List, Optional

import numpy as np


class StyleRAG:
    """Retrieve style exemplars from FAISS index for RAG-enhanced generation."""

    def __init__(self, data_dir: str, embedding_model: str = "BAAI/bge-m3"):
        import faiss

        self.data_dir = Path(data_dir)
        self._encoder = None
        self._embedding_model = embedding_model

        # Load FAISS index
        index_path = self.data_dir / "style_index.faiss"
        self.index = faiss.read_index(str(index_path))

        # Load chunk map
        with open(self.data_dir / "chunk_map.json", "r", encoding="utf-8") as f:
            self.chunk_map = json.load(f)

        # Load raw chunks for text retrieval
        self.raw_chunks = {}
        raw_file = self.data_dir / "chunks_raw.jsonl"
        with open(raw_file, "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                self.raw_chunks[record["chunk_id"]] = record["raw_text"]

        # Load style centroid
        self.style_centroid = np.load(str(self.data_dir / "style_centroid.npy"))

    @property
    def encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer(self._embedding_model)
        return self._encoder

    def retrieve(self, query: str, top_k: int = 5) -> List[str]:
        """Retrieve top-k style exemplars most similar to query."""
        query_embedding = self.encoder.encode(
            [query], normalize_embeddings=True
        ).astype(np.float32)

        scores, indices = self.index.search(query_embedding, top_k)

        exemplars = []
        for idx in indices[0]:
            if idx < 0:
                continue
            chunk_id = self.chunk_map[idx]["chunk_id"]
            if chunk_id in self.raw_chunks:
                exemplars.append(self.raw_chunks[chunk_id])

        return exemplars

    def get_random_exemplars(self, n: int = 3, seed: Optional[int] = None) -> List[str]:
        """Get random exemplars from the corpus."""
        rng = np.random.RandomState(seed)
        total = len(self.chunk_map)
        indices = rng.choice(total, size=min(n, total), replace=False)
        exemplars = []
        for idx in indices:
            chunk_id = self.chunk_map[idx]["chunk_id"]
            if chunk_id in self.raw_chunks:
                exemplars.append(self.raw_chunks[chunk_id])
        return exemplars
