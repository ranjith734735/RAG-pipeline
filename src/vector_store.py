"""In-memory cosine-similarity vector search using NumPy."""
from __future__ import annotations
from typing import Any
import numpy as np

class VectorStore:
    def __init__(self, chunks: list[dict[str, Any]], embeddings: list[list[float]]):
        if not chunks or not embeddings or len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings must be non-empty and have matching lengths.")
        matrix = np.asarray(embeddings, dtype=np.float32)
        if matrix.ndim != 2 or not np.isfinite(matrix).all():
            raise ValueError("Embeddings must be a finite 2D matrix.")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        self.matrix = matrix / np.maximum(norms, 1e-12)
        self.chunks = chunks

    def search(self, query_embedding: list[float], top_k: int = 4) -> list[dict[str, Any]]:
        query = np.asarray(query_embedding, dtype=np.float32)
        if query.ndim != 1 or query.shape[0] != self.matrix.shape[1]:
            raise ValueError("Query embedding dimensions do not match the document index.")
        query = query / max(float(np.linalg.norm(query)), 1e-12)
        scores = self.matrix @ query
        indices = np.argsort(scores)[::-1][:max(1, top_k)]
        return [{**self.chunks[int(i)], "score": float(scores[i])} for i in indices]
