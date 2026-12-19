"""Character-window chunking with source metadata."""
from __future__ import annotations
from typing import Any

def chunk_records(records: list[dict[str, Any]], chunk_size: int = 900, overlap: int = 150) -> list[dict[str, Any]]:
    if chunk_size < 100:
        raise ValueError("chunk_size must be at least 100 characters.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")
    chunks = []
    for record in records:
        text = record["text"].strip()
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            piece = text[start:end].strip()
            if piece:
                chunks.append({"text": piece, "source": record["source"], "location": record.get("location", "Document")})
            if end >= len(text):
                break
            start = end - overlap
    return chunks
