"""Ollama HTTP client for embeddings and chat generation."""
from __future__ import annotations
import os
from typing import Any
import requests

BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "llama3.2")
TIMEOUT = (10, 180)

class OllamaError(RuntimeError):
    """Raised when Ollama is unavailable or returns an error."""

def _post(endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        response = requests.post(f"{BASE_URL}{endpoint}", json=payload, timeout=TIMEOUT)
        response.raise_for_status()
        return response.json()
    except requests.ConnectionError as exc:
        raise OllamaError(f"Cannot connect to Ollama at {BASE_URL}. Start Ollama and retry.") from exc
    except requests.Timeout as exc:
        raise OllamaError("Ollama timed out. Try a smaller document set.") from exc
    except requests.HTTPError as exc:
        detail = exc.response.text[:500] if exc.response is not None else str(exc)
        raise OllamaError(f"Ollama returned an error: {detail}") from exc
    except ValueError as exc:
        raise OllamaError("Ollama returned an invalid response.") from exc

def embed_texts(texts: list[str], batch_size: int = 24) -> list[list[float]]:
    vectors = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        data = _post("/api/embed", {"model": EMBED_MODEL, "input": batch})
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(batch):
            raise OllamaError("Embedding response did not contain one vector per text.")
        vectors.extend(embeddings)
    return vectors

def generate_answer(question: str, context: str) -> str:
    system = (
        "You are a careful document question-answering assistant. Answer using only the "
        "provided context. If the context does not contain the answer, say the uploaded "
        "documents do not provide enough information. Do not invent facts. Refer to source "
        "labels such as [1] when useful."
    )
    data = _post("/api/chat", {
        "model": CHAT_MODEL,
        "stream": False,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": f"DOCUMENT CONTEXT:\n{context}\n\nQUESTION:\n{question}"},
        ],
        "options": {"temperature": 0.2},
    })
    answer = data.get("message", {}).get("content", "").strip()
    if not answer:
        raise OllamaError("The chat model returned an empty answer.")
    return answer
