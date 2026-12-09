from functools import lru_cache
import hashlib
from typing import Any

from google import genai
from google.genai import types
from upstash_vector import Index, Vector

from app.core.config import Setting

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 1536


def is_rag_configured() -> bool:
    """Return True when Gemini and Upstash Vector credentials are set."""
    return bool(
        Setting.GEMINI_API_KEY
        and Setting.UPSTASH_VECTOR_REST_URL
        and Setting.UPSTASH_VECTOR_REST_TOKEN
    )


@lru_cache
def get_embed_client() -> genai.Client:
    """Cached Gemini client for text embeddings."""
    if not Setting.GEMINI_API_KEY:
        raise RuntimeError("GOOGLE_API_KEY is not configured")
    return genai.Client(api_key=Setting.GEMINI_API_KEY)


@lru_cache
def get_vector_index() -> Index:
    """Cached Upstash Vector index client."""
    if not Setting.UPSTASH_VECTOR_REST_URL or not Setting.UPSTASH_VECTOR_REST_TOKEN:
        raise RuntimeError("UPSTASH_VECTOR_REST_URL and UPSTASH_VECTOR_REST_TOKEN must be set")
    return Index(
        url=Setting.UPSTASH_VECTOR_REST_URL,
        token=Setting.UPSTASH_VECTOR_REST_TOKEN,
    )


def embed_texts(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    """Generate 1536-dim Gemini embeddings."""
    if not texts:
        return []
    client = get_embed_client()
    vectors: list[list[float]] = []
    for idx in range(0, len(texts), 32):
        batch = texts[idx : idx + 32]
        res = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=EMBEDDING_DIM,
            ),
        )
        for item in res.embeddings:
            vectors.append(list(item.values))
    return vectors


def upsert_text(text: str, title: str = "Record") -> dict[str, Any]:
    """Embed and store a text record in Upstash Vector DB."""
    clean_title = (title or "Record").strip()[:120]
    clean_text = " ".join((text or "").split())
    if not clean_text:
        return {"title": clean_title, "chunks_added": 0}

    vec = embed_texts([clean_text], task_type="RETRIEVAL_DOCUMENT")[0]
    rec_hash = hashlib.sha1(f"{clean_title}:{clean_text[:200]}".encode("utf-8")).hexdigest()[:10]

    get_vector_index().upsert(
        vectors=[
            Vector(
                id=f"rec-{rec_hash}",
                vector=vec,
                metadata={"title": clean_title, "text": clean_text},
            )
        ]
    )
    return {"title": clean_title, "chunks_added": 1}


def search_knowledge(query: str, top_k: int = 4) -> list[dict[str, Any]]:
    """Search Upstash Vector DB for relevant records."""
    clean_query = (query or "").strip()
    if not clean_query or not is_rag_configured():
        return []

    query_vec = embed_texts([clean_query], task_type="RETRIEVAL_QUERY")[0]
    matches = get_vector_index().query(
        vector=query_vec,
        top_k=top_k,
        include_metadata=True,
    )
    results: list[dict[str, Any]] = []
    for match in matches:
        meta = getattr(match, "metadata", None) or {}
        text = meta.get("text", "")
        if text:
            results.append(
                {
                    "title": meta.get("title", "Record"),
                    "text": text,
                    "score": round(float(getattr(match, "score", 0.0)), 4),
                }
            )
    return results


def get_rag_stats() -> dict[str, Any]:
    """Return Upstash Vector DB status and stored record count."""
    if not is_rag_configured():
        return {"configured": False, "vector_count": 0, "dimension": EMBEDDING_DIM}
    info = get_vector_index().info()
    return {
        "configured": True,
        "vector_count": int(getattr(info, "vector_count", 0)),
        "dimension": int(getattr(info, "dimension", EMBEDDING_DIM)),
    }


def clear_knowledge() -> None:
    """Delete all vectors from Upstash Vector DB."""
    get_vector_index().reset()
