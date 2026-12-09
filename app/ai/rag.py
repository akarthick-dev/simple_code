from functools import lru_cache
import hashlib
from io import BytesIO
from typing import Any

from google import genai
from google.genai import types
from upstash_vector import Index, Vector

from app.core.config import Setting

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 1536


def is_rag_configured() -> bool:
    """Return True when both Upstash Vector and Gemini credentials exist."""
    return bool(
        Setting.GEMINI_API_KEY
        and Setting.UPSTASH_VECTOR_REST_URL
        and Setting.UPSTASH_VECTOR_REST_TOKEN
    )


@lru_cache
def get_embed_client() -> genai.Client:
    """Create a cached Gemini client for generating embeddings."""
    if not Setting.GEMINI_API_KEY:
        raise RuntimeError("GOOGLE_API_KEY is not configured")
    return genai.Client(api_key=Setting.GEMINI_API_KEY)


@lru_cache
def get_vector_index() -> Index:
    """Create a cached Upstash Vector Index client from environment settings."""
    if not Setting.UPSTASH_VECTOR_REST_URL or not Setting.UPSTASH_VECTOR_REST_TOKEN:
        raise RuntimeError("UPSTASH_VECTOR_REST_URL and UPSTASH_VECTOR_REST_TOKEN must be set")
    return Index(
        url=Setting.UPSTASH_VECTOR_REST_URL,
        token=Setting.UPSTASH_VECTOR_REST_TOKEN,
    )


def extract_text_from_upload(filename: str, raw_bytes: bytes) -> str:
    """Extract UTF-8 text from plain text/markdown/json or PDF uploads."""
    lower = (filename or "").lower()
    if lower.endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError:
            from PyPDF2 import PdfReader  # type: ignore[no-redef]
        reader = PdfReader(BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(p.strip() for p in pages if p.strip())
    return raw_bytes.decode("utf-8", errors="replace")


def chunk_text(text: str, chunk_size: int = 700, overlap: int = 120) -> list[str]:
    """Split text into overlapping character chunks aligned cleanly near whitespace."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        if end < len(cleaned):
            space = cleaned.rfind(" ", start + chunk_size // 2, end)
            if space > start:
                end = space
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(cleaned):
            break
        start = max(end - overlap, start + 1)
    return chunks


def embed_texts(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    """Generate 1536-dimensional embeddings using Gemini."""
    if not texts:
        return []
    client = get_embed_client()
    vectors: list[list[float]] = []
    # Batch in groups of 32 to stay well within per-request payload limits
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


def upsert_document(title: str, text: str) -> dict[str, Any]:
    """Chunk, embed, and store a document in Upstash Vector."""
    clean_title = (title or "Untitled").strip()[:120]
    chunks = chunk_text(text)
    if not chunks:
        return {"title": clean_title, "chunks_added": 0}

    embeddings = embed_texts(chunks, task_type="RETRIEVAL_DOCUMENT")
    doc_hash = hashlib.sha1(f"{clean_title}:{text[:200]}".encode("utf-8")).hexdigest()[:10]

    vectors = [
        Vector(
            id=f"{doc_hash}-{i}",
            vector=vec,
            metadata={"title": clean_title, "text": chunk, "chunk_index": i},
        )
        for i, (chunk, vec) in enumerate(zip(chunks, embeddings))
    ]
    get_vector_index().upsert(vectors=vectors)
    return {"title": clean_title, "chunks_added": len(vectors)}


def search_knowledge(query: str, top_k: int = 4) -> list[dict[str, Any]]:
    """Search Upstash Vector for the most relevant knowledge chunks."""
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
                    "title": meta.get("title", "Document"),
                    "text": text,
                    "score": round(float(getattr(match, "score", 0.0)), 4),
                }
            )
    return results


def get_rag_stats() -> dict[str, Any]:
    """Return current Upstash Vector index status and stored chunk count."""
    if not is_rag_configured():
        return {"configured": False, "vector_count": 0, "dimension": EMBEDDING_DIM}
    info = get_vector_index().info()
    return {
        "configured": True,
        "vector_count": int(getattr(info, "vector_count", 0)),
        "dimension": int(getattr(info, "dimension", EMBEDDING_DIM)),
    }


def clear_knowledge() -> None:
    """Delete all vectors from the Upstash Vector index."""
    get_vector_index().reset()
