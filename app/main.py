from pathlib import Path
import asyncio
import contextlib

from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.ai.llm import (
    DEFAULT_LIVE_MODEL,
    DEFAULT_VOICE,
    SUPPORTED_LIVE_MODELS,
    SUPPORTED_VOICES,
    VAD_PRESETS,
    relay_gemini_live_session,
)
from app.ai.rag import (
    clear_knowledge,
    extract_text_from_upload,
    get_rag_stats,
    is_rag_configured,
    upsert_document,
)
from app.core.config import Setting

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Gemini Live Voice")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class TextKnowledgeRequest(BaseModel):
    title: str = "Notes"
    text: str


@app.get("/")
async def landing_page():
    """Serve the live voice interface."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health_check():
    return {"status": "health"}


@app.get("/api_key")
async def get_api_key():
    """Confirm whether the configured API keys are available without exposing them."""
    return {
        "groq_configured": bool(Setting.GROQ_API_KEY),
        "gemini_configured": bool(Setting.GEMINI_API_KEY),
        "rag_configured": is_rag_configured(),
    }


@app.get("/api/voice/options")
async def voice_options():
    """Return supported live models, prebuilt voices, and VAD presets."""
    return {
        "default_model": DEFAULT_LIVE_MODEL,
        "default_voice": DEFAULT_VOICE,
        "models": list(SUPPORTED_LIVE_MODELS),
        "voices": list(SUPPORTED_VOICES),
        "vad_modes": list(VAD_PRESETS.keys()),
        "rag_configured": is_rag_configured(),
    }


@app.get("/api/rag/stats")
async def rag_stats():
    """Return Upstash Vector chunk count and configuration status."""
    return await asyncio.to_thread(get_rag_stats)


@app.post("/api/rag/text")
async def add_rag_text(req: TextKnowledgeRequest):
    """Chunk, embed, and store pasted text into Upstash Vector."""
    if not is_rag_configured():
        raise HTTPException(status_code=503, detail="Upstash Vector is not configured.")
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    return await asyncio.to_thread(upsert_document, req.title, req.text)


@app.post("/api/rag/upload")
async def upload_rag_file(file: UploadFile = File(...)):
    """Extract text from an uploaded .txt/.md/.pdf/.json file and index it in Upstash Vector."""
    if not is_rag_configured():
        raise HTTPException(status_code=503, detail="Upstash Vector is not configured.")
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    text = extract_text_from_upload(file.filename or "upload.txt", raw)
    if not text.strip():
        raise HTTPException(status_code=400, detail="Could not extract text from file.")
    return await asyncio.to_thread(upsert_document, file.filename or "Upload", text)


@app.delete("/api/rag/clear")
async def reset_rag():
    """Clear all stored vectors from Upstash Vector."""
    if not is_rag_configured():
        raise HTTPException(status_code=503, detail="Upstash Vector is not configured.")
    await asyncio.to_thread(clear_knowledge)
    return {"cleared": True}


@app.websocket("/ws/voice")
async def voice_websocket(
    websocket: WebSocket,
    model: str = Query(DEFAULT_LIVE_MODEL),
    voice: str = Query(DEFAULT_VOICE),
    vad: str = Query("balanced"),
    lang: str = Query("auto"),
):
    """Bridge browser 16 kHz PCM audio with Gemini Live API."""
    await websocket.accept()
    try:
        await relay_gemini_live_session(
            websocket=websocket,
            model=model,
            voice_name=voice,
            vad_mode=vad,
            language_hint=lang,
        )
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        with contextlib.suppress(Exception):
            await websocket.send_json({"type": "error", "message": str(exc)})
            await websocket.close(code=1011)
