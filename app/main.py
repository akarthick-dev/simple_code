from pathlib import Path
import contextlib

from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.ai.llm import (
    DEFAULT_LIVE_MODEL,
    DEFAULT_VOICE,
    SUPPORTED_LIVE_MODELS,
    SUPPORTED_VOICES,
    VAD_PRESETS,
    relay_gemini_live_session,
)
from app.core.config import Setting

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Gemini Live Voice")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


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
    }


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
