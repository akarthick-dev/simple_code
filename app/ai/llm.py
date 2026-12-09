import asyncio
import contextlib
import json
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect
from google import genai
from google.genai import types

from app.ai.rag import is_rag_configured, search_knowledge
from app.core.config import Setting

RAG_TOOL = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="search_knowledge",
            description=(
                "Search the user's uploaded documents, notes, and knowledge base "
                "for relevant facts or answers."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(
                        type=types.Type.STRING,
                        description="Concise search query for the knowledge base.",
                    )
                },
                required=["query"],
            ),
        )
    ]
)

DEFAULT_LIVE_MODEL = "gemini-4-live"
DEFAULT_VOICE = "Leda"
SUPPORTED_LIVE_MODELS = (
    "gemini-4-live",
    "gemini-3.8-live",
    "gemini-2.5-flash-native-audio-latest",
)
SUPPORTED_VOICES = (
    "Leda",
    "Zephyr",
    "Achernar",
    "Laomedeia",
    "Aoede",
    "Sulafat",
    "Callirrhoe",
    "Kore",
    "Puck",
    "Charon",
    "Fenrir",
    "Orus",
)

VAD_PRESETS: dict[str, types.AutomaticActivityDetection] = {
    "balanced": types.AutomaticActivityDetection(
        disabled=False,
        start_of_speech_sensitivity=types.StartSensitivity.START_SENSITIVITY_HIGH,
        end_of_speech_sensitivity=types.EndSensitivity.END_SENSITIVITY_HIGH,
        prefix_padding_ms=150,
        silence_duration_ms=600,
    ),
    "patient": types.AutomaticActivityDetection(
        disabled=False,
        start_of_speech_sensitivity=types.StartSensitivity.START_SENSITIVITY_LOW,
        end_of_speech_sensitivity=types.EndSensitivity.END_SENSITIVITY_LOW,
        prefix_padding_ms=250,
        silence_duration_ms=1100,
    ),
}


def get_live_client() -> genai.Client:
    """Create a Gemini client configured for the v1beta Live API."""
    if not Setting.GEMINI_API_KEY:
        raise RuntimeError("GOOGLE_API_KEY is not configured (set it in .env or Space Secrets)")
    return genai.Client(
        api_key=Setting.GEMINI_API_KEY,
        http_options={"api_version": "v1beta"},
    )


def build_live_config(
    voice_name: str = DEFAULT_VOICE,
    vad_mode: str = "balanced",
    language_hint: str = "auto",
) -> types.LiveConnectConfig:
    """Build a LiveConnectConfig with native audio, VAD, and live transcripts."""
    safe_voice = voice_name if voice_name in SUPPORTED_VOICES else DEFAULT_VOICE
    vad_config = VAD_PRESETS.get(vad_mode, VAD_PRESETS["balanced"])

    language_rule = (
        "Always reply naturally and concisely in whatever language the user speaks."
        if language_hint == "auto"
        else f"Prefer responding in {language_hint} unless the user clearly switches languages."
    )

    rag_enabled = is_rag_configured()
    rag_rule = (
        " You also have access to `search_knowledge` for the user's uploaded notes and documents—"
        "call it whenever the user asks about their stored data, files, or specific facts."
        if rag_enabled
        else ""
    )

    return types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=safe_voice)
            )
        ),
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        realtime_input_config=types.RealtimeInputConfig(
            automatic_activity_detection=vad_config,
        ),
        context_window_compression=types.ContextWindowCompressionConfig(
            sliding_window=types.SlidingWindow(),
        ),
        tools=[RAG_TOOL] if rag_enabled else None,
        system_instruction=(
            "You are a helpful, natural voice assistant. Keep spoken responses clear, "
            "direct, and conversational without markdown or bullet lists. "
            + language_rule
            + rag_rule
        ),
    )


async def _forward_client_audio(websocket: WebSocket, session: Any) -> None:
    """Forward 16 kHz PCM microphone frames and text events from client to Gemini."""
    while True:
        message = await websocket.receive()
        if message["type"] == "websocket.disconnect":
            raise WebSocketDisconnect()

        pcm_bytes = message.get("bytes")
        if pcm_bytes:
            await session.send_realtime_input(
                audio=types.Blob(data=pcm_bytes, mime_type="audio/pcm;rate=16000")
            )
            continue

        raw_text = message.get("text")
        if not raw_text:
            continue

        with contextlib.suppress(json.JSONDecodeError):
            payload = json.loads(raw_text)
            if payload.get("type") == "text" and payload.get("text"):
                await session.send_client_content(
                    turns=types.Content(
                        role="user",
                        parts=[types.Part(text=str(payload["text"]))],
                    ),
                    turn_complete=True,
                )


async def _handle_tool_calls(websocket: WebSocket, session: Any, tool_call: Any) -> None:
    """Execute Gemini Live function calls (RAG search) and return tool responses."""
    responses: list[types.FunctionResponse] = []
    for fc in tool_call.function_calls or []:
        if fc.name == "search_knowledge":
            query = str((fc.args or {}).get("query", "")).strip()
            await websocket.send_json({"type": "rag_search", "query": query})
            try:
                matches = await asyncio.to_thread(search_knowledge, query, 4)
                payload: dict[str, Any] = (
                    {"matches": matches}
                    if matches
                    else {"matches": [], "note": "No matching information found in knowledge base."}
                )
            except Exception as exc:
                payload = {"error": str(exc)}
        else:
            payload = {"error": f"Unknown tool: {fc.name}"}

        responses.append(
            types.FunctionResponse(id=fc.id, name=fc.name, response=payload)
        )

    if responses:
        await session.send_tool_response(function_responses=responses)


async def _forward_gemini_events(websocket: WebSocket, session: Any) -> None:
    """Stream 24 kHz PCM audio, transcripts, tool calls, and VAD events to the client."""
    while True:
        received_any = False
        saw_tool_call = False
        async for response in session.receive():
            received_any = True
            if response.go_away:
                await websocket.send_json(
                    {
                        "type": "go_away",
                        "time_left": str(getattr(response.go_away, "time_left", "")),
                    }
                )

            if response.tool_call:
                saw_tool_call = True
                await _handle_tool_calls(websocket, session, response.tool_call)
                continue

            server_content = response.server_content
            if not server_content:
                continue

            if server_content.interrupted:
                await websocket.send_json({"type": "interrupted"})

            if server_content.input_transcription and server_content.input_transcription.text:
                await websocket.send_json(
                    {
                        "type": "input_transcript",
                        "text": server_content.input_transcription.text,
                        "finished": bool(server_content.input_transcription.finished),
                    }
                )

            if server_content.output_transcription and server_content.output_transcription.text:
                await websocket.send_json(
                    {
                        "type": "output_transcript",
                        "text": server_content.output_transcription.text,
                        "finished": bool(server_content.output_transcription.finished),
                    }
                )

            if server_content.model_turn and server_content.model_turn.parts:
                for part in server_content.model_turn.parts:
                    if (
                        part.inline_data
                        and part.inline_data.data
                        and "audio/pcm" in (part.inline_data.mime_type or "")
                    ):
                        await websocket.send_bytes(part.inline_data.data)

            if server_content.turn_complete and not saw_tool_call:
                await websocket.send_json({"type": "turn_complete"})

        if not received_any:
            break


async def relay_gemini_live_session(
    websocket: WebSocket,
    model: str = DEFAULT_LIVE_MODEL,
    voice_name: str = DEFAULT_VOICE,
    vad_mode: str = "balanced",
    language_hint: str = "auto",
) -> None:
    """Run a bidirectional Gemini Live audio session over a FastAPI WebSocket."""
    safe_model = model if model in SUPPORTED_LIVE_MODELS else DEFAULT_LIVE_MODEL
    config = build_live_config(
        voice_name=voice_name,
        vad_mode=vad_mode,
        language_hint=language_hint,
    )
    client = get_live_client()

    async with client.aio.live.connect(model=safe_model, config=config) as session:
        await websocket.send_json(
            {
                "type": "ready",
                "model": safe_model,
                "voice": voice_name if voice_name in SUPPORTED_VOICES else DEFAULT_VOICE,
                "vad_mode": vad_mode if vad_mode in VAD_PRESETS else "balanced",
            }
        )

        sender = asyncio.create_task(_forward_client_audio(websocket, session))
        receiver = asyncio.create_task(_forward_gemini_events(websocket, session))

        done, pending = await asyncio.wait(
            {sender, receiver},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        for task in done:
            exc = task.exception()
            if exc and not isinstance(exc, WebSocketDisconnect):
                raise exc
