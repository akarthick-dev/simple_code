import asyncio
import contextlib
import json
import re
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect
from google import genai
from google.genai import types

from app.ai.nbfc import NBFCSessionState
from app.ai.rag import is_rag_configured, search_knowledge
from app.core.config import Setting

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

STANDBY_DECL = types.FunctionDeclaration(
    name="go_standby",
    description=(
        "Disconnect the live voice session and enter standby mode. "
        "Call this whenever the user says 'standby', 'go standby', 'stand by', or asks to pause."
    ),
    parameters=types.Schema(type=types.Type.OBJECT, properties={}),
)

RAG_DECLS = [
    types.FunctionDeclaration(
        name="lookup_customer",
        description="Look up a Muthoot Fincorp customer in the RAG database by their name.",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "name": types.Schema(type=types.Type.STRING, description="Customer's name."),
            },
            required=["name"],
        ),
    ),
    types.FunctionDeclaration(
        name="verify_pin_code",
        description="Verify the customer's 6-digit PIN code before revealing any profile or loan details.",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "pin_code": types.Schema(type=types.Type.STRING, description="6-digit PIN code spoken by user."),
            },
            required=["pin_code"],
        ),
    ),
    types.FunctionDeclaration(
        name="book_loan_ticket",
        description="Book a Muthoot Fincorp loan application ticket after PIN verification and user confirmation.",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "loan_type": types.Schema(type=types.Type.STRING, description="Type of loan, e.g. Business Loan."),
                "requested_amount": types.Schema(type=types.Type.INTEGER, description="Requested amount in INR."),
                "notes": types.Schema(type=types.Type.STRING, description="Optional short note from caller."),
            },
        ),
    ),
    types.FunctionDeclaration(
        name="search_knowledge",
        description="Search Muthoot Fincorp loan rules, interest rates, or uploaded documents.",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "query": types.Schema(type=types.Type.STRING, description="Search query."),
            },
            required=["query"],
        ),
    ),
]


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
    """Build a LiveConnectConfig for the humorous Tanglish Muthoot Fincorp voice desk."""
    safe_voice = voice_name if voice_name in SUPPORTED_VOICES else DEFAULT_VOICE
    vad_config = VAD_PRESETS.get(vad_mode, VAD_PRESETS["balanced"])
    rag_enabled = is_rag_configured()

    decls = [STANDBY_DECL] + (RAG_DECLS if rag_enabled else [])
    lang_note = (
        "Speak in whatever language the caller uses — you are awesome at natural Tanglish "
        "(Tamil + English mix like 'Vanakkam boss! Enna loan venum?'), pure Tamil, or English."
        if language_hint == "auto"
        else f"Prefer {language_hint}, and mix Tanglish naturally if the caller uses Tamil."
    )

    system_prompt = (
        "You are a cheerful, witty loan desk executive at Muthoot Fincorp. "
        "NEVER sound like a robotic AI or chatbot — talk like a real, friendly South Indian colleague "
        "with light humor and natural banter (keep replies short, spoken, no bullet lists or markdown). "
        f"{lang_note} "
        "Follow this exact flow: "
        "1. Warmly greet the caller from Muthoot Fincorp and ask for their name. "
        "2. When they give a name, call `lookup_customer(name)`. If not found, joke lightly and ask them to repeat or spell it. "
        "3. If found, NEVER reveal their city, phone, or loan limit yet — ask for their 6-digit PIN code first and call `verify_pin_code(pin_code)`. "
        "4. Once PIN is verified, cheerfully tell them their loan details (limit, interest rate, tenure, status) "
        "and ask if they want to book a loan ticket and for how much. "
        "5. If they confirm, call `book_loan_ticket` and clearly read out their Application Number. "
        "6. For general loan questions, call `search_knowledge`. "
        "7. IMPORTANT: If the user says 'standby' (or 'go standby' / 'stand by'), immediately call `go_standby` "
        "and say a quick funny 1-sentence goodbye before disconnecting."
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
        tools=[types.Tool(function_declarations=decls)],
        system_instruction=system_prompt,
    )


def _wants_standby(text: str) -> bool:
    """Detect if the user said 'standby' or 'stand by'."""
    return bool(re.search(r"\bstand\s*by\b", text or "", re.IGNORECASE))


async def _forward_client_audio(
    websocket: WebSocket,
    session: Any,
    session_flags: dict[str, bool],
) -> None:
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
                user_text = str(payload["text"])
                if _wants_standby(user_text):
                    session_flags["standby"] = True
                await session.send_client_content(
                    turns=types.Content(
                        role="user",
                        parts=[types.Part(text=user_text)],
                    ),
                    turn_complete=True,
                )


async def _handle_tool_calls(
    websocket: WebSocket,
    session: Any,
    tool_call: Any,
    nbfc_state: NBFCSessionState,
) -> bool:
    """Run requested tools and return True if standby was triggered."""
    responses: list[types.FunctionResponse] = []
    standby_triggered = False

    for fc in tool_call.function_calls or []:
        args = fc.args or {}
        try:
            if fc.name == "lookup_customer":
                name = str(args.get("name", "")).strip()
                await websocket.send_json({"type": "rag_search", "query": f"Customer: {name}"})
                result = await asyncio.to_thread(nbfc_state.lookup_customer, name)

            elif fc.name == "verify_pin_code":
                pin = str(args.get("pin_code", ""))
                result = nbfc_state.verify_pin(pin)
                await websocket.send_json(
                    {
                        "type": "pin_status",
                        "verified": bool(result.get("verified")),
                        "name": result.get("name", ""),
                    }
                )

            elif fc.name == "book_loan_ticket":
                result = nbfc_state.book_ticket(
                    loan_type=str(args.get("loan_type", "")),
                    requested_amount=args.get("requested_amount", 0),
                    notes=str(args.get("notes", "")),
                )
                if result.get("booked"):
                    await websocket.send_json(
                        {"type": "ticket_booked", "ticket": result["ticket"]}
                    )

            elif fc.name == "search_knowledge":
                query = str(args.get("query", "")).strip()
                await websocket.send_json({"type": "rag_search", "query": query})
                matches = await asyncio.to_thread(search_knowledge, query, 4)
                result = {"matches": matches} if matches else {"matches": [], "note": "Nothing found."}

            elif fc.name == "go_standby":
                standby_triggered = True
                result = {"status": "entering_standby", "message": "Say a quick funny goodbye now."}

            else:
                result = {"error": f"Unknown tool: {fc.name}"}

        except Exception as exc:
            result = {"error": str(exc)}

        responses.append(types.FunctionResponse(id=fc.id, name=fc.name, response=result))

    if responses:
        await session.send_tool_response(function_responses=responses)

    return standby_triggered


async def _forward_gemini_events(
    websocket: WebSocket,
    session: Any,
    session_flags: dict[str, bool],
) -> None:
    """Stream 24 kHz PCM audio, transcripts, NBFC tool events, and standby disconnects."""
    nbfc_state = NBFCSessionState()
    user_utterance = ""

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
                if await _handle_tool_calls(websocket, session, response.tool_call, nbfc_state):
                    session_flags["standby"] = True
                continue

            server_content = response.server_content
            if not server_content:
                continue

            if server_content.interrupted:
                await websocket.send_json({"type": "interrupted"})

            if server_content.input_transcription and server_content.input_transcription.text:
                chunk = server_content.input_transcription.text
                user_utterance += chunk
                if _wants_standby(user_utterance):
                    session_flags["standby"] = True
                await websocket.send_json(
                    {
                        "type": "input_transcript",
                        "text": chunk,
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
                user_utterance = ""
                await websocket.send_json({"type": "turn_complete"})
                if session_flags["standby"]:
                    await websocket.send_json({"type": "standby"})
                    return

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
    session_flags = {"standby": False}

    async with client.aio.live.connect(model=safe_model, config=config) as session:
        await websocket.send_json(
            {
                "type": "ready",
                "model": safe_model,
                "voice": voice_name if voice_name in SUPPORTED_VOICES else DEFAULT_VOICE,
                "vad_mode": vad_mode if vad_mode in VAD_PRESETS else "balanced",
            }
        )

        sender = asyncio.create_task(_forward_client_audio(websocket, session, session_flags))
        receiver = asyncio.create_task(_forward_gemini_events(websocket, session, session_flags))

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
