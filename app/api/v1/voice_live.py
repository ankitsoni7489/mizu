import asyncio
import base64
import contextlib
import hashlib
import json
import logging
import math
import ssl
import time
from pathlib import PurePath
from typing import Any

import httpx
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from google import genai
from google.genai import types

from app.core.config import settings
from app.repositories.conversation_repository import (
    DAILY_VOICE_LIMIT_DETAIL,
    conversation_repository,
)
from app.repositories.voice_session_repository import voice_session_repository
from app.services.acoustic_emotion_service import sanitize_vocal_cue
from app.services.speech_to_text import (
    SUPPORTED_AUDIO_TYPES,
    collapse_repeated_words,
    normalize_audio_type,
)
from app.services.voice_context_cache import voice_context_cache
from app.services.voice_service import stream_voice_turn

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Live Voice"])

MAX_AUDIO_BYTES = settings.max_audio_size_bytes
MAX_AUDIO_CHUNKS = 2000
MAX_CONTROL_MESSAGE_BYTES = 16 * 1024
AUTH_TIMEOUT_SECONDS = 10
AUDIO_TIMEOUT_SECONDS = 60
GEMINI_CONNECT_TIMEOUT_SECONDS = 8.0
GEMINI_CLOSE_TIMEOUT_SECONDS = 3.0
USAGE_STATUS_REFRESH_SECONDS = 15
MAX_FILENAME_LENGTH = 100
LIVE_HISTORY_LIMIT = 4
LIVE_CONTEXT_WARM_TIMEOUT_SECONDS = 0.35

DEFAULT_FILENAME = "recording.webm"
DEFAULT_CONTENT_TYPE = "audio/webm"

ALLOWED_EXTENSIONS = {
    ".mp3",
    ".mpeg",
    ".mp4",
    ".m4a",
    ".wav",
    ".webm",
    ".ogg",
    ".flac",
    ".aac",
}

_background_tasks: set[asyncio.Task] = set()


def _fire_and_forget(coro, *, name: str) -> None:
    task = asyncio.create_task(coro, name=name)
    _background_tasks.add(task)

    def _done(done_task: asyncio.Task) -> None:
        _background_tasks.discard(done_task)
        if done_task.cancelled():
            return
        exc = done_task.exception()
        if exc is not None:
            logger.error(
                "Live voice background task failed: task=%s",
                name,
                exc_info=(type(exc), exc, exc.__traceback__),
            )

    task.add_done_callback(_done)


async def drain_live_background_tasks(timeout: float = 5.0) -> None:
    if not _background_tasks:
        return
    pending = list(_background_tasks)
    _, still_pending = await asyncio.wait(pending, timeout=timeout)
    for task in still_pending:
        task.cancel()
    if still_pending:
        with contextlib.suppress(Exception):
            await asyncio.gather(*still_pending, return_exceptions=True)


async def _warm_context_cache(user_id: str) -> tuple[str, str]:
    """Warm memory and identity caches in the background on session start."""
    memory_ctx = ""
    identity_ctx = ""
    with contextlib.suppress(Exception):
        from app.services.voice_service import (
            get_voice_identity_context,
            get_voice_memory_context,
        )

        memory_raw, identity_raw = await asyncio.wait_for(
            asyncio.gather(
                get_voice_memory_context(user_id),
                get_voice_identity_context(user_id),
            ),
            timeout=LIVE_CONTEXT_WARM_TIMEOUT_SECONDS,
        )
        memory_ctx = str(memory_raw or "").strip()
        identity_ctx = str(identity_raw or "").strip()
    return memory_ctx, identity_ctx


def _build_gemini_live_system_instruction(
    *,
    history: list[dict[str, str]],
    page_context: dict[str, object] | None,
    memory_ctx: str,
    identity_ctx: str,
    include_overview: bool = False,
) -> str:
    parts = [
        (
            "You are Mizu, a warm, concise female voice companion with a soft, "
            "natural tone. Reply briefly in the user's language (English, Hindi, "
            "or Hinglish) without stuttering or repeated words."
        ),
    ]
    if include_overview and settings.eternia_overview_context:
        parts.append(settings.eternia_overview_context[:800])
    if identity_ctx:
        parts.append(f"User identity:\n{identity_ctx[:400]}")
    if memory_ctx:
        parts.append(f"Memory:\n{memory_ctx[:400]}")
    if page_context:
        parts.append(
            f"UI context: {json.dumps(page_context, ensure_ascii=False)[:300]}"
        )
    if history:
        recent = history[-LIVE_HISTORY_LIMIT:]
        lines = [
            f"{item['role'].upper()}: {collapse_repeated_words(item['content'])[:220]}"
            for item in recent
        ]
        parts.append("Recent turns:\n" + "\n".join(lines))
    return "\n\n".join(parts)


def _build_gemini_live_config(
    system_instruction: str,
    *,
    enable_transcriptions: bool = False,
) -> types.LiveConnectConfig:
    voice_name = (settings.gemini_live_voice_name or "Aoede").strip()
    speech_config = types.SpeechConfig(
        voice_config=types.VoiceConfig(
            prebuilt_voice_config=types.PrebuiltVoiceConfig(
                voice_name=voice_name,
            )
        )
    )
    return types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        speech_config=speech_config,
        system_instruction=types.Content(
            parts=[types.Part.from_text(text=system_instruction)]
        ),
        input_audio_transcription=(
            types.AudioTranscriptionConfig() if enable_transcriptions else None
        ),
        output_audio_transcription=(
            types.AudioTranscriptionConfig() if enable_transcriptions else None
        ),
    )


async def _run_gemini_live_relay(
    *,
    websocket: WebSocket,
    user_id: str,
    conversation_id: str,
    quota_deadline: float,
    event_loop: asyncio.AbstractEventLoop,
) -> None:
    """Option A relay: Gemini Live native audio I/O with FastAPI session/persistence authority."""
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured for gemini_live.")

    enable_transcriptions = bool(
        getattr(settings, "gemini_live_enable_transcriptions", False)
    )

    session_history: list[dict[str, str]] = []
    memory_ctx = ""
    identity_ctx = ""
    page_context: dict[str, object] | None = None
    active_turn_id: int | str = 0
    turn_seq = 0
    turn_started_at = 0.0
    first_audio_logged = False
    audio_streaming_active = False
    interrupted_for_turn = False
    current_user_transcript_parts: list[str] = []
    current_assistant_parts: list[str] = []
    persisted_turn_keys: set[str] = set()
    send_lock = asyncio.Lock()
    gemini_lock = asyncio.Lock()
    last_outbound_activity = event_loop.time()
    socket_closed = False

    async def safe_send_json(payload: dict[str, Any]) -> bool:
        if socket_closed:
            return False
        async with send_lock:
            if socket_closed:
                return False
            try:
                await websocket.send_json(payload)
                return True
            except Exception:
                return False

    async def safe_close_socket(code: int) -> None:
        nonlocal socket_closed
        async with send_lock:
            if socket_closed:
                return
            socket_closed = True
            with contextlib.suppress(Exception):
                await websocket.close(code=code)

    def _persist_turn_if_any(
        turn_id: int | str,
        user_text: str,
        assistant_text: str,
    ) -> None:
        cleaned_user = collapse_repeated_words(user_text).strip()
        cleaned_assistant = collapse_repeated_words(assistant_text).strip()
        if not cleaned_user and not cleaned_assistant:
            return
        dedupe_key = hashlib.sha256(
            f"{turn_id}|{cleaned_user}|{cleaned_assistant}".encode("utf-8")
        ).hexdigest()
        if dedupe_key in persisted_turn_keys:
            return
        persisted_turn_keys.add(dedupe_key)
        if len(persisted_turn_keys) > 256:
            persisted_turn_keys.clear()
            persisted_turn_keys.add(dedupe_key)

        if cleaned_user:
            session_history.append({"role": "user", "content": cleaned_user})
        if cleaned_assistant:
            session_history.append({"role": "assistant", "content": cleaned_assistant})

        async def _persist() -> None:
            if cleaned_user:
                await conversation_repository.add_message(
                    conversation_id=conversation_id,
                    user_id=user_id,
                    role="user",
                    content=cleaned_user,
                )
            if cleaned_assistant:
                await conversation_repository.add_message(
                    conversation_id=conversation_id,
                    user_id=user_id,
                    role="assistant",
                    content=cleaned_assistant,
                )

        _fire_and_forget(_persist(), name="mizu-gemini-live-save-turn")

    api_version = (settings.gemini_live_api_version or "v1beta").strip()
    client = genai.Client(
        api_key=settings.gemini_api_key,
        http_options={"api_version": api_version},
    )

    state: dict[str, Any] = {
        "session": None,
        "recv_task": None,
        "keepalive_task": None,
        "ctx": None,
        "closing": False,
        "connecting": False,
    }

    async def _close_gemini_session_unlocked() -> None:
        current_task = asyncio.current_task()
        for key in ("recv_task", "keepalive_task"):
            task = state.get(key)
            if task is not None and task is not current_task and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await asyncio.wait_for(task, timeout=GEMINI_CLOSE_TIMEOUT_SECONDS)
            state[key] = None

        ctx = state.get("ctx")
        state["ctx"] = None
        state["session"] = None
        if ctx is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(
                    ctx.__aexit__(None, None, None),
                    timeout=GEMINI_CLOSE_TIMEOUT_SECONDS,
                )

    async def _close_gemini_session() -> None:
        async with gemini_lock:
            await _close_gemini_session_unlocked()

    async def _receive_from_gemini(session: Any) -> None:
        nonlocal current_user_transcript_parts, current_assistant_parts, interrupted_for_turn, first_audio_logged
        try:
            async for response in session.receive():
                if state["closing"] or socket_closed:
                    return
                if state.get("session") is not session:
                    return

                server_content = getattr(response, "server_content", None)
                if server_content is None:
                    continue

                turn_id_snapshot = active_turn_id

                if getattr(server_content, "interrupted", False):
                    spoken_prefix = collapse_repeated_words(
                        "".join(current_assistant_parts)
                    ).strip()
                    user_prefix = collapse_repeated_words(
                        "".join(current_user_transcript_parts)
                    ).strip()
                    _persist_turn_if_any(turn_id_snapshot, user_prefix, spoken_prefix)
                    current_user_transcript_parts = []
                    current_assistant_parts = []
                    interrupted_for_turn = True
                    await safe_send_json({
                        "type": "interrupted",
                        "turn_id": turn_id_snapshot,
                        "spoken_text": spoken_prefix,
                    })
                    continue

                input_tx = getattr(server_content, "input_transcription", None)
                if input_tx and getattr(input_tx, "text", None):
                    tx_text = collapse_repeated_words(input_tx.text)
                    current_user_transcript_parts.append(tx_text)
                    await safe_send_json({
                        "type": "transcript",
                        "turn_id": turn_id_snapshot,
                        "text": "".join(current_user_transcript_parts).strip(),
                        "is_final": False,
                    })

                model_turn = getattr(server_content, "model_turn", None)
                if model_turn and getattr(model_turn, "parts", None):
                    for part in model_turn.parts:
                        inline_data = getattr(part, "inline_data", None)
                        if inline_data and getattr(inline_data, "data", None):
                            if interrupted_for_turn:
                                continue
                            pcm_bytes = inline_data.data
                            if isinstance(pcm_bytes, str):
                                pcm_bytes = base64.b64decode(pcm_bytes)
                            if pcm_bytes:
                                if not first_audio_logged and turn_started_at > 0:
                                    first_audio_logged = True
                                    logger.info(
                                        "Mizu Live timing: turn=%s first_audio_ms=%.1f",
                                        turn_id_snapshot,
                                        (time.perf_counter() - turn_started_at) * 1000,
                                    )
                                await safe_send_json({
                                    "type": "audio",
                                    "turn_id": turn_id_snapshot,
                                    "format": "pcm_s16le",
                                    "sample_rate": settings.gemini_live_output_sample_rate,
                                    "audio": base64.b64encode(pcm_bytes).decode("ascii"),
                                })

                output_tx = getattr(server_content, "output_transcription", None)
                if output_tx and getattr(output_tx, "text", None):
                    out_text = collapse_repeated_words(output_tx.text)
                    current_assistant_parts.append(out_text)

                if getattr(server_content, "turn_complete", False):
                    final_user = collapse_repeated_words(
                        "".join(current_user_transcript_parts)
                    ).strip()
                    final_assistant = collapse_repeated_words(
                        "".join(current_assistant_parts)
                    ).strip()
                    current_user_transcript_parts = []
                    current_assistant_parts = []
                    interrupted_for_turn = False

                    if final_user:
                        await safe_send_json({
                            "type": "transcript",
                            "turn_id": turn_id_snapshot,
                            "text": final_user,
                            "is_final": True,
                        })
                    if final_assistant:
                        await safe_send_json({
                            "type": "response",
                            "turn_id": turn_id_snapshot,
                            "text": final_assistant,
                            "audio_format": "pcm_s16le",
                            "audio_available": True,
                            "audio_failures": 0,
                        })

                    _persist_turn_if_any(turn_id_snapshot, final_user, final_assistant)

                    remaining_seconds = max(
                        0,
                        math.ceil(quota_deadline - event_loop.time()),
                    )
                    await safe_send_json({
                        "type": "turn_complete",
                        "turn_id": turn_id_snapshot,
                        "remaining_seconds": remaining_seconds,
                    })
                    if remaining_seconds == 0:
                        await safe_send_json({
                            "type": "session_expired",
                            "detail": DAILY_VOICE_LIMIT_DETAIL,
                            "remaining_seconds": 0,
                        })
                        await safe_close_socket(4403)
                        return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if state["closing"] or socket_closed:
                return
            if state.get("session") is session:
                async with gemini_lock:
                    if state.get("session") is session:
                        state["session"] = None
                        state["ctx"] = None
            logger.warning("Gemini Live receive loop ended: %s", exc)
            await safe_send_json({
                "type": "error",
                "turn_id": active_turn_id,
                "detail": "Gemini Live stream interrupted; reconnecting on next turn.",
            })
            remaining_seconds = max(0, math.ceil(quota_deadline - event_loop.time()))
            await safe_send_json({
                "type": "turn_complete",
                "turn_id": active_turn_id,
                "remaining_seconds": remaining_seconds,
            })

    async def _keepalive_loop(session: Any) -> None:
        try:
            while not state["closing"] and not socket_closed:
                await asyncio.sleep(settings.gemini_live_idle_ping_seconds)
                if state["closing"] or socket_closed or audio_streaming_active or state["connecting"]:
                    continue
                if state.get("session") is not session:
                    return
                idle_for = event_loop.time() - last_outbound_activity
                if idle_for >= settings.gemini_live_idle_ping_seconds:
                    async with gemini_lock:
                        if (
                            state.get("session") is session
                            and not state["closing"]
                            and not audio_streaming_active
                        ):
                            try:
                                await session.send_realtime_input(
                                    activity_start=types.ActivityStart()
                                )
                                await session.send_realtime_input(
                                    activity_end=types.ActivityEnd()
                                )
                            except Exception as exc:
                                logger.warning(
                                    "Gemini Live keepalive ping failed; resetting session: %s",
                                    exc,
                                )
                                state["session"] = None
                                return
        except asyncio.CancelledError:
            raise

    async def _hydrate_context_background() -> None:
        nonlocal memory_ctx, identity_ctx
        with contextlib.suppress(Exception):
            history_result = await asyncio.wait_for(
                conversation_repository.get_messages(
                    conversation_id=conversation_id,
                    user_id=user_id,
                    skip=0,
                    limit=LIVE_HISTORY_LIMIT,
                ),
                timeout=LIVE_CONTEXT_WARM_TIMEOUT_SECONDS,
            )
            if (
                isinstance(history_result, tuple)
                and len(history_result) == 2
                and history_result[0] is not None
                and not session_history
            ):
                messages, _ = history_result
                session_history.extend(
                    {
                        "role": item["role"],
                        "content": collapse_repeated_words(item["content"]),
                    }
                    for item in messages
                    if isinstance(item, dict)
                    and item.get("role") in ("user", "assistant")
                    and item.get("content")
                )
        memory_ctx, identity_ctx = await _warm_context_cache(user_id)

    async def _ensure_gemini_session(force_reconnect: bool = False) -> Any:
        async with gemini_lock:
            if force_reconnect:
                await _close_gemini_session_unlocked()
            if state["session"] is not None:
                return state["session"]

            state["connecting"] = True
            try:
                system_instruction = _build_gemini_live_system_instruction(
                    history=session_history,
                    page_context=page_context,
                    memory_ctx=memory_ctx,
                    identity_ctx=identity_ctx,
                    include_overview=bool(page_context),
                )
                config = _build_gemini_live_config(
                    system_instruction,
                    enable_transcriptions=enable_transcriptions,
                )
                ctx = client.aio.live.connect(
                    model=settings.gemini_live_model,
                    config=config,
                )
                session = await asyncio.wait_for(
                    ctx.__aenter__(),
                    timeout=GEMINI_CONNECT_TIMEOUT_SECONDS,
                )
                state["ctx"] = ctx
                state["session"] = session
                state["recv_task"] = asyncio.create_task(
                    _receive_from_gemini(session),
                    name="mizu-gemini-live-recv",
                )
                state["keepalive_task"] = asyncio.create_task(
                    _keepalive_loop(session),
                    name="mizu-gemini-live-keepalive",
                )
                return session
            finally:
                state["connecting"] = False

    async def _send_to_gemini(send_fn: Any) -> bool:
        nonlocal last_outbound_activity
        for attempt in range(2):
            session = await _ensure_gemini_session(force_reconnect=(attempt == 1))
            try:
                async with gemini_lock:
                    if state.get("session") is not session or state["closing"]:
                        continue
                    await send_fn(session)
                last_outbound_activity = event_loop.time()
                return True
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Gemini Live send failed (attempt %d/2): %s",
                    attempt + 1,
                    exc,
                )
                async with gemini_lock:
                    if state.get("session") is session:
                        state["session"] = None
                if attempt == 1:
                    return False
        return False

    try:
        connect_started = time.perf_counter()
        await _ensure_gemini_session()
        logger.info(
            "Gemini Live session ready: conversation_id=%s connect_ms=%.1f voice=%s transcriptions=%s",
            conversation_id,
            (time.perf_counter() - connect_started) * 1000,
            settings.gemini_live_voice_name or "Aoede",
            enable_transcriptions,
        )
        _fire_and_forget(
            _hydrate_context_background(),
            name="mizu-gemini-live-hydrate-context",
        )

        while not socket_closed:
            remaining_seconds = max(0, math.ceil(quota_deadline - event_loop.time()))
            if remaining_seconds == 0:
                await safe_send_json({
                    "type": "session_expired",
                    "detail": DAILY_VOICE_LIMIT_DETAIL,
                    "remaining_seconds": 0,
                })
                await safe_close_socket(4403)
                return

            try:
                message = await asyncio.wait_for(
                    websocket.receive(),
                    timeout=min(AUDIO_TIMEOUT_SECONDS, max(1, remaining_seconds)),
                )
            except asyncio.TimeoutError:
                continue

            if message["type"] == "websocket.disconnect":
                socket_closed = True
                return

            if message.get("bytes") is not None:
                chunk = message["bytes"]
                if not chunk or len(chunk) > MAX_AUDIO_BYTES:
                    continue
                mime_type = f"audio/pcm;rate={settings.gemini_live_input_sample_rate}"
                sent = await _send_to_gemini(
                    lambda s, c=chunk, m=mime_type: s.send_realtime_input(
                        audio=types.Blob(data=c, mime_type=m)
                    )
                )
                if not sent:
                    await safe_send_json({
                        "type": "error",
                        "turn_id": active_turn_id,
                        "detail": "Gemini Live audio stream disconnected; try speaking again.",
                    })
                continue

            control_text = message.get("text")
            if not isinstance(control_text, str):
                continue
            if len(control_text.encode("utf-8")) > MAX_CONTROL_MESSAGE_BYTES:
                await safe_send_json({"type": "error", "detail": "Control message exceeds maximum size."})
                await safe_close_socket(1009)
                return

            try:
                event = json.loads(control_text)
            except ValueError:
                await safe_send_json({"type": "error", "detail": "Invalid JSON control message."})
                continue

            if not isinstance(event, dict):
                await safe_send_json({
                    "type": "error",
                    "detail": "Control message must be a JSON object.",
                })
                continue

            event_type = event.get("type")

            if event_type == "start_audio":
                raw_turn_id = event.get("turn_id")
                turn_seq += 1
                active_turn_id = (
                    raw_turn_id
                    if isinstance(raw_turn_id, (int, str)) and not isinstance(raw_turn_id, bool)
                    else turn_seq
                )
                raw_ctx = event.get("page_context")
                if isinstance(raw_ctx, dict):
                    page_context = raw_ctx
                interrupted_for_turn = False
                first_audio_logged = False
                turn_started_at = 0.0
                current_user_transcript_parts = []
                current_assistant_parts = []
                audio_streaming_active = True

                sent = await _send_to_gemini(
                    lambda s: s.send_realtime_input(activity_start=types.ActivityStart())
                )
                if not sent:
                    audio_streaming_active = False
                    await safe_send_json({
                        "type": "error",
                        "turn_id": active_turn_id,
                        "detail": "Unable to start Gemini Live turn; try speaking again.",
                    })
                    continue
                await safe_send_json({"type": "audio_started", "turn_id": active_turn_id})

            elif event_type == "end_audio":
                audio_streaming_active = False
                sent = await _send_to_gemini(
                    lambda s: s.send_realtime_input(activity_end=types.ActivityEnd())
                )
                turn_started_at = time.perf_counter()
                first_audio_logged = False
                logger.info("Mizu Live timing: turn=%s event=end_audio sent=%s", active_turn_id, sent)
                if not sent:
                    await safe_send_json({
                        "type": "error",
                        "turn_id": active_turn_id,
                        "detail": "Gemini Live disconnected before finishing your turn.",
                    })
                    await safe_send_json({
                        "type": "turn_complete",
                        "turn_id": active_turn_id,
                        "remaining_seconds": max(0, math.ceil(quota_deadline - event_loop.time())),
                    })
                    continue
                await safe_send_json({"type": "processing", "turn_id": active_turn_id})

            elif event_type == "interrupt":
                req_turn_id = event.get("turn_id")
                target_turn_id = req_turn_id if req_turn_id is not None else active_turn_id
                spoken_prefix = collapse_repeated_words(
                    "".join(current_assistant_parts)
                ).strip()
                user_prefix = collapse_repeated_words(
                    "".join(current_user_transcript_parts)
                ).strip()
                _persist_turn_if_any(target_turn_id, user_prefix, spoken_prefix)
                current_user_transcript_parts = []
                current_assistant_parts = []
                interrupted_for_turn = True
                audio_streaming_active = False

                await safe_send_json({
                    "type": "interrupted",
                    "turn_id": target_turn_id,
                    "spoken_text": spoken_prefix,
                })

            elif event_type == "text":
                text_val = event.get("text")
                if isinstance(text_val, str) and text_val.strip():
                    raw_turn_id = event.get("turn_id")
                    turn_seq += 1
                    active_turn_id = (
                        raw_turn_id
                        if isinstance(raw_turn_id, (int, str)) and not isinstance(raw_turn_id, bool)
                        else turn_seq
                    )
                    interrupted_for_turn = False
                    audio_streaming_active = False
                    current_user_transcript_parts = [text_val.strip()]
                    current_assistant_parts = []
                    sent = await _send_to_gemini(
                        lambda s, t=text_val.strip(): s.send_realtime_input(text=t)
                    )
                    turn_started_at = time.perf_counter()
                    first_audio_logged = False
                    logger.info("Mizu Live timing: turn=%s event=text sent=%s", active_turn_id, sent)
                    if not sent:
                        await safe_send_json({
                            "type": "error",
                            "turn_id": active_turn_id,
                            "detail": "Gemini Live disconnected while sending text.",
                        })
                        await safe_send_json({
                            "type": "turn_complete",
                            "turn_id": active_turn_id,
                            "remaining_seconds": max(0, math.ceil(quota_deadline - event_loop.time())),
                        })
                        continue
                    await safe_send_json({"type": "processing", "turn_id": active_turn_id})

            elif event_type == "close":
                audio_streaming_active = False
                await safe_close_socket(1000)
                return
    finally:
        state["closing"] = True
        spoken_prefix = collapse_repeated_words("".join(current_assistant_parts)).strip()
        user_prefix = collapse_repeated_words("".join(current_user_transcript_parts)).strip()
        _persist_turn_if_any(active_turn_id, user_prefix, spoken_prefix)
        await _close_gemini_session()


@router.websocket("/voice/live")
async def live_voice(websocket: WebSocket):
    origin = websocket.headers.get("origin")
    if origin is not None and origin not in settings.cors_origins:
        logger.warning(
            "Live voice: WebSocket origin rejected. origin=%r allowed=%r",
            origin,
            settings.cors_origins,
        )
        await websocket.close(code=1008)
        return

    await websocket.accept()
    logger.info("Live voice: WebSocket accepted; awaiting authentication.")

    processing_task: asyncio.Task | None = None
    usage_session_id: str | None = None
    user_id: str | None = None

    try:
        # 1. Authenticate using the single-use session ticket.
        try:
            auth_frame = await asyncio.wait_for(
                websocket.receive(),
                timeout=AUTH_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            await websocket.close(code=4401)
            return

        if auth_frame.get("type") == "websocket.disconnect":
            return

        auth_text = auth_frame.get("text")
        if not isinstance(auth_text, str):
            await websocket.close(code=4401)
            return
        if len(auth_text.encode("utf-8")) > MAX_CONTROL_MESSAGE_BYTES:
            await websocket.close(code=1009)
            return
        try:
            auth_message = json.loads(auth_text)
        except json.JSONDecodeError:
            await websocket.close(code=4401)
            return

        if not isinstance(auth_message, dict) or auth_message.get("type") != "authenticate":
            await websocket.close(code=4401)
            return

        ticket = auth_message.get("ticket")
        if not isinstance(ticket, str) or not ticket.strip():
            await websocket.close(code=4401)
            return

        token_hash = hashlib.sha256(ticket.encode("utf-8")).hexdigest()
        session = await voice_session_repository.consume_ticket(token_hash)
        if session is None:
            await websocket.close(code=4401)
            return

        user_id = session["user_id"]
        conversation_id = session["conversation_id"]

        # 2. Verify conversation ownership and daily quota concurrently.
        conversation, (is_limit_reached, remaining_seconds) = (
            await asyncio.gather(
                conversation_repository.get_conversation(
                    conversation_id=conversation_id,
                    user_id=user_id,
                ),
                conversation_repository.get_daily_usage_status(user_id),
            )
        )

        if conversation is None:
            await websocket.close(code=4403)
            return

        if is_limit_reached:
            await websocket.send_json({
                "type": "session_expired",
                "detail": DAILY_VOICE_LIMIT_DETAIL,
                "remaining_seconds": 0,
            })
            await websocket.close(code=4403)
            return

        usage_session_id = (
            await conversation_repository.start_daily_voice_session(
                user_id=user_id,
                conversation_id=conversation_id,
            )
        )

        _fire_and_forget(
            _warm_context_cache(user_id),
            name="mizu-warm-voice-cache",
        )

        event_loop = asyncio.get_running_loop()
        quota_deadline = event_loop.time() + remaining_seconds

        use_gemini_live = (
            settings.voice_live_engine == "gemini_live"
            and bool(settings.gemini_api_key)
        )

        await websocket.send_json({
            "type": "session_ready",
            "conversation_id": conversation_id,
            "remaining_seconds": remaining_seconds,
            "engine": "gemini_live" if use_gemini_live else "legacy_pipeline",
            "output_sample_rate": (
                settings.gemini_live_output_sample_rate if use_gemini_live else None
            ),
        })

        if use_gemini_live:
            await _run_gemini_live_relay(
                websocket=websocket,
                user_id=user_id,
                conversation_id=conversation_id,
                quota_deadline=quota_deadline,
                event_loop=event_loop,
            )
            return

        # Legacy pipeline fallback (when VOICE_LIVE_ENGINE=legacy_pipeline).
        audio_chunks: list[bytes] = []
        total_bytes = 0
        chunk_count = 0
        filename = DEFAULT_FILENAME
        content_type = DEFAULT_CONTENT_TYPE
        audio_started = False
        active_turn_id: int | str | None = None
        page_context: dict[str, object] | None = None
        session_language_state: dict[str, object] = {}
        session_history: list[dict[str, str]] | None = None
        legacy_send_lock = asyncio.Lock()

        async def send_legacy_json(payload: dict[str, Any]) -> None:
            async with legacy_send_lock:
                await websocket.send_json(payload)

        async def process_audio_turn(
            audio_data: bytes,
            turn_filename: str,
            turn_content_type: str,
            turn_page_context: dict[str, object] | None,
            turn_id: int | str | None,
        ):
            nonlocal processing_task, session_history
            try:
                if session_history is None:
                    history_result = await conversation_repository.get_messages(
                        conversation_id=conversation_id,
                        user_id=user_id,
                        skip=0,
                        limit=12,
                    )
                    if (
                        not isinstance(history_result, tuple)
                        or len(history_result) != 2
                        or history_result[0] is None
                    ):
                        raise RuntimeError("Unable to retrieve conversation history.")
                    messages, _ = history_result
                    session_history = [
                        {
                            "role": item["role"],
                            "content": collapse_repeated_words(item["content"]),
                        }
                        for item in messages
                        if isinstance(item, dict)
                        and item.get("role") in ("user", "assistant")
                        and item.get("content")
                    ]
                history = list(session_history)
                transcript: str | None = None
                turn_completed = False

                async for event in stream_voice_turn(
                    audio_data=audio_data,
                    filename=turn_filename,
                    content_type=turn_content_type,
                    conversation_history=history,
                    user_id=user_id,
                    page_context=turn_page_context,
                    audio_output_format="mp3",
                    session_language_state=session_language_state,
                ):
                    event_type = event.get("type")
                    if event_type == "metadata":
                        event_transcript = event.get("transcript")
                        if not isinstance(event_transcript, str) or not event_transcript.strip():
                            raise RuntimeError("Voice service returned an empty transcript.")
                        transcript = collapse_repeated_words(event_transcript)
                        msg: dict[str, object] = {
                            "type": "transcript",
                            "text": transcript,
                            "mode": event.get("mode"),
                        }
                        if turn_id is not None:
                            msg["turn_id"] = turn_id
                        vocal_cue = sanitize_vocal_cue(event.get("vocal_cue"))
                        if vocal_cue is not None:
                            msg["vocal_cue"] = vocal_cue
                        await send_legacy_json(msg)
                    elif event_type == "audio":
                        audio_segment = event.get("audio")
                        if not isinstance(audio_segment, bytes) or not audio_segment:
                            raise RuntimeError("Voice service returned an invalid audio segment.")
                        await send_legacy_json({
                            "type": "audio",
                            "turn_id": turn_id,
                            "audio": base64.b64encode(audio_segment).decode("ascii"),
                        })
                    elif event_type == "complete":
                        raw_reply = event.get("reply")
                        if not isinstance(transcript, str) or not isinstance(raw_reply, str) or not raw_reply.strip():
                            raise RuntimeError("Voice service returned an incomplete turn.")
                        reply = collapse_repeated_words(raw_reply)
                        session_history.extend([
                            {"role": "user", "content": transcript},
                            {"role": "assistant", "content": reply},
                        ])

                        async def persist_completed_turn() -> None:
                            await conversation_repository.add_message(
                                conversation_id=conversation_id,
                                user_id=user_id,
                                role="user",
                                content=transcript,
                            )
                            await conversation_repository.add_message(
                                conversation_id=conversation_id,
                                user_id=user_id,
                                role="assistant",
                                content=reply,
                            )

                        _fire_and_forget(persist_completed_turn(), name="mizu-live-save-turn")
                        await send_legacy_json({
                            "type": "response",
                            "text": reply,
                            "mode": event.get("mode"),
                            "turn_id": turn_id,
                            "audio_format": event.get("audio_format", "mp3"),
                            "audio_available": event.get("audio_available", False),
                            "audio_failures": event.get("audio_failures", 0),
                        })
                        rem = max(0, math.ceil(quota_deadline - event_loop.time()))
                        await send_legacy_json({
                            "type": "turn_complete",
                            "turn_id": turn_id,
                            "remaining_seconds": rem,
                        })
                        turn_completed = True
                        break
                if not turn_completed:
                    raise RuntimeError("Voice service ended without completing the turn.")
            except asyncio.CancelledError:
                raise
            except Exception as error:
                logger.exception("Legacy live voice turn failed.")
                with contextlib.suppress(Exception):
                    await send_legacy_json({
                        "type": "error",
                        "detail": f"Mizu could not process this voice turn: {type(error).__name__}: {error}",
                        "turn_id": turn_id,
                    })
            finally:
                if processing_task is asyncio.current_task():
                    processing_task = None

        while True:
            if processing_task is not None and processing_task.done():
                processing_task = None
            try:
                message = await asyncio.wait_for(
                    websocket.receive(),
                    timeout=AUDIO_TIMEOUT_SECONDS,
                )
            except asyncio.TimeoutError:
                audio_started = False
                audio_chunks.clear()
                total_bytes = 0
                chunk_count = 0
                continue

            if message["type"] == "websocket.disconnect":
                return
            if message.get("bytes") is not None:
                if processing_task is not None:
                    continue
                if not audio_started:
                    await send_legacy_json({
                        "type": "error",
                        "detail": "Send start_audio before streaming audio bytes.",
                    })
                    continue
                chunk = message["bytes"]
                if not chunk:
                    continue
                if total_bytes + len(chunk) > MAX_AUDIO_BYTES or chunk_count + 1 > MAX_AUDIO_CHUNKS:
                    await send_legacy_json({
                        "type": "error",
                        "detail": "Audio exceeds maximum size limit.",
                    })
                    await websocket.close(code=1009)
                    return
                total_bytes += len(chunk)
                chunk_count += 1
                audio_chunks.append(chunk)
                continue
            control_text = message.get("text")
            if not isinstance(control_text, str):
                continue
            if len(control_text.encode("utf-8")) > MAX_CONTROL_MESSAGE_BYTES:
                await send_legacy_json({"type": "error", "detail": "Control message exceeds maximum size."})
                await websocket.close(code=1009)
                return
            try:
                event = json.loads(control_text)
            except ValueError:
                await send_legacy_json({"type": "error", "detail": "Invalid JSON control message."})
                continue
            if not isinstance(event, dict):
                await send_legacy_json({
                    "type": "error",
                    "detail": "Control message must be a JSON object.",
                })
                continue
            event_type = event.get("type")
            if event_type == "interrupt":
                if processing_task is not None and not processing_task.done():
                    processing_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await processing_task
                    processing_task = None
                await send_legacy_json({
                    "type": "interrupt_acknowledged",
                    "turn_id": event.get("turn_id"),
                })
            elif event_type == "start_audio":
                if processing_task is not None or audio_started:
                    continue
                raw_fn = event.get("filename", DEFAULT_FILENAME)
                raw_ct = event.get("content_type", DEFAULT_CONTENT_TYPE)
                safe_fn = PurePath(str(raw_fn).replace("\\", "/")).name[:MAX_FILENAME_LENGTH] or DEFAULT_FILENAME
                norm_ct = normalize_audio_type(str(raw_ct), safe_fn)
                if norm_ct not in SUPPORTED_AUDIO_TYPES:
                    await send_legacy_json({
                        "type": "error",
                        "detail": "Unsupported audio filename or content type.",
                    })
                    continue
                filename, content_type = safe_fn, norm_ct
                page_context = event.get("page_context") if isinstance(event.get("page_context"), dict) else None
                audio_chunks, total_bytes, chunk_count = [], 0, 0
                audio_started = True
                active_turn_id = event.get("turn_id")
                await send_legacy_json({"type": "audio_started", "turn_id": active_turn_id})
            elif event_type == "end_audio":
                if not audio_started or not audio_chunks:
                    continue
                audio_started = False
                audio_data = b"".join(audio_chunks)
                audio_chunks, total_bytes, chunk_count = [], 0, 0
                await send_legacy_json({"type": "processing", "turn_id": active_turn_id})
                processing_task = asyncio.create_task(
                    process_audio_turn(audio_data, filename, content_type, page_context, active_turn_id)
                )
            elif event_type == "close":
                await websocket.close(code=1000)
                return

    except WebSocketDisconnect:
        logger.info("Live voice client disconnected.")
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("Live voice session failed.")
        with contextlib.suppress(RuntimeError):
            await websocket.close(code=1011)
    finally:
        if processing_task is not None and not processing_task.done():
            processing_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await processing_task
        if usage_session_id is not None and user_id is not None:
            try:
                await conversation_repository.end_daily_voice_session(
                    user_id=user_id,
                    session_id=usage_session_id,
                )
            except (ssl.SSLError, httpx.TransportError, ConnectionError, TimeoutError):
                try:
                    await conversation_repository.end_daily_voice_session(
                        user_id=user_id,
                        session_id=usage_session_id,
                    )
                except Exception:
                    logger.error(
                        "Live voice usage-session cleanup retry failed; WebSocket teardown continues.",
                        exc_info=True,
                    )
            except Exception:
                logger.exception("Live voice usage-session cleanup failed.")


