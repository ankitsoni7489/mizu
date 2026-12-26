import asyncio
import base64
import contextlib
import io
import json
import logging
import time
from urllib.parse import quote

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    UploadFile,
    status,
)
from fastapi.responses import StreamingResponse

from app.api.dependencies.auth import get_current_user
from app.repositories.conversation_repository import (
    DAILY_VOICE_LIMIT_DETAIL,
    conversation_repository,
)
from app.services.speech_to_text import (
    SUPPORTED_AUDIO_TYPES,
    collapse_repeated_words,
    normalize_audio_type,
)
from app.services.voice_service import process_voice_turn, stream_voice_turn

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/voice",
    tags=["Voice"],
)

MAX_AUDIO_SIZE = 15 * 1024 * 1024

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
                "Background voice task failed: task=%s",
                name,
                exc_info=(type(exc), exc, exc.__traceback__),
            )

    task.add_done_callback(_done)


async def drain_background_tasks(timeout: float = 5.0) -> None:
    if not _background_tasks:
        return
    pending = list(_background_tasks)
    _, still_pending = await asyncio.wait(pending, timeout=timeout)
    for task in still_pending:
        task.cancel()
    if still_pending:
        with contextlib.suppress(Exception):
            await asyncio.gather(*still_pending, return_exceptions=True)


def normalize_audio_content_type(content_type: str | None) -> str:
    """Remove optional codec parameters from the uploaded MIME type."""
    if not content_type:
        return ""
    return normalize_audio_type(content_type)


def _safe_header_quote(value: str) -> str:
    cleaned = value.replace("\r", " ").replace("\n", " ")
    return quote(cleaned, safe="")


async def ensure_daily_voice_available(user_id: str) -> int:
    is_limit_reached, remaining_seconds = (
        await conversation_repository.get_daily_usage_status(user_id)
    )
    if is_limit_reached:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=DAILY_VOICE_LIMIT_DETAIL,
        )
    return remaining_seconds


def _extract_history(history_result: object) -> list[dict[str, str]]:
    if (
        not isinstance(history_result, tuple)
        or len(history_result) != 2
        or history_result[0] is None
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )
    messages, _ = history_result
    return [
        {
            "role": message["role"],
            "content": collapse_repeated_words(str(message["content"])),
        }
        for message in messages
        if isinstance(message, dict)
        and message.get("role") in {"user", "assistant"}
        and message.get("content")
    ]


@router.post(
    "/{conversation_id}",
    summary="Send voice message to Mizu",
    responses={
        200: {
            "description": "Generated Mizu speech in WAV format."
        }
    },
)
async def send_voice_message(
    conversation_id: str,
    audio: UploadFile = File(...),
    current_user: dict = Depends(get_current_user),
):
    """Receive voice, process it through Mizu and return spoken audio."""
    user_id = current_user.get("_id")
    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authenticated user.",
        )

    user_id = str(user_id)
    filename = audio.filename or "recording.wav"
    content_type = normalize_audio_type(audio.content_type, filename)

    if content_type not in SUPPORTED_AUDIO_TYPES:
        await audio.close()
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported audio format: {audio.content_type}",
        )

    try:
        audio_data = await audio.read(MAX_AUDIO_SIZE + 1)
    finally:
        await audio.close()

    if not audio_data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Audio recording is empty.",
        )

    if len(audio_data) > MAX_AUDIO_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Audio recording exceeds the 15 MB limit.",
        )

    history_result, remaining_seconds = await asyncio.gather(
        conversation_repository.get_messages(
            conversation_id=conversation_id,
            user_id=user_id,
            skip=0,
            limit=50,
        ),
        ensure_daily_voice_available(user_id),
    )
    conversation_history = _extract_history(history_result)
    session_language_state: dict[str, object] = {}
    usage_session_id: str | None = None

    try:
        usage_session_id = (
            await conversation_repository.start_daily_voice_session(
                user_id=user_id,
                conversation_id=conversation_id,
            )
        )

        result = await process_voice_turn(
            audio_data=audio_data,
            filename=filename,
            content_type=content_type,
            conversation_history=conversation_history,
            user_id=user_id,
            session_language_state=session_language_state,
        )
        transcript = collapse_repeated_words(str(result.get("transcript") or ""))
        reply = collapse_repeated_words(str(result.get("reply") or ""))
        audio_bytes = result.get("audio")
        if not isinstance(audio_bytes, (bytes, bytearray)) or not audio_bytes:
            raise RuntimeError("Voice turn returned empty audio.")

        _fire_and_forget(
            conversation_repository.add_message(
                conversation_id=conversation_id,
                user_id=user_id,
                role="user",
                content=transcript,
            ),
            name="mizu-save-user-msg",
        )
        _fire_and_forget(
            conversation_repository.add_message(
                conversation_id=conversation_id,
                user_id=user_id,
                role="assistant",
                content=reply,
            ),
            name="mizu-save-assistant-msg",
        )

        session_to_close = usage_session_id
        usage_session_id = None

        async def _finish_session() -> None:
            if session_to_close is not None:
                with contextlib.suppress(Exception):
                    await conversation_repository.end_daily_voice_session(
                        user_id=user_id,
                        session_id=session_to_close,
                    )

        _fire_and_forget(_finish_session(), name="mizu-end-voice-session")

        headers = {
            "X-Conversation-Id": conversation_id,
            "X-Transcript": _safe_header_quote(transcript),
            "X-Mizu-Reply": _safe_header_quote(reply),
            "X-Mizu-Mode": str(result.get("mode") or "voice"),
            "X-Remaining-Seconds": str(remaining_seconds),
            "Content-Disposition": 'inline; filename="mizu_response.wav"',
            "Cache-Control": "no-store",
            "Access-Control-Expose-Headers": (
                "X-Conversation-Id, X-Transcript, "
                "X-Mizu-Reply, X-Mizu-Mode, X-Remaining-Seconds"
            ),
        }

        return StreamingResponse(
            io.BytesIO(bytes(audio_bytes)),
            media_type="audio/wav",
            headers=headers,
        )

    except HTTPException:
        raise
    except Exception:
        logger.exception("Mizu voice processing failed.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Mizu voice service is temporarily unavailable.",
        )
    finally:
        if usage_session_id is not None:
            with contextlib.suppress(Exception):
                await conversation_repository.end_daily_voice_session(
                    user_id=user_id,
                    session_id=usage_session_id,
                )


@router.post(
    "/{conversation_id}/stream",
    summary="Stream Mizu voice response progressively",
)
async def stream_voice_message(
    conversation_id: str,
    audio: UploadFile = File(...),
    current_user: dict = Depends(get_current_user),
):
    """Stream NDJSON metadata and independently playable audio segments."""
    user_id = current_user.get("_id")
    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authenticated user.",
        )

    user_id = str(user_id)
    filename = audio.filename or "recording.wav"
    content_type = normalize_audio_type(audio.content_type, filename)
    upload_validation_started = time.perf_counter()

    if content_type not in SUPPORTED_AUDIO_TYPES:
        await audio.close()
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported audio format: {audio.content_type}",
        )

    try:
        audio_data = await audio.read(MAX_AUDIO_SIZE + 1)
    finally:
        await audio.close()

    if not audio_data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Audio recording is empty.",
        )

    if len(audio_data) > MAX_AUDIO_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Audio recording exceeds the 15 MB limit.",
        )

    logger.info(
        "Mizu voice stage completed: stage=audio_upload_validation "
        "transport=http_stream duration_ms=%.2f audio_bytes=%d",
        (time.perf_counter() - upload_validation_started) * 1000,
        len(audio_data),
    )

    history_result, remaining_seconds = await asyncio.gather(
        conversation_repository.get_messages(
            conversation_id=conversation_id,
            user_id=user_id,
            skip=0,
            limit=50,
        ),
        ensure_daily_voice_available(user_id),
    )
    history = _extract_history(history_result)
    session_language_state: dict[str, object] = {}

    async def event_stream():
        usage_session_id: str | None = None

        try:
            usage_session_id = (
                await conversation_repository.start_daily_voice_session(
                    user_id=user_id,
                    conversation_id=conversation_id,
                )
            )

            async for event in stream_voice_turn(
                audio_data=audio_data,
                filename=filename,
                content_type=content_type,
                conversation_history=history,
                user_id=user_id,
                audio_output_format="mp3",
                session_language_state=session_language_state,
            ):
                event_type = event.get("type")

                if event_type == "metadata":
                    transcript = collapse_repeated_words(
                        str(event.get("transcript") or "")
                    )
                    event = {**event, "transcript": transcript}
                    _fire_and_forget(
                        conversation_repository.add_message(
                            conversation_id=conversation_id,
                            user_id=user_id,
                            role="user",
                            content=transcript,
                        ),
                        name="mizu-save-user-transcript",
                    )

                elif event_type == "complete":
                    reply = collapse_repeated_words(
                        str(event.get("reply") or "")
                    )
                    _fire_and_forget(
                        conversation_repository.add_message(
                            conversation_id=conversation_id,
                            user_id=user_id,
                            role="assistant",
                            content=reply,
                        ),
                        name="mizu-save-assistant-reply",
                    )
                    session_to_close = usage_session_id
                    usage_session_id = None
                    if session_to_close is not None:
                        with contextlib.suppress(Exception):
                            await conversation_repository.end_daily_voice_session(
                                user_id=user_id,
                                session_id=session_to_close,
                            )
                    last_remaining = remaining_seconds
                    with contextlib.suppress(Exception):
                        _, last_remaining = (
                            await conversation_repository.get_daily_usage_status(
                                user_id
                            )
                        )
                    event = {
                        **event,
                        "reply": reply,
                        "remaining_seconds": last_remaining,
                    }

                elif event_type == "audio":
                    raw_audio = event.get("audio")
                    if not isinstance(raw_audio, (bytes, bytearray)) or not raw_audio:
                        continue
                    event = {
                        **event,
                        "audio": base64.b64encode(bytes(raw_audio)).decode("ascii"),
                    }

                yield (
                    json.dumps(
                        event,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                ).encode("utf-8")

        except HTTPException as exc:
            yield (
                json.dumps(
                    {
                        "type": "error",
                        "status_code": exc.status_code,
                        "message": str(exc.detail),
                    },
                    separators=(",", ":"),
                )
                + "\n"
            ).encode("utf-8")

        except Exception:
            logger.exception("Mizu progressive voice processing failed.")
            error_event = {
                "type": "error",
                "status_code": status.HTTP_503_SERVICE_UNAVAILABLE,
                "message": "Mizu could not complete the voice response.",
            }
            yield (json.dumps(error_event, separators=(",", ":")) + "\n").encode("utf-8")

        finally:
            if usage_session_id is not None:
                with contextlib.suppress(Exception):
                    await conversation_repository.end_daily_voice_session(
                        user_id=user_id,
                        session_id=usage_session_id,
                    )

    return StreamingResponse(
        event_stream(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",
        },
    )