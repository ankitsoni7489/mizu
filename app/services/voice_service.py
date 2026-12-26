import asyncio
import contextlib
import hashlib
import io
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
import wave
from collections.abc import AsyncIterator, Awaitable
from pathlib import Path
from typing import Literal, TypeVar

from app.modules.conversation_modes import ConversationMode, detect_conversation_mode
from app.repositories.user_repository import user_repository
from app.services.acoustic_emotion_service import (
    analyze_vocal_delivery,
    sanitize_vocal_cue,
)
from app.services.groq_service import (
    generate_reply_stream,
)
from app.services.intent_guidance import match_intent
from app.services.memory_extraction_service import memory_extraction_service
from app.services.memory_service import memory_service
from app.services.safety_service import (
    detects_stress_guidance_trigger,
    get_safety_response,
    get_stress_guidance_response,
)
from app.services.speech_to_text import (
    collapse_repeated_words,
    transcribe_audio,
)
from app.services.text_to_speech import (
    detect_explicit_language,
    detect_language,
    generate_speech,
)
from app.services.voice_context_cache import voice_context_cache

logger = logging.getLogger(__name__)
_T = TypeVar("_T")
_AMBIGUOUS_LANGUAGE_FILLERS = {
    "hmm",
    "hm",
    "mm",
    "uh",
    "um",
    "uhh",
    "okay",
    "ok",
    "yes",
    "yeah",
    "yep",
    "no",
    "hi",
    "hello",
    "haan",
    "han",
    "ji",
    "theek",
    "thik",
    "achha",
    "accha",
    "acha",
    "bilkul",
    "sure",
    "right",
    "got",
    "it",
}

PRE_LLM_LOOKUP_TIMEOUT_SECONDS = 1.0
_MIN_CLAUSE_WORDS = 3
_MIN_CLAUSE_CHARS = 8
_EARLY_FLUSH_WORDS = 6
_EARLY_FLUSH_WORDS_BY_LANG = {
    "en": _EARLY_FLUSH_WORDS,
    "hinglish": 8,
    "hi": 10,
}


async def _measure_voice_stage(
    stage: str,
    operation: Awaitable[_T],
) -> _T:
    started = time.perf_counter()
    try:
        return await operation
    finally:
        logger.info(
            "Mizu voice stage completed: stage=%s duration_ms=%.2f",
            stage,
            (time.perf_counter() - started) * 1000,
        )


async def _with_soft_timeout(
    stage: str,
    operation: Awaitable[_T],
    fallback: _T,
    timeout_seconds: float = PRE_LLM_LOOKUP_TIMEOUT_SECONDS,
) -> _T:
    try:
        return await asyncio.wait_for(operation, timeout=timeout_seconds)
    except TimeoutError:
        logger.warning(
            "Mizu voice stage exceeded budget; using fallback. stage=%s timeout_ms=%.1f",
            stage,
            timeout_seconds * 1000,
        )
        return fallback


async def _measure_transcription(
    audio_data: bytes,
    filename: str,
    content_type: str,
) -> str:
    started = time.perf_counter()
    try:
        return await transcribe_audio(
            audio_data=audio_data,
            filename=filename,
            content_type=content_type,
        )
    finally:
        logger.info(
            "Mizu voice stt_ms=%.2f",
            (time.perf_counter() - started) * 1000,
        )


def resolve_response_language(
    transcript: str,
    conversation_history: list[dict[str, str]] | None = None,
    session_language_state: dict[str, object] | None = None,
) -> str:
    """Resolve language per turn while preserving explicit session switches."""
    history = conversation_history or []
    state = session_language_state
    if state is not None and not state.get("_language_state_initialized"):
        _initialize_session_language_state(state, history)

    explicit_language = detect_explicit_language(transcript)
    if explicit_language:
        if state is not None:
            state["session_language_preference"] = explicit_language
            state["last_detected_language"] = explicit_language
            state["language_shift_candidate"] = None
            state["language_shift_count"] = 0
        return explicit_language

    if _is_ambiguous_language_filler(transcript):
        prior_language = (
            state.get("session_language_preference")
            or state.get("last_detected_language")
            if state is not None
            else None
        )
        if not isinstance(prior_language, str):
            prior_language = _get_prior_user_language(transcript, history)
        if prior_language:
            return prior_language
        detected = detect_language(transcript)
        if state is not None:
            state["last_detected_language"] = detected
        return detected

    detected = detect_language(transcript)
    if state is None:
        return detected

    preference = state.get("session_language_preference")
    if isinstance(preference, str) and preference != detected:
        candidate = state.get("language_shift_candidate")
        shift_count = (
            int(state.get("language_shift_count", 0)) + 1
            if candidate == detected
            else 1
        )
        state["language_shift_candidate"] = detected
        state["language_shift_count"] = shift_count
        if shift_count < 2:
            state["last_detected_language"] = detected
            return preference
        state["session_language_preference"] = None

    state["language_shift_candidate"] = None
    state["language_shift_count"] = 0
    state["last_detected_language"] = detected
    return detected


_DEVA_FILLERS = {"हाँ", "हां", "हूँ", "हूं", "जी", "ठीक", "अच्छा", "ओके", "अरे"}


def _initialize_session_language_state(
    state: dict[str, object],
    conversation_history: list[dict[str, str]],
) -> None:
    for message in conversation_history:
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        explicit_language = detect_explicit_language(content)
        if explicit_language:
            state["session_language_preference"] = explicit_language
            state["last_detected_language"] = explicit_language
            state["language_shift_candidate"] = None
            state["language_shift_count"] = 0
            continue
        if _is_ambiguous_language_filler(content):
            continue
        detected = detect_language(content)
        preference = state.get("session_language_preference")
        if isinstance(preference, str) and preference != detected:
            candidate = state.get("language_shift_candidate")
            shift_count = (
                int(state.get("language_shift_count", 0)) + 1
                if candidate == detected
                else 1
            )
            state["language_shift_candidate"] = detected
            state["language_shift_count"] = shift_count
            if shift_count >= 2:
                state["session_language_preference"] = None
        else:
            state["language_shift_candidate"] = None
            state["language_shift_count"] = 0
        state["last_detected_language"] = detected
    state["_language_state_initialized"] = True


def _is_ambiguous_language_filler(text: str) -> bool:
    words = re.findall(r"[a-z]+|[\u0900-\u097F]+", text.casefold())
    return bool(words) and all(
        word in _AMBIGUOUS_LANGUAGE_FILLERS or word in _DEVA_FILLERS
        for word in words
    )


def _get_prior_user_language(
    current_turn: str,
    conversation_history: list[dict[str, str]],
) -> str | None:
    user_messages = [
        message for message in conversation_history
        if message.get("role") == "user"
    ]
    if user_messages and user_messages[-1].get("content") == current_turn:
        user_messages.pop()

    for message in reversed(user_messages):
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        explicit_language = detect_explicit_language(content)
        if explicit_language:
            return explicit_language
        if not _is_ambiguous_language_filler(content):
            return detect_language(content)
    return None


async def get_voice_memory_context(user_id: str | None) -> str:
    """Retrieve consent-approved memories without interrupting voice service."""
    if not user_id:
        return ""
    cache_hit, cached_context = voice_context_cache.get(
        user_id,
        "memory",
    )
    if cache_hit:
        logger.info("Mizu voice context cache: context=memory result=hit")
        return cached_context
    logger.info("Mizu voice context cache: context=memory result=miss")
    try:
        context = await memory_service.build_consented_memory_context(
            user_id=user_id,
            limit=10,
        )
    except Exception:
        logger.exception("Unable to retrieve Mizu voice memory context.")
        return ""
    voice_context_cache.set(user_id, "memory", context)
    return context


async def get_voice_identity_context(user_id: str | None) -> str:
    """Retrieve the authenticated account name independently of memory consent."""
    if not user_id:
        return ""

    cache_hit, cached_context = voice_context_cache.get(
        user_id,
        "identity",
    )
    if cache_hit:
        logger.info("Mizu voice context cache: context=identity result=hit")
        return cached_context
    logger.info("Mizu voice context cache: context=identity result=miss")

    try:
        user = await user_repository.get_by_id(str(user_id))
        display_name = user.get("display_name") if user else None

        if not isinstance(display_name, str):
            voice_context_cache.set(user_id, "identity", "")
            return ""

        display_name = " ".join(display_name.split())[:100]

        if not display_name:
            voice_context_cache.set(user_id, "identity", "")
            return ""

        context = f"Display name: {display_name}"
        voice_context_cache.set(user_id, "identity", context)
        return context
    except Exception:
        logger.exception(
            "Unable to retrieve authenticated Mizu identity context."
        )
        return ""


_memory_extraction_tasks: set[asyncio.Task] = set()


def schedule_memory_extraction(
    user_id: str | None,
    conversation_history: list[dict[str, str]],
    assistant_reply: str,
) -> None:
    """Schedule consent-checked memory extraction without delaying voice delivery."""
    cleaned_reply = collapse_repeated_words(assistant_reply or "").strip()
    if not user_id or not cleaned_reply:
        return
    extraction_history = list(conversation_history)
    extraction_history.append({
        "role": "assistant",
        "content": cleaned_reply,
    })
    task = asyncio.create_task(
        memory_extraction_service.extract_and_save(
            user_id=user_id,
            conversation_history=extraction_history,
        ),
        name="mizu-memory-extraction",
    )
    _memory_extraction_tasks.add(task)

    def _on_task_done(completed_task: asyncio.Task) -> None:
        _memory_extraction_tasks.discard(completed_task)
        if completed_task.cancelled():
            return
        error = completed_task.exception()
        if error is not None:
            logger.error(
                "Mizu background memory extraction task failed.",
                exc_info=(type(error), error, error.__traceback__),
            )

    task.add_done_callback(_on_task_done)


async def drain_memory_extraction_tasks(timeout: float = 5.0) -> None:
    if not _memory_extraction_tasks:
        return
    pending = list(_memory_extraction_tasks)
    _, still_pending = await asyncio.wait(pending, timeout=timeout)
    for task in still_pending:
        task.cancel()
    if still_pending:
        with contextlib.suppress(Exception):
            await asyncio.gather(*still_pending, return_exceptions=True)


MAX_TTS_CHUNK_LENGTH = 220
MAX_RESPONSE_TEXT_LENGTH = 5000
MAX_TTS_CHUNKS = 25
MAX_COMBINED_AUDIO_BYTES = 50 * 1024 * 1024
TTS_MAX_RETRIES = 1
TTS_RETRY_DELAYS_SECONDS = (0.1,)


def _speech_text_log_fields(text: str) -> dict[str, object]:
    """Provide actionable, privacy-preserving context for TTS diagnostics."""
    return {
        "characters": len(text),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:12],
    }


def _is_retryable_tts_error(exc: Exception) -> bool:
    """Return True only for errors that may succeed on a subsequent attempt."""
    retryable_names = {
        "NoAudioReceived",
        "ConnectionError",
        "ConnectError",
        "ConnectTimeout",
        "ReadTimeout",
        "WriteTimeout",
        "TimeoutError",
        "WebSocketException",
        "WebSocketDisconnect",
        "ClientConnectionError",
        "ServerDisconnectedError",
        "RemoteProtocolError",
    }
    current: BaseException | None = exc
    while current is not None:
        if isinstance(current, (ConnectionError, TimeoutError, OSError)):
            return True
        if type(current).__name__ in retryable_names:
            return True
        message = str(current).lower()
        if any(
            marker in message
            for marker in (
                "no audio was received",
                "temporarily unavailable",
                "connection reset",
                "connection aborted",
                "connection refused",
                "timed out",
                "timeout",
                "websocket",
                "http 429",
                "http 500",
                "http 502",
                "http 503",
                "http 504",
                "status code 429",
                "status code 500",
                "status code 502",
                "status code 503",
                "status code 504",
                "empty audio",
            )
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


async def generate_speech_with_retry(
    text: str,
    *,
    segment_number: int | None = None,
    language: str | None = None,
    output_format: Literal["wav", "mp3"] = "wav",
) -> bytes:
    """Generate one speech segment with a fast single retry on transient errors."""
    cleaned_text = collapse_repeated_words(text or "").strip()
    for attempt in range(TTS_MAX_RETRIES + 1):
        try:
            audio = await generate_speech(
                cleaned_text,
                language=language,
                output_format=output_format,
            )
            if not audio:
                raise RuntimeError("TTS returned empty audio.")
            if not isinstance(audio, bytes):
                audio = bytes(audio)
            return audio
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            can_retry = (
                attempt < TTS_MAX_RETRIES
                and _is_retryable_tts_error(exc)
            )
            if not can_retry:
                raise
            delay = TTS_RETRY_DELAYS_SECONDS[attempt]
            log_fields = _speech_text_log_fields(cleaned_text)
            logger.warning(
                "Transient Mizu TTS failure; retrying. "
                "segment=%s attempt=%d/%d delay_seconds=%.2f error_type=%s "
                "characters=%d text_sha256=%s",
                segment_number if segment_number is not None else "single",
                attempt + 1,
                TTS_MAX_RETRIES + 1,
                delay,
                type(exc).__name__,
                log_fields["characters"],
                log_fields["sha256"],
            )
            await asyncio.sleep(delay)
    raise RuntimeError("TTS retry loop exited unexpectedly.")


def get_ffmpeg_path() -> str:
    """Find FFmpeg using PATH or the FFMPEG_PATH environment override."""
    path = shutil.which("ffmpeg")
    if path:
        return path
    configured = os.environ.get("FFMPEG_PATH", "").strip()
    if configured and Path(configured).is_file():
        return configured
    raise RuntimeError(
        "FFmpeg executable not found. Install FFmpeg or set FFMPEG_PATH."
    )


def split_text_for_speech(text: str) -> list[str]:
    """Split responses into chunks supported by the TTS service."""
    text = collapse_repeated_words(text).strip()
    if not text:
        raise ValueError("Cannot generate speech from empty text.")
    if len(text) > MAX_RESPONSE_TEXT_LENGTH:
        raise ValueError(
            f"Response exceeds the {MAX_RESPONSE_TEXT_LENGTH}-character TTS limit."
        )
    if len(text) <= MAX_TTS_CHUNK_LENGTH:
        return [text]
    sentences = re.split(r"(?<=[.!?।])\s+", text)
    chunks = []
    current = ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        words = sentence.split()
        for word in words:
            if len(word) > MAX_TTS_CHUNK_LENGTH:
                raise ValueError("A single word exceeds the TTS limit.")
            candidate = f"{current} {word}".strip()
            if len(candidate) <= MAX_TTS_CHUNK_LENGTH:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = word
    if current:
        chunks.append(current)
    if len(chunks) > MAX_TTS_CHUNKS:
        raise ValueError(
            f"Response requires too many TTS chunks. Maximum: {MAX_TTS_CHUNKS}."
        )
    return chunks


def _combine_wav_audio_sync(audio_chunks: list[bytes]) -> bytes:
    """Validate WAV chunks and combine them using FFmpeg."""
    if not audio_chunks:
        raise ValueError("No audio chunks were generated.")
    total_size = sum(len(chunk) for chunk in audio_chunks)
    if total_size > MAX_COMBINED_AUDIO_BYTES:
        raise ValueError("Combined audio exceeds the permitted size.")
    reference_params = None
    for index, audio_data in enumerate(audio_chunks):
        if not audio_data:
            raise ValueError(f"Audio chunk {index + 1} is empty.")
        try:
            with wave.open(io.BytesIO(audio_data), "rb") as audio:
                if audio.getcomptype() != "NONE":
                    raise ValueError("Compressed WAV chunks are not supported.")
                params = (
                    audio.getnchannels(),
                    audio.getsampwidth(),
                    audio.getframerate(),
                    audio.getcomptype(),
                )
                if reference_params is None:
                    reference_params = params
                elif params != reference_params:
                    raise ValueError(
                        "Audio chunks have incompatible WAV formats."
                    )
                if audio.getnframes() <= 0:
                    raise ValueError(
                        f"Audio chunk {index + 1} contains no audio frames."
                    )
        except (wave.Error, EOFError) as exc:
            raise ValueError(
                f"Audio chunk {index + 1} is not a valid WAV file."
            ) from exc
    ffmpeg_path = get_ffmpeg_path()
    with tempfile.TemporaryDirectory(prefix="mizu_audio_") as temp_dir:
        temp_path = Path(temp_dir)
        input_paths = []
        for index, audio_data in enumerate(audio_chunks):
            input_path = temp_path / f"chunk_{index:03d}.wav"
            input_path.write_bytes(audio_data)
            input_paths.append(input_path)
        command = [ffmpeg_path, "-nostdin", "-hide_banner", "-loglevel", "error"]
        for input_path in input_paths:
            command.extend(["-i", str(input_path)])
        command.extend([
            "-filter_complex",
            f"concat=n={len(input_paths)}:v=0:a=1[out]",
            "-map",
            "[out]",
            "-c:a",
            "pcm_s16le",
            "-f",
            "wav",
            "pipe:1",
        ])
        try:
            process = subprocess.run(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=120,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                "FFmpeg audio combination timed out."
            ) from exc
        if process.returncode != 0:
            error = process.stderr.decode(
                "utf-8",
                errors="replace",
            )
            raise RuntimeError(
                f"FFmpeg audio combination failed: {error}"
            )
        combined_audio = process.stdout
        if len(combined_audio) < 44 or combined_audio[:4] != b"RIFF":
            raise RuntimeError(
                "FFmpeg produced an invalid combined WAV file."
            )
        if len(combined_audio) > MAX_COMBINED_AUDIO_BYTES:
            raise ValueError(
                "Generated WAV exceeds the permitted output size."
            )
        return combined_audio


def combine_wav_audio(audio_chunks: list[bytes]) -> bytes:
    """Synchronous compatibility wrapper."""
    return _combine_wav_audio_sync(audio_chunks)


async def generate_response_audio(
    text: str,
    *,
    language: str | None = None,
) -> bytes:
    """Generate and safely combine speech for a complete response."""
    chunks = split_text_for_speech(text)
    tts_started = time.perf_counter()
    semaphore = asyncio.Semaphore(3)

    async def _synth_one(index: int, chunk: str) -> tuple[int, bytes, float]:
        async with semaphore:
            chunk_started = time.perf_counter()
            audio = await generate_speech_with_retry(
                chunk,
                segment_number=index,
                language=language,
            )
            elapsed_ms = (time.perf_counter() - chunk_started) * 1000
            if not audio:
                raise RuntimeError("TTS returned empty audio.")
            return index, audio, elapsed_ms

    try:
        results = await asyncio.gather(
            *(_synth_one(idx, chunk) for idx, chunk in enumerate(chunks, start=1))
        )
        audio_chunks: list[bytes] = []
        total_size = 0
        for index, audio, chunk_ms in results:
            logger.info(
                "Mizu TTS chunk completed: chunk=%d/%d duration_ms=%.2f",
                index,
                len(chunks),
                chunk_ms,
            )
            total_size += len(audio)
            if total_size > MAX_COMBINED_AUDIO_BYTES:
                raise ValueError("Generated audio exceeds the permitted size.")
            audio_chunks.append(audio)
    finally:
        logger.info(
            "Mizu TTS generation finished: chunks=%d duration_ms=%.2f",
            len(chunks),
            (time.perf_counter() - tts_started) * 1000,
        )

    combine_started = time.perf_counter()
    try:
        combined_audio = await asyncio.to_thread(
            _combine_wav_audio_sync,
            audio_chunks,
        )
    finally:
        logger.info(
            "Mizu WAV combination finished: chunks=%d duration_ms=%.2f",
            len(audio_chunks),
            (time.perf_counter() - combine_started) * 1000,
        )
    return combined_audio


async def get_vocal_delivery_cues(
    audio_data: bytes,
) -> dict[str, str] | None:
    """Run local acoustic analysis without blocking the event loop."""
    try:
        return await asyncio.to_thread(
            analyze_vocal_delivery,
            audio_data,
        )
    except (OSError, RuntimeError, ValueError) as error:
        logger.warning(
            "Acoustic vocal analysis was unavailable. error_type=%s",
            type(error).__name__,
        )
        return None


async def process_voice_turn(
    audio_data: bytes,
    filename: str,
    content_type: str,
    conversation_history: list[dict[str, str]] | None = None,
    user_id: str | None = None,
    session_language_state: dict[str, object] | None = None,
) -> dict:
    """Process one voice turn using the streaming pipeline and return a WAV dict."""
    if not audio_data:
        raise ValueError("Incoming audio is empty.")

    transcript = ""
    reply = ""
    mode = ConversationMode.LISTEN.value
    audio_chunks: list[bytes] = []
    audio_format = "wav"

    async for event in stream_voice_turn(
        audio_data=audio_data,
        filename=filename,
        content_type=content_type,
        conversation_history=conversation_history,
        user_id=user_id,
        audio_output_format="wav",
        session_language_state=session_language_state,
    ):
        event_type = event.get("type")
        if event_type == "metadata":
            transcript = str(event.get("transcript") or "")
            mode = str(event.get("mode") or "general")
        elif event_type == "audio":
            chunk = event.get("audio")
            if isinstance(chunk, (bytes, bytearray)) and chunk:
                audio_chunks.append(bytes(chunk))
        elif event_type == "complete":
            reply = str(event.get("reply") or "")
            mode = str(event.get("mode") or mode)
            audio_format = str(event.get("audio_format") or "wav")

    if not transcript.strip():
        raise ValueError("Speech recognition returned an empty transcript.")
    if not reply.strip():
        raise RuntimeError("Mizu generated an empty response.")

    if len(audio_chunks) > 1:
        combined_audio = await asyncio.to_thread(combine_wav_audio, audio_chunks)
    elif audio_chunks:
        combined_audio = audio_chunks[0]
    else:
        combined_audio = b""
    return {
        "transcript": transcript,
        "reply": reply,
        "mode": mode,
        "audio": combined_audio,
        "audio_format": audio_format,
    }


def _has_speakable_content(text: str) -> bool:
    """
    Return True when text contains at least one Unicode letter or number.
    This keeps Hindi/Devanagari and other writing systems valid while
    rejecting punctuation-only, whitespace-only, and symbol-only fragments.
    """
    return isinstance(text, str) and any(char.isalnum() for char in text)


def _normalize_speech_segment(text: str) -> str:
    normalized = re.sub(
        r"[^\w\u0900-\u097F]+",
        " ",
        text.casefold(),
    )
    normalized = normalized.replace("\u0964", " ").replace("\u0965", " ")
    return " ".join(normalized.split())


def _collapse_adjacent_duplicate_words(text: str) -> str:
    matches = list(re.finditer(r"[\w\u0900-\u0963\u0966-\u097F]+", text))
    if len(matches) < 2:
        return text
    result = []
    cursor = 0
    previous_word = None
    for match in matches:
        separator = text[cursor:match.start()]
        word = match.group()
        if (
            previous_word == word.casefold()
            and not separator.strip(" \t\r\n,;:.-!?।॥")
        ):
            cursor = match.end()
            continue
        result.append(separator)
        result.append(word)
        cursor = match.end()
        previous_word = word.casefold()
    result.append(text[cursor:])
    return "".join(result)


def _trim_segment_overlap(
    previous: str,
    current: str,
    *,
    min_overlap_words: int = 1,
) -> str:
    token_pattern = r"[\w\u0900-\u0963\u0966-\u097F]+"
    previous_words = list(re.finditer(token_pattern, previous.casefold()))
    current_words = list(re.finditer(token_pattern, current))
    overlap_limit = min(len(previous_words), len(current_words))
    if overlap_limit < min_overlap_words:
        return current
    for overlap_size in range(overlap_limit, min_overlap_words - 1, -1):
        previous_tail = [
            match.group()
            for match in previous_words[-overlap_size:]
        ]
        current_head = [
            match.group().casefold()
            for match in current_words[:overlap_size]
        ]
        if previous_tail == current_head:
            trim_to = current_words[overlap_size - 1].end()
            return current[trim_to:].lstrip(" \t\r\n,;:.-!?।॥")
    return current


def _has_prefix_suffix_echo(previous: str, current: str) -> bool:
    previous_words = _normalize_speech_segment(previous).split()
    current_words = _normalize_speech_segment(current).split()
    if not previous_words or not current_words:
        return False
    shorter, longer = (
        (current_words, previous_words)
        if len(current_words) <= len(previous_words)
        else (previous_words, current_words)
    )
    return (
        longer[:len(shorter)] == shorter
        or longer[-len(shorter):] == shorter
    )


def _extract_ready_speech(
    buffer: str,
    language: str | None = None,
) -> tuple[str | None, str]:
    """
    Extract complete sentences or natural clauses early enough to start TTS
    quickly while avoiding choppy micro-chunks.
    """
    lang = (language or "").strip().lower()
    early_flush_words = _EARLY_FLUSH_WORDS_BY_LANG.get(lang, _EARLY_FLUSH_WORDS)
    min_clause_words = 5 if lang == "hi" else _MIN_CLAUSE_WORDS

    for match in re.finditer(r"(?<=[.!?\u0964])\s+", buffer):
        ready_text = buffer[:match.start()].strip()
        if len(ready_text.split()) >= 2 and len(ready_text) >= 6:
            remaining = buffer[match.end():]
            return ready_text, remaining

    for match in re.finditer(r"(?<=[,;:])\s+", buffer):
        ready_text = buffer[:match.start() + 1].strip()
        if (
            len(ready_text.split()) >= min_clause_words
            and len(ready_text) >= _MIN_CLAUSE_CHARS
        ):
            remaining = buffer[match.end():]
            return ready_text, remaining

    words = buffer.split()
    if len(words) >= early_flush_words:
        ready_text = " ".join(words[:early_flush_words])
        match = re.search(
            r"^(?:\s*\S+){" + str(early_flush_words) + r"}\s+",
            buffer,
        )
        if match:
            return ready_text, buffer[match.end():]

    if len(buffer) > MAX_TTS_CHUNK_LENGTH:
        split_at = buffer.rfind(
            " ",
            0,
            MAX_TTS_CHUNK_LENGTH + 1,
        )
        if split_at <= 0:
            raise ValueError("A single word exceeds the TTS limit.")
        ready_text = buffer[:split_at].strip()
        remaining = buffer[split_at + 1:]
        return ready_text or None, remaining

    return None, buffer


async def stream_voice_turn(
    audio_data: bytes,
    filename: str,
    content_type: str,
    conversation_history: list[dict[str, str]] | None = None,
    user_id: str | None = None,
    page_context: dict[str, object] | None = None,
    audio_output_format: Literal["wav", "mp3"] = "wav",
    session_language_state: dict[str, object] | None = None,
) -> AsyncIterator[dict]:
    """
    Process a voice turn and yield progressive response events.
    Groq text generation and TTS synthesis run concurrently through a
    bounded queue. Audio events remain ordered and independently playable.
    Event types:
      metadata: transcript and detected mode
      audio: independently playable segment in audio_output_format
      complete: final text response and mode
    """
    total_started = time.perf_counter()
    if not audio_data:
        raise ValueError("Incoming audio is empty.")
    producer_task: asyncio.Task | None = None
    tts_worker_tasks: list[asyncio.Task] = []
    try:
        stage_started = time.perf_counter()
        transcript, memory_context, identity_context, vocal_delivery_cues = (
            await asyncio.gather(
                _measure_voice_stage(
                    "transcription",
                    _measure_transcription(
                        audio_data,
                        filename,
                        content_type,
                    ),
                ),
                _measure_voice_stage(
                    "memory_context_lookup",
                    _with_soft_timeout(
                        "memory_context_lookup",
                        get_voice_memory_context(user_id),
                        "",
                    ),
                ),
                _measure_voice_stage(
                    "identity_context_lookup",
                    _with_soft_timeout(
                        "identity_context_lookup",
                        get_voice_identity_context(user_id),
                        "",
                    ),
                ),
                _measure_voice_stage(
                    "acoustic_analysis",
                    _with_soft_timeout(
                        "acoustic_analysis",
                        get_vocal_delivery_cues(audio_data),
                        None,
                    ),
                ),
            )
        )
        pre_llm_ready_ms = (time.perf_counter() - stage_started) * 1000
        logger.info(
            "Mizu voice stage completed: stage=pre_llm_ready duration_ms=%.2f",
            pre_llm_ready_ms,
        )
        transcript = collapse_repeated_words(transcript or "").strip()
        if not transcript:
            raise ValueError("Speech recognition returned an empty transcript.")
        response_language = resolve_response_language(
            transcript,
            conversation_history,
            session_language_state,
        )
        explicit_language = detect_explicit_language(transcript)
        detected_language = (
            None
            if _is_ambiguous_language_filler(transcript)
            else detect_language(transcript)
        )
        history_roles = [
            message.get("role")
            for message in (conversation_history or [])[-4:]
        ]
        logger.info(
            "Mizu voice response language selected: transcript=%r "
            "history_length=%d last_roles=%s explicit_language=%s "
            "detected_language=%s response_language=%s",
            transcript[:120],
            len(conversation_history or []),
            history_roles,
            explicit_language or "none",
            detected_language or "undetermined",
            response_language,
        )

        selected_mode = detect_conversation_mode(transcript)
        history = list(conversation_history or [])
        history.append({"role": "user", "content": transcript})
        metadata: dict[str, object] = {
            "type": "metadata",
            "transcript": transcript,
            "mode": selected_mode.value,
        }
        sanitized_cue = sanitize_vocal_cue(vocal_delivery_cues)
        if sanitized_cue is not None:
            metadata["vocal_cue"] = sanitized_cue
        yield metadata
        safety_reply = get_safety_response(
            selected_mode,
            response_language,
        )
        response_parts: list[str] = []
        speech_buffer = ""
        sequence = 0
        attempted_chunks = 0
        chunk_counter_lock = asyncio.Lock()
        total_audio_bytes = 0
        failed_tts_chunks = 0
        first_text_logged = False
        first_audio_logged = False
        last_audio_emitted_at: float | None = None
        response_chars = 0

        async def synthesize_and_emit(text: str) -> AsyncIterator[dict]:
            """
            Synthesize one or more bounded chunks.
            A failed TTS segment is logged and skipped; it must not discard
            the generated text or abort the rest of the conversation.
            """
            nonlocal sequence, attempted_chunks
            nonlocal total_audio_bytes, failed_tts_chunks
            nonlocal first_audio_logged
            nonlocal last_audio_emitted_at
            cleaned_text = collapse_repeated_words(text or "").strip()
            if not _has_speakable_content(cleaned_text):
                logger.debug(
                    "Skipping non-speakable TTS segment. characters=%d",
                    len(cleaned_text),
                )
                return
            chunks = split_text_for_speech(cleaned_text)
            for chunk in chunks:
                async with chunk_counter_lock:
                    attempted_chunks += 1
                    if attempted_chunks > MAX_TTS_CHUNKS:
                        raise ValueError(
                            "Response exceeds the maximum TTS chunk count."
                        )
                    chunk_number = attempted_chunks
                chunk_started = time.perf_counter()
                try:
                    audio = await generate_speech_with_retry(
                        chunk,
                        segment_number=chunk_number,
                        language=response_language,
                        output_format=audio_output_format,
                    )
                except Exception:
                    failed_tts_chunks += 1
                    log_fields = _speech_text_log_fields(chunk)
                    logger.exception(
                        "Mizu TTS segment failed after retry policy; "
                        "preserving text response. segment=%d characters=%d "
                        "text_sha256=%s",
                        chunk_number,
                        log_fields["characters"],
                        log_fields["sha256"],
                    )
                    continue
                chunk_ms = (time.perf_counter() - chunk_started) * 1000
                if total_audio_bytes + len(audio) > MAX_COMBINED_AUDIO_BYTES:
                    raise ValueError(
                        "Generated audio exceeds the permitted size."
                    )
                total_audio_bytes += len(audio)
                event = {
                    "type": "audio",
                    "sequence": sequence,
                    "audio": audio,
                }
                sequence += 1
                if not first_audio_logged:
                    first_audio_logged = True
                    logger.info(
                        "Mizu voice tts_first_chunk_ms=%.2f",
                        (time.perf_counter() - total_started) * 1000,
                    )
                    logger.info(
                        "Mizu time_to_first_tts_audio_ms=%.2f",
                        (time.perf_counter() - total_started) * 1000,
                    )
                emitted_at = time.perf_counter()
                if last_audio_emitted_at is not None:
                    logger.info(
                        "Mizu voice inter_chunk_gap_ms=%.2f chunk=%d",
                        (emitted_at - last_audio_emitted_at) * 1000,
                        sequence,
                    )
                last_audio_emitted_at = emitted_at
                logger.info(
                    "Mizu voice stage completed: "
                    "stage=tts_chunk_synthesis segment=%d duration_ms=%.2f",
                    sequence,
                    chunk_ms,
                )
                yield event

        if safety_reply is not None:
            reply = collapse_repeated_words(safety_reply)
            async for event in synthesize_and_emit(reply):
                yield event
            yield {
                "type": "complete",
                "reply": reply,
                "mode": selected_mode.value,
                "audio_format": audio_output_format,
                "audio_available": sequence > 0,
                "audio_failures": failed_tts_chunks,
            }
            return

        if detects_stress_guidance_trigger(transcript):
            stress_reply = collapse_repeated_words(
                get_stress_guidance_response(response_language)
            )
            async for event in synthesize_and_emit(stress_reply):
                yield event
            yield {
                "type": "complete",
                "reply": stress_reply,
                "mode": selected_mode.value,
                "audio_format": audio_output_format,
                "audio_available": sequence > 0,
                "audio_failures": failed_tts_chunks,
            }
            return

        intent_match = match_intent(transcript)
        effective_page_context: dict[str, object] = dict(page_context or {})
        if intent_match is not None and not intent_match.is_high_risk:
            effective_page_context["intent_guidance"] = {
                "tag": intent_match.tag,
                "examples": list(intent_match.examples),
            }

        worker_count = 2
        speech_queue: asyncio.Queue[
            tuple[int, str, float] | None
        ] = asyncio.Queue(maxsize=worker_count)
        completed_queue: asyncio.Queue[
            tuple[int, float, list[tuple[int, bytes, float]], int, Exception | None]
            | None
        ] = asyncio.Queue(maxsize=worker_count)
        producer_errors: list[Exception] = []
        segment_errors: list[Exception] = []
        segment_count = 0

        seen_segments: set[str] = set()
        recent_segments: list[str] = []
        last_tail_word: str | None = None

        def _dedupe_against_prior_segment(
            text: str,
            previous_tail_word: str | None,
        ) -> str:
            if response_language == "hi" and len(text.split()) > 1:
                return text
            if not previous_tail_word:
                return text
            first_word = re.search(
                r"[\w\u0900-\u0963\u0966-\u097F]+",
                text,
                re.UNICODE,
            )
            if (
                first_word is None
                or first_word.group().casefold() != previous_tail_word
            ):
                return text
            return text[first_word.end():].lstrip(
                " \t\r\n,;:!?।॥."
            )

        async def queue_speech_segment(text: str) -> None:
            nonlocal segment_count, last_tail_word
            text = _collapse_adjacent_duplicate_words(text)
            overlap_min = 2 if response_language == "hi" else 1
            for prior in recent_segments[-2:]:
                text = _trim_segment_overlap(
                    prior,
                    text,
                    min_overlap_words=overlap_min,
                )
            text = _dedupe_against_prior_segment(text, last_tail_word)
            text = _collapse_adjacent_duplicate_words(text).strip()
            norm = _normalize_speech_segment(text)
            if not norm:
                return
            if norm in seen_segments or any(
                _has_prefix_suffix_echo(prior, text)
                for prior in recent_segments[-2:]
            ):
                logger.debug("Skipping duplicate TTS segment: %r", text[:80])
                return
            seen_segments.add(norm)
            recent_segments.append(text)
            logger.info("TTS_SEG #%d: %r", segment_count, text)
            enqueue_started = time.perf_counter()
            await speech_queue.put(
                (segment_count, text, time.perf_counter())
            )
            words = re.findall(
                r"[\w\u0900-\u0963\u0966-\u097F]+",
                text,
                re.UNICODE,
            )
            last_tail_word = words[-1].casefold() if words else None
            segment_count += 1
            logger.info(
                "Mizu TTS queue event: stage=enqueue_duration "
                "duration_ms=%.2f queue_depth=%d",
                (time.perf_counter() - enqueue_started) * 1000,
                speech_queue.qsize(),
            )

        async def synthesize_queued_segments() -> None:
            nonlocal attempted_chunks
            while True:
                queued_segment = await speech_queue.get()
                if queued_segment is None:
                    await completed_queue.put(None)
                    return

                segment_index, segment_text, queued_at = queued_segment
                logger.info(
                    "Mizu TTS queue event: stage=segment_wait "
                    "duration_ms=%.2f queue_depth=%d",
                    (time.perf_counter() - queued_at) * 1000,
                    speech_queue.qsize(),
                )
                audio_chunks: list[tuple[int, bytes, float]] = []
                segment_failures = 0
                segment_error = None
                try:
                    for chunk in split_text_for_speech(segment_text):
                        async with chunk_counter_lock:
                            attempted_chunks += 1
                            if attempted_chunks > MAX_TTS_CHUNKS:
                                raise ValueError(
                                    "Response exceeds the maximum TTS chunk count."
                                )
                            chunk_number = attempted_chunks
                        chunk_started = time.perf_counter()
                        try:
                            audio = await generate_speech_with_retry(
                                chunk,
                                segment_number=chunk_number,
                                language=response_language,
                                output_format=audio_output_format,
                            )
                        except Exception:
                            segment_failures += 1
                            log_fields = _speech_text_log_fields(chunk)
                            logger.exception(
                                "Mizu TTS segment failed after retry policy; "
                                "preserving text response. segment=%d "
                                "characters=%d text_sha256=%s",
                                chunk_number,
                                log_fields["characters"],
                                log_fields["sha256"],
                            )
                            continue
                        audio_chunks.append((
                            chunk_number,
                            audio,
                            (time.perf_counter() - chunk_started) * 1000,
                        ))
                except Exception as error:
                    segment_error = error

                await completed_queue.put((
                    segment_index,
                    queued_at,
                    audio_chunks,
                    segment_failures,
                    segment_error,
                ))

        async def produce_speech_segments() -> None:
            nonlocal speech_buffer, response_chars, first_text_logged
            try:
                llm_started = time.perf_counter()
                async for token in generate_reply_stream(
                    conversation_history=history,
                    mode=selected_mode,
                    memory_context=memory_context,
                    identity_context=identity_context,
                    page_context=effective_page_context or None,
                    vocal_delivery_cues=vocal_delivery_cues,
                    response_language=response_language,
                ):
                    if not token:
                        continue
                    if not first_text_logged:
                        first_text_logged = True
                        logger.info(
                            "Mizu voice llm_ttft_ms=%.2f",
                            (time.perf_counter() - llm_started) * 1000,
                        )
                        logger.info(
                            "Mizu time_to_first_text_ms=%.2f",
                            (time.perf_counter() - total_started) * 1000,
                        )
                    response_parts.append(token)
                    response_chars += len(token)
                    if response_chars > MAX_RESPONSE_TEXT_LENGTH:
                        raise ValueError(
                            "Response exceeds the permitted text length."
                        )
                    speech_buffer += token
                    while True:
                        ready_text, speech_buffer = _extract_ready_speech(
                            speech_buffer,
                            language=response_language,
                        )
                        if ready_text is None:
                            break
                        if _has_speakable_content(ready_text):
                            await queue_speech_segment(ready_text)
                        else:
                            logger.debug(
                                "Skipping non-speakable streamed TTS fragment. "
                                "characters=%d",
                                len(ready_text),
                            )
                if speech_buffer.strip():
                    final_segment = speech_buffer.strip()
                    if _has_speakable_content(final_segment):
                        await queue_speech_segment(final_segment)
                    else:
                        logger.debug(
                            "Skipping final non-speakable TTS fragment. "
                            "characters=%d",
                            len(final_segment),
                        )
                    speech_buffer = ""
            except Exception as exc:
                producer_errors.append(exc)
            finally:
                for _ in range(worker_count):
                    await speech_queue.put(None)

        tts_worker_tasks = [
            asyncio.create_task(
                synthesize_queued_segments(),
                name=f"mizu-tts-worker-{index + 1}",
            )
            for index in range(worker_count)
        ]
        producer_task = asyncio.create_task(
            produce_speech_segments(),
            name="mizu-groq-speech-producer",
        )
        pending_segments: dict[
            int,
            tuple[list[tuple[int, bytes, float]], int, Exception | None],
        ] = {}
        next_segment = 0
        finished_workers = 0
        while finished_workers < worker_count:
            completed_segment = await completed_queue.get()
            if completed_segment is None:
                finished_workers += 1
                continue
            (
                segment_index,
                _queued_at,
                audio_chunks,
                segment_failures,
                segment_error,
            ) = completed_segment
            pending_segments[segment_index] = (
                audio_chunks,
                segment_failures,
                segment_error,
            )

            while next_segment in pending_segments:
                chunks, failures, error = pending_segments.pop(next_segment)
                next_segment += 1
                failed_tts_chunks += failures
                if error is not None:
                    segment_errors.append(error)
                    continue
                for chunk_number, audio, chunk_ms in chunks:
                    if total_audio_bytes + len(audio) > MAX_COMBINED_AUDIO_BYTES:
                        raise ValueError(
                            "Generated audio exceeds the permitted size."
                        )
                    total_audio_bytes += len(audio)
                    event = {
                        "type": "audio",
                        "sequence": sequence,
                        "audio": audio,
                    }
                    sequence += 1
                    if not first_audio_logged:
                        first_audio_logged = True
                        first_audio_ms = (
                            time.perf_counter() - total_started
                        ) * 1000
                        logger.info(
                            "Mizu voice tts_first_chunk_ms=%.2f",
                            first_audio_ms,
                        )
                        logger.info(
                            "Mizu time_to_first_tts_audio_ms=%.2f",
                            first_audio_ms,
                        )
                    emitted_at = time.perf_counter()
                    if last_audio_emitted_at is not None:
                        logger.info(
                            "Mizu voice inter_chunk_gap_ms=%.2f chunk=%d",
                            (emitted_at - last_audio_emitted_at) * 1000,
                            sequence,
                        )
                    last_audio_emitted_at = emitted_at
                    logger.info(
                        "Mizu voice stage completed: "
                        "stage=tts_chunk_synthesis segment=%d "
                        "duration_ms=%.2f",
                        chunk_number,
                        chunk_ms,
                    )
                    yield event
        await producer_task
        producer_task = None
        await asyncio.gather(*tts_worker_tasks)
        tts_worker_tasks.clear()
        if segment_errors:
            raise segment_errors[0]
        if producer_errors:
            raise producer_errors[0]
        reply = collapse_repeated_words("".join(response_parts).strip())
        if not reply:
            raise RuntimeError("Mizu generated an empty response.")
        schedule_memory_extraction(
            user_id=user_id,
            conversation_history=history,
            assistant_reply=reply,
        )
        logger.info(
            "Mizu progressive response completed: "
            "audio_chunks=%d failed_tts_chunks=%d audio_bytes=%d "
            "duration_ms=%.2f",
            sequence,
            failed_tts_chunks,
            total_audio_bytes,
            (time.perf_counter() - total_started) * 1000,
        )
        yield {
            "type": "complete",
            "reply": reply,
            "mode": selected_mode.value,
            "audio_format": audio_output_format,
            "audio_available": sequence > 0,
            "audio_failures": failed_tts_chunks,
        }
    finally:
        if producer_task is not None and not producer_task.done():
            producer_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await producer_task
        for worker_task in tts_worker_tasks:
            if not worker_task.done():
                worker_task.cancel()
        if tts_worker_tasks:
            await asyncio.gather(
                *tts_worker_tasks,
                return_exceptions=True,
            )
        logger.info(
            "Mizu progressive voice turn finished: duration_ms=%.2f",
            (time.perf_counter() - total_started) * 1000,
        )