import asyncio
import base64
import contextlib
import json
import logging
import math
import os
import re
import time
from io import BytesIO
from pathlib import Path

import av
import httpx
import numpy as np

from app.core.config import settings

logger = logging.getLogger(__name__)

SARVAM_STT_URL = "https://api.sarvam.ai/speech-to-text"
SILENCE_SAMPLE_RATE = 16000
SILENCE_RMS_THRESHOLD = 24
MIN_AUDIBLE_SAMPLES = SILENCE_SAMPLE_RATE // 10

SUPPORTED_AUDIO_TYPES = {
    "audio/mpeg",
    "audio/mp3",
    "audio/mp4",
    "audio/m4a",
    "audio/wav",
    "audio/x-wav",
    "audio/webm",
    "audio/ogg",
    "audio/flac",
    "audio/aac",
}

MIME_ALIASES = {
    "audio/mp3": "audio/mpeg",
    "audio/x-mp3": "audio/mpeg",
    "audio/x-wav": "audio/wav",
    "audio/wave": "audio/wav",
    "audio/m4a": "audio/mp4",
    "audio/x-m4a": "audio/mp4",
    "audio/x-aac": "audio/aac",
    "video/webm": "audio/webm",
    "video/mp4": "audio/mp4",
    "video/ogg": "audio/ogg",
}


_sarvam_client: httpx.AsyncClient | None = None


def _resolve_sarvam_api_key() -> str:
    """Resolve SARVAM_API_KEY from settings with an env fallback."""
    key = (
        settings.sarvam_api_key
        or os.getenv("SARVAM_API_KEY")
        or ""
    ).strip().strip('"').strip("'")
    return key


def _get_sarvam_client() -> httpx.AsyncClient:
    global _sarvam_client
    if _sarvam_client is None or _sarvam_client.is_closed:
        _sarvam_client = httpx.AsyncClient(
            timeout=httpx.Timeout(settings.sarvam_tts_timeout_seconds),
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )
    return _sarvam_client


async def close_groq_client() -> None:
    """Close the reusable Sarvam STT client during application shutdown."""
    global _sarvam_client
    client = _sarvam_client
    _sarvam_client = None
    if client is not None and not client.is_closed:
        with contextlib.suppress(Exception):
            await client.aclose()
        logger.info("Sarvam STT client closed.")


# ---------------------------------------------------------
# AUDIO TYPE NORMALIZATION
# ---------------------------------------------------------

def normalize_audio_type(
    content_type: str | None,
    filename: str | None = None,
) -> str:
    """Normalize MIME types received from different browsers."""

    mime_type = (
        (content_type or "")
        .split(";", 1)[0]
        .strip()
        .lower()
    )

    mime_type = MIME_ALIASES.get(mime_type, mime_type)

    if mime_type in {"", "application/octet-stream"}:
        extension = Path(filename or "").suffix.lower()

        extension_map = {
            ".mp3": "audio/mpeg",
            ".mpeg": "audio/mpeg",
            ".mp4": "audio/mp4",
            ".m4a": "audio/mp4",
            ".wav": "audio/wav",
            ".webm": "audio/webm",
            ".ogg": "audio/ogg",
            ".flac": "audio/flac",
            ".aac": "audio/aac",
        }

        mime_type = extension_map.get(extension, "")

    return mime_type


def _has_audible_audio(audio_data: bytes) -> bool:
    active_samples = 0
    try:
        with av.open(BytesIO(audio_data), mode="r") as container:
            audio_stream = next(
                (
                    stream
                    for stream in container.streams
                    if stream.type == "audio"
                ),
                None,
            )
            if audio_stream is None:
                return False

            resampler = av.AudioResampler(
                format="s16",
                layout="mono",
                rate=SILENCE_SAMPLE_RATE,
            )
            for frame in container.decode(audio=audio_stream.index):
                for output_frame in resampler.resample(frame):
                    samples = output_frame.to_ndarray().reshape(-1)
                    if samples.size and math.sqrt(
                        float(np.mean(np.square(samples.astype(np.float64))))
                    ) >= SILENCE_RMS_THRESHOLD:
                        active_samples += samples.size
                        if active_samples >= MIN_AUDIBLE_SAMPLES:
                            return True
            for output_frame in resampler.resample(None):
                samples = output_frame.to_ndarray().reshape(-1)
                if samples.size and math.sqrt(
                    float(np.mean(np.square(samples.astype(np.float64))))
                ) >= SILENCE_RMS_THRESHOLD:
                    active_samples += samples.size
                    if active_samples >= MIN_AUDIBLE_SAMPLES:
                        return True
    except (av.error.FFmpegError, OSError, ValueError) as error:
        logger.warning(
            "Unable to check audio silence; allowing STT to inspect input. "
            "error_type=%s",
            type(error).__name__,
        )
        return True

    return False


# ---------------------------------------------------------
# SPEECH-TO-TEXT
# ---------------------------------------------------------

def collapse_repeated_words(text: str) -> str:
    """Remove adjacent duplicate Latin or Devanagari words."""
    matches = list(
        re.finditer(r"[\w\u0900-\u0963\u0966-\u097F]+", text, re.UNICODE)
    )
    if len(matches) < 2:
        return text

    output = []
    cursor = 0
    previous_word = None
    for match in matches:
        separator = text[cursor:match.start()]
        word = match.group()
        if (
            previous_word == word.casefold()
            and not separator.strip(" \t\r\n,;:!?")
        ):
            cursor = match.end()
            continue
        output.extend((separator, word))
        cursor = match.end()
        previous_word = word.casefold()
    output.append(text[cursor:])
    return "".join(output)


async def transcribe_audio(
    audio_data: bytes,
    filename: str,
    content_type: str,
) -> str:
    """
    Transcribe audio using Sarvam's multilingual speech-to-text API.

    Supports automatic language detection across English, Hindi, and Hinglish
    with configurable mode (`translit`, `codemix`, or `transcribe`).
    """

    started_at = time.perf_counter()

    if not audio_data:
        raise ValueError("Audio data cannot be empty.")

    safe_filename = Path(filename or "recording.webm").name or "recording.webm"
    normalized_type = normalize_audio_type(
        content_type,
        safe_filename,
    )

    if normalized_type not in SUPPORTED_AUDIO_TYPES:
        raise ValueError(
            f"Unsupported audio format: "
            f"{normalized_type or content_type}"
        )

    if not await asyncio.to_thread(_has_audible_audio, audio_data):
        raise ValueError("No speech could be detected in silent audio.")

    try:
        api_key = _resolve_sarvam_api_key()
        if not api_key:
            raise RuntimeError("Sarvam API key is not configured.")

        model = settings.sarvam_stt_model.strip()
        mode = settings.sarvam_stt_mode
        keyterms = [
            term.strip()
            for term in settings.sarvam_stt_keyterms.split(",")
            if term.strip()
        ]
        client = _get_sarvam_client()
        headers = {"api-subscription-key": api_key}
        data = {
            "model": model,
            "mode": mode,
            "language_code": "unknown",
            "keyterms": json.dumps(keyterms, ensure_ascii=False),
        }
        response = await client.post(
            SARVAM_STT_URL,
            headers=headers,
            data=data,
            files={
                "file": (
                    safe_filename,
                    audio_data,
                    normalized_type,
                )
            },
        )
        if response.status_code == 415:
            logger.info(
                "Sarvam STT rejected multipart audio with 415; retrying base64 JSON."
            )
            response = await client.post(
                SARVAM_STT_URL,
                headers=headers,
                json={
                    "audio": base64.b64encode(audio_data).decode("ascii"),
                    "audio_format": normalized_type,
                    **data,
                    "keyterms": keyterms,
                },
            )
        response.raise_for_status()

        response_data = response.json()
        if not isinstance(response_data, dict):
            raise RuntimeError("Sarvam STT returned an invalid JSON payload.")
        raw_text = str(
            response_data.get("transcript") or response_data.get("text") or ""
        ).strip()
        text = collapse_repeated_words(raw_text).strip()

        if not text:
            raise ValueError(
                "No speech could be detected in the audio."
            )

        elapsed_ms = (
            time.perf_counter() - started_at
        ) * 1000

        logger.info(
            "Mizu transcription completed: "
            "model=%s mode=%s duration_ms=%.2f audio_bytes=%d raw_chars=%d clean_chars=%d",
            model,
            mode,
            elapsed_ms,
            len(audio_data),
            len(raw_text),
            len(text),
        )

        return text

    except Exception:
        logger.exception(
            "Mizu transcription failed: model=%s",
            settings.sarvam_stt_model,
        )
        raise