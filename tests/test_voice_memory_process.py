import asyncio
import io
import wave
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services import voice_service


def _make_wav_bytes(num_frames: int = 160, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"\x00\x00" * num_frames)
    return buf.getvalue()


def _assert_valid_wav(audio_bytes: bytes, *, sample_rate: int = 16000) -> None:
    assert isinstance(audio_bytes, (bytes, bytearray))
    assert audio_bytes.startswith(b"RIFF")
    assert b"WAVE" in audio_bytes[:16]
    with wave.open(io.BytesIO(audio_bytes), "rb") as combined_wav:
        assert combined_wav.getnchannels() == 1
        assert combined_wav.getsampwidth() == 2
        assert combined_wav.getframerate() == sample_rate
        assert combined_wav.getnframes() > 0


@pytest.mark.anyio
async def test_process_voice_turn_passes_user_memory(monkeypatch):
    captured = {}
    wav_bytes = _make_wav_bytes()

    async def fake_transcribe_audio(**kwargs):
        return "Hello Mizu"

    async def fake_memory_context(user_id):
        captured["user_id"] = user_id
        return "The user prefers concise explanations."

    async def fake_identity_context(user_id):
        return ""

    async def fake_generate_reply_stream(**kwargs):
        captured["memory_context"] = kwargs.get("memory_context", "")
        captured["response_language"] = kwargs.get("response_language")
        yield "Hello! How can I help you?"

    async def fake_generate_speech(text, language=None, output_format="wav", **kwargs):
        captured["tts_language"] = language
        return wav_bytes

    monkeypatch.setattr(voice_service, "transcribe_audio", fake_transcribe_audio)
    monkeypatch.setattr(voice_service, "get_voice_memory_context", fake_memory_context)
    monkeypatch.setattr(voice_service, "get_voice_identity_context", fake_identity_context)
    monkeypatch.setattr(voice_service, "generate_reply_stream", fake_generate_reply_stream)
    monkeypatch.setattr(voice_service, "generate_speech", fake_generate_speech)
    monkeypatch.setattr(
        voice_service,
        "detect_conversation_mode",
        lambda transcript: SimpleNamespace(value="general"),
    )
    monkeypatch.setattr(
        voice_service,
        "get_safety_response",
        lambda mode, response_language=None: None,
    )

    result = await voice_service.process_voice_turn(
        audio_data=b"fake-audio",
        filename="test.wav",
        content_type="audio/wav",
        conversation_history=[],
        user_id="user-123",
    )

    assert captured["user_id"] == "user-123"
    assert captured["memory_context"] == "The user prefers concise explanations."
    assert captured["response_language"] == "en"
    assert captured["tts_language"] == "en"
    assert result["reply"] == "Hello! How can I help you?"
    _assert_valid_wav(result["audio"])


@pytest.mark.anyio
async def test_process_voice_turn_does_not_wait_for_background_memory_extraction(
    monkeypatch,
):
    extraction_started = asyncio.Event()
    release_extraction = asyncio.Event()
    extraction_finished = asyncio.Event()
    wav_bytes = _make_wav_bytes()

    async def fake_transcribe_audio(**kwargs):
        return "Please remember that I prefer concise explanations."

    async def fake_memory_context(user_id):
        return ""

    async def fake_generate_reply_stream(**kwargs):
        yield "Got it. I will keep it in mind during this conversation."

    async def fake_generate_speech(text, language=None, output_format="wav", **kwargs):
        return wav_bytes

    async def delayed_extraction(**kwargs):
        extraction_started.set()
        await release_extraction.wait()
        extraction_finished.set()

    monkeypatch.setattr(voice_service, "transcribe_audio", fake_transcribe_audio)
    monkeypatch.setattr(
        voice_service, "get_vocal_delivery_cues", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(voice_service, "get_voice_memory_context", fake_memory_context)
    monkeypatch.setattr(voice_service, "get_voice_identity_context", fake_memory_context)
    monkeypatch.setattr(voice_service, "generate_reply_stream", fake_generate_reply_stream)
    monkeypatch.setattr(voice_service, "generate_speech", fake_generate_speech)
    monkeypatch.setattr(
        voice_service,
        "detect_conversation_mode",
        lambda transcript: SimpleNamespace(value="general"),
    )
    monkeypatch.setattr(
        voice_service,
        "get_safety_response",
        lambda mode, response_language=None: None,
    )
    monkeypatch.setattr(
        voice_service.memory_extraction_service,
        "extract_and_save",
        delayed_extraction,
    )

    try:
        result = await asyncio.wait_for(
            voice_service.process_voice_turn(
                audio_data=b"fake-audio",
                filename="test.wav",
                content_type="audio/wav",
                conversation_history=[],
                user_id="user-123",
            ),
            timeout=1,
        )
        await asyncio.wait_for(extraction_started.wait(), timeout=1)
        assert result["reply"] == (
            "Got it. I will keep it in mind during this conversation."
        )
        _assert_valid_wav(result["audio"])
        assert not extraction_finished.is_set()
    finally:
        release_extraction.set()
        if extraction_started.is_set():
            await asyncio.wait_for(extraction_finished.wait(), timeout=1)