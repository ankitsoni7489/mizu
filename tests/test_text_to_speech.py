import asyncio
import base64
import io
import json
import wave
from unittest.mock import AsyncMock

import httpx
import pytest

from app.services import text_to_speech
from app.services.text_to_speech import prepare_speech_text, validate_wav


@pytest.fixture(autouse=True)
def disable_cartesia_for_unit_tests(monkeypatch):
    monkeypatch.delenv("TTS_PROVIDER", raising=False)
    monkeypatch.setattr(text_to_speech.settings, "tts_provider", "cartesia")
    monkeypatch.setattr(text_to_speech.settings, "cartesia_api_key", None)
    monkeypatch.setattr(
        text_to_speech.settings,
        "cartesia_fallback_enabled",
        True,
    )


def test_validate_wav_accepts_valid_wav_audio():
    output = io.BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(b"\x00\x00")

    audio = output.getvalue()
    assert validate_wav(audio) == audio


def test_validate_wav_rejects_invalid_wave_signature():
    with pytest.raises(RuntimeError, match="invalid WAV header"):
        validate_wav(b"RIFF" + b"\x00" * 4 + b"NOPE" + b"\x00" * 36)


def test_english_speech_prefers_english_voice(monkeypatch):
    selected_voices = []

    async def fake_synthesize(text, voice):
        selected_voices.append(voice)
        return b"mp3"

    async def fake_convert(_audio):
        return b"wav"

    monkeypatch.setattr(
        text_to_speech,
        "_synthesize_with_voice",
        fake_synthesize,
    )
    monkeypatch.setattr(
        text_to_speech,
        "convert_mp3_to_wav",
        fake_convert,
    )

    audio = asyncio.run(
        text_to_speech.generate_speech(
            "This reply should remain in English."
        )
    )

    assert selected_voices == [text_to_speech.FALLBACK_ENGLISH_VOICE]
    assert audio == b"wav"


def test_mp3_speech_skips_wav_conversion(monkeypatch):
    async def fake_synthesize(text, voice):
        assert voice == text_to_speech.PRIMARY_HINDI_VOICE
        return b"mp3-audio"

    async def fail_if_converted(_audio):
        raise AssertionError("Live MP3 output should skip WAV conversion.")

    monkeypatch.setattr(
        text_to_speech,
        "_synthesize_with_voice",
        fake_synthesize,
    )
    monkeypatch.setattr(
        text_to_speech,
        "convert_mp3_to_wav",
        fail_if_converted,
    )

    audio = asyncio.run(
        text_to_speech.generate_speech(
            "\u0928\u092e\u0938\u094d\u0924\u0947",
            language="hi",
            output_format="mp3",
        )
    )

    assert audio == b"mp3-audio"


def test_hindi_speech_does_not_fall_back_to_an_english_voice(monkeypatch):
    selected_voices = []

    async def failing_hindi_synthesis(text, voice):
        selected_voices.append(voice)
        raise RuntimeError("Hindi voice temporarily unavailable")

    monkeypatch.setattr(
        text_to_speech,
        "_synthesize_with_voice",
        failing_hindi_synthesis,
    )

    with pytest.raises(RuntimeError, match="All eligible TTS voices failed"):
        asyncio.run(
            text_to_speech.generate_speech(
                "\u0928\u092e\u0938\u094d\u0924\u0947",
                language="hi",
            )
        )

    assert selected_voices == [text_to_speech.PRIMARY_HINDI_VOICE]


def test_english_speech_does_not_fall_back_to_a_hindi_voice(monkeypatch):
    selected_voices = []

    async def failing_english_synthesis(text, voice):
        selected_voices.append(voice)
        raise RuntimeError("English voice temporarily unavailable")

    monkeypatch.setattr(
        text_to_speech,
        "_synthesize_with_voice",
        failing_english_synthesis,
    )

    with pytest.raises(RuntimeError, match="All eligible TTS voices failed"):
        asyncio.run(
            text_to_speech.generate_speech(
                "Hello there.",
                language="en",
            )
        )

    assert selected_voices == [text_to_speech.FALLBACK_ENGLISH_VOICE]


def test_cartesia_failure_falls_back_to_edge_without_live_requests(monkeypatch):
    calls = []

    async def failing_cartesia(**kwargs):
        calls.append(("cartesia", kwargs["language"]))
        raise RuntimeError("Cartesia HTTP 429 quota exceeded.")

    async def fake_edge(**kwargs):
        calls.append(("edge", kwargs["language"]))
        return b"edge-audio"

    monkeypatch.setattr(
        text_to_speech.settings,
        "cartesia_api_key",
        "test-key",
    )
    monkeypatch.setattr(
        text_to_speech.settings,
        "cartesia_english_voice_id",
        "configured-english-id",
    )
    monkeypatch.setattr(
        text_to_speech.settings,
        "cartesia_hindi_voice_id",
        "configured-hindi-id",
    )
    monkeypatch.setattr(
        text_to_speech.settings,
        "cartesia_fallback_enabled",
        True,
    )
    monkeypatch.setattr(
        text_to_speech,
        "generate_cartesia_speech",
        failing_cartesia,
    )
    monkeypatch.setattr(
        text_to_speech,
        "generate_edge_speech",
        fake_edge,
    )

    audio = asyncio.run(
        text_to_speech.generate_speech(
            "Hello there.",
            language="en",
            output_format="mp3",
        )
    )

    assert audio == b"edge-audio"
    assert calls == [("cartesia", "en"), ("edge", "en")]


def test_cartesia_failure_does_not_change_provider_without_opt_in(monkeypatch):
    async def failing_cartesia(**_kwargs):
        raise RuntimeError("Cartesia unavailable")

    async def unexpected_edge(**_kwargs):
        raise AssertionError("Edge fallback must remain disabled.")

    monkeypatch.setattr(text_to_speech.settings, "cartesia_api_key", "test-key")
    monkeypatch.setattr(
        text_to_speech.settings,
        "cartesia_english_voice_id",
        "configured-english-id",
    )
    monkeypatch.setattr(
        text_to_speech.settings,
        "cartesia_hindi_voice_id",
        "configured-hindi-id",
    )
    monkeypatch.setattr(
        text_to_speech.settings,
        "cartesia_fallback_enabled",
        False,
    )
    monkeypatch.setattr(
        text_to_speech,
        "generate_cartesia_speech",
        failing_cartesia,
    )
    monkeypatch.setattr(
        text_to_speech,
        "generate_edge_speech",
        unexpected_edge,
    )

    with pytest.raises(RuntimeError, match="Cartesia unavailable"):
        asyncio.run(
            text_to_speech.generate_speech(
                "Hello there.",
                language="en",
            )
        )


def test_missing_cartesia_requires_explicit_edge_fallback(monkeypatch):
    async def unexpected_edge(**_kwargs):
        raise AssertionError("Edge TTS must not be used without opt-in.")

    monkeypatch.setattr(text_to_speech.settings, "cartesia_api_key", None)
    monkeypatch.setattr(
        text_to_speech.settings,
        "cartesia_fallback_enabled",
        False,
    )
    monkeypatch.setattr(
        text_to_speech,
        "generate_edge_speech",
        unexpected_edge,
    )

    with pytest.raises(
        RuntimeError,
        match="Edge TTS fallback is disabled",
    ):
        asyncio.run(
            text_to_speech.generate_speech(
                "Hello there.",
                language="en",
            )
        )


def test_explicit_edge_fallback_uses_configured_language_voice(monkeypatch):
    selected_voices = []

    async def fake_synthesize(text, voice):
        selected_voices.append(voice)
        return b"mp3"

    monkeypatch.setattr(text_to_speech.settings, "cartesia_api_key", None)
    monkeypatch.setattr(
        text_to_speech.settings,
        "cartesia_fallback_enabled",
        True,
    )
    monkeypatch.setattr(
        text_to_speech.settings,
        "edge_tts_english_voice",
        "en-US-AriaNeural",
    )
    monkeypatch.setattr(
        text_to_speech,
        "_synthesize_with_voice",
        fake_synthesize,
    )

    audio = asyncio.run(
        text_to_speech.generate_speech(
            "This reply should remain in English.",
            language="en",
            output_format="mp3",
        )
    )

    assert audio == b"mp3"
    assert selected_voices == ["en-US-AriaNeural"]


def test_cartesia_uses_configured_model_and_language_voice(monkeypatch):
    captured = {}

    class FakeResponse:
        status_code = 200
        content = b"mp3"
        text = ""

    class FakeClient:
        async def post(self, url, *, json, headers):
            captured.update(url=url, payload=json, headers=headers)
            return FakeResponse()

    monkeypatch.setattr(text_to_speech.settings, "cartesia_api_key", "test-key")
    monkeypatch.setattr(text_to_speech.settings, "cartesia_model", "sonic-test")
    monkeypatch.setattr(
        text_to_speech.settings,
        "cartesia_english_voice_id",
        "configured-english-id",
    )
    monkeypatch.setattr(
        text_to_speech.settings,
        "cartesia_hindi_voice_id",
        "configured-hindi-id",
    )
    monkeypatch.setattr(
        text_to_speech,
        "_get_cartesia_client",
        lambda: FakeClient(),
    )

    result = asyncio.run(
        text_to_speech.generate_cartesia_speech(
            "Namaste.",
            language="hinglish",
            output_format="mp3",
        )
    )

    assert result == b"mp3"
    assert captured["payload"]["model_id"] == "sonic-test"
    assert captured["payload"]["voice"]["id"] == "configured-hindi-id"
    assert captured["payload"]["language"] == "hi"


def test_cartesia_hindi_voice_never_defaults_to_english(monkeypatch):
    monkeypatch.setattr(
        text_to_speech.settings,
        "cartesia_english_voice_id",
        "configured-english-id",
    )
    monkeypatch.setattr(
        text_to_speech.settings,
        "cartesia_hindi_voice_id",
        None,
    )

    with pytest.raises(RuntimeError, match="Cartesia Hindi voice ID"):
        text_to_speech._resolve_cartesia_voice_and_language("hi")


def test_english_cartesia_voice_resolves_exact_id_without_language_fallback(
    monkeypatch,
):
    english_voice_id = "db6b0ed5-d5d3-463d-ae85-518a07d3c2b4"
    hindi_voice_id = "configured-hindi-id"
    monkeypatch.setattr(
        text_to_speech.settings,
        "cartesia_english_voice_id",
        english_voice_id,
    )
    monkeypatch.setattr(
        text_to_speech.settings,
        "cartesia_hindi_voice_id",
        hindi_voice_id,
    )

    assert text_to_speech._resolve_cartesia_voice_and_language("en") == (
        english_voice_id,
        "en",
    )
    assert text_to_speech._resolve_cartesia_voice_and_language("hi") == (
        hindi_voice_id,
        "hi",
    )


def test_unconfigured_cartesia_voice_override_is_rejected(monkeypatch):
    monkeypatch.setattr(
        text_to_speech.settings,
        "cartesia_english_voice_id",
        "configured-english-id",
    )

    with pytest.raises(ValueError, match="does not match the configured"):
        text_to_speech._resolve_cartesia_voice_and_language(
            "en",
            voice="unconfigured-voice-id",
        )


def test_detect_language_honors_explicit_request_for_hindi():
    assert text_to_speech.detect_language("Please speak in Hindi.") == "hi"
    assert text_to_speech.detect_language("Aap kaise ho?") == "hinglish"
    assert text_to_speech.detect_language("Please speak in English.") == "en"


def test_detect_language_recognizes_long_mixed_hinglish_turns():
    assert text_to_speech.detect_language(
        "I have been thinking about it all afternoon and mujhe lagta "
        "a small change might help."
    ) == "hinglish"
    assert text_to_speech.detect_language(
        "मुझे aaj bahut stress ho raha hai."
    ) == "hinglish"
    assert text_to_speech.detect_language(
        "मुझे आज काम के बाद चाय पीनी है।"
    ) == "hi"


def test_explicit_language_switches_are_recognized_across_supported_languages():
    assert (
        text_to_speech.detect_explicit_language("Switch to English please.")
        == "en"
    )
    assert (
        text_to_speech.detect_explicit_language("Hindi mein jawab do.")
        == "hi"
    )
    assert (
        text_to_speech.detect_explicit_language("Hinglish mein bolo.")
        == "hinglish"
    )
    assert (
        text_to_speech.detect_explicit_language(
            "\u0939\u093f\u0902\u0926\u0940 \u092e\u0947\u0902 "
            "\u091c\u0935\u093e\u092c \u0926\u094b\u0964"
        )
        == "hi"
    )


def test_prepare_speech_text_preserves_devanagari_and_removes_emoji():
    assert prepare_speech_text("नमस्ते 👋 दुनिया!") == "नमस्ते दुनिया!"


def test_prepare_speech_text_rejects_non_speakable_fragments():
    with pytest.raises(ValueError, match="no speakable characters"):
        prepare_speech_text("👋 ✨")


def test_prepare_speech_text_collapses_adjacent_repeated_words():
    assert prepare_speech_text("Hello hello, नमस्ते नमस्ते!") == (
        "Hello, नमस्ते!"
    )


@pytest.mark.anyio
async def test_sarvam_tts_uses_language_voice_and_decodes_audio(monkeypatch):
    request_payload = {}
    audio = b"fake-mp3-audio"

    async def handler(request):
        request_payload.update(json.loads(request.content))
        assert request.headers["api-subscription-key"] == "test-key"
        return httpx.Response(
            200,
            json={"audios": [base64.b64encode(audio).decode("ascii")]},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(text_to_speech, "_sarvam_tts_client", client)
    monkeypatch.setattr(text_to_speech.settings, "sarvam_api_key", "test-key")
    monkeypatch.setattr(
        text_to_speech.settings,
        "sarvam_tts_model",
        "bulbul:v4-flash",
    )
    monkeypatch.setattr(text_to_speech.settings, "tts_provider", "sarvam")

    result = await text_to_speech.generate_speech(
        "Hello hello there.",
        language="en",
        output_format="mp3",
    )

    assert result == audio
    assert request_payload["model"] == "bulbul:v4-flash"
    assert request_payload["speaker"] == "simran_en_customer"
    assert request_payload["language_code"] == "en-IN"
    assert request_payload["speech_sample_rate"] == 24000
    assert request_payload["text"] == "Hello there."


@pytest.mark.anyio
async def test_sarvam_tts_uses_hindi_speaker_for_hindi_and_hinglish(monkeypatch):
    request_payload = {}

    async def handler(request):
        request_payload.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={"audios": [base64.b64encode(b"mp3").decode("ascii")]},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(text_to_speech, "_sarvam_tts_client", client)
    monkeypatch.setattr(text_to_speech.settings, "sarvam_api_key", "test-key")

    await text_to_speech.generate_sarvam_speech(
        "नमस्ते",
        language="hi",
        output_format="mp3",
    )

    assert request_payload["speaker"] == "simran_hi_conversation"
    assert request_payload["language_code"] == "hi-IN"


@pytest.mark.anyio
async def test_sarvam_tts_falls_back_to_edge_when_cartesia_is_unconfigured(
    monkeypatch,
):
    monkeypatch.setattr(text_to_speech.settings, "tts_provider", "sarvam")
    monkeypatch.setattr(text_to_speech.settings, "sarvam_api_key", "test-key")
    monkeypatch.setattr(text_to_speech.settings, "cartesia_api_key", None)
    monkeypatch.setattr(
        text_to_speech,
        "generate_sarvam_speech",
        AsyncMock(side_effect=RuntimeError("Sarvam unavailable")),
    )
    edge = AsyncMock(return_value=b"edge-audio")
    monkeypatch.setattr(text_to_speech, "generate_edge_speech", edge)

    result = await text_to_speech.generate_speech(
        "Hello there.",
        language="en",
    )

    assert result == b"edge-audio"
    edge.assert_awaited_once()
