import base64
import json
import wave
from io import BytesIO

import httpx
import numpy as np
import pytest

from app.services import speech_to_text


def _wav_bytes(samples: np.ndarray) -> bytes:
    buffer = BytesIO()
    with wave.open(buffer, "wb") as audio_file:
        audio_file.setnchannels(1)
        audio_file.setsampwidth(2)
        audio_file.setframerate(16000)
        audio_file.writeframes(samples.astype("<i2").tobytes())
    return buffer.getvalue()


def _audible_wav_bytes() -> bytes:
    samples = (
        np.sin(np.linspace(0, 2 * np.pi * 220, 16000)) * 5000
    ).astype(np.int16)
    return _wav_bytes(samples)


@pytest.fixture(autouse=True)
def clear_sarvam_client(monkeypatch):
    monkeypatch.setattr(speech_to_text, "_sarvam_client", None)
    monkeypatch.setattr(speech_to_text.settings, "sarvam_api_key", "test-key")
    monkeypatch.setattr(
        speech_to_text.settings,
        "sarvam_stt_keyterms",
        "Mizu,Saara",
    )


@pytest.mark.anyio
async def test_silent_audio_is_rejected_without_calling_sarvam(monkeypatch):
    def fail_if_called():
        raise AssertionError("Silent audio must not reach Sarvam.")

    monkeypatch.setattr(speech_to_text, "_get_sarvam_client", fail_if_called)

    with pytest.raises(ValueError, match="silent audio"):
        await speech_to_text.transcribe_audio(
            _wav_bytes(np.zeros(16000, dtype=np.int16)),
            "silence.wav",
            "audio/wav",
        )


@pytest.mark.anyio
async def test_sarvam_request_uses_multilingual_model_and_collapses_echoes(
    monkeypatch,
):
    request_data = {}

    async def handler(request):
        request_data["headers"] = request.headers
        request_data["content"] = request.content.decode("latin-1")
        return httpx.Response(
            200,
            json={"transcript": "Hello hello, नमस्ते नमस्ते।"},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(speech_to_text, "_sarvam_client", client)
    monkeypatch.setattr(
        speech_to_text.settings,
        "sarvam_stt_model",
        "saaras:v4",
    )
    monkeypatch.setattr(
        speech_to_text.settings,
        "sarvam_stt_mode",
        "translit",
    )

    result = await speech_to_text.transcribe_audio(
        _audible_wav_bytes(),
        "mixed.wav",
        "audio/wav",
    )

    assert result == "Hello, नमस्ते।"
    assert request_data["headers"]["api-subscription-key"] == "test-key"
    assert 'name="model"\r\n\r\nsaaras:v4' in request_data["content"]
    assert 'name="mode"\r\n\r\ntranslit' in request_data["content"]
    assert 'name="language_code"\r\n\r\nunknown' in request_data["content"]
    assert json.dumps(["Mizu", "Saara"]) in request_data["content"]


@pytest.mark.anyio
async def test_415_retries_with_base64_json(monkeypatch):
    requests = []

    async def handler(request):
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(415)
        return httpx.Response(200, json={"transcript": "Mizu is here."})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(speech_to_text, "_sarvam_client", client)

    audio = _audible_wav_bytes()
    result = await speech_to_text.transcribe_audio(
        audio,
        "voice.wav",
        "audio/wav",
    )

    assert result == "Mizu is here."
    assert len(requests) == 2
    assert json.loads(requests[1].content)["audio"] == base64.b64encode(
        audio
    ).decode("ascii")
    assert json.loads(requests[1].content)["keyterms"] == ["Mizu", "Saara"]


@pytest.mark.anyio
async def test_empty_transcription_is_rejected(monkeypatch):
    async def handler(_request):
        return httpx.Response(200, json={"transcript": "  "})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(speech_to_text, "_sarvam_client", client)

    with pytest.raises(ValueError, match="No speech could be detected"):
        await speech_to_text.transcribe_audio(
            _audible_wav_bytes(),
            "empty-transcript.wav",
            "audio/wav",
        )
