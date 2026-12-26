from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from app.services import voice_service
from app.services.intent_guidance import (
    HIGH_RISK_INTENT_TAGS,
    IntentMatch,
    load_intent_examples,
    match_intent,
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def test_load_intent_examples_normalizes_legacy_key_and_mojibake(tmp_path: Path) -> None:
    payload = {
        "intents": [
            {
                "tag": "greetings",
                "patterns": ["hey", "hello"],
                "resonses": ["Hello!  How are you?", "â€œHiâ€\x9d there\ufffd"],
            },
            {
                "tag": "domesticviolence",
                "patterns": ["my partner yells at me"],
                "responses": ["Raw line that must never be returned."],
            },
        ]
    }
    intents_file = tmp_path / "intents.json"
    intents_file.write_text(json.dumps(payload), encoding="utf-8")

    entries = load_intent_examples(intents_file)
    tags = {tag: responses for tag, _, responses in entries}

    assert set(tags) == {"greetings", "domesticviolence"}
    assert tags["greetings"] == ["Hello! How are you?", '"Hi" there']


def test_match_intent_safe_and_high_risk_gating(tmp_path: Path) -> None:
    payload = {
        "intents": [
            {
                "tag": "greetings",
                "patterns": ["hey", "hi"],
                "responses": ["Hello!", "Hey there!"],
            },
            {
                "tag": "self-esteem-A",
                "patterns": ["i feel like i failed myself"],
                "responses": ["You are carrying a lot right now."],
            },
            {
                "tag": "domesticviolence",
                "patterns": ["my partner yells at me"],
                "responses": ["Do not expose raw response."],
            },
        ]
    }
    intents_file = tmp_path / "intents.json"
    intents_file.write_text(json.dumps(payload), encoding="utf-8")
    entries = load_intent_examples(intents_file)

    greeting = match_intent("hey", entries)
    assert greeting is not None
    assert greeting.tag == "greetings"
    assert greeting.is_high_risk is False
    assert greeting.examples == ("Hello!", "Hey there!")

    esteem = match_intent("i feel like i failed myself", entries)
    assert esteem is not None
    assert esteem.tag == "self-esteem-A"
    assert esteem.is_high_risk is False

    abuse = match_intent("my partner yells at me", entries)
    assert abuse is not None
    assert abuse.tag == "domesticviolence"
    assert abuse.is_high_risk is True
    assert abuse.examples == ()
    assert "domesticviolence" in HIGH_RISK_INTENT_TAGS


@pytest.mark.anyio
async def test_stream_voice_turn_stress_trigger_bypasses_llm() -> None:
    async def _fake_stream(*_args, **_kwargs):
        raise AssertionError("generate_reply_stream should not be called on stress trigger")
        yield ""  # pragma: no cover

    events: list[dict] = []
    with (
        patch.object(
            voice_service,
            "transcribe_audio",
            new=AsyncMock(return_value="i am having stress right now"),
        ),
        patch.object(
            voice_service,
            "get_voice_memory_context",
            new=AsyncMock(return_value=""),
        ),
        patch.object(
            voice_service,
            "get_voice_identity_context",
            new=AsyncMock(return_value=""),
        ),
        patch.object(
            voice_service,
            "get_vocal_delivery_cues",
            new=AsyncMock(return_value=None),
        ),
        patch.object(
            voice_service,
            "detects_stress_guidance_trigger",
            return_value=True,
        ),
        patch.object(
            voice_service,
            "get_stress_guidance_response",
            return_value="You can talk to a peer listener or book an expert session.",
        ),
        patch.object(
            voice_service,
            "generate_speech",
            new=AsyncMock(return_value=b"RIFFfakewav"),
        ),
        patch.object(
            voice_service,
            "generate_reply_stream",
            new=_fake_stream,
        ),
    ):
        async for event in voice_service.stream_voice_turn(
            audio_data=b"fake-audio",
            filename="turn.wav",
            content_type="audio/wav",
        ):
            events.append(event)

    complete_events = [e for e in events if e.get("type") == "complete"]
    assert len(complete_events) == 1
    assert "peer listener" in complete_events[0]["reply"].lower()


@pytest.mark.anyio
async def test_stream_voice_turn_passes_safe_intent_guidance_to_llm() -> None:
    captured_page_context: dict[str, object] | None = None

    async def _fake_stream(*_args, **kwargs):
        nonlocal captured_page_context
        captured_page_context = kwargs.get("page_context")
        yield "Hey! How are you feeling today?"

    events: list[dict] = []
    with (
        patch.object(
            voice_service,
            "transcribe_audio",
            new=AsyncMock(return_value="hey"),
        ),
        patch.object(
            voice_service,
            "get_voice_memory_context",
            new=AsyncMock(return_value=""),
        ),
        patch.object(
            voice_service,
            "get_voice_identity_context",
            new=AsyncMock(return_value=""),
        ),
        patch.object(
            voice_service,
            "get_vocal_delivery_cues",
            new=AsyncMock(return_value=None),
        ),
        patch.object(
            voice_service,
            "detects_stress_guidance_trigger",
            return_value=False,
        ),
        patch.object(
            voice_service,
            "match_intent",
            return_value=IntentMatch(
                tag="greetings",
                score=1.0,
                examples=("Hello! How are you today!",),
                is_high_risk=False,
            ),
        ),
        patch.object(
            voice_service,
            "generate_speech",
            new=AsyncMock(return_value=b"RIFFfakewav"),
        ),
        patch.object(
            voice_service,
            "generate_reply_stream",
            new=_fake_stream,
        ),
    ):
        async for event in voice_service.stream_voice_turn(
            audio_data=b"fake-audio",
            filename="turn.wav",
            content_type="audio/wav",
        ):
            events.append(event)

    assert captured_page_context is not None
    assert captured_page_context["intent_guidance"] == {
        "tag": "greetings",
        "examples": ["Hello! How are you today!"],
    }