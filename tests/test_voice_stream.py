
import asyncio
import logging

import pytest

from app.services import voice_service


def test_extract_ready_speech_emits_a_short_natural_clause():
    ready_text, remainder = voice_service._extract_ready_speech(
        "That sounds really good, and I think so."
    )

    assert ready_text == "That sounds really good,"
    assert remainder == "and I think so."


def test_extract_ready_speech_flushes_at_early_word_threshold():
    ready_text, remainder = voice_service._extract_ready_speech(
        "I have been feeling a little overwhelmed lately"
    )

    assert ready_text == "I have been feeling a little"
    assert remainder == "overwhelmed lately"


def test_extract_ready_speech_waits_for_a_complete_word_boundary():
    ready_text, remainder = voice_service._extract_ready_speech(
        "We can take one small"
    )

    assert ready_text is None
    assert remainder == "We can take one small"


def test_split_text_for_speech_collapses_adjacent_duplicates():
    assert voice_service.split_text_for_speech(
        "We should should speak speak slowly."
    ) == ["We should speak slowly."]


@pytest.fixture
def mock_stream_dependencies(monkeypatch):
    captured = {}

    async def fake_transcribe_audio(**kwargs):
        return "Hello Mizu"

    async def fake_get_vocal_delivery_cues(audio_data):
        return {
            "cue": "elevated_variation",
            "confidence": "moderate",
            "debug_detail": "must not be emitted",
        }

    async def fake_generate_reply_stream(**kwargs):
        captured["response_language"] = kwargs.get("response_language")
        yield "Hello there. "
        yield "How can I help you today?"

    async def fake_generate_speech(
        text,
        language=None,
        output_format="wav",
    ):
        captured["tts_language"] = language
        captured["output_format"] = output_format
        return b"fake-wav-audio-" + text.encode("utf-8")

    monkeypatch.setattr(
        voice_service,
        "transcribe_audio",
        fake_transcribe_audio,
    )
    monkeypatch.setattr(
        voice_service,
        "get_vocal_delivery_cues",
        fake_get_vocal_delivery_cues,
    )

    monkeypatch.setattr(
        voice_service,
        "generate_reply_stream",
        fake_generate_reply_stream,
    )

    monkeypatch.setattr(
        voice_service,
        "generate_speech",
        fake_generate_speech,
    )

    monkeypatch.setattr(
        voice_service,
        "get_safety_response",
        lambda mode, response_language=None: None,
    )
    return captured


def test_current_turn_language_overrides_older_explicit_preference():
    history = [
        {
            "role": "user",
            "content": "Please speak only in English.",
        }
    ]

    assert (
        voice_service.resolve_response_language(
            "Mujhe coffee chahiye.",
            history,
        )
        == "hinglish"
    )
    assert (
        voice_service.resolve_response_language(
            "Please speak in Hindi.",
            history,
        )
        == "hi"
    )
    assert (
        voice_service.resolve_response_language(
            "\u0928\u092e\u0938\u094d\u0924\u0947",
            [],
        )
        == "hi"
    )


@pytest.mark.parametrize(
    ("history", "transcript", "expected_language"),
    [
        (
            [
                {"role": "user", "content": "I want to keep chatting in English."},
                {"role": "assistant", "content": "Of course, I can help."},
            ],
            "Mujhe coffee chahiye.",
            "hinglish",
        ),
        (
            [
                {
                    "role": "user",
                    "content": "\u092e\u0941\u091d\u0947 \u0906\u091c "
                    "\u0915\u093e\u092e \u0915\u0947 \u092c\u093e\u0926 "
                    "\u091a\u093e\u092f \u092a\u0940\u0928\u0940 \u0939\u0948\u0964",
                },
                {
                    "role": "assistant",
                    "content": "\u092e\u0948\u0902 \u092f\u0939\u093e\u0901 "
                    "\u0939\u0942\u0901\u0964",
                },
            ],
            "Okay, sounds good.",
            "en",
        ),
        (
            [
                {
                    "role": "user",
                    "content": "\u092e\u0941\u091d\u0947 \u0939\u093f\u0902\u0926\u0940 "
                    "\u092e\u0947\u0902 \u092c\u093e\u0924 \u0915\u0930\u0928\u0940 "
                    "\u0939\u0948\u0964",
                },
                {
                    "role": "assistant",
                    "content": "Hello, I can help with that.",
                },
            ],
            "Okay.",
            "hi",
        ),
        (
            [
                {"role": "user", "content": "Mera naam Sahil hai."},
                {"role": "assistant", "content": "Main yahin hoon."},
            ],
            "Yes, that helps.",
            "en",
        ),
        (
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello, I'm here."},
            ],
            "\u0928\u092e\u0938\u094d\u0924\u0947",
            "hi",
        ),
    ],
)
def test_response_language_follows_current_turn_except_ambiguous_fillers(
    history,
    transcript,
    expected_language,
):
    assert (
        voice_service.resolve_response_language(transcript, history)
        == expected_language
    )


def test_explicit_language_switch_overrides_the_conversation_lock():
    history = [
        {
            "role": "user",
            "content": "\u092e\u0941\u091d\u0947 "
            "\u0939\u093f\u0902\u0926\u0940 \u092e\u0947\u0902 "
            "\u092c\u093e\u0924 \u0915\u0930\u0928\u0940 \u0939\u0948\u0964",
        },
        {
            "role": "assistant",
            "content": "\u092e\u0948\u0902 \u0906\u092a\u0915\u0940 "
            "\u092e\u0926\u0926 \u0915\u0930\u0942\u0901\u0917\u0940\u0964",
        },
    ]

    assert (
        voice_service.resolve_response_language(
            "Switch to English please.",
            history,
        )
        == "en"
    )


@pytest.mark.parametrize(
    ("prior_message", "filler", "expected_language"),
    [
        ("मैं आज काम के बाद चाय पीना चाहती हूँ।", "Okay.", "hi"),
        ("Mujhe coffee chahiye.", "Haan.", "hinglish"),
        ("I would like to continue in English.", "Haan.", "en"),
    ],
)
def test_short_fillers_preserve_the_previous_user_language(
    prior_message,
    filler,
    expected_language,
):
    history = [{"role": "user", "content": prior_message}]

    assert (
        voice_service.resolve_response_language(filler, history)
        == expected_language
    )


def test_explicit_hinglish_switch_wins_over_hindi_history():
    history = [{"role": "user", "content": "मुझे हिंदी में बात करनी है।"}]

    assert (
        voice_service.resolve_response_language(
            "Please switch to Hinglish.",
            history,
        )
        == "hinglish"
    )


def test_session_language_lock_survives_fillers_and_accepts_explicit_switches():
    state = {}
    history = []

    assert voice_service.resolve_response_language(
        "I feel a little tired today.",
        history,
        state,
    ) == "en"
    assert voice_service.resolve_response_language("Hmm.", history, state) == "en"

    assert voice_service.resolve_response_language(
        "Hindi mein baat karo.",
        history,
        state,
    ) == "hi"
    assert voice_service.resolve_response_language(
        "I need a little rest.",
        history,
        state,
    ) == "hi"
    assert voice_service.resolve_response_language("Okay.", history, state) == "hi"

    assert voice_service.resolve_response_language(
        "Switch to Hinglish.",
        history,
        state,
    ) == "hinglish"
    assert voice_service.resolve_response_language(
        "Please speak English only.",
        history,
        state,
    ) == "en"
    assert voice_service.resolve_response_language("Haan.", history, state) == "en"


def test_explicit_language_lock_releases_after_sustained_clear_shift():
    state = {}

    assert voice_service.resolve_response_language(
        "English only, please.",
        session_language_state=state,
    ) == "en"
    assert voice_service.resolve_response_language(
        "Mujhe aaj coffee chahiye.",
        session_language_state=state,
    ) == "en"
    assert voice_service.resolve_response_language(
        "Main kal apni dost se milungi.",
        session_language_state=state,
    ) == "hinglish"
    assert state["session_language_preference"] is None


def test_segment_dedup_collapses_words_and_trims_cross_segment_overlap():
    collapsed = voice_service._collapse_adjacent_duplicate_words(
        "We should should speak speak slowly."
    )
    assert collapsed == "We should speak slowly."
    assert voice_service._trim_segment_overlap(
        "We should plan the next step",
        "the next step carefully.",
    ) == "carefully."
    assert voice_service._trim_segment_overlap(
        "मैं यहाँ हूँ",
        "यहाँ हूँ, सुन रही हूँ।",
    ) == "सुन रही हूँ।"


@pytest.mark.parametrize(
    ("transcript", "expected_language"),
    [
        ("\u0928\u092e\u0938\u094d\u0924\u0947", "hi"),
        (
            "\u092e\u0941\u091d\u0947 \u092c\u093e\u0924 "
            "\u0915\u0930\u0928\u0940 \u0939\u0948",
            "hi",
        ),
        ("Mujhe aaj thoda stress ho raha hai.", "hinglish"),
        ("Namaste, mujhe baat karni hai.", "hinglish"),
    ],
)
def test_first_turn_detects_hindi_and_hinglish(transcript, expected_language):
    assert voice_service.resolve_response_language(transcript) == expected_language


@pytest.mark.parametrize(
    ("prior_message", "transcript", "expected_language"),
    [
        (
            "I have been feeling stressed about work lately.",
            "Mujhe aaj stress ho raha hai.",
            "hinglish",
        ),
        (
            "I have been feeling stressed about work lately.",
            "Mujhe coffee.",
            "hinglish",
        ),
        (
            "I have been feeling stressed about work lately.",
            "\u092e\u0941\u091d\u0947 \u0915\u093e\u092e "
            "\u0915\u094b \u0932\u0947\u0915\u0930 \u0924\u0928\u093e\u0935 "
            "\u0939\u0948",
            "hi",
        ),
        (
            "Mujhe aaj stress ho raha hai.",
            "I feel anxious about work today.",
            "en",
        ),
        (
            "Main aaj thoda pareshan hoon.",
            "Okay.",
            "hinglish",
        ),
        (
            "I have been feeling stressed about work lately.",
            "Haan.",
            "en",
        ),
        (
            "Main aaj thoda pareshan hoon.",
            "I'm feeling bahut anxious today.",
            "hinglish",
        ),
    ],
)
def test_language_switches_automatically_on_current_turn(
    prior_message,
    transcript,
    expected_language,
):
    history = [{"role": "user", "content": prior_message}]

    assert (
        voice_service.resolve_response_language(transcript, history)
        == expected_language
    )


@pytest.mark.anyio
async def test_stream_voice_turn_emits_metadata_audio_and_complete(
    mock_stream_dependencies,
):
    events = []

    async for event in voice_service.stream_voice_turn(
        audio_data=b"fake-input-audio",
        filename="test.wav",
        content_type="audio/wav",
        conversation_history=[],
    ):
        events.append(event)

    assert events[0]["type"] == "metadata"
    assert events[0]["transcript"] == "Hello Mizu"
    assert "mode" in events[0]
    assert events[0]["vocal_cue"] == {
        "cue": "elevated_variation",
        "confidence": "moderate",
    }

    audio_events = [
        event for event in events
        if event["type"] == "audio"
    ]

    assert len(audio_events) >= 1

    for index, event in enumerate(audio_events):
        assert event["sequence"] == index
        assert isinstance(event["audio"], bytes)
        assert event["audio"]

    assert events[-1]["type"] == "complete"
    assert events[-1]["reply"] == (
        "Hello there. How can I help you today?"
    )
    assert events[-1]["audio_available"] is True
    assert events[-1]["audio_failures"] == 0
    assert events[-1]["audio_format"] == "wav"


@pytest.mark.anyio
async def test_stream_collapses_transcript_before_language_detection_and_history(
    mock_stream_dependencies,
    monkeypatch,
):
    async def fake_transcribe_audio(**_kwargs):
        return "Mujhe mujhe coffee chahiye."

    captured_history = []

    async def fake_reply_stream(**kwargs):
        mock_stream_dependencies["response_language"] = kwargs.get(
            "response_language"
        )
        captured_history.extend(kwargs["conversation_history"])
        yield "I hear you."

    monkeypatch.setattr(
        voice_service,
        "transcribe_audio",
        fake_transcribe_audio,
    )
    monkeypatch.setattr(
        voice_service,
        "generate_reply_stream",
        fake_reply_stream,
    )

    events = [
        event
        async for event in voice_service.stream_voice_turn(
            audio_data=b"fake-input-audio",
            filename="test.wav",
            content_type="audio/wav",
            conversation_history=[],
        )
    ]

    assert events[0]["transcript"] == "Mujhe coffee chahiye."
    assert captured_history == [
        {"role": "user", "content": "Mujhe coffee chahiye."}
    ]
    assert mock_stream_dependencies["response_language"] == "hinglish"


@pytest.mark.anyio
async def test_safety_reply_is_deduplicated_before_audio_and_completion(
    mock_stream_dependencies,
    monkeypatch,
):
    synthesized_text = []

    async def capture_speech(text, language=None, output_format="wav"):
        synthesized_text.append(text)
        return b"fake-audio"

    monkeypatch.setattr(
        voice_service,
        "get_safety_response",
        lambda mode, response_language=None: "I I am here with you.",
    )
    monkeypatch.setattr(
        voice_service,
        "generate_speech",
        capture_speech,
    )

    events = [
        event
        async for event in voice_service.stream_voice_turn(
            audio_data=b"fake-input-audio",
            filename="test.wav",
            content_type="audio/wav",
            conversation_history=[],
        )
    ]

    assert synthesized_text == ["I am here with you."]
    assert events[-1]["reply"] == "I am here with you."


@pytest.mark.anyio
async def test_stream_voice_turn_logs_stage_timings(
    mock_stream_dependencies,
    caplog,
):
    caplog.set_level(logging.INFO, logger="app.services.voice_service")

    async for _ in voice_service.stream_voice_turn(
        audio_data=b"fake-input-audio",
        filename="test.wav",
        content_type="audio/wav",
    ):
        pass

    for metric in (
        "stage=transcription",
        "stage=memory_context_lookup",
        "stage=identity_context_lookup",
        "stage=acoustic_analysis",
        "stage=pre_llm_ready",
        "stt_ms=",
        "llm_ttft_ms=",
        "time_to_first_text_ms=",
        "stage=enqueue_duration",
        "stage=segment_wait",
        "stage=tts_chunk_synthesis",
        "tts_first_chunk_ms=",
        "time_to_first_tts_audio_ms=",
        "inter_chunk_gap_ms=",
        "progressive voice turn finished: duration_ms=",
    ):
        assert metric in caplog.text


@pytest.mark.anyio
async def test_tts_segments_synthesize_ahead_but_emit_in_order(
    mock_stream_dependencies,
    monkeypatch,
):
    second_segment_started = asyncio.Event()
    generated_segments = []

    async def fake_reply_stream(**kwargs):
        yield "One two three four five. "
        yield "Second phrase is ready now."

    async def overlapping_generate_speech(
        text,
        language=None,
        output_format="wav",
    ):
        generated_segments.append(text)
        if text.startswith("One"):
            await asyncio.wait_for(second_segment_started.wait(), timeout=1)
            return b"first-audio"
        second_segment_started.set()
        return b"second-audio"

    monkeypatch.setattr(
        voice_service,
        "generate_reply_stream",
        fake_reply_stream,
    )
    monkeypatch.setattr(
        voice_service,
        "generate_speech",
        overlapping_generate_speech,
    )

    events = [
        event
        async for event in voice_service.stream_voice_turn(
                    audio_data=b"fake-input-audio",
                    filename="test.wav",
                    content_type="audio/wav",
        )
    ]
    audio_events = [event for event in events if event["type"] == "audio"]

    assert generated_segments == ["One two three four five.", "Second phrase is ready now."]
    assert [event["audio"] for event in audio_events] == [
        b"first-audio",
        b"second-audio",
    ]


@pytest.mark.anyio
async def test_clause_audio_is_emitted_before_reply_stream_finishes(
    mock_stream_dependencies,
    monkeypatch,
):
    first_audio_emitted = asyncio.Event()
    synthesized_text = []

    async def gated_reply_stream(**kwargs):
        yield "I hear you, "
        await asyncio.wait_for(first_audio_emitted.wait(), timeout=1)
        yield "and I am listening."

    async def fake_speech(text, language=None, output_format="wav"):
        synthesized_text.append(text)
        return b"clause-audio"

    monkeypatch.setattr(
        voice_service,
        "generate_reply_stream",
        gated_reply_stream,
    )
    monkeypatch.setattr(
        voice_service,
        "generate_speech",
        fake_speech,
    )

    events = []
    async for event in voice_service.stream_voice_turn(
        audio_data=b"fake-input-audio",
        filename="test.wav",
        content_type="audio/wav",
    ):
        events.append(event)
        if event["type"] == "audio":
            first_audio_emitted.set()

    assert synthesized_text[0] == "I hear you,"
    assert events[-1]["reply"] == "I hear you, and I am listening."


@pytest.mark.anyio
async def test_tts_queue_skips_short_and_multilingual_duplicates(
    mock_stream_dependencies,
    monkeypatch,
):
    synthesized_text = []

    async def repeated_reply_stream(**_kwargs):
        yield "Hello there. "
        yield "hello, THERE! "
        yield "नमस्ते आप यहाँ हैं। "
        yield "नमस्ते, आप यहाँ हैं!"
        yield " We should plan the next step. "
        yield " the next step carefully."

    async def capture_speech(text, language=None, output_format="wav"):
        synthesized_text.append(text)
        return b"audio"

    monkeypatch.setattr(
        voice_service,
        "generate_reply_stream",
        repeated_reply_stream,
    )
    monkeypatch.setattr(
        voice_service,
        "generate_speech",
        capture_speech,
    )

    events = [
        event
        async for event in voice_service.stream_voice_turn(
        audio_data=b"fake-input-audio",
        filename="test.wav",
        content_type="audio/wav",
        )
    ]

    assert synthesized_text == [
        "Hello there.",
        "नमस्ते आप यहाँ हैं।",
        "We should plan the next step.",
        "carefully.",
    ]
    assert [event["sequence"] for event in events if event["type"] == "audio"] == [
        0,
        1,
        2,
        3,
    ]
    assert events[-1]["reply"].endswith("We should plan the next step. carefully.")


def test_tts_queue_detects_prefix_and_suffix_echoes():
    assert voice_service._has_prefix_suffix_echo(
        "I am here with you",
        "here with you",
    )
    assert voice_service._has_prefix_suffix_echo(
        "I am here with you",
        "I am here with you now",
    )
    assert not voice_service._has_prefix_suffix_echo(
        "I am here with you",
        "you can tell me",
    )


@pytest.mark.anyio
async def test_stream_voice_turn_preserves_reply_when_tts_fails(
    mock_stream_dependencies,
    monkeypatch,
):
    async def failing_generate_speech(
        text,
        language=None,
        output_format="wav",
    ):
        raise RuntimeError("Edge temporarily unavailable")

    monkeypatch.setattr(
        voice_service,
        "generate_speech",
        failing_generate_speech,
    )

    events = []

    async for event in voice_service.stream_voice_turn(
        audio_data=b"fake-input-audio",
        filename="test.wav",
        content_type="audio/wav",
        conversation_history=[],
    ):
        events.append(event)

    assert [event for event in events if event["type"] == "audio"] == []
    assert events[-1]["type"] == "complete"
    assert events[-1]["reply"] == "Hello there. How can I help you today?"
    assert events[-1]["audio_available"] is False
    assert events[-1]["audio_failures"] == 2


@pytest.mark.anyio
async def test_stream_voice_turn_keeps_hindi_language_for_reply_and_tts(
    mock_stream_dependencies,
    monkeypatch,
):
    async def fake_hindi_transcription(**kwargs):
        return "\u0928\u092e\u0938\u094d\u0924\u0947"

    monkeypatch.setattr(
        voice_service,
        "transcribe_audio",
        fake_hindi_transcription,
    )

    async for _ in voice_service.stream_voice_turn(
        audio_data=b"fake-input-audio",
        filename="test.wav",
        content_type="audio/wav",
        conversation_history=[
            {
                "role": "user",
                "content": "\u092e\u0941\u091d\u0947 \u0906\u091c "
                "\u0915\u093e\u092e \u0915\u0947 \u092c\u093e\u0926 "
                "\u091a\u093e\u092f \u092a\u0940\u0928\u0940 \u0939\u0948\u0964",
            }
        ],
        audio_output_format="mp3",
    ):
        pass

    assert mock_stream_dependencies["response_language"] == "hi"
    assert mock_stream_dependencies["tts_language"] == "hi"
    assert mock_stream_dependencies["output_format"] == "mp3"


@pytest.mark.anyio
async def test_stream_voice_turn_rejects_empty_audio():
    with pytest.raises(ValueError, match="Incoming audio is empty"):
        async for _ in voice_service.stream_voice_turn(
            audio_data=b"",
            filename="test.wav",
            content_type="audio/wav",
        ):
            pass


@pytest.mark.anyio
async def test_stream_voice_turn_rejects_empty_transcription(
    monkeypatch,
):
    async def fake_transcribe_audio(**kwargs):
        return ""

    monkeypatch.setattr(
        voice_service,
        "transcribe_audio",
        fake_transcribe_audio,
    )

    with pytest.raises(ValueError, match="empty transcript"):
        async for _ in voice_service.stream_voice_turn(
            audio_data=b"fake-input-audio",
            filename="test.wav",
            content_type="audio/wav",
        ):
            pass


@pytest.mark.anyio
async def test_stream_voice_turn_propagates_generation_error(
    monkeypatch,
):
    async def fake_transcribe_audio(**kwargs):
        return "Hello Mizu"

    async def failing_reply_stream(**kwargs):
        raise RuntimeError("Groq connection failed")
        yield

    monkeypatch.setattr(
        voice_service,
        "transcribe_audio",
        fake_transcribe_audio,
    )

    monkeypatch.setattr(
        voice_service,
        "generate_reply_stream",
        failing_reply_stream,
    )

    monkeypatch.setattr(
        voice_service,
        "get_safety_response",
        lambda mode, response_language=None: None,
    )

    with pytest.raises(RuntimeError, match="Groq connection failed"):
        async for _ in voice_service.stream_voice_turn(
            audio_data=b"fake-input-audio",
            filename="test.wav",
            content_type="audio/wav",
        ):
            pass
