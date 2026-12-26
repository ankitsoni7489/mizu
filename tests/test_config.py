import pytest
from pydantic import ValidationError

from app.core.config import Settings


def _settings(**overrides):
    values = {
        "jwt_secret_key": "test-secret",
        "cors_origins": ["http://localhost:5500"],
        "voice_live_engine": "legacy_pipeline",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def test_llm_and_stt_model_defaults():
    assert _settings().groq_model == "qwen/qwen3.8-27b"
    assert _settings().groq_fallback_model is None
    assert _settings().memory_extraction_model == "qwen/qwen3.8-27b"
    assert _settings().sarvam_stt_model == "saaras:v4"
    assert _settings().sarvam_stt_mode == "codemix"
    assert _settings().sarvam_stt_keyterms == "Mizu,Saara"
    assert _settings().sarvam_tts_model == "bulbul:v4-flash"
    assert _settings().sarvam_tts_speaker == "simran_en_customer"
    assert _settings().sarvam_tts_hindi_speaker == "aparna_hi_customer"
    assert _settings().sarvam_tts_sample_rate == 24000


def test_app_name_defaults_to_mizu():
    assert _settings().app_name == "Mizu AI"


def test_llm_provider_and_models_are_configurable():
    config = _settings(
        llm_provider="openai",
        llm_base_url="https://llm.example/v1",
        llm_api_key="configured",
        llm_model="custom-primary",
        groq_fallback_model="custom-fallback",
        memory_extraction_model="small-memory-model",
        sarvam_stt_mode="codemix",
        sarvam_api_key="configured",
        tts_provider="sarvam",
    )

    assert config.llm_provider == "openai"
    assert config.llm_base_url == "https://llm.example/v1"
    assert config.llm_model == "custom-primary"
    assert config.groq_fallback_model == "custom-fallback"
    assert config.memory_extraction_model == "small-memory-model"
    assert config.sarvam_stt_mode == "codemix"
    assert config.tts_provider == "sarvam"


def test_cors_origins_reject_wildcards_and_non_origin_paths():
    with pytest.raises(ValidationError, match="explicit HTTP\\(S\\) origins"):
        _settings(cors_origins=["*"])

    with pytest.raises(ValidationError, match="explicit HTTP\\(S\\) origins"):
        _settings(cors_origins=["https://example.com/app"])


def test_cors_origins_are_normalized_and_deduplicated():
    config = _settings(
        cors_origins=[
            "https://example.com/",
            "https://example.com",
        ]
    )

    assert config.cors_origins == ["https://example.com"]


def test_production_configuration_requires_provider_credentials_and_https():
    with pytest.raises(
        ValidationError,
        match="Invalid production configuration",
    ):
        _settings(
            environment="production",
            jwt_secret_key="short",
            groq_api_key=None,
            database_provider="supabase",
            supabase_url=None,
            supabase_service_role_key=None,
            cors_origins=["http://localhost:5500"],
        )


def test_valid_production_configuration_is_accepted():
    config = _settings(
        environment="production",
        jwt_secret_key="s" * 40,
        groq_api_key="configured",
        cartesia_api_key="configured",
        cartesia_english_voice_id="english-voice-id",
        cartesia_hindi_voice_id="hindi-voice-id",
        database_provider="supabase",
        supabase_url="https://project.supabase.co",
        supabase_service_role_key="configured",
        cors_origins=["https://mizu.example.com"],
        sarvam_api_key="configured",
    )

    assert config.environment == "production"


def test_production_allows_explicit_loopback_cors_origins():
    config = _settings(
        environment="production",
        jwt_secret_key="s" * 40,
        groq_api_key="configured",
        cartesia_api_key="configured",
        cartesia_english_voice_id="english-voice-id",
        cartesia_hindi_voice_id="hindi-voice-id",
        database_provider="supabase",
        supabase_url="https://project.supabase.co",
        supabase_service_role_key="configured",
        cors_origins=[
            "https://aurenity.in",
            "http://localhost:5500",
            "http://127.0.0.1:5500",
        ],
        sarvam_api_key="configured",
    )

    assert config.cors_origins == [
        "https://aurenity.in",
        "http://localhost:5500",
        "http://127.0.0.1:5500",
    ]


def test_production_still_rejects_non_loopback_http_cors_origins():
    with pytest.raises(
        ValidationError,
        match="production CORS origins must use HTTPS",
    ):
        _settings(
            environment="production",
            jwt_secret_key="s" * 40,
            groq_api_key="configured",
            cartesia_api_key="configured",
            cartesia_english_voice_id="english-voice-id",
            cartesia_hindi_voice_id="hindi-voice-id",
            database_provider="supabase",
            supabase_url="https://project.supabase.co",
            supabase_service_role_key="configured",
            cors_origins=["http://example.com"],
        )


def test_cartesia_requires_explicit_language_voice_ids():
    with pytest.raises(
        ValidationError,
        match="CARTESIA_ENGLISH_VOICE_ID.*CARTESIA_HINDI_VOICE_ID",
    ):
        _settings(
            environment="production",
            tts_provider="cartesia",
            supabase_url="https://project.supabase.co",
            supabase_service_role_key="configured",
            cartesia_api_key="configured",
            cartesia_english_voice_id=None,
            cartesia_hindi_voice_id=None,
        )


def test_english_cartesia_voice_default_is_locked():
    config = _settings()

    assert (
        config.cartesia_english_voice_id
        == "db6b0ed5-d5d3-463d-ae85-518a07d3c2b4"
    )


def test_production_requires_cartesia_or_explicit_fallback():
    with pytest.raises(
        ValidationError,
        match="CARTESIA_API_KEY is required",
    ):
        _settings(
            environment="production",
            jwt_secret_key="s" * 40,
            groq_api_key="configured",
            database_provider="supabase",
            supabase_url="https://project.supabase.co",
            supabase_service_role_key="configured",
            cors_origins=["https://mizu.example.com"],
            tts_provider="cartesia",
        )

    config = _settings(
        environment="production",
        jwt_secret_key="s" * 40,
        groq_api_key="configured",
        cartesia_fallback_enabled=True,
        database_provider="supabase",
        supabase_url="https://project.supabase.co",
        supabase_service_role_key="configured",
        cors_origins=["https://mizu.example.com"],
        tts_provider="cartesia",
    )
    assert config.cartesia_fallback_enabled is True


def test_production_sarvam_requires_key_and_model_without_cartesia_voices():
    with pytest.raises(
        ValidationError,
        match="SARVAM_API_KEY is required",
    ):
        _settings(
            environment="production",
            jwt_secret_key="s" * 40,
            groq_api_key="configured",
            tts_provider="sarvam",
            sarvam_api_key=None,
            database_provider="supabase",
            supabase_url="https://project.supabase.co",
            supabase_service_role_key="configured",
            cors_origins=["https://mizu.example.com"],
        )

    config = _settings(
        environment="production",
        jwt_secret_key="s" * 40,
        groq_api_key="configured",
        tts_provider="sarvam",
        sarvam_api_key="configured",
        sarvam_tts_model="bulbul:v4-flash",
        database_provider="supabase",
        supabase_url="https://project.supabase.co",
        supabase_service_role_key="configured",
        cors_origins=["https://mizu.example.com"],
    )
    assert config.tts_provider == "sarvam"
