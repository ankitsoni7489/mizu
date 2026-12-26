from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
GROQ_MODEL = "qwen/qwen3.8-27b"
LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}

ETERNIA_OVERVIEW_CONTEXT = (
    "Eternia platform overview: Eternia is a student wellbeing and AI companion "
    "web experience where Mizu serves as the conversational voice and chat "
    "companion across English, Hindi, and Hinglish. Use page_context (route, "
    "section, page_title) when present to orient the user, and never invent "
    "pricing, unannounced features, or policy claims not present in context."
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "Mizu AI"
    app_version: str = "0.1.0"
    environment: str = "development"
    eternia_overview_context: str = ETERNIA_OVERVIEW_CONTEXT

    # Live voice routing (Option A: Gemini Live relay for /voice/live)
    voice_live_engine: Literal["gemini_live", "legacy_pipeline"] = "gemini_live"
    gemini_api_key: str | None = None
    gemini_live_model: str = "gemini-live-1"
    gemini_live_api_version: str = "v1beta"
    gemini_live_voice_name: str = "Aoede"
    gemini_live_input_sample_rate: int = Field(default=16000, ge=8000, le=48000)
    gemini_live_output_sample_rate: int = Field(default=24000, ge=8000, le=48000)
    gemini_live_idle_ping_seconds: float = Field(default=45.0, ge=5.0, le=110.0)
    gemini_live_session_max_seconds: float = Field(default=900.0, ge=30.0, le=3600.0)

    # Audio upload limits
    max_audio_size_bytes: int = Field(
        default=15 * 1024 * 1024,
        ge=1024,
        le=100 * 1024 * 1024,
    )
    rate_limit_default_per_minute: int = Field(default=120, ge=1, le=10000)
    rate_limit_auth_per_minute: int = Field(default=10, ge=1, le=1000)
    rate_limit_voice_per_minute: int = Field(default=20, ge=1, le=1000)

    # Database selection
    database_provider: Literal["mongodb", "supabase"] = "mongodb"

    # MongoDB
    mongodb_uri: str | None = None
    mongodb_database: str = "voicesense"

    # Supabase
    supabase_url: str | None = None
    supabase_service_role_key: str | None = None

    # Groq AI
    groq_api_key: str | None = None
    groq_model: str = GROQ_MODEL
    groq_fallback_model: str | None = None
    groq_temperature: float = Field(default=0.65, ge=0, le=2)
    groq_max_tokens: int = Field(default=1024, ge=1, le=8192)
    llm_provider: Literal["groq", "openai", "azure"] = "groq"
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str | None = None
    llm_api_version: str = "2024-10-21"
    memory_extraction_provider: Literal["groq", "openai", "azure"] | None = None
    memory_extraction_base_url: str | None = None
    memory_extraction_api_key: str | None = None
    memory_extraction_model: str = "qwen/qwen3.8-27b"
    memory_extraction_api_version: str | None = None

    # Text to speech (legacy HTTP / fallback routes)
    tts_provider: Literal["edge", "cartesia", "sarvam"] = "sarvam"
    cartesia_api_key: str | None = None
    cartesia_model: str = "sonic-3.6"
    cartesia_hindi_voice_id: str | None = None
    cartesia_english_voice_id: str | None = (
        "db6b0ed5-d5d3-463d-ae85-518a07d3c2b4"
    )
    cartesia_timeout_seconds: float = Field(default=10.0, ge=1.0, le=60.0)
    cartesia_fallback_enabled: bool = False
    sarvam_api_key: str | None = None
    sarvam_stt_model: str = "saaras:v4"
    sarvam_stt_mode: Literal["translit", "codemix", "transcribe"] = "codemix"
    sarvam_stt_keyterms: str = "Mizu,Saara"
    sarvam_tts_model: str = "bulbul:v4-flash"
    sarvam_tts_speaker: str = "simran_en_customer"
    sarvam_tts_hindi_speaker: str | None = "aparna_hi_customer"
    sarvam_tts_dict_id: str | None = None
    sarvam_tts_enable_preprocessing: bool | None = None
    sarvam_tts_sample_rate: int = Field(default=24000, ge=8000, le=48000)
    sarvam_tts_timeout_seconds: float = Field(default=20.0, ge=1.0, le=60.0)
    edge_tts_english_voice: str = "en-IN-NeerjaNeural"
    edge_tts_hindi_voice: str = "hi-IN-SwaraNeural"

    # CORS
    cors_origins: list[str] = [
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

    # JWT authentication
    jwt_secret_key: str = Field(...)
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = Field(
        default=30,
        ge=1,
        le=1440,
    )
    eternia_bridge_secret: str | None = None

    @field_validator(
        "sarvam_tts_dict_id",
        "gemini_api_key",
        "sarvam_api_key",
        "cartesia_api_key",
        "groq_api_key",
    )
    @classmethod
    def normalize_optional_string(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().strip('"').strip("'")
        return cleaned or None

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_cors_origins_before(cls, value: Any) -> Any:
        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                return []
            if raw.startswith("["):
                try:
                    return json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise ValueError("CORS_ORIGINS must be valid JSON or a comma-separated list.") from exc
            return [item.strip() for item in raw.split(",") if item.strip()]
        return value

    @field_validator("cors_origins")
    @classmethod
    def validate_cors_origins(cls, origins: list[str]) -> list[str]:
        if not origins:
            raise ValueError("CORS_ORIGINS must contain at least one origin.")

        normalized_origins = []
        for origin in origins:
            if not isinstance(origin, str) or "*" in origin:
                raise ValueError(
                    "CORS_ORIGINS must contain explicit HTTP(S) origins."
                )
            try:
                parsed = urlsplit(origin)
                hostname = parsed.hostname
                parsed.port
            except ValueError as exc:
                raise ValueError(
                    "CORS_ORIGINS contains an invalid origin."
                ) from exc

            if (
                parsed.scheme not in {"http", "https"}
                or not hostname
                or parsed.username
                or parsed.password
                or parsed.path not in {"", "/"}
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError(
                    "CORS_ORIGINS must contain explicit HTTP(S) origins."
                )

            normalized = f"{parsed.scheme}://{parsed.netloc}"
            if normalized not in normalized_origins:
                normalized_origins.append(normalized)
        return normalized_origins

    @model_validator(mode="after")
    def validate_production_configuration(self) -> "Settings":
        errors = []
        has_cartesia_key = bool(self.cartesia_api_key and self.cartesia_api_key.strip())
        has_english_voice = bool(
            self.cartesia_english_voice_id and self.cartesia_english_voice_id.strip()
        )
        has_hindi_voice = bool(
            self.cartesia_hindi_voice_id and self.cartesia_hindi_voice_id.strip()
        )

        if not self.gemini_live_model.strip():
            errors.append("GEMINI_LIVE_MODEL must not be empty")
        if not self.gemini_live_voice_name.strip():
            errors.append("GEMINI_LIVE_VOICE_NAME must not be empty")

        if self.tts_provider == "cartesia" and has_cartesia_key:
            if not self.cartesia_model.strip():
                errors.append("CARTESIA_MODEL must not be empty")
            missing_voices = []
            if not has_english_voice:
                missing_voices.append("CARTESIA_ENGLISH_VOICE_ID")
            if not has_hindi_voice:
                missing_voices.append("CARTESIA_HINDI_VOICE_ID")
            if missing_voices:
                errors.append(
                    f"{', '.join(missing_voices)} are required for Cartesia"
                )

        if self.tts_provider == "sarvam":
            if not self.sarvam_tts_model.strip():
                errors.append("SARVAM_TTS_MODEL must not be empty")

        if not self.edge_tts_english_voice.strip().startswith("en-"):
            errors.append("EDGE_TTS_ENGLISH_VOICE must use an English locale")
        if not self.edge_tts_hindi_voice.strip().startswith("hi-"):
            errors.append("EDGE_TTS_HINDI_VOICE must use a Hindi locale")

        is_production = self.environment.strip().lower() in {
            "prod",
            "production",
        }
        if not is_production:
            if errors:
                raise ValueError(
                    "Invalid voice configuration: " + "; ".join(errors)
                )
            return self

        if len(self.jwt_secret_key.strip()) < 32:
            errors.append("JWT_SECRET_KEY must be at least 32 characters")

        if self.voice_live_engine == "gemini_live":
            if not self.gemini_api_key:
                errors.append(
                    "GEMINI_API_KEY is required when VOICE_LIVE_ENGINE=gemini_live"
                )
        elif not self.groq_api_key or not self.groq_api_key.strip():
            errors.append("GROQ_API_KEY is required")

        if self.voice_live_engine == "legacy_pipeline":
            if (
                self.tts_provider == "cartesia"
                and not has_cartesia_key
                and not self.cartesia_fallback_enabled
            ):
                errors.append(
                    "CARTESIA_API_KEY is required when TTS_PROVIDER=cartesia unless the Edge TTS fallback is explicitly enabled"
                )
            if self.tts_provider == "sarvam":
                if not self.sarvam_api_key or not self.sarvam_api_key.strip():
                    errors.append("SARVAM_API_KEY is required when TTS_PROVIDER=sarvam")
                if not self.sarvam_tts_model.strip():
                    errors.append("SARVAM_TTS_MODEL must not be empty")
                if not (self.sarvam_tts_speaker or "").strip():
                    errors.append("SARVAM_TTS_SPEAKER must not be empty")

        if self.database_provider == "supabase":
            if not self.supabase_url or not self.supabase_url.strip():
                errors.append("SUPABASE_URL is required")
            if (
                not self.supabase_service_role_key
                or not self.supabase_service_role_key.strip()
            ):
                errors.append("SUPABASE_SERVICE_ROLE_KEY is required")
        elif not self.mongodb_uri or not self.mongodb_uri.strip():
            errors.append("MONGODB_URI is required")

        if any(
            not origin.startswith("https://")
            and urlsplit(origin).hostname not in LOOPBACK_HOSTS
            for origin in self.cors_origins
        ):
            errors.append("production CORS origins must use HTTPS")

        if errors:
            raise ValueError(
                "Invalid production configuration: " + "; ".join(errors)
            )
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()