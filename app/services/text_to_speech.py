import asyncio
import base64
import contextlib
import io
import logging
import os
import re
import shutil
import subprocess
import time
import unicodedata
import wave
from pathlib import Path
from typing import Literal

import edge_tts
import httpx

from app.core.config import settings

logger = logging.getLogger(__name__)

DEFAULT_EDGE_VOICE = settings.edge_tts_hindi_voice
PRIMARY_HINDI_VOICE = settings.edge_tts_hindi_voice
FALLBACK_ENGLISH_VOICE = settings.edge_tts_english_voice

HINDI_VOICE_LOCALE = "hi-IN"
REQUIRED_VOICE_GENDER = "Female"

MAX_INPUT_LENGTH = 450
EDGE_TTS_TIMEOUT_SECONDS = 25
EDGE_TTS_MAX_CONCURRENCY = 3

CARTESIA_TTS_BYTES_URL = "https://api.cartesia.ai/tts/bytes"
CARTESIA_API_VERSION = "2026-08-14"

EDGE_RATE = "+0%"
EDGE_PITCH = "+0Hz"
EDGE_VOLUME = "+0%"

AUDIO_VOLUME = 1.15
AUDIO_PEAK_LIMIT = 0.95

_edge_tts_semaphore = asyncio.Semaphore(EDGE_TTS_MAX_CONCURRENCY)
_cartesia_client: httpx.AsyncClient | None = None
_sarvam_tts_client: httpx.AsyncClient | None = None
SARVAM_TTS_URL = "https://api.sarvam.ai/text-to-speech"

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]+")
_TOKEN_RE = re.compile(r"[A-Za-z\u0900-\u097F]+|[^\w\s\u0900-\u097F]+|\s+")

_PRESERVED_PROPER_NOUNS = {"mizu", "eternia", "saara"}

# Common Romanized Hindi/Hinglish tokens mapped to natural Devanagari for hi-IN TTS.
_ROMAN_TO_DEVANAGARI = {
    "aaj": "आज",
    "aap": "आप",
    "aapka": "आपका",
    "aapke": "आपके",
    "aapki": "आपकी",
    "aapko": "आपको",
    "abhi": "अभी",
    "acha": "अच्छा",
    "achha": "अच्छा",
    "accha": "अच्छा",
    "arre": "अरे",
    "aur": "और",
    "bahut": "बहुत",
    "bata": "बता",
    "batao": "बताओ",
    "bhai": "भाई",
    "bilkul": "बिल्कुल",
    "bohot": "बहुत",
    "bolo": "बोलो",
    "chahiye": "चाहिए",
    "chalo": "चलो",
    "dekho": "देखो",
    "ek": "एक",
    "gaya": "गया",
    "gayi": "गई",
    "haan": "हाँ",
    "hai": "है",
    "hain": "हैं",
    "han": "हाँ",
    "ho": "हो",
    "hoga": "होगा",
    "hogi": "होगी",
    "hona": "होना",
    "hoon": "हूँ",
    "hota": "होता",
    "hoti": "होती",
    "hun": "हूँ",
    "ji": "जी",
    "kaisa": "कैसा",
    "kaise": "कैसे",
    "kaisi": "कैसी",
    "kal": "कल",
    "kar": "कर",
    "karna": "करना",
    "karni": "करनी",
    "karo": "करो",
    "karu": "करूँ",
    "koi": "कोई",
    "kuch": "कुछ",
    "kya": "क्या",
    "kyu": "क्यों",
    "kyun": "क्यों",
    "kyunki": "क्योंकि",
    "lagta": "लगता",
    "lagti": "लगती",
    "main": "मैं",
    "matlab": "मतलब",
    "mera": "मेरा",
    "mere": "मेरे",
    "meri": "मेरी",
    "mujhe": "मुझे",
    "mujhse": "मुझसे",
    "nahi": "नहीं",
    "nahin": "नहीं",
    "namaskar": "नमस्कार",
    "namaste": "नमस्ते",
    "ok": "ठीक",
    "okay": "ठीक",
    "pasand": "पसंद",
    "raha": "रहा",
    "rahe": "रहे",
    "rahi": "रही",
    "sab": "सब",
    "sahi": "सही",
    "samajh": "समझ",
    "sunao": "सुनाओ",
    "suno": "सुनो",
    "tera": "आपका",
    "tere": "आपके",
    "teri": "आपकी",
    "theek": "ठीक",
    "thik": "ठीक",
    "thoda": "थोड़ा",
    "tum": "तुम",
    "tumhara": "तुम्हारा",
    "tumhari": "तुम्हारी",
    "tumhe": "तुम्हें",
    "woh": "वह",
    "yaar": "यार",
    "ye": "यह",
    "yeh": "यह",
    "zyada": "ज़्यादा",
}

# English loanwords/cognates rewritten to Devanagari in pure Hindi mode so TTS
# uses native Indic phonetics without English-accented readings.
_HINDI_COGNATE_TO_DEVANAGARI = {
    "app": "ऐप",
    "audio": "ऑडियो",
    "call": "कॉल",
    "chat": "चैट",
    "click": "क्लिक",
    "dashboard": "डैशबोर्ड",
    "email": "ईमेल",
    "expert": "एक्सपर्ट",
    "feature": "सुविधा",
    "features": "सुविधाएँ",
    "file": "फ़ाइल",
    "help": "मदद",
    "internet": "इंटरनेट",
    "link": "लिंक",
    "listener": "लिसनर",
    "message": "संदेश",
    "minute": "मिनट",
    "minutes": "मिनट",
    "note": "नोट",
    "notes": "नोट्स",
    "password": "पासवर्ड",
    "peer": "पियर",
    "problem": "समस्या",
    "report": "विवरण",
    "screen": "स्क्रीन",
    "second": "सेकंड",
    "seconds": "सेकंड",
    "session": "सेशन",
    "share": "साझा",
    "support": "सहायता",
    "system": "प्रणाली",
    "test": "जाँच",
    "time": "समय",
    "update": "अपडेट",
    "video": "वीडियो",
    "website": "वेबसाइट",
}


def _resolve_sarvam_api_key() -> str:
    return (
        settings.sarvam_api_key
        or os.getenv("SARVAM_API_KEY")
        or ""
    ).strip().strip('"').strip("'")


def _resolve_sarvam_dict_id() -> str | None:
    dict_id = (
        getattr(settings, "sarvam_tts_dict_id", None)
        or os.getenv("SARVAM_TTS_DICT_ID")
        or ""
    ).strip()
    return dict_id or None


def _resolve_sarvam_enable_preprocessing() -> bool | None:
    env_val = os.getenv("SARVAM_TTS_ENABLE_PREPROCESSING")
    if env_val is not None and env_val.strip() != "":
        return env_val.strip().lower() in {"1", "true", "yes", "on"}
    configured = getattr(settings, "sarvam_tts_enable_preprocessing", None)
    if isinstance(configured, bool):
        return configured
    return None


def _get_cartesia_client() -> httpx.AsyncClient:
    global _cartesia_client
    if _cartesia_client is None or _cartesia_client.is_closed:
        _cartesia_client = httpx.AsyncClient(
            timeout=httpx.Timeout(
                connect=4.0,
                read=settings.cartesia_timeout_seconds,
                write=4.0,
                pool=4.0,
            ),
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )
    return _cartesia_client


async def close_cartesia_client() -> None:
    global _cartesia_client, _sarvam_tts_client
    cartesia = _cartesia_client
    sarvam = _sarvam_tts_client
    _cartesia_client = None
    _sarvam_tts_client = None
    if cartesia is not None and not cartesia.is_closed:
        with contextlib.suppress(Exception):
            await cartesia.aclose()
    if sarvam is not None and not sarvam.is_closed:
        with contextlib.suppress(Exception):
            await sarvam.aclose()


def _get_sarvam_tts_client() -> httpx.AsyncClient:
    global _sarvam_tts_client
    if _sarvam_tts_client is None or _sarvam_tts_client.is_closed:
        _sarvam_tts_client = httpx.AsyncClient(
            timeout=httpx.Timeout(settings.sarvam_tts_timeout_seconds),
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )
    return _sarvam_tts_client


def _find_ffmpeg() -> str | None:
    candidates = [
        shutil.which("ffmpeg"),
        os.environ.get("FFMPEG_PATH"),
    ]
    winget_packages = (
        Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Packages"
    )
    if winget_packages.is_dir():
        for package_dir in winget_packages.glob("Gyan.FFmpeg.Shared_*"):
            candidates.extend(
                str(path)
                for path in package_dir.glob("ffmpeg-*-full_build*/bin/ffmpeg.exe")
            )
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(candidate)
    return None


FFMPEG_PATH = _find_ffmpeg()


def _get_ffmpeg_path() -> str:
    global FFMPEG_PATH
    if not FFMPEG_PATH or not os.path.isfile(FFMPEG_PATH):
        FFMPEG_PATH = _find_ffmpeg()
    if not FFMPEG_PATH or not os.path.isfile(FFMPEG_PATH):
        raise RuntimeError(
            "FFmpeg was not found. Install FFmpeg, add it to PATH, "
            "or set the FFMPEG_PATH environment variable."
        )
    return FFMPEG_PATH


HINGLISH_INDICATORS = {
    "aap", "aapka", "aapke", "aapki", "aapko", "abhi", "acha", "achha",
    "aaj", "arre", "bahut", "batao", "bilkul", "bohot", "chahiye",
    "haan", "han", "ji", "namaskar", "namaste",
    "hai", "hain", "ho", "hona", "hoon", "hun", "kaisa", "kaisi",
    "kaise", "kar", "karna", "karo", "karu", "kya", "kyun", "main",
    "matlab", "mera", "mere", "meri", "mujhe", "mujhse", "nahi", "nahin",
    "pasand", "raha", "rahe", "rahi", "samajh", "sahi", "sunao",
    "suno", "theek", "thoda", "tum", "tumhara", "tumhari", "tumhe", "yaar",
    "yeh", "ye", "woh",
}
HINGLISH_STRONG_INDICATORS = {
    "aap", "aapka", "aapke", "aapki", "aapko", "bahut", "bohot", "chahiye",
    "kyunki", "lagta", "lagti", "mera", "mere", "meri", "mujhe",
    "mujhse", "nahi", "nahin", "pasand", "raha", "rahi", "thoda",
    "tumhara", "tumhari", "tumhe", "yaar",
}


_EXPLICIT_LANGUAGE_REQUESTS = {
    "en": re.compile(
        r"\b(?:speak|reply|answer|respond|talk|continue|keep|use|write)"
        r"(?:\s+me)?\s+(?:(?:speaking|talking)\s+)?"
        r"(?:only\s+)?(?:in\s+)?english\b"
        r"|\benglish\s+(?:only|please)\b"
        r"|\b(?:switch|change)(?:\s+the\s+language)?\s+to\s+english\b"
        r"|(?:अंग्रेज़ी|अंग्रेजी)\s+में\s+(?:बोलो|बात|जवाब|उत्तर|लिखो)",
        re.IGNORECASE,
    ),
    "hi": re.compile(
        r"\b(?:speak|reply|answer|respond|talk|continue|keep|use|write)"
        r"(?:\s+me)?\s+(?:(?:speaking|talking)\s+)?"
        r"(?:only\s+)?(?:in\s+)?hindi\b"
        r"|\bhindi\s+only\b"
        r"|\bhindi\s+please\b"
        r"|\b(?:switch|change)(?:\s+the\s+language)?\s+to\s+hindi\b"
        r"|\bhindi\s+mein\s+(?:bolo|baat\s+karo|jawab\s+do|likho)\b"
        r"|\b(?:use|write)\s+(?:in\s+)?devanagari\b"
        r"|हिंदी\s+में\s+(?:बोलो|बात|जवाब|उत्तर|लिखो)",
        re.IGNORECASE,
    ),
    "hinglish": re.compile(
        r"\b(?:speak|reply|answer|respond|talk|continue|keep|use|write)"
        r"(?:\s+me)?\s+(?:(?:speaking|talking)\s+)?"
        r"(?:only\s+)?(?:in\s+)?hinglish\b"
        r"|\bhinglish\s+please\b"
        r"|\b(?:switch|change)(?:\s+the\s+language)?\s+to\s+hinglish\b"
        r"|\bhinglish\s+mein\s+(?:bolo|baat\s+karo|jawab\s+do|likho)\b"
        r"|\b(?:use|write)\s+(?:in\s+)?roman\s+hindi\b"
        r"|हिंग्लिश\s+में\s+(?:बोलो|बात|जवाब|लिखो)"
        r"|रोमन\s+हिंदी\s+में\s+(?:बोलो|बात|जवाब|लिखो)",
        re.IGNORECASE,
    ),
}


def detect_explicit_language(text: str) -> str | None:
    if not text or not text.strip():
        return None
    requested_languages = [
        (match.start(), language)
        for language, pattern in _EXPLICIT_LANGUAGE_REQUESTS.items()
        if (match := pattern.search(text)) is not None
    ]
    if requested_languages:
        return max(requested_languages)[1]
    return None


_EXTRA_HINGLISH_STRONG = {
    "kya", "kyun", "kyu", "kaise", "kaisa", "kaisi", "nahi", "nahin", "haan",
    "hain", "hai", "batao", "bata", "karo", "karni", "karna", "mujhe", "tum",
    "tumhe", "mera", "meri", "mere", "aaj", "kal", "abhi", "thoda", "zyada",
    "bahut", "achha", "accha", "acha", "theek", "thik", "samajh", "suno",
    "dekho", "bolo", "chalo", "bhai", "yaar", "kuch", "koi", "sab",
    "raha", "rahi", "rahe", "gaya", "gayi", "hota", "hoti", "hoga", "hogi",
}


def detect_language(text: str) -> str:
    if not text or not text.strip():
        return "en"

    requested_language = detect_explicit_language(text)
    if requested_language:
        return requested_language

    word_list = _LATIN_WORD_RE.findall(text.lower())
    has_devanagari = _DEVANAGARI_RE.search(text) is not None
    if has_devanagari and not word_list:
        return "hi"

    if not word_list:
        return "en"
    hinglish_count = sum(
        1
        for w in word_list
        if (
            w in HINGLISH_INDICATORS
            or w in HINGLISH_STRONG_INDICATORS
            or w in _EXTRA_HINGLISH_STRONG
        )
    )
    strong_count = sum(
        1
        for w in word_list
        if w in HINGLISH_STRONG_INDICATORS or w in _EXTRA_HINGLISH_STRONG
    )
    ratio = hinglish_count / len(word_list)
    if has_devanagari:
        if strong_count or len(word_list) >= 2:
            return "hinglish"
        return "hi"

    if (strong_count >= 1 and (len(word_list) <= 4 or ratio >= 0.1)) or (
        hinglish_count >= 2 and ratio >= 0.25
    ):
        return "hinglish"
    if strong_count >= 1 and len(word_list) <= 7:
        return "hinglish"
    if hinglish_count == 1 and len(word_list) <= 4 and ratio >= 0.25:
        return "hinglish"
    return "en"


async def get_female_hindi_voices(force_refresh: bool = False) -> list[str]:
    return [settings.edge_tts_hindi_voice]


def get_hindi_voice_candidates() -> list[str]:
    return [settings.edge_tts_hindi_voice]


_ALLOWED_PUNCTUATION = {
    ".", ",", "?", "!", ";", ":", "\u0964", "'", "\u2019",
}
_MARKDOWN_OR_HTML_HINT = re.compile(
    r"[`*_~<>|#\[\]]|https?://|www\.|\.{2,}|[\u2014\u2013]"
)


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


def _normalize_for_language_tts(text: str, selected_language: str) -> str:
    """Align script, cognates, and cadence before TTS."""
    if selected_language == "en":
        return text

    tokens = _TOKEN_RE.findall(text)
    if not tokens:
        return text

    converted: list[str] = []
    for token in tokens:
        if _LATIN_WORD_RE.fullmatch(token):
            lower = token.lower()
            if lower in _PRESERVED_PROPER_NOUNS:
                converted.append(token)
                continue
            mapped = _ROMAN_TO_DEVANAGARI.get(lower)
            if mapped:
                converted.append(mapped)
                continue
            if selected_language == "hi":
                cognate = _HINDI_COGNATE_TO_DEVANAGARI.get(lower)
                if cognate:
                    converted.append(cognate)
                    continue
                converted.append(lower)
                continue
        converted.append(token)

    normalized = "".join(converted)
    if selected_language == "hi":
        normalized = re.sub(
            r"(?<=[\u0900-\u097F])\.(?=\s|$)",
            "\u0964",
            normalized,
        )
    return re.sub(r"\s+", " ", normalized).strip()


def prepare_speech_text(text: str, language: str | None = None) -> str:
    if not isinstance(text, str):
        raise ValueError("Speech text must be a string.")
    text = collapse_repeated_words(unicodedata.normalize("NFC", text))
    if _MARKDOWN_OR_HTML_HINT.search(text):
        text = re.sub(r"```[\s\S]*?```", " ", text).replace("```", " ")
        text = re.sub(r"`[^`]*`", " ", text)
        text = re.sub(r"(?:https?://|www\.)\S+", " ", text, flags=re.IGNORECASE)
        text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
        text = re.sub(r"<[^>]*>", " ", text)
        text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.MULTILINE)
        text = re.sub(r"^\s*[-+*]\s+", "", text, flags=re.MULTILINE)
        text = re.sub(r"[*_~>|]+", " ", text)
        text = re.sub(r"\.{2,}|[\u2014\u2013]+", ", ", text)

    text = re.sub(r"(?i)\b(?:undefined|null|none|nan)\b", " ", text)
    if any(sym in text for sym in ("\u20b9", "$", "\u20ac", "\u00a3")):
        text = (
            text.replace("\u20b9", " \u0930\u0941\u092a\u092f\u0947 ")
            .replace("$", " dollars ")
            .replace("\u20ac", " euros ")
            .replace("\u00a3", " pounds ")
        )

    cleaned = []
    for char in text:
        category = unicodedata.category(char)
        if (
            category[0] in {"L", "M", "N"}
            or char.isspace()
            or char in _ALLOWED_PUNCTUATION
        ):
            cleaned.append(char)
        else:
            cleaned.append(" ")
    text = "".join(cleaned)
    text = re.sub(r"([,.!?;:\u0964])\1+", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.!?;:\u0964])", r"\1", text)
    text = re.sub(r"([,.!?;:\u0964])(?=\S)", r"\1 ", text)
    text = re.sub(r"\s+", " ", text).strip()

    resolved_lang = (
        language.strip().lower()
        if isinstance(language, str) and language.strip()
        else detect_language(text)
    )
    if resolved_lang not in {"en", "hi", "hinglish"}:
        resolved_lang = detect_language(text)
    text = _normalize_for_language_tts(text, resolved_lang)

    if not any(unicodedata.category(char)[0] in {"L", "N"} for char in text):
        raise ValueError("Speech text contains no speakable characters.")
    return text


def validate_wav(audio_data: bytes) -> bytes:
    if not audio_data or len(audio_data) < 44:
        raise RuntimeError("Generated audio is empty or incomplete.")
    if audio_data[:4] != b"RIFF" or audio_data[8:12] != b"WAVE":
        raise RuntimeError("Generated audio has an invalid WAV header.")
    try:
        with wave.open(io.BytesIO(audio_data), "rb") as wav_file:
            if wav_file.getnchannels() <= 0 or wav_file.getframerate() <= 0:
                raise RuntimeError("Generated audio has an invalid WAV header.")
    except (wave.Error, EOFError) as exc:
        raise RuntimeError("Generated audio has an invalid WAV header.") from exc
    return audio_data


def _run_ffmpeg(audio_data: bytes) -> bytes:
    ffmpeg = _get_ffmpeg_path()
    audio_filter = f"volume={AUDIO_VOLUME},alimiter=limit={AUDIO_PEAK_LIMIT}"
    command = [
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", "pipe:0", "-map_metadata", "-1", "-vn",
        "-af", audio_filter, "-acodec", "pcm_s16le",
        "-f", "wav", "pipe:1",
    ]
    process = subprocess.run(
        command,
        input=audio_data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=30,
        check=False,
    )
    if process.returncode != 0:
        error = process.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"FFmpeg audio processing failed: {error}")
    return validate_wav(process.stdout)


async def convert_mp3_to_wav(mp3_audio: bytes) -> bytes:
    if not mp3_audio:
        raise RuntimeError("Edge TTS returned empty audio.")
    return await asyncio.to_thread(_run_ffmpeg, mp3_audio)


def _resolve_cartesia_voice_and_language(
    selected_language: str,
    voice: str | None = None,
) -> tuple[str, str]:
    if selected_language not in {"en", "hi", "hinglish"}:
        selected_language = detect_language(selected_language)

    cartesia_language = "en" if selected_language == "en" else "hi"
    if selected_language == "en":
        configured_voice = settings.cartesia_english_voice_id
    else:
        configured_voice = settings.cartesia_hindi_voice_id

    if not configured_voice or not configured_voice.strip():
        language_name = "English" if selected_language == "en" else "Hindi"
        raise RuntimeError(
            f"The Cartesia {language_name} voice ID is not configured."
        )

    voice_id = configured_voice.strip()
    if voice is not None and voice.strip() and voice.strip() != voice_id:
        raise ValueError(
            "The requested Cartesia voice does not match the configured language voice."
        )
    return voice_id, cartesia_language


def _resolve_edge_voice(
    selected_language: str,
    voice: str | None = None,
) -> str:
    if selected_language not in {"en", "hi", "hinglish"}:
        selected_language = detect_language(selected_language)

    if selected_language == "en":
        configured_voice = settings.edge_tts_english_voice
        expected_locale = "en-"
    else:
        configured_voice = settings.edge_tts_hindi_voice
        expected_locale = "hi-"

    selected_voice = configured_voice.strip()
    if not selected_voice.startswith(expected_locale):
        raise RuntimeError(
            "The configured Edge TTS voice does not match the response language."
        )
    if voice is not None and voice.strip() and voice.strip() != selected_voice:
        raise ValueError(
            "The requested Edge TTS voice is not configured."
        )
    return selected_voice


async def generate_cartesia_speech(
    text: str,
    voice: str | None = None,
    language: str | None = None,
    output_format: Literal["wav", "mp3"] = "wav",
    *,
    prepared: bool = False,
) -> bytes:
    if output_format not in {"wav", "mp3"}:
        raise ValueError("Unsupported TTS output format.")

    api_key = (settings.cartesia_api_key or "").strip().strip('"').strip("'")
    if not api_key:
        raise RuntimeError("Cartesia API key is not configured; Edge TTS fallback is disabled.")

    selected_language = (
        language
        if language in {"en", "hi", "hinglish"}
        else detect_language(text)
    )
    transcript = text if prepared else prepare_speech_text(text, language=selected_language)
    voice_id, cartesia_language = _resolve_cartesia_voice_and_language(
        selected_language=selected_language,
        voice=voice,
    )
    model_id = settings.cartesia_model.strip()
    if not model_id:
        raise RuntimeError("The Cartesia TTS model is not configured.")

    if output_format == "mp3":
        fmt_payload: dict[str, object] = {
            "container": "mp3",
            "sample_rate": 44100,
            "bit_rate": 128000,
        }
    else:
        fmt_payload = {
            "container": "wav",
            "encoding": "pcm_s16le",
            "sample_rate": 44100,
        }

    payload = {
        "model_id": model_id,
        "transcript": transcript,
        "voice": {
            "mode": "id",
            "id": voice_id,
        },
        "language": cartesia_language,
        "output_format": fmt_payload,
    }

    headers = {
        "X-API-Key": api_key,
        "Authorization": f"Bearer {api_key}",
        "Cartesia-Version": CARTESIA_API_VERSION,
        "Content-Type": "application/json",
    }

    client = _get_cartesia_client()
    response = await client.post(
        CARTESIA_TTS_BYTES_URL,
        json=payload,
        headers=headers,
    )
    if response.status_code >= 400:
        detail = response.text[:240]
        raise RuntimeError(
            f"Cartesia TTS HTTP {response.status_code}: {detail}"
        )

    audio = response.content
    if not audio:
        raise RuntimeError("Cartesia TTS returned empty audio.")
    if output_format == "wav":
        return validate_wav(audio)
    return audio


def _resolve_sarvam_speaker(selected_language: str, voice: str | None = None) -> str:
    if voice and voice.strip():
        return voice.strip()
    if selected_language == "en":
        speaker = (getattr(settings, "sarvam_tts_speaker", None) or "").strip()
    else:
        speaker = (
            getattr(settings, "sarvam_tts_hindi_speaker", None)
            or getattr(settings, "sarvam_tts_speaker", None)
            or ""
        ).strip()
    if not speaker:
        raise RuntimeError("The Sarvam TTS speaker is not configured.")
    return speaker


async def generate_sarvam_speech(
    text: str,
    voice: str | None = None,
    language: str | None = None,
    output_format: Literal["wav", "mp3"] = "wav",
    *,
    prepared: bool = False,
) -> bytes:
    if output_format not in {"wav", "mp3"}:
        raise ValueError("Unsupported TTS output format.")

    api_key = _resolve_sarvam_api_key()
    if not api_key:
        raise RuntimeError("Sarvam API key is not configured.")

    selected_language = (
        language
        if language in {"en", "hi", "hinglish"}
        else detect_language(text)
    )
    prepared_text = text if prepared else prepare_speech_text(text, language=selected_language)
    language_code = "en-IN" if selected_language == "en" else "hi-IN"
    speaker = _resolve_sarvam_speaker(selected_language, voice)
    pace = 0.94 if selected_language == "hi" else 1.0
    dict_id = _resolve_sarvam_dict_id()
    enable_preprocessing = _resolve_sarvam_enable_preprocessing()

    payload: dict[str, object] = {
        "text": prepared_text,
        "model": settings.sarvam_tts_model,
        "speaker": speaker,
        "language_code": language_code,
        "pace": pace,
        "speech_sample_rate": settings.sarvam_tts_sample_rate,
        "output_audio_codec": output_format,
    }
    if dict_id:
        payload["dict_id"] = dict_id
    if enable_preprocessing is not None:
        payload["enable_preprocessing"] = enable_preprocessing

    logger.info(
        "Sarvam TTS request. language=%s target_language_code=%s speaker=%s "
        "pace=%.2f dict_id=%s preprocessing=%s chars=%d",
        selected_language,
        language_code,
        speaker,
        pace,
        dict_id or "none",
        enable_preprocessing if enable_preprocessing is not None else "default",
        len(prepared_text),
    )

    client = _get_sarvam_tts_client()
    response = await client.post(
        SARVAM_TTS_URL,
        headers={"api-subscription-key": api_key},
        json=payload,
    )
    if response.status_code >= 400:
        raise RuntimeError(
            f"Sarvam TTS HTTP {response.status_code}: {response.text[:240]}"
        )

    audios = response.json().get("audios")
    if not isinstance(audios, list) or not audios or not isinstance(audios[0], str):
        raise RuntimeError("Sarvam TTS returned no audio.")
    try:
        audio = base64.b64decode(audios[0], validate=True)
    except ValueError as error:
        raise RuntimeError("Sarvam TTS returned invalid base64 audio.") from error
    if not audio:
        raise RuntimeError("Sarvam TTS returned empty audio.")
    if output_format == "wav":
        try:
            return validate_wav(audio)
        except RuntimeError:
            return await asyncio.to_thread(_run_ffmpeg, audio)
    return audio


async def _synthesize_with_voice(text: str, voice: str) -> bytes:
    async with _edge_tts_semaphore:
        communicator = edge_tts.Communicate(
            text=text, voice=voice, rate=EDGE_RATE,
            volume=EDGE_VOLUME, pitch=EDGE_PITCH,
        )
        audio_stream = io.BytesIO()
        async with asyncio.timeout(EDGE_TTS_TIMEOUT_SECONDS):
            async for chunk in communicator.stream():
                if chunk.get("type") == "audio":
                    audio_stream.write(chunk["data"])
        audio = audio_stream.getvalue()
        if not audio:
            raise RuntimeError(f"Edge TTS returned empty audio for {voice}.")
        return audio


async def generate_edge_speech(
    text: str,
    voice: str | None = None,
    language: str | None = None,
    output_format: Literal["wav", "mp3"] = "wav",
    *,
    prepared: bool = False,
) -> bytes:
    if output_format not in {"wav", "mp3"}:
        raise ValueError("Unsupported TTS output format.")

    selected_language = (
        language
        if language in {"en", "hi", "hinglish"}
        else detect_language(text)
    )
    prepared_text = text if prepared else prepare_speech_text(text, language=selected_language)
    expected_locale = "en-" if selected_language == "en" else "hi-"

    selected_voice = _resolve_edge_voice(selected_language, voice)
    if not selected_voice.startswith(expected_locale):
        raise ValueError(
            "The selected TTS voice does not match the requested language."
        )

    failures: list[str] = []
    t0 = time.perf_counter()
    try:
        mp3_audio = await _synthesize_with_voice(
            text=prepared_text,
            voice=selected_voice,
        )
        edge_ms = (time.perf_counter() - t0) * 1000.0
        if output_format == "mp3":
            logger.info(
                "Edge TTS synthesized segment. language=%s voice=%s chars=%d format=mp3 edge_ms=%.1f",
                selected_language,
                selected_voice,
                len(prepared_text),
                edge_ms,
            )
            return mp3_audio

        t_ff = time.perf_counter()
        wav_audio = await convert_mp3_to_wav(mp3_audio)
        ffmpeg_ms = (time.perf_counter() - t_ff) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "Edge TTS synthesized segment. language=%s voice=%s chars=%d format=wav edge_ms=%.1f ffmpeg_ms=%.1f total_ms=%.1f",
            selected_language,
            selected_voice,
            len(prepared_text),
            edge_ms,
            ffmpeg_ms,
            total_ms,
        )
        return wav_audio
    except asyncio.CancelledError:
        raise
    except Exception as error:
        failures.append(f"{selected_voice}: {type(error).__name__}: {error}")
        logger.warning(
            "TTS voice failed. Voice=%s, Error=%s",
            selected_voice,
            error,
        )
    raise RuntimeError("All eligible TTS voices failed. " + " | ".join(failures))


async def close_groq_client() -> None:
    await close_cartesia_client()


def _is_cartesia_fallback_enabled() -> bool:
    env_val = os.getenv("CARTESIA_FALLBACK_ENABLED")
    if env_val is not None and env_val.strip() != "":
        return env_val.strip().lower() in {"1", "true", "yes", "on"}
    return bool(getattr(settings, "cartesia_fallback_enabled", False))


async def generate_speech(
    text: str,
    voice: str | None = None,
    language: str | None = None,
    output_format: Literal["wav", "mp3"] = "wav",
) -> bytes:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Speech text cannot be empty.")
    selected_language = (
        language.strip().lower()
        if isinstance(language, str) and language.strip()
        else detect_language(text)
    )
    if selected_language not in {"en", "hi", "hinglish"}:
        selected_language = detect_language(text)

    prepared_text = prepare_speech_text(text, language=selected_language)
    if len(prepared_text) > MAX_INPUT_LENGTH:
        raise ValueError(f"Speech text exceeds the {MAX_INPUT_LENGTH}-character limit.")

    provider = (
        os.getenv("TTS_PROVIDER")
        or getattr(settings, "tts_provider", None)
        or "cartesia"
    ).strip().lower()

    if provider == "edge":
        resolved_voice = _resolve_edge_voice(selected_language)
        if voice and voice.strip() == resolved_voice:
            resolved_voice = _resolve_edge_voice(selected_language, voice)
        return await generate_edge_speech(
            text=prepared_text,
            voice=resolved_voice,
            language=selected_language,
            output_format=output_format,
            prepared=True,
        )

    if provider == "cartesia":
        fallback_enabled = _is_cartesia_fallback_enabled()
        if not (settings.cartesia_api_key or "").strip():
            if not fallback_enabled:
                raise RuntimeError("Cartesia API key is not configured; Edge TTS fallback is disabled.")
            edge_voice = _resolve_edge_voice(selected_language)
            return await generate_edge_speech(
                text=prepared_text,
                voice=edge_voice,
                language=selected_language,
                output_format=output_format,
                prepared=True,
            )
        try:
            _resolve_cartesia_voice_and_language(selected_language, voice)
            return await generate_cartesia_speech(
                text=prepared_text,
                voice=voice,
                language=selected_language,
                output_format=output_format,
                prepared=True,
            )
        except asyncio.CancelledError:
            raise
        except Exception as error:
            if not fallback_enabled:
                logger.error(
                    "Cartesia primary TTS failed; fallback is disabled. "
                    "model=%s language=%s error_type=%s",
                    settings.cartesia_model,
                    selected_language,
                    type(error).__name__,
                )
                raise
            edge_voice = _resolve_edge_voice(selected_language)
            logger.warning(
                "Cartesia primary TTS failed; using explicitly enabled "
                "Edge fallback. language=%s voice=%s error_type=%s",
                selected_language,
                edge_voice,
                type(error).__name__,
            )
            return await generate_edge_speech(
                text=prepared_text,
                voice=edge_voice,
                language=selected_language,
                output_format=output_format,
                prepared=True,
            )

    if provider == "sarvam":
        try:
            return await generate_sarvam_speech(
                text=prepared_text,
                voice=voice,
                language=selected_language,
                output_format=output_format,
                prepared=True,
            )
        except asyncio.CancelledError:
            raise
        except Exception as sarvam_error:
            if (settings.cartesia_api_key or "").strip():
                try:
                    return await generate_cartesia_speech(
                        text=prepared_text,
                        voice=None,
                        language=selected_language,
                        output_format=output_format,
                        prepared=True,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as cartesia_error:
                    logger.warning(
                        "Sarvam and Cartesia TTS failed; using Edge TTS. "
                        "sarvam_error=%s cartesia_error_type=%s",
                        type(sarvam_error).__name__,
                        type(cartesia_error).__name__,
                    )
            else:
                logger.warning(
                    "Sarvam TTS failed; using Edge TTS. error_type=%s",
                    type(sarvam_error).__name__,
                )
            edge_voice = _resolve_edge_voice(selected_language)
            return await generate_edge_speech(
                text=prepared_text,
                voice=edge_voice,
                language=selected_language,
                output_format=output_format,
                prepared=True,
            )

    raise ValueError(f"Unsupported TTS provider: {provider}")