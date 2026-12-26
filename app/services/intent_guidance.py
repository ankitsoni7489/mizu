from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

_TOKEN_RE = re.compile(r"[a-z0-9']+")
_MOJIBAKE_MAP = (
    ("\u00e2\u20ac\u0153", '"'),
    ("\u00e2\u20ac\u009d", '"'),
    ("\u00e2\u20ac\u02dc", "'"),
    ("\u00e2\u20ac\u2122", "'"),
    ("\u00c2", " "),
    ("\ufffd", ""),
)

DEFAULT_INTENTS_PATH = Path(__file__).resolve().parents[2] / "data" / "intents.json"
HIGH_RISK_INTENT_TAGS = frozenset({
    "domesticviolence",
    "substanceabuse-a",
    "substanceabuse-b",
    "griefandloss",
})


@dataclass(frozen=True)
class IntentMatch:
    tag: str
    score: float
    examples: tuple[str, ...]
    is_high_risk: bool = False


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def _clean_text(value: str) -> str:
    cleaned = value
    for bad, replacement in _MOJIBAKE_MAP:
        cleaned = cleaned.replace(bad, replacement)
    return re.sub(r"\s+", " ", cleaned).strip()


def load_intent_examples(
    path: str | Path = DEFAULT_INTENTS_PATH,
) -> list[tuple[str, list[str], list[str]]]:
    target = Path(path)
    if not target.exists():
        return []
    raw = json.loads(target.read_text(encoding="utf-8", errors="replace"))
    entries: list[tuple[str, list[str], list[str]]] = []
    for item in raw.get("intents", []):
        if not isinstance(item, dict):
            continue
        tag = str(item.get("tag", "")).strip()
        patterns = [
            _clean_text(str(p))
            for p in item.get("patterns", [])
            if _clean_text(str(p))
        ]
        responses = item.get("responses") or item.get("resonses") or []
        cleaned_responses = [
            _clean_text(str(r))
            for r in responses
            if isinstance(r, str) and _clean_text(r)
        ]
        if tag and patterns:
            entries.append((tag, patterns, cleaned_responses))
    return entries


@lru_cache(maxsize=4)
def get_intent_entries(resolved_path: str) -> list[tuple[str, list[str], list[str]]]:
    return load_intent_examples(resolved_path)


def resolve_intents_path(path: str | Path | None = None) -> Path:
    if path is not None:
        return Path(path)
    env_path = os.getenv("MIZU_INTENTS_PATH", "").strip()
    if env_path:
        return Path(env_path)
    return DEFAULT_INTENTS_PATH


def match_intent(
    text: str,
    entries: list[tuple[str, list[str], list[str]]] | None = None,
    min_score: float = 0.25,
) -> IntentMatch | None:
    query_tokens = _tokens(text)
    if not query_tokens:
        return None

    active_entries = (
        entries
        if entries is not None
        else get_intent_entries(str(resolve_intents_path()))
    )
    if not active_entries:
        return None

    lowered_query = " ".join(text.lower().split())
    best_tag = ""
    best_score = 0.0
    best_responses: list[str] = []

    for tag, patterns, responses in active_entries:
        for pattern in patterns:
            pat_tokens = _tokens(pattern)
            if not pat_tokens:
                continue
            overlap = len(query_tokens & pat_tokens)
            if overlap == 0:
                continue
            score = overlap / len(pat_tokens)
            if pattern.lower() in lowered_query:
                score = min(1.0, score + 0.15)
            if score > best_score:
                best_score = score
                best_tag = tag
                best_responses = responses

    if best_score < min_score or not best_tag:
        return None

    is_high_risk = best_tag in HIGH_RISK_INTENT_TAGS
    examples = () if is_high_risk else tuple(best_responses[:2])
    return IntentMatch(
        tag=best_tag,
        score=best_score,
        examples=examples,
        is_high_risk=is_high_risk,
    )