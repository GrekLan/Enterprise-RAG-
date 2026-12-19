import logfire
from groq import Groq
from portkey_ai import Portkey, createHeaders, PORTKEY_GATEWAY_URL
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from app.config import settings


# Production gateway config:
#   - Fallback: primary @rag/llama-3.3-70b-versatile → @brag/llama-3.1-8b-instant on failure
#   - Cache: semantic mode (requires Portkey Enterprise — silently falls back to simple on free/starter)
#   - Retry: 2 attempts on rate limit / server error before triggering the fallback target
GATEWAY_CONFIG = {
    "strategy": {"mode": "fallback"},
    "cache": {"mode": "simple"},
    "retry": {
        "attempts": 2,
        "on_status_codes": [429, 503]
    },
    "targets": [
        {"override_params": {"model": f"@{settings.GROQ_SLUG}/{settings.GROQ_MODEL}"}},
        {"override_params": {"model": f"@{settings.GROQ_SLUG_2}/{settings.GROQ_FALLBACK_MODEL}"}},
    ]
}


class _DirectGroqCompletions:
    """Minimal OpenAI-compatible completions adapter using Groq primary + fallback keys."""

    def __init__(self, primary_key: str | None, fallback_key: str | None):
        self._primary = Groq(api_key=primary_key)
        self._fallback = Groq(api_key=fallback_key or primary_key)

    def create(self, *, messages, temperature: float = 0.1, model: str | None = None, **kwargs):
        primary_model = model or settings.GROQ_MODEL
        try:
            return self._primary.chat.completions.create(
                model=primary_model,
                messages=messages,
                temperature=temperature,
                **kwargs,
            )
        except Exception as e:
            logfire.warning(f"Primary Groq call failed ({e}); falling back to {settings.GROQ_FALLBACK_MODEL}.")
            return self._fallback.chat.completions.create(
                model=settings.GROQ_FALLBACK_MODEL,
                messages=messages,
                temperature=temperature,
                **kwargs,
            )


class _DirectGroqChat:
    def __init__(self, primary_key: str | None, fallback_key: str | None):
        self.completions = _DirectGroqCompletions(primary_key, fallback_key)


class _DirectGroqGateway:
    def __init__(self, primary_key: str | None, fallback_key: str | None):
        self.chat = _DirectGroqChat(primary_key, fallback_key)


if settings.PORTKEY_API_KEY:
    portkey_client = Portkey(
        api_key=settings.PORTKEY_API_KEY,
        config=GATEWAY_CONFIG
    )
else:
    logfire.warning("PORTKEY_API_KEY not set — using direct Groq primary/fallback client.")
    portkey_client = _DirectGroqGateway(settings.GROQ_API_KEY, settings.GROQ_FALLBACK_API_KEY)


def get_langchain_llm(feature: str = "rag"):
    """
    Returns a Portkey-backed ChatOpenAI when PORTKEY_API_KEY is configured,
    or falls back to direct ChatGroq with secondary-key fallback when unset.
    """
    if settings.PORTKEY_API_KEY:
        return ChatOpenAI(
            api_key=settings.PORTKEY_API_KEY,
            base_url=PORTKEY_GATEWAY_URL,
            model=f"@{settings.GROQ_SLUG}/{settings.GROQ_MODEL}",
            temperature=0,
            default_headers=createHeaders(
                api_key=settings.PORTKEY_API_KEY,
                config=GATEWAY_CONFIG,
                metadata={
                    "feature": feature,
                    "_user": "rag-system",
                    "environment": "production"
                }
            )
        )

    primary = ChatGroq(
        api_key=settings.GROQ_API_KEY,
        model=settings.GROQ_MODEL,
        temperature=0,
    )
    fallback = ChatGroq(
        api_key=settings.GROQ_FALLBACK_API_KEY or settings.GROQ_API_KEY,
        model=settings.GROQ_FALLBACK_MODEL,
        temperature=0,
    )
    return primary.with_fallbacks([fallback])

def extract_cache_status(response) -> str:
    """
    Pull x-portkey-cache-status from the Portkey native client response headers.
    Tries multiple attribute paths defensively — returns 'MISS' if not found.
    """
    for attr in ("_raw_response", "_response", "_http_response"):
        raw = getattr(response, attr, None)
        if raw is not None:
            status = getattr(raw, "headers", {}).get("x-portkey-cache-status", "")
            if status:
                return status.upper()
    return "MISS"