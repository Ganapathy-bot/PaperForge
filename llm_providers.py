"""
Multi-LLM provider config focused on OpenAI · Groq · Gemini
(with optional extras). OpenAI-compatible client factory + smart fallbacks.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from openai import OpenAI


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    api_key_env: str
    default_model: str
    base_url: Optional[str] = None
    description: str = ""
    # Providers that often choke on parallel tool calls
    parallel_tools: bool = True


# Primary stack (user has these) + optional extras
PROVIDERS: Dict[str, ProviderConfig] = {
    "openai": ProviderConfig(
        name="openai",
        api_key_env="OPENAI_API_KEY",
        default_model=os.getenv("OPENAI_MODEL", "gpt-4o"),
        base_url=None,
        description="OpenAI — strong tool-use & polished academic prose",
        parallel_tools=True,
    ),
    "groq": ProviderConfig(
        name="groq",
        api_key_env="GROQ_API_KEY",
        default_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        base_url="https://api.groq.com/openai/v1",
        description="Groq — very fast interviews, outlines, brainstorming",
        parallel_tools=False,
    ),
    "gemini": ProviderConfig(
        name="gemini",
        api_key_env="GEMINI_API_KEY",
        default_model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        description="Google Gemini — synthesis, critique, related-work angles",
        parallel_tools=True,
    ),
    # Optional extras (not required)
    "deepseek": ProviderConfig(
        name="deepseek",
        api_key_env="DEEPSEEK_API_KEY",
        default_model="deepseek-chat",
        base_url="https://api.deepseek.com",
        description="DeepSeek (optional)",
    ),
    "openrouter": ProviderConfig(
        name="openrouter",
        api_key_env="OPENROUTER_API_KEY",
        default_model=os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
        base_url="https://openrouter.ai/api/v1",
        description="OpenRouter — multi-model gateway (OpenAI/Gemini/Llama/…)",
        parallel_tools=True,
    ),
    "ollama": ProviderConfig(
        name="ollama",
        api_key_env="OLLAMA_API_KEY",
        default_model="llama3.2",
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        description="Local Ollama (optional)",
        parallel_tools=False,
    ),
}

# Preferred order when auto-assigning / falling back
PRIMARY_STACK: Sequence[str] = ("openrouter", "groq", "openai", "gemini")

_client_cache: Dict[str, OpenAI] = {}


def _raw_key(provider: str) -> str:
    cfg = PROVIDERS.get(provider)
    if not cfg:
        return ""
    return (os.getenv(cfg.api_key_env) or "").strip()


def is_dummy_key(provider: str) -> bool:
    key = _raw_key(provider)
    if not key:
        return True
    low = key.lower()
    return (
        low.startswith("sk-dummy")
        or "replace-me" in low
        or "your-" in low
        or low in {"dummy", "changeme", "no-key-needed"}
        # ollama accepts a placeholder but is still "local"
        or (provider == "ollama" and low == "ollama")
    )


def is_live_key(provider: str) -> bool:
    """True when a non-dummy API key appears set for this provider."""
    if provider == "ollama":
        # Local — treat as live if user enabled it explicitly
        return os.getenv("OLLAMA_ENABLED", "").lower() in {"1", "true", "yes"}
    return bool(_raw_key(provider)) and not is_dummy_key(provider)


def live_providers(prefer: Sequence[str] = PRIMARY_STACK) -> List[str]:
    found = [p for p in prefer if p in PROVIDERS and is_live_key(p)]
    # also any other configured non-dummy providers
    for p in PROVIDERS:
        if p not in found and is_live_key(p):
            found.append(p)
    return found


def pick_provider(
    preferred: str,
    fallbacks: Sequence[str] = PRIMARY_STACK,
) -> str:
    """
    Prefer `preferred` if its key is live; else first live fallback;
    else return preferred anyway (call will fail with a clear auth error).
    """
    preferred = (preferred or "openai").lower().strip()
    if preferred in PROVIDERS and is_live_key(preferred):
        return preferred
    for fb in fallbacks:
        if fb in PROVIDERS and is_live_key(fb):
            return fb
    # nothing live — keep preferred so config stays intentional
    return preferred if preferred in PROVIDERS else "openai"


def resolve_model(provider: str, model: Optional[str] = None) -> str:
    cfg = PROVIDERS.get(provider)
    if not cfg:
        raise ValueError(
            f"Unknown provider '{provider}'. Choose one of: {', '.join(PROVIDERS)}"
        )
    return model or cfg.default_model


def supports_parallel_tools(provider: str) -> bool:
    cfg = PROVIDERS.get(provider)
    return True if not cfg else cfg.parallel_tools


def list_providers() -> str:
    lines = []
    for key, cfg in PROVIDERS.items():
        live = is_live_key(key)
        key_set = bool(_raw_key(key))
        flag = "LIVE" if live else ("dummy" if key_set else "missing")
        lines.append(
            f"- {key:10} [{flag:6}] model={cfg.default_model!r}  "
            f"env={cfg.api_key_env}  # {cfg.description}"
        )
    live = live_providers()
    lines.append(f"\nLive stack: {', '.join(live) if live else '(none — set real keys in .env)'}")
    return "\n".join(lines)


def get_client(provider: str = "openai") -> OpenAI:
    """Return a cached OpenAI-compatible client for the given provider name."""
    provider = (provider or "openai").lower().strip()
    if provider in _client_cache:
        return _client_cache[provider]

    cfg = PROVIDERS.get(provider)
    if not cfg:
        raise ValueError(
            f"Unknown provider '{provider}'. Choose one of: {', '.join(PROVIDERS)}"
        )

    api_key = _raw_key(provider) or f"sk-dummy-missing-{provider}"

    kwargs: dict = {"api_key": api_key}
    if cfg.base_url:
        kwargs["base_url"] = cfg.base_url

    if provider == "openrouter":
        kwargs["default_headers"] = {
            "HTTP-Referer": os.getenv("OPENROUTER_REFERER", "http://localhost"),
            "X-Title": os.getenv("OPENROUTER_APP_NAME", "agent-from-scratch"),
        }

    client = OpenAI(**kwargs)
    _client_cache[provider] = client
    return client


def provider_banner() -> str:
    live = live_providers()
    bits = []
    for p in PRIMARY_STACK:
        mark = "✓" if p in live else "·"
        bits.append(f"{mark} {p}")
    return "  ".join(bits) + (f"   live={live}" if live else "   (no live keys yet)")


def clear_client_cache() -> None:
    """Drop cached clients (call after env key changes in same process)."""
    _client_cache.clear()
