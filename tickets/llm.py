"""OpenAI-compatible client per provider, plus list prices for cost estimates."""

import os

from openai import OpenAI

PROVIDERS: dict[str, tuple[str | None, str]] = {
    # name: (base_url, env var with the API key)
    "deepseek": ("https://api.deepseek.com", "DEEPSEEK_API_KEY"),
    "openai": (None, "OPENAI_API_KEY"),
    "ollama": ("http://localhost:11434/v1", ""),
}

# USD per 1M tokens (input cache miss, input cache hit, output). DeepSeek peak-hour list prices from
# api-docs.deepseek.com/quick_start/pricing, checked 2026-12-17; off-peak is half, so this is an upper bound.
PRICES: dict[str, tuple[float, float, float]] = {
    "deepseek-flash": (0.30, 0.006, 1.20),
    "deepseek-v4-pro": (1.32, 0.044, 3.96),
}


def client(provider: str, base_url: str | None = None) -> OpenAI:
    default_url, key_env = PROVIDERS[provider]
    if provider == "ollama":
        default_url = os.environ.get("OLLAMA_BASE_URL", default_url)
    api_key = os.environ.get(key_env, "") if key_env else "ollama"  # Ollama ignores the key
    if not api_key:
        raise SystemExit(f"Set {key_env} to use provider {provider}")
    return OpenAI(api_key=api_key, base_url=base_url or default_url, timeout=90.0, max_retries=3)


def cost_usd(price: tuple[float, float, float], prompt_tokens: int, cached_tokens: int, completion_tokens: int) -> float:
    miss, hit, out = price
    return ((prompt_tokens - cached_tokens) * miss + cached_tokens * hit + completion_tokens * out) / 1e6
