"""Model token pricing catalog and USD cost calculation for LLM inference calls.

Rates are expressed in USD per 1,000,000 tokens: (input_per_1m, output_per_1m).
Override or extend at runtime via the ``MODEL_PRICING_JSON`` environment variable
with entries formatted as ``{"provider/model": [input_per_1m, output_per_1m]}`` or
``{"model": [input_per_1m, output_per_1m]}``.
"""

from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from typing import Any, Optional

logger = logging.getLogger("monitoring.pricing")

# USD per 1M tokens: (input_cost_per_1m, output_cost_per_1m)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    # Cerebras
    "cerebras/gpt-oss-120b": (0.35, 0.75),
    "cerebras/llama-3.3-70b": (0.85, 1.20),
    "cerebras/llama3.1-8b": (0.10, 0.10),
    "cerebras/qwen-3-32b": (0.40, 0.80),
    "cerebras/qwen-3-235b-a22b": (0.60, 1.20),
    # Groq
    "groq/openai/gpt-oss-120b": (0.15, 0.75),
    "groq/openai/gpt-oss-20b": (0.075, 0.30),
    "groq/llama-3.3-70b-versatile": (0.59, 0.79),
    "groq/llama-3.1-8b-instant": (0.05, 0.08),
    "groq/qwen/qwen3-32b": (0.29, 0.59),
    # DeepInfra
    "deepinfra/openai/gpt-oss-120b": (0.10, 0.40),
    "deepinfra/openai/gpt-oss-20b": (0.04, 0.15),
    "deepinfra/qwen/qwen3-32b": (0.10, 0.30),
    "deepinfra/qwen/qwen3.5-9b": (0.05, 0.15),
    "deepinfra/qwen/qwen2.5-72b-instruct": (0.23, 0.40),
    "deepinfra/meta-llama/llama-3.3-70b-instruct": (0.23, 0.40),
    # OpenRouter
    "openrouter/meta-llama/llama-3.3-70b-instruct": (0.12, 0.30),
    "openrouter/openai/gpt-oss-120b": (0.15, 0.60),
    # Gemini
    "gemini/gemini-3.8-flash": (0.15, 0.60),
    "gemini/gemini-2.5-flash": (0.15, 0.60),
    "gemini/gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini/gemini-2.5-pro": (1.25, 10.00),
    "gemini/gemini-2.0-flash": (0.10, 0.40),
    # Vertex AI
    "vertex/openai/gpt-oss-120b-maas": (0.09, 0.36),
    "vertex/google/gemini-3.5-flash-lite": (0.30, 2.50),
    "vertex/google/gemini-2.5-flash-lite": (0.10, 0.40),
    # OpenAI
    "openai/gpt-4o-mini": (0.15, 0.60),
    "openai/gpt-4o": (2.50, 10.00),
    "openai/gpt-4.1-mini": (0.40, 1.60),
    "openai/gpt-4.1": (2.00, 8.00),
    # Anthropic
    "anthropic/claude-3-5-sonnet-20241022": (3.00, 15.00),
    "anthropic/claude-3-5-haiku-20241022": (0.80, 4.00),
    "anthropic/claude-sonnet-4-20250514": (3.00, 15.00),
    # Provider-agnostic model fallbacks
    "gpt-oss-120b": (0.20, 0.60),
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-120b-maas": (0.09, 0.36),
    "openai/gpt-oss-20b": (0.075, 0.30),
    "qwen/qwen3-32b": (0.10, 0.30),
    "qwen/qwen3.5-9b": (0.05, 0.15),
    "meta-llama/llama-3.3-70b-instruct": (0.20, 0.40),
    "gemini-3.8-flash": (0.15, 0.60),
    "gpt-4o-mini": (0.15, 0.60),
}

PROVIDER_DEFAULT_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "cerebras": (0.35, 0.75),
    "groq": (0.15, 0.75),
    "deepinfra": (0.10, 0.40),
    "openrouter": (0.20, 0.60),
    "gemini": (0.15, 0.60),
    "vertex": (0.09, 0.36),
    "openai": (0.50, 1.50),
    "anthropic": (3.00, 15.00),
    "azure": (0.50, 1.50),
}

FALLBACK_PRICING_PER_1M: tuple[float, float] = (0.25, 0.75)


@lru_cache(maxsize=1)
def _load_env_pricing_overrides() -> dict[str, tuple[float, float]]:
    raw = (os.environ.get("MODEL_PRICING_JSON") or "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            return {}
        out: dict[str, tuple[float, float]] = {}
        for k, v in parsed.items():
            if isinstance(v, (list, tuple)) and len(v) >= 2:
                out[str(k).strip().lower()] = (float(v[0]), float(v[1]))
            elif isinstance(v, dict):
                out[str(k).strip().lower()] = (
                    float(v.get("input", 0.0)),
                    float(v.get("output", 0.0)),
                )
        return out
    except Exception:
        logger.warning("Failed to parse MODEL_PRICING_JSON; using built-in rates")
        return {}


def normalize_provider(provider: Optional[str]) -> str:
    p = (provider or "").strip().lower()
    if p.startswith("llm."):
        p = p[4:]
    return p or "unknown"


def normalize_model(model: Optional[str]) -> str:
    return (model or "").strip().lower()


def get_model_pricing(
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> tuple[float, float, str]:
    """Resolve ``(input_per_1m, output_per_1m, pricing_source)`` for a provider/model."""
    prov = normalize_provider(provider)
    mod = normalize_model(model)

    if mod.endswith(":free"):
        return 0.0, 0.0, "free_tier"

    overrides = _load_env_pricing_overrides()
    candidates = []
    if prov != "unknown" and mod:
        candidates.append(f"{prov}/{mod}")
        if "/" in mod:
            candidates.append(f"{prov}/{mod.split('/', 1)[1]}")
    if mod:
        candidates.append(mod)
        if "/" in mod:
            candidates.append(mod.split("/", 1)[1])

    for key in candidates:
        if key in overrides:
            return overrides[key][0], overrides[key][1], f"env:{key}"
    for key in candidates:
        if key in MODEL_PRICING_PER_1M:
            return MODEL_PRICING_PER_1M[key][0], MODEL_PRICING_PER_1M[key][1], f"catalog:{key}"

    # Longest prefix match in built-in catalog
    if prov != "unknown" and mod:
        prefix = f"{prov}/"
        best_match: Optional[str] = None
        for key in MODEL_PRICING_PER_1M:
            if key.startswith(prefix) and mod.startswith(key[len(prefix):]):
                if best_match is None or len(key) > len(best_match):
                    best_match = key
        if best_match is not None:
            rates = MODEL_PRICING_PER_1M[best_match]
            return rates[0], rates[1], f"catalog_prefix:{best_match}"

    if prov in PROVIDER_DEFAULT_PRICING_PER_1M:
        rates = PROVIDER_DEFAULT_PRICING_PER_1M[prov]
        return rates[0], rates[1], f"provider_default:{prov}"

    return FALLBACK_PRICING_PER_1M[0], FALLBACK_PRICING_PER_1M[1], "global_fallback"


def calculate_cost(
    provider: Optional[str],
    model: Optional[str],
    prompt_tokens: int,
    completion_tokens: int,
) -> dict[str, Any]:
    """Compute exact input, output, and total USD cost for an LLM call."""
    in_tokens = max(0, int(prompt_tokens or 0))
    out_tokens = max(0, int(completion_tokens or 0))
    in_rate, out_rate, source = get_model_pricing(provider=provider, model=model)

    input_cost = (in_tokens / 1_000_000.0) * in_rate
    output_cost = (out_tokens / 1_000_000.0) * out_rate
    total_cost = input_cost + output_cost

    return {
        "input_cost_usd": round(input_cost, 8),
        "output_cost_usd": round(output_cost, 8),
        "cost_usd": round(total_cost, 8),
        "input_rate_per_1m_usd": in_rate,
        "output_rate_per_1m_usd": out_rate,
        "pricing_source": source,
    }
