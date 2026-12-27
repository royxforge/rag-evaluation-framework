"""Pure request-validation helpers for the API layer.

Kept free of database/Celery imports so they can be unit tested and reused
without requiring the full async API dependency stack.
"""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlsplit

ALLOWED_PROVIDERS = frozenset({"openai", "anthropic", "ollama", "litellm"})

# Scoring options that may be forwarded to metric scorers, with their
# (type, min, max) bounds. Arbitrary request options are rejected.
SCORING_OPTION_BOUNDS: dict[str, tuple[type, float, float]] = {
    "num_samples": (int, 1, 20),
    "temperature": (float, 0.0, 2.0),
    "relevance_threshold": (float, 0.0, 1.0),
}

MAX_OPTION_STRING_LENGTH = 4096
MAX_BATCH_ITEMS = 1000


def validate_llm_string(llm: Any) -> str:
    """Validate a 'provider/model' string against the provider allowlist."""
    if not isinstance(llm, str) or "/" not in llm:
        raise ValueError("'llm' must be in 'provider/model' format")
    provider, model = llm.split("/", 1)
    provider = provider.strip().lower()
    model = model.strip()
    if provider not in ALLOWED_PROVIDERS:
        raise ValueError(
            f"Unsupported LLM provider '{provider}'. "
            f"Available: {', '.join(sorted(ALLOWED_PROVIDERS))}"
        )
    if not model or len(model) > 200 or any(ch.isspace() for ch in model):
        raise ValueError("'llm' model name is invalid")
    return f"{provider}/{model}"


def _allowed_ollama_base_urls() -> set[str]:
    raw = os.environ.get("OLLAMA_ALLOWED_BASE_URLS", "")
    return {u.strip().rstrip("/").lower() for u in raw.split(",") if u.strip()}


def _origin(url: str) -> str:
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    port = parts.port
    default_port = (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
    netloc = host if port is None or default_port else f"{host}:{port}"
    return f"{scheme}://{netloc}"


def parse_evaluate_options(
    llm_string: str, options: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate request ``options`` and split into adapter config + scoring options.

    Only allowlisted scoring options and safe adapter configuration are
    accepted. In particular, arbitrary ``base_url`` values (which turned the
    API into an SSRF proxy via the Ollama adapter) are rejected unless the
    provider is Ollama and the origin is explicitly listed in
    ``OLLAMA_ALLOWED_BASE_URLS``.
    """
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise ValueError("'options' must be a JSON object")
    if len(options) > 20:
        raise ValueError("Too many options supplied")

    provider = llm_string.split("/", 1)[0].lower()
    adapter_config: dict[str, Any] = {}
    scoring_options: dict[str, Any] = {}

    for key, value in options.items():
        if not isinstance(key, str):
            raise ValueError("Option keys must be strings")

        bounds = SCORING_OPTION_BOUNDS.get(key)
        if bounds is not None:
            expected_type, low, high = bounds
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Option '{key}' must be a number")
            if expected_type is int and not isinstance(value, int):
                raise ValueError(f"Option '{key}' must be an integer")
            if not (low <= float(value) <= high):
                raise ValueError(f"Option '{key}' must be between {low} and {high}")
            scoring_options[key] = int(value) if expected_type is int else float(value)
            continue

        if key == "api_key":
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Option 'api_key' must be a non-empty string")
            if len(value) > MAX_OPTION_STRING_LENGTH:
                raise ValueError("Option 'api_key' is too long")
            adapter_config["api_key"] = value.strip()
            continue

        if key == "base_url":
            if provider != "ollama":
                raise ValueError("Option 'base_url' is only supported for ollama providers")
            if not isinstance(value, str) or len(value) > 2048:
                raise ValueError("Option 'base_url' must be a valid URL string")
            try:
                parts = urlsplit(value.strip())
                origin = _origin(value.strip())
                port_ok = parts.port is not None or parts.scheme.lower() in ("http", "https")
            except ValueError:
                raise ValueError("Option 'base_url' is not a valid URL") from None
            if parts.scheme.lower() not in ("http", "https") or not parts.hostname or not port_ok:
                raise ValueError("Option 'base_url' must be an http(s) URL")
            allowed = _allowed_ollama_base_urls()
            normalized = value.strip().rstrip("/")
            if not allowed or (
                origin not in allowed and normalized.lower() not in allowed
            ):
                raise ValueError(
                    "Option 'base_url' is not permitted; configure the allowed origins in "
                    "OLLAMA_ALLOWED_BASE_URLS"
                )
            adapter_config["base_url"] = normalized
            continue

        raise ValueError(f"Unknown option: '{key}'")

    return adapter_config, scoring_options


def validate_batch_items(items: Any) -> list[dict[str, Any]]:
    """Validate submitted batch items, returning normalized copies.

    Raises ``ValueError`` with a client-safe message on invalid input.
    """
    if not isinstance(items, list) or not items:
        raise ValueError("'items' must be a non-empty list")
    if len(items) > MAX_BATCH_ITEMS:
        raise ValueError(f"Maximum {MAX_BATCH_ITEMS} items per batch")

    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"items[{idx}] must be an object")
        question = item.get("question")
        answer = item.get("answer")
        context = item.get("context", [])
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"items[{idx}].question must be a non-empty string")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"items[{idx}].answer must be a non-empty string")
        if not isinstance(context, list) or not all(isinstance(c, str) for c in context):
            raise ValueError(f"items[{idx}].context must be a list of strings")
        normalized.append({"question": question, "context": context, "answer": answer})
    return normalized
