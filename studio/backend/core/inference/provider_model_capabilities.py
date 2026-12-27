# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import re
from typing import Any

REASONING_EFFORT_SCALE = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

MODEL_CAPABILITY_PROVIDERS = frozenset(
    {"openrouter", "llama_cpp", "custom", "vllm", "unsloth_studio"}
)


def _sorted_efforts(values: Any) -> list[str] | None:
    if not isinstance(values, list):
        return None
    known = {v for v in values if isinstance(v, str) and v in REASONING_EFFORT_SCALE}
    return [level for level in REASONING_EFFORT_SCALE if level in known]


def _string_list(values: Any) -> list[str] | None:
    if not isinstance(values, list):
        return None
    items = [v.strip().lower() for v in values if isinstance(v, str) and v.strip()]
    return items or None


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value) if value > 0 else None


def openrouter_model_capabilities(raw: dict[str, Any]) -> dict[str, Any] | None:
    model_id = raw.get("id")
    if not isinstance(model_id, str) or not model_id.strip():
        return None
    architecture = raw.get("architecture")
    architecture = architecture if isinstance(architecture, dict) else {}
    top_provider = raw.get("top_provider")
    top_provider = top_provider if isinstance(top_provider, dict) else {}

    reasoning_raw = raw.get("reasoning")
    reasoning: dict[str, Any] | None = None
    if isinstance(reasoning_raw, dict):
        default_effort = reasoning_raw.get("default_effort")
        reasoning = {
            "supported_efforts": (
                list(REASONING_EFFORT_SCALE)
                if "supported_efforts" in reasoning_raw
                and reasoning_raw["supported_efforts"] is None
                else _sorted_efforts(reasoning_raw.get("supported_efforts"))
            ),
            "mandatory": reasoning_raw.get("mandatory") is True,
            "default_effort": default_effort if default_effort in REASONING_EFFORT_SCALE else None,
            "default_enabled": (
                reasoning_raw.get("default_enabled")
                if isinstance(reasoning_raw.get("default_enabled"), bool)
                else None
            ),
        }

    return {
        "id": model_id.strip(),
        "input_modalities": _string_list(architecture.get("input_modalities")),
        "reasoning": reasoning,
        "max_output_tokens": _positive_int(top_provider.get("max_completion_tokens")),
        "supported_parameters": _string_list(raw.get("supported_parameters")),
    }


def custom_model_capabilities(raw: dict[str, Any]) -> dict[str, Any] | None:
    """Reads OpenRouter's reasoning record or Splash's {thinks, efforts, default}."""
    model_id, record = raw.get("id"), raw.get("reasoning")
    if not isinstance(model_id, str) or not model_id.strip() or not isinstance(record, dict):
        return None
    listed = _sorted_efforts(record.get("supported_efforts") or record.get("efforts")) or []
    efforts = [level for level in listed if level != "none"]
    if not efforts:
        return None
    default = record.get("default_effort") or record.get("default")
    mandatory = record.get("mandatory") is True
    offered = efforts if mandatory else ["none", *efforts]
    return {
        "id": model_id.strip(),
        "reasoning": {
            "supported_efforts": efforts,
            "mandatory": mandatory,
            "default_effort": default if default in offered else None,
        },
    }


def catalog_lookup_ids(provider_type: str, model: str) -> list[str]:
    """Mirrors lookupCandidates in model-catalog.ts: OpenRouter `~alias` and `:variant` ids name the base model."""
    normalized = model.strip().lower()
    candidates = [normalized] if normalized else []
    if provider_type == "openrouter" and normalized:
        bare = normalized.removeprefix("~")
        variant = bare.find(":")
        if bare != normalized:
            if variant > 0:
                candidates.append(normalized.split(":", 1)[0])
            candidates.append(bare)
        if variant > 0:
            candidates.append(bare[:variant])
    return candidates


def provider_model_capabilities(
    provider_type: str, models: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    if provider_type not in ("openrouter", "custom"):
        return []
    read = custom_model_capabilities if provider_type == "custom" else openrouter_model_capabilities
    mapped = (read(m) for m in models if isinstance(m, dict))
    return [entry for entry in mapped if entry is not None]


MODELS_DEV_URL = "https://models.dev/api.json"

MODELS_DEV_PROVIDER_MAP = {
    "openai": "openai",
    "anthropic": "anthropic",
    "openrouter": "openrouter",
    "google": "gemini",
    "mistral": "mistral",
    "deepseek": "deepseek",
    "moonshotai": "kimi",
    "cohere": "cohere",
    "huggingface": "huggingface",
    "alibaba": "qwen",
    "zai": "zai",
    "opencode": "opencode",
    "opencode-go": "opencode_go",
    "ollama-cloud": "ollama",
    "lmstudio": "lmstudio",
    "xai": "xai",
    "nvidia": "nvidia",
    "perplexity": "perplexity",
    "vercel": "vercel",
    "azure": "azure",
    "amazon-bedrock": "bedrock",
    "google-vertex": "vertex",
}


def _trim_models_dev_model(model: dict[str, Any]) -> dict[str, Any]:
    entry: dict[str, Any] = {}
    if model.get("reasoning") is True:
        entry["reasoning"] = True
    options = model.get("reasoning_options")
    options = options if isinstance(options, list) else []
    for option in options:
        if not isinstance(option, dict):
            continue
        if option.get("type") == "effort":
            efforts = _sorted_efforts(option.get("values"))
            if efforts:
                entry["efforts"] = efforts
        elif option.get("type") == "toggle":
            entry["toggle"] = True
    modalities = model.get("modalities")
    inputs = modalities.get("input") if isinstance(modalities, dict) else None
    if isinstance(inputs, list) and inputs:
        entry["input"] = [m for m in inputs if isinstance(m, str)]
    # The frontend merges this over its snapshot, so a missing field erases the bundled one.
    limit = model.get("limit")
    context = limit.get("context") if isinstance(limit, dict) else None
    if isinstance(context, int) and not isinstance(context, bool) and context > 0:
        entry["context"] = context
    # The model list folds away anything released over a year ago.
    released = model.get("release_date")
    if isinstance(released, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", released):
        entry["released"] = released
    # The prompt's own cap where it is below the window (gpt-5.5: 922K of 1.05M).
    prompt = limit.get("input") if isinstance(limit, dict) else None
    if isinstance(prompt, int) and not isinstance(prompt, bool) and prompt > 0:
        entry["input_tokens"] = prompt
    return entry


def trim_models_dev_catalog(raw: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    catalog: dict[str, dict[str, dict[str, Any]]] = {}
    for source, provider_type in MODELS_DEV_PROVIDER_MAP.items():
        provider = raw.get(source)
        models = provider.get("models") if isinstance(provider, dict) else None
        if not isinstance(models, dict):
            continue
        bucket = catalog.setdefault(provider_type, {})
        for model_id, model in models.items():
            if isinstance(model_id, str) and model_id.strip() and isinstance(model, dict):
                bucket[model_id.strip().lower()] = _trim_models_dev_model(model)
    return catalog


MODELS_DEV_MODEL_LIST_SOURCES = {
    "openai": "openai",
    "anthropic": "anthropic",
    "gemini": "google",
    "deepseek": "deepseek",
    "zai": "zai",
    "kimi": "moonshotai",
    "mistral": "mistral",
    "minimax": "minimax",
    "opencode": "opencode",
    "opencode_go": "opencode-go",
    "qwen": "alibaba",
    "huggingface": "huggingface",
    "xai": "xai",
    "nvidia": "nvidia",
    "cohere": "cohere",
}


def _is_chat_model(model: dict[str, Any]) -> bool:
    modalities = model.get("modalities")
    modalities = modalities if isinstance(modalities, dict) else {}
    inputs, outputs = modalities.get("input"), modalities.get("output")
    return (
        model.get("status") != "deprecated"
        and isinstance(inputs, list)
        and "text" in inputs
        and isinstance(outputs, list)
        and "text" in outputs
    )


def models_dev_chat_models(raw: dict[str, Any]) -> dict[str, list[str]]:
    catalog: dict[str, list[str]] = {}
    for provider_type, source in MODELS_DEV_MODEL_LIST_SOURCES.items():
        provider = raw.get(source)
        models = provider.get("models") if isinstance(provider, dict) else None
        if not isinstance(models, dict):
            continue
        chat = [
            (str(model.get("release_date") or ""), model_id.strip())
            for model_id, model in models.items()
            if isinstance(model_id, str)
            and model_id.strip()
            and isinstance(model, dict)
            and _is_chat_model(model)
        ]
        chat.sort(key = lambda entry: entry[0], reverse = True)
        catalog[provider_type] = [model_id for _, model_id in chat]
    return catalog
