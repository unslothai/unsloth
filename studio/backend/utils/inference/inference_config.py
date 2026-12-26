# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from pathlib import Path
from typing import Dict, Any, Optional
from functools import lru_cache
from urllib.parse import unquote
import glob
import json
import math
import os
import re
import yaml
import structlog
from loggers import get_logger

from utils.models.model_config import load_model_defaults

logger = get_logger(__name__)


_FAMILY_DEFAULTS: Optional[Dict[str, Any]] = None
_FAMILY_PATTERNS: Optional[list] = None


def _load_family_defaults():
    global _FAMILY_DEFAULTS, _FAMILY_PATTERNS
    if _FAMILY_DEFAULTS is not None:
        return

    json_path = (
        Path(__file__).parent.parent.parent / "assets" / "configs" / "inference_defaults.json"
    )
    try:
        with open(json_path, "r", encoding = "utf-8") as f:
            data = json.load(f)
        _FAMILY_DEFAULTS = data.get("families", {})
        _FAMILY_PATTERNS = data.get("patterns", [])
    except Exception as e:
        logger.warning(f"Failed to load inference_defaults.json: {e}")
        _FAMILY_DEFAULTS = {}
        _FAMILY_PATTERNS = []


def get_inference_family(model_id: str) -> Optional[str]:
    _load_family_defaults()

    if not _FAMILY_PATTERNS or not _FAMILY_DEFAULTS:
        return None

    normalized = model_id.lower()
    if "/" in normalized and not normalized.endswith(".gguf"):
        normalized = normalized.split("/", 1)[1]

    # Patterns are longest-first in the JSON; the file name outranks parent folders.
    for part in reversed(re.split(r"[\\/]", normalized)):
        for pattern in _FAMILY_PATTERNS:
            if pattern in part and _FAMILY_DEFAULTS.get(pattern):
                return pattern
    return None


def get_family_inference_params(model_id: str) -> Dict[str, Any]:
    family = get_inference_family(model_id)
    return dict(_FAMILY_DEFAULTS[family]) if family else {}


# The smallest quants of these families loop on long outputs; a min_p floor and presence penalty stop that.
_LOW_BIT_SAMPLING = {"min_p": 0.01, "presence_penalty": 1.5}
_QUANT_LABEL_RE = re.compile(r"(?:^|[-_./\\:@\s])((?:i?q\d|b?f16|f32)[a-z0-9_]*)")
_LOW_BIT_QUANT_RE = re.compile(r"iq1_|iq2_xxs(?:_|$)")


def _is_low_bit_quant(*names: Optional[str]) -> bool:
    """The first name with a quant label decides, and in a path its last label: a file outranks its folders."""
    for name in names:
        labels = _QUANT_LABEL_RE.findall(name.lower()) if isinstance(name, str) else []
        if labels:
            return _LOW_BIT_QUANT_RE.match(labels[-1]) is not None
    return False


def low_bit_sampling_overrides(
    model_identifier: Optional[str], variant: Optional[str] = None
) -> Dict[str, Any]:
    if not isinstance(model_identifier, str):
        return {}
    name = _bare_model_id(model_identifier)
    if get_inference_family(name) != "qwen4" and _qwen_card_thinking(name) is None:
        return {}
    return dict(_LOW_BIT_SAMPLING) if _is_low_bit_quant(variant, name) else {}


def _has_specific_yaml(model_identifier: str) -> bool:
    """Must agree with load_model_defaults, or family defaults could override a model's own."""
    from utils.models.model_config import _REVERSE_MODEL_MAPPING, defaults_lookup_names

    script_dir = Path(__file__).parent.parent.parent
    defaults_dir = script_dir / "assets" / "configs" / "model_defaults"

    names = defaults_lookup_names(model_identifier)
    if any(name.lower() in _REVERSE_MODEL_MAPPING for name in names):
        return True

    return any(
        config_path.is_file()
        for name in names
        for config_path in defaults_dir.rglob(glob.escape(name.replace("/", "_")) + ".yaml")
    )


def with_low_bit_sampling(
    config: Optional[Dict[str, Any]],
    model_identifier: Optional[str],
    variant: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    overrides = low_bit_sampling_overrides(model_identifier, variant)
    if not config or not overrides:
        return config
    return {**config, **overrides}


def load_inference_config(model_identifier: str) -> Dict[str, Any]:
    model_defaults = load_model_defaults(model_identifier)

    script_dir = Path(__file__).parent.parent.parent
    defaults_dir = script_dir / "assets" / "configs" / "model_defaults"
    default_config_path = defaults_dir / "default.yaml"

    default_inference = {}
    if default_config_path.exists():
        try:
            with open(default_config_path, "r", encoding = "utf-8") as f:
                default_config = yaml.safe_load(f) or {}
                default_inference = default_config.get("inference", {})
        except Exception as e:
            logger.warning(f"Failed to load default.yaml: {e}")

    family_params = get_family_inference_params(model_identifier)

    model_inference = model_defaults.get("inference", {})

    has_own_yaml = _has_specific_yaml(model_identifier)

    def _get_param(key, hardcoded_default):
        if has_own_yaml:
            val = model_inference.get(key)
            if val is not None and isinstance(val, (int, float)):
                return val
            if key in family_params:
                return family_params[key]
            return default_inference.get(key, hardcoded_default)
        else:
            if key in family_params:
                return family_params[key]
            return default_inference.get(key, hardcoded_default)

    inference_config = {
        "temperature": _get_param("temperature", 0.7),
        "top_p": _get_param("top_p", 0.95),
        "top_k": _get_param("top_k", -1),
        "min_p": _get_param("min_p", 0.01),
        "presence_penalty": _get_param("presence_penalty", 0.0),
        "trust_remote_code": model_inference.get(
            "trust_remote_code", default_inference.get("trust_remote_code", False)
        ),
    }

    # A local file's name carries its quant; Hub loads pass the variant through with_low_bit_sampling.
    if not has_own_yaml:
        inference_config.update(low_bit_sampling_overrides(model_identifier))

    return inference_config


# Precedence: env pin, client, saved, Extra Arguments, model recommendation, default.
_SAMPLING_FIELDS = {
    "temperature": ("UNSLOTH_SAMPLING_TEMPERATURE", 0.6, 0.0, 2.0, False),
    "top_p": ("UNSLOTH_SAMPLING_TOP_P", 0.95, 0.0, 1.0, False),
    "top_k": ("UNSLOTH_SAMPLING_TOP_K", 20, -1, 100, True),
    "min_p": ("UNSLOTH_SAMPLING_MIN_P", 0.01, 0.0, 1.0, False),
    "repetition_penalty": ("UNSLOTH_SAMPLING_REPETITION_PENALTY", 1.0, 1.0, 2.0, False),
    "presence_penalty": ("UNSLOTH_SAMPLING_PRESENCE_PENALTY", 0.0, 0.0, 2.0, False),
}

SAMPLING_FIELD_NAMES = tuple(_SAMPLING_FIELDS)

# repetition_penalty is never auto-recommended, matching the Chat UI's preset-policy.ts.
_UI_RECOMMENDED_FIELDS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty")

# Mirrors resolveQwenThinkingParams in the Chat UI (qwen-sampling-table.ts).
_QWEN3_THINKING_SAMPLING = {
    True: {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
    False: {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0},
}
_QWEN_CARD_RE = re.compile(r"(?:^|[^a-z0-9])(qwen3\.[568])(?:[-_:\\/](\d+b))?(?![a-z0-9])")
# (temperature, presence_penalty) per card with thinking on; mirrored by QWEN_CARD_THINKING in the UI.
_QWEN_CARD_THINKING = {
    "qwen3.5": (1.0, 1.5),
    "qwen3.5-397b": (0.6, 0.0),
    "qwen3.6": (1.0, 1.5),
    "qwen3.6-27b": (1.0, 0.0),
    "qwen3.8": (1.0, 0.0),
}


def _bare_model_id(model_id: str) -> str:
    return unquote(model_id) if model_id.startswith("ollama-manifest:") else model_id


def _qwen_card_thinking(name: str) -> Optional[tuple]:
    family = get_inference_family(name)
    cards = [card for card in _QWEN_CARD_RE.findall(name.lower()) if card[0] == family]
    if not cards:
        return None
    # The last match: a file name outranks its folders.
    return _QWEN_CARD_THINKING.get("-".join(cards[-1])) or _QWEN_CARD_THINKING[family]


@lru_cache(maxsize = 128)
def qwen3_mode_sampling(model_id: str, thinking: bool) -> Dict[str, Any]:
    base = _QWEN3_THINKING_SAMPLING[thinking]
    name = _bare_model_id(model_id)
    family = get_inference_family(name)
    if thinking and family and family.endswith("-thinking"):
        return {**base, "temperature": _FAMILY_DEFAULTS[family]["temperature"]}
    card = _qwen_card_thinking(name) if thinking else None
    return {**base, "temperature": card[0], "presence_penalty": card[1]} if card else base


def _clean_sampling_value(field: str, val: Any):
    """NaN passes a plain range check, so finiteness is tested explicitly."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    _env, _default, lo, hi, is_int = _SAMPLING_FIELDS[field]
    try:
        val = int(val) if is_int else float(val)
    except (ValueError, OverflowError):
        return None
    if isinstance(val, float) and not math.isfinite(val):
        return None
    if val < lo or val > hi:
        return None
    return val


def _operator_sampling_override(field: str):
    _env, _default, _lo, _hi, is_int = _SAMPLING_FIELDS[field]
    raw = os.environ.get(_env)
    if raw is None or raw.strip() == "":
        return None
    try:
        val = int(raw) if is_int else float(raw)
    except (TypeError, ValueError):
        return None
    return _clean_sampling_value(field, val)


@lru_cache(maxsize = 128)
def _recommended_sampling(model_id: str, variant: Optional[str] = None) -> Dict[str, Any]:
    """Uses load_inference_config so server and UI values match."""
    if not model_id:
        return {}
    try:
        cfg = load_inference_config(model_id) or {}
        if variant:
            cfg = with_low_bit_sampling(cfg, model_id, variant) or {}
    except Exception as e:
        logger.debug(f"Could not load recommended sampling for '{model_id}': {e}")
        return {}
    recommended: Dict[str, Any] = {}
    for field in _UI_RECOMMENDED_FIELDS:
        cleaned = _clean_sampling_value(field, cfg.get(field))
        if cleaned is not None:
            recommended[field] = cleaned
    return recommended


# llama-server's sampling flags (common/arg.cpp), by request field.
_EXTRA_ARGS_SAMPLING_FLAGS = {
    "temperature": frozenset({"--temp", "--temperature"}),
    "top_p": frozenset({"--top-p"}),
    "top_k": frozenset({"--top-k"}),
    "min_p": frozenset({"--min-p"}),
    "repetition_penalty": frozenset({"--repeat-penalty"}),
    "presence_penalty": frozenset({"--presence-penalty"}),
    "frequency_penalty": frozenset({"--frequency-penalty"}),
}


def sampling_from_extra_args(args) -> Dict[str, Any]:
    from core.inference.llama_server_args import _last_flag_value

    found: Dict[str, Any] = {}
    for field, flags in _EXTRA_ARGS_SAMPLING_FLAGS.items():
        try:
            raw = _last_flag_value(args, flags)
            value = int(raw) if field == "top_k" else float(raw)
        except (TypeError, ValueError):
            continue
        # No range check: llama-server already launched with this value.
        if math.isfinite(value):
            found[field] = value
    return found


def _saved_sampling(model_id: Optional[str]) -> Dict[str, Any]:
    if not model_id:
        return {}
    try:
        from utils.model_sampling_defaults import saved_sampling_defaults
        return saved_sampling_defaults(model_id)
    except Exception as e:
        logger.debug(f"Could not read saved sampling defaults for '{model_id}': {e}")
        return {}


def resolve_effective_sampling(
    model_id: Optional[str],
    explicit: Dict[str, Any],
    *,
    fill_defaults: bool = True,
    thinking: Optional[bool] = None,
    variant: Optional[str] = None,
    extra_sampling: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    # One-argument call unless a variant is known, so existing callers and stubs still work.
    recommended = (
        _recommended_sampling(model_id or "", variant)
        if isinstance(variant, str) and variant
        else _recommended_sampling(model_id or "")
    )
    family = get_inference_family(model_id or "")
    if thinking is not None and "qwen3" in (family or (model_id or "").lower()):
        recommended = {**recommended, **qwen3_mode_sampling(model_id or "", thinking)}
    elif thinking is False and family == "qwen4":
        recommended = {
            **recommended,
            **_QWEN3_THINKING_SAMPLING[False],
            "presence_penalty": 1.5,
        }
    elif thinking is False and family in ("kimi-k2.5", "kimi-k2.6"):
        recommended = {**recommended, "temperature": 0.6}  # instant mode, as in the Chat UI
    if thinking is not None:
        recommended = {**recommended, **low_bit_sampling_overrides(model_id, variant)}
    recommended = {**recommended, **(extra_sampling or {})}
    saved = _saved_sampling(model_id)
    if saved:
        recommended = {**recommended, **saved}
    effective: Dict[str, Any] = {}
    for field, (_env, default, _lo, _hi, _int) in _SAMPLING_FIELDS.items():
        override = _operator_sampling_override(field)
        if override is not None:
            effective[field] = override
        elif explicit.get(field) is not None:
            effective[field] = explicit[field]
        elif field in recommended:
            effective[field] = recommended[field]
        elif fill_defaults:
            effective[field] = default
    return effective
