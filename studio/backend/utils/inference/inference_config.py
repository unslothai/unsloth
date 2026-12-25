# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Load inference params (temperature, top_p, top_k, min_p) from model YAML, family defaults, or default.yaml."""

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
    """Load and cache inference_defaults.json."""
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
    """The inference_defaults.json family an identifier matches (e.g. "unsloth/Qwen3.5-9B-GGUF" to "qwen3.5"), or None."""
    _load_family_defaults()

    if not _FAMILY_PATTERNS or not _FAMILY_DEFAULTS:
        return None

    normalized = model_id.lower()
    if "/" in normalized and not normalized.endswith(".gguf"):
        normalized = normalized.split("/", 1)[1]

    # Match patterns, ordered longest-match-first in the JSON; the file name outranks its parent folders.
    for part in reversed(re.split(r"[\\/]", normalized)):
        for pattern in _FAMILY_PATTERNS:
            if pattern in part and _FAMILY_DEFAULTS.get(pattern):
                return pattern
    return None


def get_family_inference_params(model_id: str) -> Dict[str, Any]:
    """Recommended inference params by model family: extracts the family from the identifier (e.g. "unsloth/Qwen3.5-9B-GGUF" to "qwen3.5") and returns matching params from inference_defaults.json, or {}."""
    family = get_inference_family(model_id)
    return dict(_FAMILY_DEFAULTS[family]) if family else {}


# Qwen4's 1-bit and smallest 2-bit quants loop on long generations at the family sampling; a min_p floor and a
# presence penalty stop that. Matched on the quant label of the loaded file only, so other Qwen4 quants and other
# families keep their defaults.
_QWEN4_LOW_BIT_LABEL_RE = re.compile(r"(?:^|[-_./\\:\s])(?:ud-)?(iq1_s|iq1_m|iq2_xxs)(?:$|[-_.\s])")
_QWEN4_LOW_BIT_SAMPLING = {"min_p": 0.01, "presence_penalty": 1.5}


def low_bit_sampling_overrides(
    model_identifier: Optional[str], variant: Optional[str] = None
) -> Dict[str, Any]:
    """Qwen4 1-bit and IQ2_XXS quants only: {min_p, presence_penalty}. The quant comes from ``variant`` (a GGUF
    variant label such as UD-IQ1_S) or, for a local file, the identifier's file name. {} for everything else."""
    if not isinstance(model_identifier, str) or get_inference_family(model_identifier) != "qwen4":
        return {}
    for text in (variant, model_identifier):
        if isinstance(text, str) and _QWEN4_LOW_BIT_LABEL_RE.search(text.lower()):
            return dict(_QWEN4_LOW_BIT_SAMPLING)
    return {}


def _has_specific_yaml(model_identifier: str) -> bool:
    """Whether a model has its own YAML config, not just default.yaml. Shares defaults_lookup_names with load_model_defaults so this answer cannot disagree with the config it actually loaded; disagreeing would let family defaults override a model's own inference params."""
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
    """``config`` (a load_inference_config result) with the Qwen4 low-bit overrides applied; unchanged otherwise."""
    overrides = low_bit_sampling_overrides(model_identifier, variant)
    if not config or not overrides:
        return config
    return {**config, **overrides}


def load_inference_config(model_identifier: str) -> Dict[str, Any]:
    """Load inference params for a model: model-specific YAML, then family defaults (inference_defaults.json), then default.yaml. Returns temperature/top_p/top_k/min_p and so on."""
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

    # Model's own YAML beats family defaults; if it only fell back to default.yaml, family defaults win.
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


# field -> (env var, default, min, max, is_int). Precedence: UNSLOTH_SAMPLING_* pin, client value,
# saved sampling, the model's Extra Arguments, per-model recommendation, static default.
# ── Effective sampling resolution for `unsloth run` / `unsloth start` ──────────
_SAMPLING_FIELDS = {
    "temperature": ("UNSLOTH_SAMPLING_TEMPERATURE", 0.6, 0.0, 2.0, False),
    "top_p": ("UNSLOTH_SAMPLING_TOP_P", 0.95, 0.0, 1.0, False),
    "top_k": ("UNSLOTH_SAMPLING_TOP_K", 20, -1, 100, True),
    "min_p": ("UNSLOTH_SAMPLING_MIN_P", 0.01, 0.0, 1.0, False),
    "repetition_penalty": ("UNSLOTH_SAMPLING_REPETITION_PENALTY", 1.0, 1.0, 2.0, False),
    "presence_penalty": ("UNSLOTH_SAMPLING_PRESENCE_PENALTY", 0.0, 0.0, 2.0, False),
}

SAMPLING_FIELD_NAMES = tuple(_SAMPLING_FIELDS)

# The five fields the Chat UI's mergeBackendRecommendedInference (presets/preset-policy.ts) seeds, auto-recommended here for request parity. repetition_penalty stays manual-only (client-sent or the UNSLOTH_SAMPLING_REPETITION_PENALTY pin), matching the UI where it is never auto-filled per model.
_UI_RECOMMENDED_FIELDS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty")

# Mirrors resolveQwenThinkingParams in the Chat UI (qwen-sampling-table.ts).
_QWEN3_THINKING_SAMPLING = {
    True: {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
    False: {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0},
}
_QWEN_CARD_RE = re.compile(r"(?:^|[^a-z0-9])(qwen3\.[568])(?:[-_:\\/](\d+b))?(?![a-z0-9])")
# (temperature, presence_penalty) with thinking on, as each model card gives them; QWEN_CARD_THINKING in the UI mirrors it.
_QWEN_CARD_THINKING = {
    "qwen3.5": (1.0, 1.5),
    "qwen3.5-397b": (0.6, 0.0),
    "qwen3.6": (1.0, 1.5),
    "qwen3.6-27b": (1.0, 0.0),
    "qwen3.8": (1.0, 0.0),
}


@lru_cache(maxsize = 128)
def qwen3_mode_sampling(model_id: str, thinking: bool) -> Dict[str, Any]:
    """The Qwen3 family's sampling for one thinking mode, by model card where the card names its own."""
    if model_id.startswith("ollama-manifest:"):
        model_id = unquote(model_id)
    base = _QWEN3_THINKING_SAMPLING[thinking]
    family = get_inference_family(model_id)
    cards = [card for card in _QWEN_CARD_RE.findall(model_id.lower()) if card[0] == family]
    if not thinking or not cards:
        return base
    # The last match: a file name outranks its folders.
    temperature, presence = (
        _QWEN_CARD_THINKING.get("-".join(cards[-1])) or _QWEN_CARD_THINKING[family]
    )
    return {**base, "temperature": temperature, "presence_penalty": presence}


def _clean_sampling_value(field: str, val: Any):
    """Coerce ``val`` to the field's numeric type when it is a finite, in-range number, else None. Rejects bool, non-numeric, NaN/inf and out-of-range values so neither a bad operator env var nor a malformed model recommendation can reach llama-server. NaN matters because ``nan < lo`` and ``nan > hi`` are both False, so a plain range check would let it through. Coerce before the finiteness check: ``math.isfinite`` and ``float()`` raise ``OverflowError`` on an int too big for a C double (an oversized UNSLOTH_SAMPLING_TOP_K would otherwise 500 the request), while an in-range int is range-checked exactly and ``int()`` rejects a NaN/inf that reached an int field."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    _env, _default, lo, hi, is_int = _SAMPLING_FIELDS[field]
    try:
        val = int(val) if is_int else float(val)
    except (ValueError, OverflowError):
        # int(nan)/int(inf) and float(oversized_int) raise; treat them as unusable.
        return None
    # After coercion an int is always finite; only a float can still be NaN/inf.
    if isinstance(val, float) and not math.isfinite(val):
        return None
    if val < lo or val > hi:
        return None
    return val


def _operator_sampling_override(field: str):
    """Operator-pinned value for a sampling field from UNSLOTH_SAMPLING_*, or None. An unparseable, non-finite or out-of-range value is ignored so a bad env var can never reach llama-server; the field then falls back to the client / recommended value."""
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
    """Per-model recommended sampling, resolved through the SAME path the Unsloth Chat UI uses. The UI seeds its sampling from the ``.inference`` block of the load/status responses, which is exactly :func:`load_inference_config` (model-specific YAML, then family defaults from inference_defaults.json, then default.yaml), so sourcing recommendations here keeps the values the server applies identical to what the UI shows. Only the fields the UI actually adopts (:data:`_UI_RECOMMENDED_FIELDS`) are recommended; each value is validated (finite and in range) before use. Cached by model id."""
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
    """Sampling flags in a model's Extra Arguments, last one wins; a missing or non-finite value is skipped."""
    from core.inference.llama_server_args import _last_flag_value

    found: Dict[str, Any] = {}
    for field, flags in _EXTRA_ARGS_SAMPLING_FLAGS.items():
        try:
            raw = _last_flag_value(args, flags)
            value = int(raw) if field == "top_k" else float(raw)
        except (TypeError, ValueError):
            continue
        # llama-server already launched with this value, so only the request schema's ranges would
        # drop it (--repeat-penalty 0.5, --top-k 200); skip only what can't be forwarded.
        if math.isfinite(value):
            found[field] = value
    return found


def _saved_sampling(model_id: Optional[str]) -> Dict[str, Any]:
    """The user's saved defaults for this model; a store that cannot be read means none, never a failed request."""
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
    """Resolve the effective sampling params for a request. ``explicit`` maps each field in :data:`SAMPLING_FIELD_NAMES` to the client-sent value, or ``None`` when the client omitted it. ``extra_sampling`` is :func:`sampling_from_extra_args` of the Extra Arguments the model's llama-server was launched with. Precedence, highest first: an operator ``UNSLOTH_SAMPLING_*`` pin, the client's explicit value, the defaults the user saved for this model, a sampling flag in ``extra_sampling``, the per-model recommendation, then the static schema default. When ``fill_defaults`` is False a field with none of the first five is omitted rather than set to the static default, so a raw proxy body (``/v1/completions``) keeps llama-server's own default for that field."""
    # One-argument call unless a variant is known, so existing callers and stubs see the same call.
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
            **low_bit_sampling_overrides(model_id, variant),
        }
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
