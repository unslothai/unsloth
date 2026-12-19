# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Persisted opt-in controls for OpenAI-compatible model auto-switching, all off by default so existing API behavior is unchanged. ``openai_api_auto_switch_model``: a ``/v1`` request whose ``model`` names a downloaded local model different from the loaded one transparently loads it first (llama-swap-style), GGUF through llama.cpp and non-GGUF weights through the inference orchestrator; unknown names pass through. ``openai_api_auto_download_model``: a ``/v1`` request naming an undownloaded GGUF repo starts a background download instead of failing, gated on auto-switch which is what serves it once it lands. ``openai_api_auto_unload_idle_seconds``: unload the loaded GGUF after this many idle seconds; enabled values have a 60s floor (0 stays "off") because a tiny TTL tears the model down between turns of an active chat, forcing a full weight reload plus prompt re-prefill per turn. ``media_api_auto_switch_model`` is the image/video twin of the first, and ``media_auto_unload_idle_seconds`` of the third: their own settings rather than a share of the chat ones, since this section is about the OpenAI API and nothing here says it frees a model the user loaded on the Image or Video page. Either idle TTL can also be set at startup via ``UNSLOTH_MODEL_IDLE_TTL`` / ``UNSLOTH_MEDIA_IDLE_TTL``; unlike the stored setting (which stays gated on auto-switch), the env value is a standalone default that enables idle-unload even with auto-switch off, for headless/container deploys, and an explicit UI/API value still overrides it. Reads are cached for a short window because these are on the per-request hot path; writes invalidate the cache."""

from __future__ import annotations

import math
import os
import re
import threading
import time
from typing import Any, Mapping, Optional

from picker.schemas import MAX_CHAT_TEMPLATE_BYTES
from core.inference.engine_specs import is_managed_engine
from utils.reasoning_budget import validate_reasoning_budget_message
from utils.account_context import OWNER, AccountContext, current_account, is_owner_context, run_as

OPENAI_AUTO_SWITCH_SETTING_KEY = "openai_api_auto_switch_model"
OPENAI_AUTO_DOWNLOAD_SETTING_KEY = "openai_api_auto_download_model"
AUTO_UNLOAD_IDLE_SETTING_KEY = "openai_api_auto_unload_idle_seconds"
MEDIA_AUTO_SWITCH_SETTING_KEY = "media_api_auto_switch_model"
MEDIA_AUTO_UNLOAD_IDLE_SETTING_KEY = "media_auto_unload_idle_seconds"
AUTO_UNLOAD_KEEP_KV_SETTING_KEY = "openai_api_auto_unload_keep_kv"
AUTO_UNLOAD_API_ONLY_SETTING_KEY = "openai_api_auto_unload_api_only"
MODEL_OVERRIDES_SETTING_KEY = "openai_api_auto_switch_overrides"
MODEL_IDLE_TTL_ENV_VAR = "UNSLOTH_MODEL_IDLE_TTL"
MEDIA_IDLE_TTL_ENV_VAR = "UNSLOTH_MEDIA_IDLE_TTL"

DEFAULT_OPENAI_AUTO_SWITCH_ENABLED = False
DEFAULT_OPENAI_AUTO_DOWNLOAD_ENABLED = False
DEFAULT_MEDIA_AUTO_SWITCH_ENABLED = False
DEFAULT_AUTO_UNLOAD_IDLE_SECONDS = 0
DEFAULT_MEDIA_AUTO_UNLOAD_IDLE_SECONDS = 0
DEFAULT_AUTO_UNLOAD_KEEP_KV = True
DEFAULT_AUTO_UNLOAD_API_ONLY = False
MIN_AUTO_UNLOAD_IDLE_SECONDS = 60

_CACHE_TTL_S = 2.0
_cache_lock = threading.Lock()
_cache: dict[tuple[str, str], tuple[float, Any]] = {}


def _coerce_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off", ""}:
            return False
    return None


def _coerce_int(value: Any) -> int | None:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return None


def _apply_idle_floor(seconds: int) -> int:
    return 0 if seconds <= 0 else max(MIN_AUTO_UNLOAD_IDLE_SECONDS, seconds)


def _cached_setting(
    key: str,
    default: Any,
    account: AccountContext = OWNER,
) -> Any:
    """Read an app setting, memoized for _CACHE_TTL_S to spare the hot path."""
    cache_key = (account.account_id, key)
    now = time.monotonic()
    with _cache_lock:
        hit = _cache.get(cache_key)
        if hit is not None and now - hit[0] < _CACHE_TTL_S:
            return hit[1]
    try:
        from storage.studio_db import get_app_setting
        stored = run_as(account, get_app_setting, key, None)
    except Exception:
        stored = None
    value = default if stored is None else stored
    with _cache_lock:
        _cache[cache_key] = (now, value)
    return value


def _invalidate(key: str, account: AccountContext = OWNER) -> None:
    cache_key = (account.account_id, key)
    with _cache_lock:
        _cache.pop(cache_key, None)


def get_openai_auto_switch_enabled() -> bool:
    parsed = _coerce_bool(_cached_setting(OPENAI_AUTO_SWITCH_SETTING_KEY, None))
    return parsed if parsed is not None else DEFAULT_OPENAI_AUTO_SWITCH_ENABLED


def get_media_auto_switch_enabled() -> bool:
    """Whether a media request may load the image or video model it names."""
    parsed = _coerce_bool(_cached_setting(MEDIA_AUTO_SWITCH_SETTING_KEY, None))
    return parsed if parsed is not None else DEFAULT_MEDIA_AUTO_SWITCH_ENABLED


def get_stored_openai_auto_download_enabled() -> bool:
    """The persisted auto-download flag, independent of auto-switch, so the UI round-trips the saved value across an auto-switch toggle instead of erasing it."""
    parsed = _coerce_bool(_cached_setting(OPENAI_AUTO_DOWNLOAD_SETTING_KEY, None))
    return parsed if parsed is not None else DEFAULT_OPENAI_AUTO_DOWNLOAD_ENABLED


def get_openai_auto_download_enabled() -> bool:
    """Whether a /v1 request may download a GGUF repo it names but doesn't have. Gated on auto-switch: that is what loads the model once it lands, so without it we would fetch gigabytes nothing can serve."""
    return get_stored_openai_auto_download_enabled() and get_openai_auto_switch_enabled()


def _stored_idle_seconds() -> Optional[int]:
    """The persisted idle TTL as an int, or None when never set."""
    return _coerce_int(_cached_setting(AUTO_UNLOAD_IDLE_SETTING_KEY, None))


def _stored_media_idle_seconds() -> Optional[int]:
    """The persisted image/video idle TTL as an int, or None when never set."""
    return _coerce_int(_cached_setting(MEDIA_AUTO_UNLOAD_IDLE_SETTING_KEY, None))


_env_floor_warned: set[str] = set()


def _env_ttl(var: str) -> Optional[int]:
    """``var`` as a non-negative seconds value, or None if unset/invalid. Floored to MIN_AUTO_UNLOAD_IDLE_SECONDS here (with a one-time warning) since headless/container deploys have no UI to surface a validation error."""
    raw = os.environ.get(var)
    if raw is None or not raw.strip():
        return None
    parsed = _coerce_int(raw)
    if parsed is None:
        return None
    floored = _apply_idle_floor(parsed)
    if floored != parsed and var not in _env_floor_warned:
        _env_floor_warned.add(var)
        from loggers import get_logger
        get_logger(__name__).warning(
            "%s=%s is below the %ss minimum; using %ss",
            var,
            parsed,
            MIN_AUTO_UNLOAD_IDLE_SECONDS,
            floored,
        )
    return floored


def _env_idle_seconds() -> Optional[int]:
    return _env_ttl(MODEL_IDLE_TTL_ENV_VAR)


def _env_media_idle_seconds() -> Optional[int]:
    return _env_ttl(MEDIA_IDLE_TTL_ENV_VAR)


def get_stored_auto_unload_idle_seconds() -> int:
    """The persisted idle-unload TTL, independent of whether auto-switch is on. The settings UI reads this so it can display and round-trip the saved value; toggling auto-switch off must not erase it. Falls back to the env override so the UI shows the startup default. The idle loop uses the gated reader below."""
    stored = _stored_idle_seconds()
    if stored is not None:
        # Floor legacy values persisted before the minimum existed, so the UI displays the effective TTL and round-trips it cleanly.
        return _apply_idle_floor(stored)
    env = _env_idle_seconds()
    return env if env is not None else DEFAULT_AUTO_UNLOAD_IDLE_SECONDS


def get_stored_media_auto_unload_idle_seconds() -> int:
    """The persisted image/video idle TTL, before any veto. The settings UI reads this so it can display and round-trip the saved value, and it falls back to the env override so the UI shows the startup default. The idle loop uses the gated reader below."""
    stored = _stored_media_idle_seconds()
    if stored is not None:
        return _apply_idle_floor(stored)
    env = _env_media_idle_seconds()
    return env if env is not None else DEFAULT_MEDIA_AUTO_UNLOAD_IDLE_SECONDS


def _residency_vetoes_unload() -> bool:
    """Model Memory residency pins the weights, so no idle TTL applies."""
    try:
        from utils.model_memory_settings import get_keep_resident
        return bool(get_keep_resident())
    except Exception:
        return False


def get_auto_unload_idle_seconds() -> int:
    """Effective idle TTL the idle loop runs on (0 = never unload)."""
    # Model Memory residency vetoes the TTL; effective reader only, stored value is kept.
    if _residency_vetoes_unload():
        return 0
    stored = _stored_idle_seconds()
    if stored is not None:
        # An explicit UI/API value stays gated on auto-switch: off reports 0 so the off state is identical to pre-feature. Floored to cover values persisted before the minimum existed.
        return _apply_idle_floor(stored) if get_openai_auto_switch_enabled() else 0
    # No stored value: UNSLOTH_MODEL_IDLE_TTL is a standalone startup default that enables idle-unload even with auto-switch off (headless/container deploys).
    env = _env_idle_seconds()
    return env if env is not None else 0


def get_media_auto_unload_idle_seconds() -> int:
    """Effective idle TTL for the image and video backends (0 = never unload). Its own setting, off by default: the chat TTL lives under "Model auto-switch (OpenAI API)" and says nothing about image or video, so inheriting it would start evicting pipelines on upgrade for everyone who had turned that on. UNSLOTH_MEDIA_IDLE_TTL is the startup default when nothing is stored, as UNSLOTH_MODEL_IDLE_TTL is for chat. Residency vetoes it like the chat reader. "Only unload models loaded by the API" does not veto it here: media auto-switch gives a request its own way to load a pipeline, so the two origins are told apart per model, which media_keepwarm does with the provenance the load routes record; with auto-switch off nothing but the user ever loads one, so that rule spares every resident model and the outcome is unchanged."""
    if _residency_vetoes_unload():
        return 0
    return get_stored_media_auto_unload_idle_seconds()


def idle_unload_is_configured() -> bool:
    """The user's idle-unload setting, ignoring the residency veto. Residency zeroes the effective TTL without them turning idle unload off, so anything deciding whether to DISCARD saved state reads this, not the gated one."""
    stored = _stored_idle_seconds()
    if stored is not None:
        return _apply_idle_floor(stored) > 0 and get_openai_auto_switch_enabled()
    env = _env_idle_seconds()
    return env is not None and env > 0


def get_auto_unload_keep_kv() -> bool:
    """Whether the idle unload persists slot KV to disk for restore on reload."""
    parsed = _coerce_bool(_cached_setting(AUTO_UNLOAD_KEEP_KV_SETTING_KEY, None))
    return parsed if parsed is not None else DEFAULT_AUTO_UNLOAD_KEEP_KV


def get_auto_unload_api_only() -> bool:
    """Whether the idle unload spares models a user loaded from the UI."""
    parsed = _coerce_bool(_cached_setting(AUTO_UNLOAD_API_ONLY_SETTING_KEY, None))
    return parsed if parsed is not None else DEFAULT_AUTO_UNLOAD_API_ONLY


def set_openai_auto_switch(
    enabled: Any,
    idle_seconds: Any,
    keep_kv: Any = None,
    auto_download: Any = None,
    api_only: Any = None,
    media_idle_seconds: Any = None,
    media_auto_switch: Any = None,
) -> tuple[bool, int, bool, bool, bool, int, bool]:
    """One-transaction write; ``None`` leaves a stored value untouched."""
    parsed_enabled = None if enabled is None else _coerce_bool(enabled)
    if enabled is not None and parsed_enabled is None:
        raise ValueError("OpenAI auto-switch must be true or false.")
    parsed_idle = None
    if idle_seconds is not None:
        parsed_idle = _coerce_int(idle_seconds)
        if parsed_idle is None:
            raise ValueError("Auto-unload idle seconds must be a non-negative integer.")
        if 0 < parsed_idle < MIN_AUTO_UNLOAD_IDLE_SECONDS:
            raise ValueError(
                f"Auto-unload idle seconds must be 0 (off) or at least "
                f"{MIN_AUTO_UNLOAD_IDLE_SECONDS}."
            )
    parsed_media_idle = None
    if media_idle_seconds is not None:
        parsed_media_idle = _coerce_int(media_idle_seconds)
        if parsed_media_idle is None:
            raise ValueError("Media auto-unload idle seconds must be a non-negative integer.")
        if 0 < parsed_media_idle < MIN_AUTO_UNLOAD_IDLE_SECONDS:
            raise ValueError(
                f"Media auto-unload idle seconds must be 0 (off) or at least "
                f"{MIN_AUTO_UNLOAD_IDLE_SECONDS}."
            )
    parsed_keep_kv = None
    if keep_kv is not None:
        parsed_keep_kv = _coerce_bool(keep_kv)
        if parsed_keep_kv is None:
            raise ValueError("Keep KV on idle unload must be true or false.")
    parsed_auto_download = None
    if auto_download is not None:
        parsed_auto_download = _coerce_bool(auto_download)
        if parsed_auto_download is None:
            raise ValueError("Auto-download missing models must be true or false.")
    parsed_api_only = None
    if api_only is not None:
        parsed_api_only = _coerce_bool(api_only)
        if parsed_api_only is None:
            raise ValueError("Auto-unload API-loaded only must be true or false.")
    parsed_media_auto_switch = None
    if media_auto_switch is not None:
        parsed_media_auto_switch = _coerce_bool(media_auto_switch)
        if parsed_media_auto_switch is None:
            raise ValueError("Media auto-switch must be true or false.")
    from storage.studio_db import upsert_app_settings

    updates: dict[str, Any] = {}
    if parsed_enabled is not None:
        updates[OPENAI_AUTO_SWITCH_SETTING_KEY] = parsed_enabled
    if parsed_idle is not None:
        updates[AUTO_UNLOAD_IDLE_SETTING_KEY] = parsed_idle
    if parsed_media_idle is not None:
        updates[MEDIA_AUTO_UNLOAD_IDLE_SETTING_KEY] = parsed_media_idle
    if parsed_keep_kv is not None:
        updates[AUTO_UNLOAD_KEEP_KV_SETTING_KEY] = parsed_keep_kv
    if parsed_auto_download is not None:
        updates[OPENAI_AUTO_DOWNLOAD_SETTING_KEY] = parsed_auto_download
    if parsed_api_only is not None:
        updates[AUTO_UNLOAD_API_ONLY_SETTING_KEY] = parsed_api_only
    if parsed_media_auto_switch is not None:
        updates[MEDIA_AUTO_SWITCH_SETTING_KEY] = parsed_media_auto_switch
    upsert_app_settings(updates)
    if parsed_enabled is not None:
        _invalidate(OPENAI_AUTO_SWITCH_SETTING_KEY)
    if parsed_idle is not None:
        _invalidate(AUTO_UNLOAD_IDLE_SETTING_KEY)
    if parsed_media_idle is not None:
        _invalidate(MEDIA_AUTO_UNLOAD_IDLE_SETTING_KEY)
    if parsed_keep_kv is not None:
        _invalidate(AUTO_UNLOAD_KEEP_KV_SETTING_KEY)
    if parsed_auto_download is not None:
        _invalidate(OPENAI_AUTO_DOWNLOAD_SETTING_KEY)
    if parsed_api_only is not None:
        _invalidate(AUTO_UNLOAD_API_ONLY_SETTING_KEY)
    if parsed_media_auto_switch is not None:
        _invalidate(MEDIA_AUTO_SWITCH_SETTING_KEY)
    return (
        parsed_enabled if parsed_enabled is not None else get_openai_auto_switch_enabled(),
        parsed_idle if parsed_idle is not None else get_stored_auto_unload_idle_seconds(),
        parsed_keep_kv if parsed_keep_kv is not None else get_auto_unload_keep_kv(),
        (
            parsed_auto_download
            if parsed_auto_download is not None
            else get_stored_openai_auto_download_enabled()
        ),
        parsed_api_only if parsed_api_only is not None else get_auto_unload_api_only(),
        (
            parsed_media_idle
            if parsed_media_idle is not None
            else get_stored_media_auto_unload_idle_seconds()
        ),
        (
            parsed_media_auto_switch
            if parsed_media_auto_switch is not None
            else get_media_auto_switch_enabled()
        ),
    )


# An override is the server-side twin of the UI's per-model config, mirrored on every save so an API load applies the same launch settings the picker would; every field is optional and absent means "app default". Mirrors _valid_cache_types in core/inference/llama_cpp.py. Legacy entries hold just {llama_extra_args, max_seq_length}, and a write replaces the fields it expresses, so the route carries `llama_extra_args` over. Known gap: the picker's global fallbacks for GPU memory mode and speculative decoding live in browser localStorage, so an API load following the global gets the default.
VALID_KV_CACHE_DTYPES = frozenset(
    {"f16", "bf16", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "iq4_nl", "f32"}
)
# The GGUF control never offers these, and a GGUF load drops them.
MLX_ONLY_SPEC_TYPES = frozenset({"eagle3"})
VALID_SPECULATIVE_TYPES = MLX_ONLY_SPEC_TYPES | frozenset(
    {
        "auto",
        "mtp",
        "dspark",
        "dflash",
        "ngram",
        "mtp+ngram",
        "off",
        "default",
        "draft-mtp",
        "draft-dspark",
        "draft-dflash",
        "ngram-mod",
        "ngram-simple",
        # /load canonicalizes these three to "off"; without them here _clean_str drops the field, so a saved disable became no override at all.
        "none",
        "disable",
        "disabled",
    }
)
# Only these consume spec_draft_n_max (mirrors DRAFT_N_MAX_SPEC_TYPES in the UI).
DRAFT_N_MAX_SPEC_TYPES = frozenset(
    {"mtp", "mtp+ngram", "draft-mtp", "dspark", "draft-dspark", "dflash", "draft-dflash"}
    | MLX_ONLY_SPEC_TYPES
)
DRAFTER_MODEL_SPEC_TYPES = DRAFT_N_MAX_SPEC_TYPES | {"auto", "default"}
# Only these load a separate draft model, and so a draft context for the dtype to apply to. Mirrors SEPARATE_DRAFT_MODEL_SPEC_TYPES in the UI.
SEPARATE_DRAFT_MODEL_SPEC_TYPES = frozenset({"dspark", "draft-dspark", "dflash", "draft-dflash"})
# Mirrors _LOAD_MODE_VALUES in llama_server_args.py. "auto" is the llama.cpp default and is not stored: an entry holding it would pin what a build may redefine.
VALID_LOAD_MODES = frozenset({"none", "mmap", "mlock", "mmap+mlock", "dio"})
_ENGRAM_PRECISION_RE = re.compile(r"[A-Za-z0-9_]{1,32}")
# Mirrors CTX_CHECKPOINTS_MAX / CACHE_RAM_MAX_MIB in llama_server_args.py.
CTX_CHECKPOINTS_MAX = 256
CACHE_RAM_MIN_MIB = -1
CACHE_RAM_MAX_MIB = 1024 * 1024
VALID_GPU_MEMORY_MODES = frozenset({"auto", "manual"})
# Mirrors MLX_KV_QUANT_CHOICES in core/inference/mlx_inference.py; a set, not a range.
VALID_MLX_KV_QUANT = frozenset({"8", "6", "5", "4", "3", "2", "tq-4", "tq-3.5", "tq-3", "tq-2"})

# Mirrors PARALLEL_MIN/MAX in llama_server_args.py.
PARALLEL_SLOTS_MIN = 1
PARALLEL_SLOTS_MAX = 64

# mirrors BATCH_MIN/MAX in llama_server_args.py, same reason as the slot bounds
BATCH_SIZE_MIN = 1
BATCH_SIZE_MAX = 65536

MAX_SEQ_LENGTH_CEILING = 1048576
MAX_CHAT_TEMPLATE_OVERRIDE_BYTES = MAX_CHAT_TEMPLATE_BYTES
# Highest device index a gpu_ids entry may name; also bounds how many ids one entry holds.
MAX_GPU_ID = 1024

# Which index space a stored gpu_ids belongs to: the same integers are ggml Vulkan ordinals under a Vulkan build and physical device ids elsewhere, so the namespace travels with the ids or a pin addresses another card. Mirrors GpuIndexKind in hooks/gpu-selection.ts, legacy rule included: an absent kind is "physical".
# cuda_device: R570+ MIG, one CUDA device per GPU instance.
VALID_GPU_INDEX_KINDS = frozenset({"physical", "vulkan", "cuda_device"})
LEGACY_GPU_INDEX_KIND = "physical"


def _mlx_kv_quant_of(entry: dict[str, Any]) -> Optional[str]:
    """Cache quantization for the entry, read from the old bit width when that is all it has."""
    if "mlx_kv_quant" in entry:
        return _clean_str(entry["mlx_kv_quant"], VALID_MLX_KV_QUANT)
    bits = entry.get("mlx_kv_bits")
    # Only a number: a hand-edited string or a bool must drop the width, not abort the whole override.
    if isinstance(bits, bool) or not isinstance(bits, (int, float)):
        return None
    from core.inference.mlx_inference import encode_mlx_kv_quant

    return _clean_str(encode_mlx_kv_quant(bits), VALID_MLX_KV_QUANT)


def _clean_str(value: Any, allowed: frozenset[str]) -> Optional[str]:
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    return normalized if normalized in allowed else None


def _bounded_int(value: Any, *, minimum: int, maximum: int) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, float) and not value.is_integer():
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if parsed < minimum or parsed > maximum:
        return None
    return parsed


_ENGINE_DEFAULTS = {"engine_parallelism": "tensor", "engine_precision": "auto"}


def normalize_model_override(
    payload: dict[str, Any], *, keep_empty_extra_args: bool = False
) -> dict[str, Any]:
    """Validate one per-model launch config, dropping anything unusable. Silently drops rather than raising: an override is a convenience mirror of the UI's config, so one stale field (a KV dtype this llama.cpp build lost, a GPU id from another host) must not block persisting the rest or fail the API load that reads it. ``validate_extra_args`` is the caller's job, since it lives in the llama_server_args allow-list module this one must not import. ``keep_empty_extra_args`` keeps an explicit empty list, the difference between "this model has no launch flags" and "nothing is stored for this model": the same thing everywhere except under a fallback, where a quant whose row is gone reads the bare repository row instead and a cleared box would come back holding whatever that legacy row carries."""
    entry: dict[str, Any] = {}
    # Defaults are not stored: a default-only row would shadow a repo row and re-tick Remember.
    if payload.get("engine_parallelism") in ("pipeline", "data"):
        entry["engine_parallelism"] = payload["engine_parallelism"]
    if payload.get("engine_precision") in ("bf16", "fp16", "int4", "int8", "fp8"):
        entry["engine_precision"] = payload["engine_precision"]
    if is_managed_engine(payload.get("engine")):
        entry["engine"] = payload["engine"]
    if payload.get("engine_kv_cache_dtype") == "fp8":
        entry["engine_kv_cache_dtype"] = "fp8"
    seed = _bounded_int(payload.get("engine_seed"), minimum = 0, maximum = 2**31 - 1)
    if seed is not None:
        entry["engine_seed"] = seed
    utilization = payload.get("engine_gpu_memory_utilization")
    if (
        isinstance(utilization, (int, float))
        and not isinstance(utilization, bool)
        and 0.05 <= utilization <= 0.99
    ):
        entry["engine_gpu_memory_utilization"] = round(float(utilization), 3)
    if payload.get("engine_mtp") in ("on", "off"):
        entry["engine_mtp"] = payload["engine_mtp"]
    parallel = _bounded_int(payload.get("engine_parallel_requests"), minimum = 1, maximum = 64)
    if parallel is not None:
        entry["engine_parallel_requests"] = parallel

    extra_args = payload.get("llama_extra_args")
    if isinstance(extra_args, (list, tuple)) and extra_args:
        entry["llama_extra_args"] = [str(arg) for arg in extra_args]
    elif keep_empty_extra_args and isinstance(extra_args, (list, tuple)):
        entry["llama_extra_args"] = []

    for key in ("max_seq_length", "custom_context_length"):
        parsed = _bounded_int(payload.get(key), minimum = 1, maximum = MAX_SEQ_LENGTH_CEILING)
        if parsed:
            entry[key] = parsed

    kv_cache_dtype = _clean_str(payload.get("kv_cache_dtype"), VALID_KV_CACHE_DTYPES)
    if kv_cache_dtype:
        entry["kv_cache_dtype"] = kv_cache_dtype

    mlx_kv_quant = _mlx_kv_quant_of(payload)
    if mlx_kv_quant:
        entry["mlx_kv_quant"] = mlx_kv_quant

    speculative_type = _clean_str(payload.get("speculative_type"), VALID_SPECULATIVE_TYPES)
    if speculative_type:
        entry["speculative_type"] = speculative_type
        # Only the modes that launch a drafter with a configurable depth (MTP, DSpark, DFlash); storing it otherwise shows an edit the loader ignores.
        if speculative_type in DRAFT_N_MAX_SPEC_TYPES:
            spec_draft_n_max = _bounded_int(payload.get("spec_draft_n_max"), minimum = 1, maximum = 16)
            if spec_draft_n_max:
                entry["spec_draft_n_max"] = spec_draft_n_max
        spec_draft_model = payload.get("spec_draft_model")
        if speculative_type in DRAFTER_MODEL_SPEC_TYPES and isinstance(spec_draft_model, str):
            if 0 < len(spec_draft_model.strip()) <= 1024:
                entry["spec_draft_model"] = spec_draft_model.strip()
        # Same rule, narrower set: the dtype needs a separate draft model, and only the sidecar modes always load one.
        if speculative_type in SEPARATE_DRAFT_MODEL_SPEC_TYPES:
            spec_draft_cache_type = _clean_str(
                payload.get("spec_draft_cache_type"), VALID_KV_CACHE_DTYPES
            )
            if spec_draft_cache_type:
                entry["spec_draft_cache_type"] = spec_draft_cache_type

    n_parallel = _bounded_int(
        payload.get("n_parallel"), minimum = PARALLEL_SLOTS_MIN, maximum = PARALLEL_SLOTS_MAX
    )
    if n_parallel:
        entry["n_parallel"] = n_parallel

    reasoning_budget = _bounded_int(
        payload.get("reasoning_budget"), minimum = -1, maximum = 2_147_483_647
    )
    # Keep defaults as tombstones, or a bare/legacy fallback can revive a reset flag.
    if reasoning_budget is not None:
        entry["reasoning_budget"] = reasoning_budget
    reasoning_budget_message = payload.get("reasoning_budget_message")
    if isinstance(reasoning_budget_message, str):
        try:
            entry["reasoning_budget_message"] = validate_reasoning_budget_message(
                reasoning_budget_message
            )
        except ValueError:
            pass
    for key in ("n_batch", "n_ubatch"):
        parsed = _bounded_int(payload.get(key), minimum = BATCH_SIZE_MIN, maximum = BATCH_SIZE_MAX)
        if parsed:
            entry[key] = parsed

    load_mode = _clean_str(payload.get("load_mode"), VALID_LOAD_MODES)
    if load_mode:
        entry["load_mode"] = load_mode

    # A repo's standalone Engram table by precision; absent loads the quant's own table.
    engram_precision = payload.get("engram_precision")
    if isinstance(engram_precision, str) and _ENGRAM_PRECISION_RE.fullmatch(
        engram_precision.strip()
    ):
        entry["engram_precision"] = engram_precision.strip()

    # 0 and -1 are meaningful (no checkpoints; no cache limit), so these store on "is not None" rather than on truth, unlike the batch sizes above.
    ctx_checkpoints = _bounded_int(
        payload.get("ctx_checkpoints"), minimum = 0, maximum = CTX_CHECKPOINTS_MAX
    )
    if ctx_checkpoints is not None:
        entry["ctx_checkpoints"] = ctx_checkpoints

    cache_ram = _bounded_int(
        payload.get("cache_ram"), minimum = CACHE_RAM_MIN_MIB, maximum = CACHE_RAM_MAX_MIB
    )
    if cache_ram is not None:
        entry["cache_ram"] = cache_ram

    if _coerce_bool(payload.get("tensor_parallel")):
        entry["tensor_parallel"] = True

    if _coerce_bool(payload.get("mlx_int8_prefill")):
        entry["mlx_int8_prefill"] = True

    if _coerce_bool(payload.get("mlx_ane_prefill")):
        entry["mlx_ane_prefill"] = True

    if _coerce_bool(payload.get("mlx_fast_verify")):
        entry["mlx_fast_verify"] = True

    if _coerce_bool(payload.get("mlx_preserve_dtype")):
        entry["mlx_preserve_dtype"] = True

    from core.inference.npu_flm_args import NPU_IMG_PRE_RESIZE_MAX, NPU_POWER_MODES

    if payload.get("npu_power_mode") in NPU_POWER_MODES:
        entry["npu_power_mode"] = payload["npu_power_mode"]
    chunk = _bounded_int(payload.get("npu_prefill_chunk_len"), minimum = 1, maximum = 1048576)
    if chunk is not None:
        entry["npu_prefill_chunk_len"] = chunk
    resize = _bounded_int(
        payload.get("npu_img_pre_resize"), minimum = 0, maximum = NPU_IMG_PRE_RESIZE_MAX
    )
    if resize is not None:
        entry["npu_img_pre_resize"] = resize

    for key in ("mlx_ple_offload", "mlx_expert_offload"):
        value = payload.get(key)
        if value == "off" or (
            isinstance(value, (int, float)) and not isinstance(value, bool) and 0 < value <= 1
        ):
            entry[key] = value if value == "off" else float(value)

    # Stored only when off: absent is the 4-bit default, so an untouched model follows it.
    if payload.get("load_in_4bit") is False:
        entry["load_in_4bit"] = False

    # Stored only when set. Like tensor_parallel: absent means the default, so an override that never touched the switch does not pin it off for a later load.
    if _coerce_bool(payload.get("disable_vision")):
        entry["disable_vision"] = True

    template = payload.get("chat_template_override")
    if isinstance(template, str) and template.strip():
        try:
            template_bytes = len(template.encode("utf-8"))
        except UnicodeEncodeError:
            template_bytes = MAX_CHAT_TEMPLATE_OVERRIDE_BYTES + 1
        if template_bytes <= MAX_CHAT_TEMPLATE_OVERRIDE_BYTES:
            entry["chat_template_override"] = template

    if _clean_str(payload.get("gpu_memory_mode"), VALID_GPU_MEMORY_MODES) == "manual":
        entry["gpu_memory_mode"] = "manual"

    gpu_layers = _bounded_int(payload.get("gpu_layers"), minimum = 0, maximum = 2**31 - 1)
    if gpu_layers is not None:
        entry["gpu_layers"] = gpu_layers

    n_cpu_moe = _bounded_int(payload.get("n_cpu_moe"), minimum = 1, maximum = 1024)
    if n_cpu_moe:
        entry["n_cpu_moe"] = n_cpu_moe

    gpu_ids = payload.get("gpu_ids")
    if isinstance(gpu_ids, (list, tuple)) and gpu_ids:
        # De-duplicate, preserving order: resolve_requested_gpu_ids rejects a repeat, so [0, 0] would 400 every later load. A set, not a scan, keeps a long array linear.
        cleaned_ids: list[int] = []
        seen_ids: set[int] = set()
        for gid in gpu_ids:
            parsed = _bounded_int(gid, minimum = 0, maximum = MAX_GPU_ID)
            if parsed is not None and parsed not in seen_ids:
                seen_ids.add(parsed)
                cleaned_ids.append(parsed)
        if cleaned_ids:
            entry["gpu_ids"] = cleaned_ids
            index_kind = _clean_str(payload.get("gpu_index_kind"), VALID_GPU_INDEX_KINDS)
            # Stored only when it is not the legacy default, so existing rows stay byte-identical.
            if index_kind and index_kind != LEGACY_GPU_INDEX_KIND:
                entry["gpu_index_kind"] = index_kind

    tensor_split = normalize_tensor_split(payload.get("tensor_split"), gpu_ids)
    if tensor_split is not None and entry.get("gpu_ids") == list(gpu_ids):
        entry["tensor_split"] = tensor_split

    return entry


def normalize_tensor_split(value: Any, gpu_ids: Any) -> Optional[list[float]]:
    """Keep a finite positive ratio only with its unmodified ordered GPU IDs."""
    if not isinstance(gpu_ids, (list, tuple)) or len(gpu_ids) < 2:
        return None
    if any(
        isinstance(gid, bool) or not isinstance(gid, int) or not 0 <= gid <= MAX_GPU_ID
        for gid in gpu_ids
    ):
        return None
    if len(set(gpu_ids)) != len(gpu_ids):
        return None
    if not isinstance(value, (list, tuple)) or len(value) != len(gpu_ids):
        return None
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0 for v in value):
        return None
    try:
        total = sum(value)
        valid = all(math.isfinite(v) for v in value) and math.isfinite(total) and total > 0
    except OverflowError:
        return None
    return list(value) if valid else None


def stored_gpu_index_kind(override: Mapping[str, Any]) -> str:
    """The index space ``override["gpu_ids"]`` was written in. Absent means physical, the only thing any writer before the field could have meant; anything unrecognised means the same, since a row this build cannot read is not evidence of a Vulkan pin."""
    kind = override.get("gpu_index_kind")
    return kind if kind in VALID_GPU_INDEX_KINDS else LEGACY_GPU_INDEX_KIND


def resolve_fit_max_seq_length(override: dict[str, Any], *, is_gguf: bool) -> Optional[int]:
    """The ``max_seq_length`` an API load should send for this override. Mirrors resolveFitMaxSeqLength in the UI (features/chat/presets/preset-policy.ts): under Manual GPU memory with Auto layers, llama.cpp's ``--fit`` owns context sizing, so the load sends the explicit context pin (or 0 to hand sizing over) rather than the stored max sequence length. None leaves the field at the loader's default."""
    manual_auto_layers = (
        is_gguf
        and override.get("gpu_memory_mode") == "manual"
        and override.get("gpu_layers") is None
    )
    if manual_auto_layers:
        return override.get("custom_context_length") or 0
    return override.get("max_seq_length") or override.get("custom_context_length")


def _engine_loads_gguf(engine: Any) -> bool:
    from core.inference.engine_specs import server_engine
    server = server_engine(engine)
    return server is not None and "gguf" in server.formats


def model_override_load_kwargs(override: dict[str, Any], *, is_gguf: bool) -> dict[str, Any]:
    """Default safetensors loads use automatic placement and must not inherit a remembered GPU pin."""
    if not override:
        return {}
    kwargs: dict[str, Any] = {}
    if is_managed_engine(override.get("engine")) and (
        not is_gguf or _engine_loads_gguf(override["engine"])
    ):
        kwargs["engine"] = override["engine"]
        kwargs["engine_parallelism"] = override.get("engine_parallelism", "tensor")
        kwargs["engine_precision"] = override.get("engine_precision", "auto")
        for key in (
            "engine_kv_cache_dtype",
            "engine_seed",
            "engine_gpu_memory_utilization",
            "engine_mtp",
            "engine_parallel_requests",
        ):
            if key in override:
                kwargs[key] = override[key]
        kwargs["load_in_4bit"] = False
        if override.get("gpu_ids") is not None:
            kwargs["gpu_ids"] = override["gpu_ids"]
    elif not is_gguf and override.get("load_in_4bit") is False:
        kwargs["load_in_4bit"] = False

    if not is_gguf and override.get("mlx_preserve_dtype"):
        kwargs["mlx_preserve_dtype"] = True

    max_seq_length = resolve_fit_max_seq_length(override, is_gguf = is_gguf)
    if max_seq_length is not None:
        kwargs["max_seq_length"] = max_seq_length
    stored_extra_args = override.get("llama_extra_args")
    if stored_extra_args:
        from core.inference.llama_server_args import drop_managed_flags

        kept, dropped = drop_managed_flags(stored_extra_args)
        if dropped:
            from loggers import get_logger
            get_logger(__name__).warning(
                "model_override.dropped_managed_flags flags=%s", ", ".join(dropped)
            )
        override = {**override, "llama_extra_args": kept}

    # MLX drafter settings; a GGUF load reads an MLX-only mode as no stored mode, keeping its launch flags.
    gguf_drops = set()
    if is_gguf:
        gguf_drops.add("spec_draft_model")
        if override.get("speculative_type") in MLX_ONLY_SPEC_TYPES:
            gguf_drops.update(("speculative_type", "spec_draft_n_max"))
    for source, target in (
        ("llama_extra_args", "llama_extra_args"),
        ("kv_cache_dtype", "cache_type_kv"),
        ("n_parallel", "n_parallel"),
        ("speculative_type", "speculative_type"),
        ("spec_draft_n_max", "spec_draft_n_max"),
        ("spec_draft_model", "spec_draft_model"),
        ("reasoning_budget", "reasoning_budget"),
        ("reasoning_budget_message", "reasoning_budget_message"),
        ("tensor_parallel", "tensor_parallel"),
        ("disable_vision", "disable_vision"),
        ("chat_template_override", "chat_template_override"),
        ("mlx_int8_prefill", "mlx_int8_prefill"),
        ("mlx_ane_prefill", "mlx_ane_prefill"),
        ("mlx_fast_verify", "mlx_fast_verify"),
        ("mlx_ple_offload", "mlx_ple_offload"),
        ("mlx_expert_offload", "mlx_expert_offload"),
    ):
        if override.get(source) is not None and source not in gguf_drops:
            kwargs[target] = override[source]
    if "engine" in kwargs:
        kwargs.pop("chat_template_override", None)

    mlx_kv_quant = _mlx_kv_quant_of(override)
    if mlx_kv_quant:
        kwargs["mlx_kv_quant"] = mlx_kv_quant

    # MLX reads the micro-batch as its prefill step, the batch as its cap on a batched prefill and
    # cache_ram as its prompt cache size.
    for key in ("n_batch", "n_ubatch", "cache_ram"):
        if override.get(key) is not None:
            kwargs[key] = override[key]
    if is_gguf:
        for key in (
            "load_mode",
            "spec_draft_cache_type",
            "ctx_checkpoints",
            "engram_precision",
        ):
            if override.get(key) is not None:
                kwargs[key] = override[key]
        if override.get("gpu_memory_mode") is not None:
            kwargs["gpu_memory_mode"] = override["gpu_memory_mode"]
        if override.get("gpu_layers") is not None:
            kwargs["gpu_layers"] = override["gpu_layers"]
        if override.get("n_cpu_moe") is not None:
            kwargs["n_cpu_moe"] = override["n_cpu_moe"]
        if override.get("gpu_ids") is not None:
            kwargs["gpu_ids"] = override["gpu_ids"]
            tensor_split = normalize_tensor_split(override.get("tensor_split"), override["gpu_ids"])
            if tensor_split is not None:
                kwargs["tensor_split"] = tensor_split

    if kwargs.get("llama_extra_args"):
        # One entry can hold a pass-through flag AND the field it shadows, and llama.cpp's last-wins parse would hand the load the stale flag, so the /load stripper (_resolve_inherited_extra_args) is imported, not mirrored. The settings page has no control for flags, so a save carries the stored ones over (routes/settings.py); the allow-list this module stays out of is validate_extra_args.
        kwargs["llama_extra_args"] = strip_args_shadowed_by(kwargs["llama_extra_args"], kwargs)
    return kwargs


def strip_args_shadowed_by(args, fields: dict[str, Any], **extra_strips) -> list[str]:
    from core.inference.llama_server_args import (
        matches_explicit_ctx_override,
        strip_shadowing_flags,
    )

    # Context's load-time value is a VRAM-fit target. A MATCHING -c/--ctx-size is the user's opt-in to exceed the safe threshold and survives, while stale and malformed flags are still stripped; /props then publishes what was really allocated.
    matching_explicit_ctx = matches_explicit_ctx_override(args, fields.get("max_seq_length"))
    return strip_shadowing_flags(
        args,
        # Only the groups these fields actually supply, as the route gates on its request's set fields: a flag with no first-class field behind it is the user's only way to set that knob and still passes through.
        strip_context = "max_seq_length" in fields and not matching_explicit_ctx,
        strip_cache = "cache_type_kv" in fields,
        strip_spec = "speculative_type" in fields or "spec_draft_n_max" in fields,
        strip_template = "chat_template_override" in fields,
        strip_reasoning_budget = "reasoning_budget" in fields,
        strip_reasoning_budget_message = "reasoning_budget_message" in fields,
        # Sent only when on, so it is always the Tensor Parallelism toggle overriding the flag; an override that leaves the toggle off keeps a row/none/layer split mode.
        strip_split_mode = bool(fields.get("tensor_parallel")),
        strip_batch = "n_batch" in fields,
        strip_ubatch = "n_ubatch" in fields,
        strip_ctx_checkpoints = "ctx_checkpoints" in fields,
        strip_cache_ram = "cache_ram" in fields,
        strip_spec_draft_cache = "spec_draft_cache_type" in fields,
        **extra_strips,
    )


def _looks_like_filesystem_path(model_id: str) -> bool:
    """True for an absolute path id, as the ./models and LM Studio scanners emit."""
    if model_id.startswith(("/", "\\")):
        return True
    return len(model_id) >= 3 and model_id[1] == ":" and model_id[2] in ("\\", "/")


# The case-insensitive path shapes. Must stay in step with features/hub/lib/model-identity.ts
_WINDOWS_DRIVE_PATH = re.compile(r"^[A-Za-z]:[\\/]")
_WSL_DRIVE_PATH = re.compile(r"^/mnt/[A-Za-z](?:/|$)")


def _fold_case_insensitive_path(model_id: str) -> Optional[str]:
    """``model_id`` folded for comparison, or None when the path is case-sensitive. A Windows drive path, a UNC share and a WSL drive path all name one file whatever the casing, and the separator is interchangeable on Windows; a POSIX path is not, and folding "/models/Foo.gguf" onto "/models/foo.gguf" would replay another model's context and GPU pin."""
    slashed = model_id.replace("\\", "/")
    if _WINDOWS_DRIVE_PATH.match(model_id):
        minimum = 3
    elif slashed.startswith("//"):
        minimum = 2
    elif _WSL_DRIVE_PATH.match(slashed):
        minimum = 6
    else:
        return None
    trimmed = slashed
    while len(trimmed) > minimum and trimmed.endswith("/"):
        trimmed = trimmed[:-1]
    return trimmed.casefold()


# A quant label may carry a bits-per-weight modifier ("IQ4_XS-3.53bpw").
_BPW_SUFFIX = re.compile(r"-[0-9]+(?:\.[0-9]+)?bpw$", re.IGNORECASE)
_MAX_QUANT_SUFFIX_LEN = 64


def split_quant_suffix(value: str) -> Optional[tuple[str, str]]:
    """``(head, quant)`` for a ``head:QUANT`` key, or None when there is none. The suffix has to be a real quant label, so an ordinary colon inside a POSIX filename is left alone: "/models/foo:bar.gguf" is one valid filename, and splitting it would graft /models/foo's launch flags onto a different model."""
    from core.inference.llama_cpp import _GGUF_KNOWN_QUANT_RE
    from hub.utils.gguf import extract_quant_label

    head, sep, tail = value.rpartition(":")
    if not sep or not head or not tail:
        return None
    if "/" in tail or "\\" in tail:
        return None
    if len(tail) <= _MAX_QUANT_SUFFIX_LEN and _GGUF_KNOWN_QUANT_RE.fullmatch(
        _BPW_SUFFIX.sub("", tail)
    ):
        return head, tail
    # A .gguf with no quant token is labelled by its stem, lowercased in storage while the scanner keeps filename casing. Requiring exactly that label keeps an ordinary colon out.
    if not head.lower().endswith(".gguf"):
        return None
    filename = head.replace("\\", "/").rsplit("/", 1)[-1]
    return (head, tail) if tail.casefold() == extract_quant_label(filename).casefold() else None


def _fold_posix_path_variant(value: str) -> str:
    """A POSIX path id with only its quant suffix folded. The browser lowercases the variant but keeps the path casing, so a stored "/models/Foo:q4_k_m" has to be reachable from "/models/Foo:Q4_K_M" without also making "/models/Foo.gguf" reachable from "/models/foo.gguf"."""
    split = split_quant_suffix(value)
    if split is None:
        return value
    head, quant = split
    return f"{head}:{quant.casefold()}"


def get_model_overrides() -> dict[str, dict]:
    """Per-model launch configs keyed by model id (see normalize_model_override), from the acting account's studio.db."""
    raw = _cached_setting(MODEL_OVERRIDES_SETTING_KEY, None, current_account())
    if not isinstance(raw, dict):
        return {}
    # Rows saved before engine defaults were dropped read as those fields unset; a row holding nothing else counts as absent.
    cleaned = {}
    for key, entry in raw.items():
        if isinstance(entry, dict):
            entry = {k: v for k, v in entry.items() if _ENGINE_DEFAULTS.get(k, object()) != v}
            if not entry:
                continue
        cleaned[key] = entry
    return cleaned


def get_model_override(model_id: str) -> dict:
    """The launch override applied when auto-switch loads ``model_id`` (or empty). Falls back to a case-insensitive match when nothing matches exactly: repo ids and quants are case-insensitive in practice and the browser normalizes them to lowercase before storing, so an exact-only lookup misses entries written from that side. Exact still wins, and an ambiguous fallback matches nothing, so two POSIX paths differing only in case stay distinct."""
    key = resolve_model_override_key(model_id)
    if key is None:
        return {}
    override = get_model_overrides().get(key)
    return override if isinstance(override, dict) else {}


def _folded_override_matches(model_id: str, overrides: dict) -> list[str]:
    """Stored keys naming the same model as ``model_id``, by the folding rules. One rule, so a reader and a remover can never fold differently."""
    if not isinstance(model_id, str):
        return []
    # POSIX paths are case-sensitive, so folding two casings would replay another model's settings. Windows drive, UNC and WSL paths do fold, and so does the browser before storing, so not folding them here strands them.
    if _looks_like_filesystem_path(model_id):
        folded = _fold_case_insensitive_path(model_id)
        if folded is not None:

            def fold(key: str) -> Optional[str]:
                return _fold_case_insensitive_path(key)
        else:
            # POSIX: the path stays case-sensitive. The browser lowercases the quant, so "/models/Foo:q4_k_m" must be reachable from the scanner's "/models/Foo:Q4_K_M".
            folded = _fold_posix_path_variant(model_id)

            def fold(key: str) -> Optional[str]:
                if not _looks_like_filesystem_path(key):
                    return None
                return None if _fold_case_insensitive_path(key) else _fold_posix_path_variant(key)
    else:
        folded = model_id.casefold()

        def fold(key: str) -> Optional[str]:
            return None if _looks_like_filesystem_path(key) else key.casefold()

    return [
        key
        for key, value in overrides.items()
        if isinstance(key, str) and fold(key) == folded and isinstance(value, dict)
    ]


def override_lookup_candidates(
    load_id: str,
    alias_id: Optional[str] = None,
    variant: Optional[str] = None,
) -> list[str]:
    """The keys a load tries, in order, when looking for its stored override. Variant-qualified before bare, and the LOAD PATH before the advertised alias: the settings UI keys a local row by the path it loads from while the alias is a derived id, so reading the alias first lets an older entry shadow a fresh save. An early build keyed a loose ``.gguf`` by its filename label, which is why the ``<path>:LABEL`` spelling is tried too. Shared so the auto-switch loader and anything showing the user what a load will apply cannot drift apart."""
    file_variant = None
    if not variant and load_id.lower().endswith(".gguf"):
        from hub.utils.gguf import extract_quant_label
        file_variant = extract_quant_label(os.path.basename(load_id))
    ordered = [
        f"{load_id}:{variant}" if variant else None,
        f"{alias_id}:{variant}" if alias_id and variant else None,
        load_id,
        f"{load_id}:{file_variant}" if file_variant else None,
        alias_id,
    ]
    seen: list[str] = []
    for key in ordered:
        if key and key not in seen:
            seen.append(key)
    return seen


def resolve_override_for_load(
    load_id: str,
    alias_id: Optional[str] = None,
    variant: Optional[str] = None,
    *,
    folder_fallback: bool = True,
) -> tuple[Optional[str], dict]:
    """``(key, override)`` the load would apply, or ``(None, {})``. Resolution belongs here rather than in a client: the folding rules are Python's (casefold is not toLowerCase), and an ambiguous fold deliberately matches nothing. A managed account without its own row falls back to the owner's (same machine)."""
    candidates = override_lookup_candidates(load_id, alias_id, variant)
    for key in candidates:
        override = get_model_override(key)
        if override:
            return resolve_model_override_key(key) or key, override
    # Last, on a miss only (it reads the folder); owner-only, so managed accounts never read owner file rows.
    weights = folder_quant_fallback_key(load_id, variant) if folder_fallback else None
    if weights and weights not in candidates:
        override = get_model_override(weights)
        if override:
            return resolve_model_override_key(weights) or weights, override
    stale = other_revision_override_key(load_id, variant)
    if stale:
        return stale, get_model_overrides()[stale]
    if not is_owner_context():
        return run_as(
            OWNER, resolve_override_for_load, load_id, alias_id, variant, folder_fallback = False
        )
    return None, {}


def other_revision_override_key(load_id: str, variant: Optional[str]) -> Optional[str]:
    """The one stored row naming this cached quant under another spelling, such as an older snapshot path: a new revision must not drop the saved context and load at the native window."""
    if not variant:
        return None
    identity = _cached_repo_override_identity(f"{load_id}:{variant}")
    if identity is None:
        return None
    matches = [
        key
        for key, value in get_model_overrides().items()
        if isinstance(key, str)
        and isinstance(value, dict)
        and _cached_repo_override_identity(key) == identity
    ]
    return matches[0] if len(matches) == 1 else None


def folder_quant_fallback_key(load_id: str, variant: Optional[str]) -> Optional[str]:
    """The picked .gguf whose saved row a load of this folder's quant falls back to, for the owner."""
    if (
        not variant
        or not is_owner_context()
        or not _looks_like_filesystem_path(load_id)
        or not os.path.isdir(load_id)
    ):
        return None
    from utils.models.gguf_lora import resolve_gguf_lora
    from utils.models.model_config import _find_local_gguf_by_variant

    try:
        weights = _find_local_gguf_by_variant(load_id, variant)
        # A GGUF LoRA folder (manifest or an adapter stamped for this file) loads the adapter.
        if weights and resolve_gguf_lora(load_id, weights) is None:
            return weights
    except Exception:
        pass
    return None


def resolve_model_override_key(model_id: str) -> Optional[str]:
    """The stored key an override lookup for ``model_id`` would actually hit. Shared by read and remove so "what a load applies" and "what forgetting this model clears" can never disagree. None when two keys fold together, since guessing between them applies one model's settings to another."""
    overrides = get_model_overrides()
    if isinstance(overrides.get(model_id), dict):
        return model_id
    matches = _folded_override_matches(model_id, overrides)
    return matches[0] if len(matches) == 1 else None


def resolve_model_override_keys(model_id: str) -> list[str]:
    """Every stored key naming the same model, for a caller clearing all of them. A lookup stops at one key, but forgetting cannot: an install upgraded from a build whose setter stored the literal id can hold two spellings of one model, and clearing only the one named leaves the survivor as the sole fold match, so the next load applies the settings that were just forgotten. POSIX paths still stand alone, so two files never clear each other."""
    overrides = get_model_overrides()
    keys = [model_id] if isinstance(overrides.get(model_id), dict) else []
    keys.extend(key for key in _folded_override_matches(model_id, overrides) if key not in keys)
    return keys


def _cached_repo_override_identity(model_id: str) -> Optional[tuple[str, str]]:
    """``(repo id, quant)`` for a key naming one quant of an HF-cache repo, else None. The two spellings of such a repo fold together here: the repo id the picker keys a cached row by, and the ``models--org--name/snapshots/<rev>`` path the loader takes (which an older release keyed the same row by). The repo id is recovered from the path exactly as the scanner and the auto-switch index derive it, so the two sides cannot disagree about which model a key names. None for anything that names no quant (a bare entry backs every quant of the repo, so it is nobody's duplicate) and for any other local path (a ``./models`` folder or loose ``.gguf`` is keyed by its path and by nothing else)."""
    split = split_quant_suffix(model_id)
    if split is None:
        return None
    base, quant = split
    from core.inference.model_ids import hf_cache_repo_id

    repo = hf_cache_repo_id(base)
    if repo is None:
        if _looks_like_filesystem_path(base):
            return None
        repo = base
    return repo.strip().casefold(), quant.strip().casefold()


def is_cache_load_path_key(model_id: str) -> bool:
    """True when ``model_id`` spells a cached quant as the path a load actually opens. The two spellings of one cached repo are not interchangeable in a lookup: ``override_lookup_candidates`` tries the load path before the advertised repo id, so of a pair only the path row is ever read and the repo-id row sits dormant. A caller choosing between stored rows has to know which side it is holding, and ``cached_repo_alias_keys`` deliberately does not say, since it answers "the other spelling" in either direction. Lives here because the ordering rule is this module's and a second copy of it would drift."""
    from core.inference.model_ids import hf_cache_repo_id

    split = split_quant_suffix(model_id)
    base = split[0] if split else model_id
    return hf_cache_repo_id(base) is not None


def cached_repo_alias_keys(model_id: str) -> list[str]:
    """Stored keys that name the same cached quant as ``model_id`` under the other spelling. The auto-switch loader reads the concrete load path before the advertised repo id, so a snapshot-path entry left behind by an upgrade outranks the repo-id entry a Settings save writes and keeps applying the pre-migration launch config. One entry per model, as the casing folds already are: the writer clears what it supersedes. Excludes every spelling of ``model_id`` itself, which the caller writes or clears on its own."""
    identity = _cached_repo_override_identity(model_id)
    if identity is None:
        return []
    own = {key.strip().casefold() for key in resolve_model_override_keys(model_id)}
    own.add(model_id.strip().casefold())
    return [
        key
        for key, value in get_model_overrides().items()
        if isinstance(key, str)
        and isinstance(value, dict)
        and key.strip().casefold() not in own
        and _cached_repo_override_identity(key) == identity
    ]


def set_model_override(
    model_id: str,
    llama_extra_args: Optional[list[str]] = None,
    max_seq_length: Optional[int] = None,
    *,
    fill_absent_fields: bool = False,
    keep_empty_extra_args: bool = False,
    **config: Any,
) -> dict:
    """Upsert one model's launch config; a config with no usable fields removes it. The two legacy parameters stay positional for existing callers; every other per-model field is passed by keyword and normalized together. ``fill_absent_fields`` writes only what is missing: an entry already stored keeps every field it holds and gains only the ones it lacks. Returns the normalized entry either way; read the map back to see what is actually stored."""
    if not model_id or not model_id.strip():
        raise ValueError("model_id is required.")
    entry = normalize_model_override(
        {
            **config,
            "llama_extra_args": llama_extra_args,
            "max_seq_length": max_seq_length,
        },
        keep_empty_extra_args = keep_empty_extra_args,
    )

    from storage.studio_db import upsert_app_setting_map_entry

    upsert_app_setting_map_entry(
        MODEL_OVERRIDES_SETTING_KEY,
        model_id.strip(),
        entry or None,
        fill_absent_fields = fill_absent_fields,
        coupled_fields = (
            # The pin and its index space are one value: filling the qualifier onto ids this browser did not write relabels them.
            ("gpu_ids", "gpu_index_kind", "tensor_split"),
            ("mlx_kv_quant", "mlx_kv_bits"),
        ),
    )
    _invalidate(MODEL_OVERRIDES_SETTING_KEY, current_account())
    return entry


def rekey_local_model_overrides(
    source_path: str,
    destination_path: str,
    *,
    extra_sources: tuple[str, ...] = (),
    keep_source: bool = False,
) -> int:
    """Migrate stored auto-switch overrides from ``source_path`` (and descendants) to ``destination_path``."""
    from datetime import datetime, timezone
    import json
    from storage.studio_db import _json_loads, get_connection

    dst_raw = (destination_path or "").strip()
    if not dst_raw:
        return 0
    dst_base = dst_raw.replace("\\", "/").rstrip("/") if "\\" in dst_raw else dst_raw.rstrip("/")
    matchers = []
    seen_prefixes: set[tuple[bool, str]] = set()
    for raw in (source_path, *extra_sources):
        src_raw = (raw or "").strip()
        if not src_raw or not _looks_like_filesystem_path(src_raw):
            continue
        src_folded = _fold_case_insensitive_path(src_raw)
        if src_folded is not None:
            prefix = src_folded.rstrip("/")
            if not prefix or (True, prefix) in seen_prefixes:
                continue
            seen_prefixes.add((True, prefix))
            matchers.append((True, prefix))
        else:
            prefix = src_raw.rstrip("/")
            if not prefix or (False, prefix) in seen_prefixes:
                continue
            seen_prefixes.add((False, prefix))
            matchers.append((False, prefix))
    if not matchers:
        return 0

    def _remap_base(base: str) -> Optional[str]:
        base_trimmed = base.rstrip("/\\")
        if not base_trimmed:
            return None
        base_folded = _fold_case_insensitive_path(base_trimmed)
        for is_folded, src_prefix in matchers:
            if is_folded:
                if base_folded is None:
                    continue
                if base_folded == src_prefix:
                    return dst_base
                if base_folded.startswith(src_prefix + "/"):
                    slashed = base_trimmed.replace("\\", "/")
                    return dst_base + slashed[len(src_prefix) :]
            else:
                if not _looks_like_filesystem_path(base_trimmed) or base_folded is not None:
                    continue
                if base_trimmed == src_prefix:
                    return dst_base
                if base_trimmed.startswith(src_prefix + "/"):
                    return dst_base + base_trimmed[len(src_prefix) :]
        return None

    def _remap_key(key: str) -> Optional[str]:
        split = split_quant_suffix(key)
        if split is not None:
            head, quant = split
            remapped = _remap_base(head)
            return f"{remapped}:{quant}" if remapped is not None else None
        return _remap_base(key)

    conn = get_connection()
    moved = 0
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT value_json FROM app_settings WHERE key = ?",
            (MODEL_OVERRIDES_SETTING_KEY,),
        ).fetchone()
        current = _json_loads(row["value_json"], {}) if row else {}
        if not isinstance(current, dict) or not current:
            conn.rollback()
            return 0
        updated = dict(current)
        for old_key, value in list(current.items()):
            if not isinstance(old_key, str):
                continue
            new_key = _remap_key(old_key)
            if new_key is None or new_key == old_key:
                continue
            if new_key not in updated:
                updated[new_key] = value
                if not keep_source:
                    updated.pop(old_key, None)
                moved += 1
            elif not keep_source:
                updated.pop(old_key, None)
                moved += 1
        if moved == 0:
            conn.rollback()
            return 0
        now = datetime.now(timezone.utc).isoformat()
        conn.execute(
            """
            INSERT INTO app_settings (key, value_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value_json = excluded.value_json,
                updated_at = excluded.updated_at
            """,
            (MODEL_OVERRIDES_SETTING_KEY, json.dumps(updated), now),
        )
        conn.commit()
    finally:
        conn.close()
    _invalidate(MODEL_OVERRIDES_SETTING_KEY, current_account())
    return moved
