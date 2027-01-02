# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import math
import os
import re
import threading
import time
from typing import Any, Mapping, Optional

from picker.schemas import MAX_CHAT_TEMPLATE_BYTES
from core.inference.engine_specs import is_managed_engine
from utils.bool_settings import coerce_bool as _coerce_bool
from utils.reasoning_budget import validate_reasoning_budget_message
from utils.account_context import OWNER, AccountContext, current_account, is_owner_context, run_as

OPENAI_AUTO_SWITCH_SETTING_KEY = "openai_api_auto_switch_model"
OPENAI_AUTO_DOWNLOAD_SETTING_KEY = "openai_api_auto_download_model"
AUTO_UNLOAD_IDLE_SETTING_KEY = "openai_api_auto_unload_idle_seconds"
AUTO_UNLOAD_STANDALONE_SETTING_KEY = "openai_api_auto_unload_standalone"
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
    """Whether a media request may load its image or video model."""
    parsed = _coerce_bool(_cached_setting(MEDIA_AUTO_SWITCH_SETTING_KEY, None))
    return parsed if parsed is not None else DEFAULT_MEDIA_AUTO_SWITCH_ENABLED


def get_stored_openai_auto_download_enabled() -> bool:
    parsed = _coerce_bool(_cached_setting(OPENAI_AUTO_DOWNLOAD_SETTING_KEY, None))
    return parsed if parsed is not None else DEFAULT_OPENAI_AUTO_DOWNLOAD_ENABLED


def get_openai_auto_download_enabled() -> bool:
    return get_stored_openai_auto_download_enabled() and get_openai_auto_switch_enabled()


def _stored_idle_seconds() -> Optional[int]:
    return _coerce_int(_cached_setting(AUTO_UNLOAD_IDLE_SETTING_KEY, None))


def _stored_media_idle_seconds() -> Optional[int]:
    return _coerce_int(_cached_setting(MEDIA_AUTO_UNLOAD_IDLE_SETTING_KEY, None))


_env_floor_warned: set[str] = set()


def _env_ttl(var: str) -> Optional[int]:
    """Floored here: headless deploys see no validation error."""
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


def _idle_seconds_need_auto_switch() -> bool:
    """A TTL saved before the two settings were split keeps the old rule until re-saved."""
    return not _coerce_bool(_cached_setting(AUTO_UNLOAD_STANDALONE_SETTING_KEY, None))


def get_stored_auto_unload_idle_seconds() -> int:
    """Ignores the residency veto, so the UI can show a paused TTL."""
    stored = _stored_idle_seconds()
    if stored is not None:
        if _idle_seconds_need_auto_switch() and not get_openai_auto_switch_enabled():
            return 0
        return _apply_idle_floor(stored)
    env = _env_idle_seconds()
    return env if env is not None else DEFAULT_AUTO_UNLOAD_IDLE_SECONDS


def get_stored_media_auto_unload_idle_seconds() -> int:
    stored = _stored_media_idle_seconds()
    if stored is not None:
        return _apply_idle_floor(stored)
    env = _env_media_idle_seconds()
    return env if env is not None else DEFAULT_MEDIA_AUTO_UNLOAD_IDLE_SECONDS


def _residency_vetoes_unload() -> bool:
    try:
        from utils.model_memory_settings import get_keep_resident
        return bool(get_keep_resident())
    except Exception:
        return False


def get_auto_unload_idle_seconds() -> int:
    if _residency_vetoes_unload():
        return 0
    return get_stored_auto_unload_idle_seconds()


def get_media_auto_unload_idle_seconds() -> int:
    """Apart from the "Model auto-switch" TTL: upgrades must not evict image or video pipelines."""
    if _residency_vetoes_unload():
        return 0
    return get_stored_media_auto_unload_idle_seconds()


def idle_unload_is_configured() -> bool:
    """Ignores the residency veto; use when deciding to DISCARD saved state."""
    return get_stored_auto_unload_idle_seconds() > 0


def get_auto_unload_keep_kv() -> bool:
    parsed = _coerce_bool(_cached_setting(AUTO_UNLOAD_KEEP_KV_SETTING_KEY, None))
    return parsed if parsed is not None else DEFAULT_AUTO_UNLOAD_KEEP_KV


def get_auto_unload_api_only() -> bool:
    parsed = _coerce_bool(_cached_setting(AUTO_UNLOAD_API_ONLY_SETTING_KEY, None))
    return parsed if parsed is not None else DEFAULT_AUTO_UNLOAD_API_ONLY


def _parse_switch(value: Any, label: str) -> Optional[bool]:
    if value is None:
        return None
    parsed = _coerce_bool(value)
    if parsed is None:
        raise ValueError(f"{label} must be true or false.")
    return parsed


def _parse_idle(value: Any, label: str) -> Optional[int]:
    if value is None:
        return None
    seconds = _coerce_int(value)
    if seconds is None:
        raise ValueError(f"{label} idle seconds must be a non-negative integer.")
    if 0 < seconds < MIN_AUTO_UNLOAD_IDLE_SECONDS:
        raise ValueError(
            f"{label} idle seconds must be 0 (off) or at least {MIN_AUTO_UNLOAD_IDLE_SECONDS}."
        )
    return seconds


def set_openai_auto_switch(
    enabled: Any,
    idle_seconds: Any,
    keep_kv: Any = None,
    auto_download: Any = None,
    api_only: Any = None,
    media_idle_seconds: Any = None,
    media_auto_switch: Any = None,
) -> tuple[bool, int, bool, bool, bool, int, bool]:
    parsed = {
        OPENAI_AUTO_SWITCH_SETTING_KEY: _parse_switch(enabled, "OpenAI auto-switch"),
        AUTO_UNLOAD_IDLE_SETTING_KEY: _parse_idle(idle_seconds, "Auto-unload"),
        MEDIA_AUTO_UNLOAD_IDLE_SETTING_KEY: _parse_idle(media_idle_seconds, "Media auto-unload"),
        AUTO_UNLOAD_KEEP_KV_SETTING_KEY: _parse_switch(keep_kv, "Keep KV on idle unload"),
        OPENAI_AUTO_DOWNLOAD_SETTING_KEY: _parse_switch(
            auto_download, "Auto-download missing models"
        ),
        AUTO_UNLOAD_API_ONLY_SETTING_KEY: _parse_switch(api_only, "Auto-unload API-loaded only"),
        MEDIA_AUTO_SWITCH_SETTING_KEY: _parse_switch(media_auto_switch, "Media auto-switch"),
    }
    updates = {key: value for key, value in parsed.items() if value is not None}
    if AUTO_UNLOAD_IDLE_SETTING_KEY in updates:
        updates[AUTO_UNLOAD_STANDALONE_SETTING_KEY] = True
    from storage.studio_db import upsert_app_settings

    upsert_app_settings(updates)
    for key in updates:
        _invalidate(key)
    return tuple(
        updates[key] if key in updates else read_stored()
        for key, read_stored in (
            (OPENAI_AUTO_SWITCH_SETTING_KEY, get_openai_auto_switch_enabled),
            (AUTO_UNLOAD_IDLE_SETTING_KEY, get_stored_auto_unload_idle_seconds),
            (AUTO_UNLOAD_KEEP_KV_SETTING_KEY, get_auto_unload_keep_kv),
            (OPENAI_AUTO_DOWNLOAD_SETTING_KEY, get_stored_openai_auto_download_enabled),
            (AUTO_UNLOAD_API_ONLY_SETTING_KEY, get_auto_unload_api_only),
            (MEDIA_AUTO_UNLOAD_IDLE_SETTING_KEY, get_stored_media_auto_unload_idle_seconds),
            (MEDIA_AUTO_SWITCH_SETTING_KEY, get_media_auto_switch_enabled),
        )
    )


# Mirrors _valid_cache_types in core/inference/llama_cpp.py.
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
        # /load turns these into "off"; dropping them loses a saved disable.
        "none",
        "disable",
        "disabled",
    }
)
# Mirrors DRAFT_N_MAX_SPEC_TYPES in the UI.
DRAFT_N_MAX_SPEC_TYPES = frozenset(
    {"mtp", "mtp+ngram", "draft-mtp", "dspark", "draft-dspark", "dflash", "draft-dflash"}
    | MLX_ONLY_SPEC_TYPES
)
DRAFTER_MODEL_SPEC_TYPES = DRAFT_N_MAX_SPEC_TYPES | {"auto", "default"}
# Mirrors SEPARATE_DRAFT_MODEL_SPEC_TYPES in the UI.
SEPARATE_DRAFT_MODEL_SPEC_TYPES = frozenset({"dspark", "draft-dspark", "dflash", "draft-dflash"})
# Mirrors _LOAD_MODE_VALUES in llama_server_args.py; the default "auto" is deliberately not stored.
VALID_LOAD_MODES = frozenset({"none", "mmap", "mlock", "mmap+mlock", "dio"})
_ENGRAM_PRECISION_RE = re.compile(r"[A-Za-z0-9_]{1,32}")
# Mirrors CTX_CHECKPOINTS_MAX / CACHE_RAM_MAX_MIB in llama_server_args.py.
CTX_CHECKPOINTS_MAX = 256
CACHE_RAM_MIN_MIB = -1
CACHE_RAM_MAX_MIB = 1024 * 1024
VALID_GPU_MEMORY_MODES = frozenset({"auto", "manual"})
# Mirrors MLX_KV_QUANT_CHOICES in core/inference/mlx_inference.py.
VALID_MLX_KV_QUANT = frozenset({"8", "6", "5", "4", "3", "2", "tq-4", "tq-3.5", "tq-3", "tq-2"})

# Mirrors PARALLEL_MIN/MAX in llama_server_args.py.
PARALLEL_SLOTS_MIN = 1
PARALLEL_SLOTS_MAX = 64

# Mirrors BATCH_MIN/MAX in llama_server_args.py.
BATCH_SIZE_MIN = 1
BATCH_SIZE_MAX = 65536

MAX_SEQ_LENGTH_CEILING = 1048576
MAX_CHAT_TEMPLATE_OVERRIDE_BYTES = MAX_CHAT_TEMPLATE_BYTES
MAX_GPU_ID = 1024

# gpu_ids index space differs under Vulkan; mirrors GpuIndexKind in hooks/gpu-selection.ts.
VALID_GPU_INDEX_KINDS = frozenset({"physical", "vulkan", "cuda_device"})
LEGACY_GPU_INDEX_KIND = "physical"


def _mlx_kv_quant_of(entry: dict[str, Any]) -> Optional[str]:
    if "mlx_kv_quant" in entry:
        return _clean_str(entry["mlx_kv_quant"], VALID_MLX_KV_QUANT)
    bits = entry.get("mlx_kv_bits")
    # A hand-edited non-number drops the width, not the whole override.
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
    """Drops unusable fields; the caller must run validate_extra_args."""
    entry: dict[str, Any] = {}
    # No stored defaults: they would shadow a repo row and re-tick Remember.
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
        if speculative_type in DRAFT_N_MAX_SPEC_TYPES:
            spec_draft_n_max = _bounded_int(payload.get("spec_draft_n_max"), minimum = 1, maximum = 16)
            if spec_draft_n_max:
                entry["spec_draft_n_max"] = spec_draft_n_max
        spec_draft_model = payload.get("spec_draft_model")
        if speculative_type in DRAFTER_MODEL_SPEC_TYPES and isinstance(spec_draft_model, str):
            if 0 < len(spec_draft_model.strip()) <= 1024:
                entry["spec_draft_model"] = spec_draft_model.strip()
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

    engram_precision = payload.get("engram_precision")
    if isinstance(engram_precision, str) and _ENGRAM_PRECISION_RE.fullmatch(
        engram_precision.strip()
    ):
        entry["engram_precision"] = engram_precision.strip()

    # 0 and -1 are meaningful here, so test "is not None" rather than truth.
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
        # De-duplicate: a repeated id would 400 every later load.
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
            # The legacy default is not stored, so existing rows stay byte-identical.
            if index_kind and index_kind != LEGACY_GPU_INDEX_KIND:
                entry["gpu_index_kind"] = index_kind

    tensor_split = normalize_tensor_split(payload.get("tensor_split"), gpu_ids)
    if tensor_split is not None and entry.get("gpu_ids") == list(gpu_ids):
        entry["tensor_split"] = tensor_split

    return entry


def normalize_tensor_split(value: Any, gpu_ids: Any) -> Optional[list[float]]:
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
    kind = override.get("gpu_index_kind")
    return kind if kind in VALID_GPU_INDEX_KINDS else LEGACY_GPU_INDEX_KIND


def resolve_fit_max_seq_length(override: dict[str, Any], *, is_gguf: bool) -> Optional[int]:
    """Mirrors resolveFitMaxSeqLength in features/chat/presets/preset-policy.ts."""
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
    """Default safetensors loads must not inherit a remembered GPU pin."""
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

    # A GGUF load treats an MLX-only mode as no stored mode, keeping its launch flags.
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

    # MLX also uses these: as prefill step, batched-prefill cap and prompt cache size.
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
        # A stored flag would override its field (llama.cpp: last wins).
        kwargs["llama_extra_args"] = strip_args_shadowed_by(kwargs["llama_extra_args"], kwargs)
    return kwargs


def strip_args_shadowed_by(args, fields: dict[str, Any], **extra_strips) -> list[str]:
    from core.inference.llama_server_args import (
        matches_explicit_ctx_override,
        strip_shadowing_flags,
    )

    # A matching -c/--ctx-size is the user's opt-in past the safe threshold and survives.
    matching_explicit_ctx = matches_explicit_ctx_override(args, fields.get("max_seq_length"))
    return strip_shadowing_flags(
        args,
        # Strip only what these fields supply; a flag with no first-class field must pass through.
        strip_context = "max_seq_length" in fields and not matching_explicit_ctx,
        strip_cache = "cache_type_kv" in fields,
        strip_spec = "speculative_type" in fields or "spec_draft_n_max" in fields,
        strip_template = "chat_template_override" in fields,
        strip_reasoning_budget = "reasoning_budget" in fields,
        strip_reasoning_budget_message = "reasoning_budget_message" in fields,
        # tensor_parallel is sent only when on; off keeps a row/none/layer split mode.
        strip_split_mode = bool(fields.get("tensor_parallel")),
        strip_batch = "n_batch" in fields,
        strip_ubatch = "n_ubatch" in fields,
        strip_ctx_checkpoints = "ctx_checkpoints" in fields,
        strip_cache_ram = "cache_ram" in fields,
        strip_spec_draft_cache = "spec_draft_cache_type" in fields,
        **extra_strips,
    )


def _looks_like_filesystem_path(model_id: str) -> bool:
    if model_id.startswith(("/", "\\")):
        return True
    return len(model_id) >= 3 and model_id[1] == ":" and model_id[2] in ("\\", "/")


# Case-insensitive path shapes; keep in step with features/hub/lib/model-identity.ts.
_WINDOWS_DRIVE_PATH = re.compile(r"^[A-Za-z]:[\\/]")
_WSL_DRIVE_PATH = re.compile(r"^/mnt/[A-Za-z](?:/|$)")


def _fold_case_insensitive_path(model_id: str) -> Optional[str]:
    """None when case-sensitive: folding POSIX paths would replay another model's context and GPU pin."""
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
    """The suffix must be a real quant label: a colon may be part of a POSIX filename."""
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
    """Fold only the quant: the browser lowercases it, but POSIX path casing must be kept."""
    split = split_quant_suffix(value)
    if split is None:
        return value
    head, quant = split
    return f"{head}:{quant.casefold()}"


def get_model_overrides() -> dict[str, dict]:
    raw = _cached_setting(MODEL_OVERRIDES_SETTING_KEY, None, current_account())
    if not isinstance(raw, dict):
        return {}
    # Stored engine defaults read as unset; a row holding nothing else counts as absent.
    cleaned = {}
    for key, entry in raw.items():
        if isinstance(entry, dict):
            entry = {k: v for k, v in entry.items() if _ENGINE_DEFAULTS.get(k, object()) != v}
            if not entry:
                continue
        cleaned[key] = entry
    return cleaned


def get_model_override(model_id: str) -> dict:
    key = resolve_model_override_key(model_id)
    if key is None:
        return {}
    override = get_model_overrides().get(key)
    return override if isinstance(override, dict) else {}


def _folded_override_matches(model_id: str, overrides: dict) -> list[str]:
    """Shared by reader and remover so they never fold differently."""
    if not isinstance(model_id, str):
        return []
    if _looks_like_filesystem_path(model_id):
        folded = _fold_case_insensitive_path(model_id)
        if folded is not None:

            def fold(key: str) -> Optional[str]:
                return _fold_case_insensitive_path(key)
        else:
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
    """Order matters: variant before bare, load path before alias, else an older entry can shadow a fresh save."""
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
    """A managed account without its own row uses the owner's; ambiguous folds match nothing."""
    candidates = override_lookup_candidates(load_id, alias_id, variant)
    for key in candidates:
        override = get_model_override(key)
        if override:
            return resolve_model_override_key(key) or key, override
    # Miss only (reads the folder); owner-only, so managed accounts skip owner file rows.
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
    """A new snapshot revision must not drop the saved context and load at the native window."""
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
        # A GGUF LoRA folder loads the adapter, so it gets no weights fallback.
        if weights and resolve_gguf_lora(load_id, weights) is None:
            return weights
    except Exception:
        pass
    return None


def resolve_model_override_key(model_id: str) -> Optional[str]:
    """None if two keys fold together, so settings never cross models."""
    overrides = get_model_overrides()
    if isinstance(overrides.get(model_id), dict):
        return model_id
    matches = _folded_override_matches(model_id, overrides)
    return matches[0] if len(matches) == 1 else None


def resolve_model_override_keys(model_id: str) -> list[str]:
    """Clearing must hit every spelling, or a survivor re-applies the forgotten settings."""
    overrides = get_model_overrides()
    keys = [model_id] if isinstance(overrides.get(model_id), dict) else []
    keys.extend(key for key in _folded_override_matches(model_id, overrides) if key not in keys)
    return keys


def _cached_repo_override_identity(model_id: str) -> Optional[tuple[str, str]]:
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
    """Lookup tries the load path first, leaving the repo-id row dormant."""
    from core.inference.model_ids import hf_cache_repo_id

    split = split_quant_suffix(model_id)
    base = split[0] if split else model_id
    return hf_cache_repo_id(base) is not None


def cached_repo_alias_keys(model_id: str) -> list[str]:
    """A leftover snapshot-path row outranks the repo-id row that a Settings save writes."""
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
            # The pin and its index space are one value; filling only the qualifier relabels the ids.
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
