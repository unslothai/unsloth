# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import contextvars
import copy
import glob
import functools
import json
import os
import posixpath
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

from loggers import get_logger
from utils.checkpoint_config import read_checkpoint_config

logger = get_logger(__name__)

__all__ = [
    "MLX_FIT_MIN_CONTEXT",
    "MLX_KV_BLOCK",
    "MLX_PREFILL_CHUNK",
    "MlxMemoryBreakdown",
    "MlxTurboQuant",
    "mlx_fit_context",
    "mlx_fit_outcome",
    "mlx_memory_breakdown",
    "mlx_offload_plan",
    "mlx_shard_files",
    "mlx_weight_bytes",
]

MLX_KV_BLOCK = 256

_PROBE_SHORT = 8
_PROBE_LONG = 40
# Above mlx-vlm's decode block (8 tokens), inside which some targets evaluate their forward.
_DRAFTER_PROBE = (16, 48)

MLX_PREFILL_CHUNK = 2048

MLX_FIT_MIN_CONTEXT = 4096
_KV_GROUP_SIZE = 64

_ATTENTION_LIVE = 3.5
_COMPUTE_BASE_BYTES = int(0.64 * 1024**3)

_RECURRENT_DTYPE_SIZE = 4

# Score copies an unfused call holds, measured on Metal.
_SCORE_LIVE = 1.13
# A TurboQuant prefill holds the cache dequantized to float32 plus a cast to the query dtype.
_TURBOQUANT_DEQUANT_BYTES = 10

_WIDTH_NAMES = {"float64": "f64", "float32": "f32", "bfloat16": "bf16", "float16": "f16"}

_CACHE_BOUND_ATTRS = ("max_size", "chunk_size")

_MAX_SAFETENSORS_HEADER = 100_000_000


@dataclass(frozen = True)
class MlxTurboQuant:
    bits: float


@dataclass
class MlxMemoryBreakdown:
    weights_bytes: int
    kv_bytes: int
    compute_bytes: int
    total_bytes: int
    gpu_bytes: int
    n_ctx: int
    layer_count: Optional[int] = None
    cache_type_kv: Optional[str] = None
    kv_estimable: bool = True
    kv_on_gpu: bool = True
    n_parallel: int = 1
    gpu_layers: Optional[int] = None
    # Fractions of the PLE tables / routed experts read from disk; None for none.
    ple_offload: Optional[float] = None
    expert_offload: Optional[float] = None
    offloadable: tuple = ()


def _snapshot_config(model_dir: str) -> Optional[dict]:
    try:
        config = read_checkpoint_config(model_dir)
    except Exception as exc:
        logger.debug("MLX estimate could not read the config of %s: %s", model_dir, exc)
        return None
    return None if config is None else _as_the_loader_reads_it(config)


def _as_the_loader_reads_it(config: dict) -> dict:
    import contextlib
    import io

    try:
        from unsloth_zoo.mlx.loader import _mlx_vlm_config_override_data
    except Exception:
        return config
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            patched = _mlx_vlm_config_override_data(config)
    except Exception:
        return config
    return patched if isinstance(patched, dict) else config


def _escapes_snapshot(shard: str) -> bool:
    # Lexical, not realpath: hub snapshot files are symlinks into ../../blobs by design.
    norm = posixpath.normpath(shard.replace("\\", "/"))
    return norm.startswith("/") or norm.split("/")[0] == ".." or norm[1:2] == ":"


def _indexed_shards(model_dir: str) -> list:
    index = os.path.join(model_dir, "model.safetensors.index.json")
    if not os.path.isfile(index):
        return []
    try:
        with open(index, encoding = "utf-8") as handle:
            weight_map = json.load(handle).get("weight_map", {})
    except (ValueError, OSError):
        return []
    if not isinstance(weight_map, dict):
        raise ValueError("model.safetensors.index.json has no weight map")
    if any(not isinstance(shard, str) for shard in weight_map.values()):
        raise ValueError("model.safetensors.index.json names a non-string shard")
    if any(_escapes_snapshot(shard) for shard in weight_map.values()):
        raise ValueError("model.safetensors.index.json names a shard outside the snapshot")
    named = sorted(set(weight_map.values()))
    return [
        os.path.join(model_dir, shard)
        for shard in named
        if os.path.isfile(os.path.join(model_dir, shard))
    ]


def mlx_shard_files(
    model_dir: str,
    config: Optional[dict] = None,
    *,
    vision: Optional[bool] = None,
) -> list:
    names = [
        (os.path.basename(path), path)
        for path in glob.glob(os.path.join(model_dir, "*.safetensors"))
    ]
    if vision is None:
        if config is None:
            return [path for _, path in names]
        vision = _builds_on_mlx_vlm(config)
    if vision:
        return _indexed_shards(model_dir) or [
            path for name, path in names if name != "consolidated.safetensors"
        ]
    return [path for name, path in names if name.startswith("model")]


def _shard_bytes(model_dir: str, config: Optional[dict] = None) -> int:
    total = 0
    for shard in mlx_shard_files(model_dir, config):
        try:
            total += os.path.getsize(os.path.realpath(shard))
        except OSError:
            continue
    return total


_SAFETENSORS_DTYPES = {
    "F64": "float32",
    "F32": "float32",
    "F16": "float16",
    "BF16": "bfloat16",
    "I64": "int64",
    "I32": "int32",
    "I16": "int16",
    "I8": "int8",
    "U64": "uint64",
    "U32": "uint32",
    "U16": "uint16",
    "U8": "uint8",
    "BOOL": "bool_",
}


def _checkpoint_tensors(model_dir: str, config: Optional[dict], dtype):
    import mlx.core as mx

    tensors = {}
    for shard in mlx_shard_files(model_dir, config):
        for name, meta in _safetensors_header(shard).items():
            if name == "__metadata__":
                continue
            stored = getattr(mx, _SAFETENSORS_DTYPES.get(meta["dtype"], "float32"))
            if dtype is not None and stored in (mx.float32, mx.float16, mx.bfloat16):
                stored = dtype
            tensors[name] = mx.zeros(tuple(meta["shape"]), dtype = stored)
    return tensors


def _resident_bytes(model_dir: str, config: dict, quantize: bool) -> int:
    import contextlib
    import inspect
    import io

    from mlx.utils import tree_flatten
    from unsloth_zoo.mlx.loader import (
        _apply_mlx_quantization,
        _resolve_mlx_quantization_spec,
    )

    # An older unsloth_zoo keeps embeddings full width.
    embeddings = (
        {"quantize_embeddings": True}
        if "quantize_embeddings" in inspect.signature(_resolve_mlx_quantization_spec).parameters
        else {}
    )

    spec = (
        None
        if not quantize
        else _resolve_mlx_quantization_spec(
            load_in_4bit = True,
            load_in_8bit = False,
            load_in_16bit = False,
            load_in_fp8 = False,
            load_in_mxfp4 = False,
            load_in_nvfp4 = False,
            full_finetuning = False,
            q_bits = None,
            q_group_size = None,
            q_mode = None,
            mlx_quantization_config = None,
            quantization_config = None,
            quant_predicate = None,
            quantize_modules = None,
            force_requantize = False,
            **embeddings,
        )
    )
    if quantize and not spec.enabled:
        raise ValueError("the loader would quantize nothing")

    dtype = _runtime_dtype()
    model = _whole_model(config, dtype)
    tensors = _checkpoint_tensors(model_dir, config, dtype)
    if not tensors:
        raise ValueError("this checkpoint ships no tensors")
    if hasattr(model, "sanitize"):
        tensors = model.sanitize(tensors)
    model.load_weights(list(tensors.items()), strict = False)
    orphaned = [name for name, _ in tree_flatten(model.parameters()) if name not in tensors]
    if orphaned:
        raise ValueError(
            f"{len(orphaned)} parameters this checkpoint does not supply, "
            f"beginning {orphaned[0]}"
        )
    _unread_vision(model)
    if quantize:
        with contextlib.redirect_stdout(io.StringIO()):
            model, _ = _apply_mlx_quantization(
                model,
                config,
                spec,
                is_vlm = _builds_on_mlx_vlm(config),
            )
    return sum(
        value.nbytes
        for name, value in tree_flatten(model.parameters())
        if hasattr(value, "nbytes") and not _mapped(name, config, quantize)
    )


def mlx_weight_bytes(
    model_dir: str,
    config: Optional[dict] = None,
    load_in_4bit: bool = False,
) -> int:
    shards = _shard_bytes(model_dir, config)
    if not config:
        return shards
    if config.get("quantization") or config.get("quantization_config"):
        return shards - _mapped_bytes(model_dir, config) - _unread_vision_bytes(model_dir, config)
    try:
        return _resident_bytes(model_dir, config, quantize = load_in_4bit)
    except Exception as exc:
        logger.debug("MLX estimate priced %s as stored: %s", model_dir, exc)
        return shards - _mapped_bytes(model_dir, config, load_in_4bit)


def _mapped(
    name: str,
    config: dict,
    quantize: bool = False,
) -> bool:
    """DeepSeek V4.1 Engram table is read row by row from the checkpoint unless quantized."""
    return not quantize and _maps_engram(config) and ".engram.embed." in name


def _maps_engram(config: dict) -> bool:
    # mlx-vlm offloads Engram for every deepseek_v41 load, whatever the config says.
    return "deepseek_v41" in (
        config.get("model_type"),
        (config.get("text_config") or {}).get("model_type"),
    )


def _mapped_bytes(
    model_dir: str,
    config: dict,
    quantize: bool = False,
) -> int:
    if quantize or not _maps_engram(config):
        return 0
    total = 0
    for shard in mlx_shard_files(model_dir, config):
        for name, meta in _safetensors_header(shard).items():
            if name != "__metadata__" and _mapped(name, config):
                start, end = meta["data_offsets"]
                total += end - start
    return total


def _safetensors_header(shard: str) -> dict:
    with open(shard, "rb") as handle:
        length = int.from_bytes(handle.read(8), "little")
        limit = min(_MAX_SAFETENSORS_HEADER, os.fstat(handle.fileno()).st_size - 8)
        if not 0 < length <= limit:
            raise ValueError(f"{shard} declares a {length}-byte safetensors header")
        return json.loads(handle.read(length))


def mlx_saved_16bit_dtype(model_dir: str, *, vision: bool) -> Optional[str]:
    try:
        config = read_checkpoint_config(model_dir)
        text_config = config.get("text_config") or {}
        if any(
            section.get(key)
            for section in (config, text_config)
            for key in ("quantization", "quantization_config")
        ):
            return None
        dtypes = {
            meta["dtype"]
            for shard in mlx_shard_files(model_dir, vision = vision)
            for name, meta in _safetensors_header(shard).items()
            if name != "__metadata__"
        }
    except (OSError, ValueError, AttributeError, KeyError, TypeError):
        return None
    # Loader recasts stray fp32 (norms, SSM state), so ignore them.
    dtypes = dtypes & {"F16", "BF16"} if dtypes & {"F16", "BF16"} else dtypes
    if len(dtypes) == 1:
        (dtype,) = dtypes
        if dtype in ("F16", "BF16"):
            return _SAFETENSORS_DTYPES[dtype]
    return None


def _runtime_dtype():
    import mlx.core as mx
    chip = mx.device_info().get("device_name", "") or ""
    return mx.float16 if chip.startswith(("Apple M1", "Apple M2")) else mx.bfloat16


def _generation_settings(config: dict) -> tuple:
    """Returns (prefill chunk, kv group size)."""
    try:
        from core.inference.mlx_inference import MLX_KV_GROUP_SIZE, mlx_prefill_chunk
    except Exception as exc:
        logger.debug("MLX estimate cannot reach the loader's generation settings: %s", exc)
        return MLX_PREFILL_CHUNK, _KV_GROUP_SIZE
    vision = _loads_as_vision(config)
    if vision and _routes_to_diffusion(config):
        raise ValueError("mlx-vlm would divert this to a diffusion generator")
    return (
        mlx_prefill_chunk(vision = vision, config = config if vision else None),
        MLX_KV_GROUP_SIZE,
    )


# Overrides the config's route: a speculative text load goes through mlx-vlm.
_ROUTE_VISION: contextvars.ContextVar = contextvars.ContextVar("mlx_route_vision", default = None)


def _loads_as_vision(config: dict) -> bool:
    forced = _ROUTE_VISION.get()
    if forced is not None:
        return forced
    from types import SimpleNamespace

    try:
        from utils.models.model_config import _is_vlm
    except Exception:
        return any(
            key in config
            for key in ("vision_config", "img_processor", "image_token_index", "projector_config")
        )
    return bool(_is_vlm(SimpleNamespace(**config)))


@contextlib.contextmanager
def _on_route(vision: Optional[bool]):
    token = _ROUTE_VISION.set(vision)
    try:
        yield
    finally:
        _ROUTE_VISION.reset(token)


# Set where the load passes unsloth_zoo's drop_vision_weights.
_DROPS_VISION: contextvars.ContextVar = contextvars.ContextVar("mlx_drops_vision", default = False)


@contextlib.contextmanager
def mlx_dropping_vision(config, disable_vision: bool):
    """Price loads inside with vision weights unread when Vision is off; audio-input models still keep them."""
    from utils.audio_tokens import is_audio_input_type

    drops = (
        disable_vision
        and getattr(config, "is_vision", False)
        and not getattr(config, "is_lora", False)
        and not is_audio_input_type(getattr(config, "audio_type", None))
    )
    token = _DROPS_VISION.set(bool(drops))
    try:
        yield
    finally:
        _DROPS_VISION.reset(token)


# Requested prompt cache in MiB; None leaves the default share of memory.
_PROMPT_CACHE_MIB: contextvars.ContextVar = contextvars.ContextVar(
    "mlx_prompt_cache_mib", default = None
)


@contextlib.contextmanager
def mlx_prompt_cache_chosen(mib: Optional[int]):
    token = _PROMPT_CACHE_MIB.set(mib if mib is not None and mib >= 0 else None)
    try:
        yield
    finally:
        _PROMPT_CACHE_MIB.reset(token)


def _unread_vision(model) -> set:
    """Detach and name the modules a vision-dropping load never reads; none on an older unsloth_zoo."""
    if not _DROPS_VISION.get():
        return set()
    try:
        from unsloth_zoo.mlx.loader import _detach_vision_modules
    except ImportError:
        return set()
    return set(_detach_vision_modules(model))


def _unread_vision_bytes(model_dir: str, config: dict) -> int:
    if not (_DROPS_VISION.get() and _builds_on_mlx_vlm(config)):
        return 0
    try:
        model = _whole_model(config, _runtime_dtype())
        tensors = _checkpoint_tensors(model_dir, config, None)
        # Before detaching: a sanitize that drops vision tensors when the model has no tower would hide them.
        if hasattr(model, "sanitize"):
            tensors = model.sanitize(tensors)
        unread = _unread_vision(model)
        if not unread:
            return 0
    except Exception as exc:
        logger.debug("MLX estimate keeps the vision weights of %s: %s", model_dir, exc)
        return 0
    return sum(value.nbytes for name, value in tensors.items() if name.split(".", 1)[0] in unread)


def _builds_on_mlx_vlm(config: dict) -> bool:
    """True on a vision route, or for a text model mlx-lm cannot build, which is still served as text."""
    from core.inference.mlx_model_support import install_mlx_model_aliases

    install_mlx_model_aliases()
    if _loads_as_vision(config):
        return True
    try:
        from unsloth_zoo.mlx.loader import _mlx_vlm_only_text_model
        if _mlx_vlm_only_text_model(config, config.get("model_type") or ""):
            return True
    except Exception:
        pass
    # mlx-lm without qwen4_exp cannot build Qwen4 MoE, so its text load also runs on mlx-vlm.
    try:
        from core.inference.mlx_model_support import _lm_builds
        from core.inference.mlx_qwen4_moe import QWEN4_MOE_MODEL_TYPES

        if config.get("model_type") not in QWEN4_MOE_MODEL_TYPES or _lm_builds(config):
            return False
        from mlx_vlm.utils import get_model_and_args

        get_model_and_args(config = dict(config))
        return True
    except Exception:
        return False


def _routes_to_diffusion(config: dict) -> bool:
    try:
        from mlx_vlm.generate.diffusion import is_diffusion_model
        from mlx_vlm.utils import get_model_and_args
    except ImportError:
        return False
    arch = get_model_and_args(config)[0]
    loader_config = _loader_config(arch, config)
    if (
        getattr(loader_config, "canvas_length", None) is None
        and getattr(loader_config, "mask_token_id", None) is None
    ):
        return False
    return bool(is_diffusion_model(arch.Model(loader_config), {}))


def _declines_to_chunk(model_class, model) -> bool:
    if getattr(model_class, "no_chunked_prefill", False) or getattr(
        model, "no_chunked_prefill", False
    ):
        return True
    if _DROPS_VISION.get():
        return False
    # mlx-vlm >= 0.8.5 Gemma 3 prefills image prompts whole.
    for host in (model, getattr(model, "language_model", None)):
        policy = getattr(host, "chunked_prefill_policy", None)
        try:
            if callable(policy) and policy(prefill_kwargs = {"has_image_tokens": True}) is False:
                return True
        except Exception:
            continue
    return False


def _tower_needs_parent(arch) -> bool:
    import inspect

    tower = getattr(arch, "LanguageModel", None)
    if tower is None or tower.__init__ is object.__init__:
        return True
    try:
        parameters = inspect.signature(tower.__init__).parameters
    except (TypeError, ValueError):
        return False
    required = [
        name
        for name, value in parameters.items()
        if name != "self"
        and value.default is inspect.Parameter.empty
        and value.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    return len(required) > 1


def _loader_config(arch, config: dict):
    """from_dict leaves nested sub-configs as dicts, so resolve them as the loader does."""
    from mlx_vlm.utils import update_module_configs

    config = dict(config)
    config.setdefault("text_config", config.pop("llm_config", {}))
    config.setdefault("vision_config", {})
    config.setdefault("audio_config", {})

    model_config = arch.ModelConfig.from_dict(config)
    model_config = update_module_configs(
        model_config,
        arch,
        config,
        ["text", "vision", "perceiver", "projector", "audio"],
    )
    return model_config


def _whole_model(config: dict, dtype):
    if config.get("model_file"):
        raise ValueError("this checkpoint carries its own model module")
    if _builds_on_mlx_vlm(config):
        from mlx_vlm.utils import get_model_and_args

        _install_oq_renames(config)
        arch = get_model_and_args(config)[0]
        model = arch.Model(_loader_config(arch, config))
    else:
        from mlx_lm.utils import _get_classes
        model_class, args_class = _get_classes(config)
        model = model_class(args_class.from_dict(config))
    model.set_dtype(dtype)
    model.eval()
    return _weightless(model)


@functools.cache
def _weightless_class(base: type) -> type:
    return type(f"_Weightless{base.__name__}", (base,), {})


def _weightless(model):
    """Broadcast stand-in weights, so a forward that evaluates anyway does not materialize a full checkpoint."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten, tree_unflatten

    for _, module in model.named_modules():
        if type(module) is nn.Embedding:
            module.__class__ = _weightless_class(nn.Embedding)
    shared = {}

    def stand_in(shape, dtype):
        # Not constant, so a first-use check comparing two kernels on it is not trivially equal.
        block = tuple(shape[-2:] if len(shape) > 2 else shape[-1:])
        if (block, dtype) not in shared:
            size = 1
            for width in block:
                size *= width
            shared[(block, dtype)] = ((mx.arange(size) % 7 - 3) * 0.01).astype(dtype).reshape(block)
        return mx.broadcast_to(shared[(block, dtype)], shape)

    stand_ins = [
        (name, stand_in(value.shape, value.dtype))
        for name, value in tree_flatten(model.parameters())
        if isinstance(value, mx.array)
        and value.ndim >= 2
        and mx.issubdtype(value.dtype, mx.floating)
    ]
    if stand_ins:
        model.update(tree_unflatten(stand_ins))
    return model


def _probe_models(config: dict, dtype):
    if not config.get("model_type"):
        raise ValueError("config.json declares no model_type")
    if config.get("model_file"):
        raise ValueError("this checkpoint carries its own model module")

    def prepared(build):
        def _build():
            model = build()
            model.set_dtype(dtype)
            model.eval()
            return _weightless(model)

        return _build

    if not _builds_on_mlx_vlm(config):
        from mlx_lm.models.cache import make_prompt_cache
        from mlx_lm.utils import _get_classes

        try:
            model_class, args_class = _get_classes(config)
        except Exception as exc:
            raise ValueError(f"mlx-lm cannot resolve this architecture: {exc}")
        yield (
            prepared(lambda: model_class(args_class.from_dict(config))),
            make_prompt_cache,
            model_class,
        )
        return

    from mlx_vlm.models.cache import make_prompt_cache
    from mlx_vlm.utils import get_model_and_args

    try:
        arch = get_model_and_args(config)[0]
    except Exception as exc:
        raise ValueError(f"mlx-vlm cannot resolve this architecture: {exc}")

    if not _tower_needs_parent(arch):

        def _tower():
            text_config = getattr(_loader_config(arch, config), "text_config", None)
            if text_config is None:
                raise ValueError("this architecture declares no text config")
            return arch.LanguageModel(text_config)

        yield prepared(_tower), make_prompt_cache, getattr(arch, "Model", None)

    def _whole_tower():
        whole = arch.Model(_loader_config(arch, config))
        return getattr(whole, "language_model", whole)

    yield prepared(_whole_tower), make_prompt_cache, getattr(arch, "Model", None)


def _turboquant_like_runtime(cache, bits: float):
    from mlx_vlm.generate.common import maybe_quantize_kv_cache
    from mlx_vlm.turboquant import TurboQuantKVCache

    # mlx-vlm converts in place, and the probe still reads the full-width cache.
    converted = [copy.copy(entry) for entry in cache]
    maybe_quantize_kv_cache(converted, 0, _KV_GROUP_SIZE, bits, kv_quant_scheme = "turboquant")
    return [
        new if any(isinstance(leaf, TurboQuantKVCache) for leaf in _sub_caches(new)) else old
        for new, old in zip(converted, cache)
    ]


def _quantize_like_runtime(cache, kv_bits):
    if not kv_bits:
        return None
    if isinstance(kv_bits, MlxTurboQuant):
        try:
            converted = _turboquant_like_runtime(cache, kv_bits.bits)
        except Exception:
            return None
        return converted if any(new is not old for new, old in zip(converted, cache)) else None
    from core.inference.mlx_inference import _quantize_kv_entries

    try:
        converted = _quantize_kv_entries(list(cache), kv_bits)
    except Exception:
        return None
    return converted if any(new is not old for new, old in zip(converted, cache)) else None


def _sub_caches(entry):
    inner = getattr(entry, "caches", None)
    if not isinstance(inner, (list, tuple)):
        return (entry,)
    return tuple(sub for cache in inner for sub in _sub_caches(cache))


def _block(entry) -> int:
    """Allocation granularity of the storage behind entry, in tokens."""
    step = getattr(entry, "step", None)
    return step if isinstance(step, int) and step > 0 else 1


def _bound_spec(entry):
    for name in _CACHE_BOUND_ATTRS:
        value = getattr(entry, name, None)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return type(entry), name, value
    return None


def _entry_bytes(entry) -> int:
    import mlx.core as mx

    # mlx-lm 0.32's KV `state` is the whole preallocated buffer; `keys_and_values` is the held part.
    held = getattr(entry, "keys_and_values", None)
    state = held() if callable(held) and getattr(entry, "keys", None) is not None else entry.state

    def nbytes(item) -> int:
        if isinstance(item, mx.array):
            return item.size * item.dtype.size
        return sum(nbytes(sub) for sub in item) if isinstance(item, (list, tuple)) else 0

    return nbytes(state)


def _width_name(dtype) -> str:
    name = str(dtype).rsplit(".", 1)[-1]
    return _WIDTH_NAMES.get(name, name)


def _cache_width_name(
    plan, kv_bits, converted: bool, full_width: str, n_ctx: int, prefill_chunk: int
) -> str:
    charged: dict = {}
    for slot in plan:
        if slot["slope"] <= 0:
            continue
        quantized = converted and slot["converts"]
        name = full_width
        if quantized:
            turboquant = isinstance(kv_bits, MlxTurboQuant)
            name = f"TurboQuant {kv_bits.bits:g}-bit" if turboquant else f"{kv_bits}-bit"
        const, slope = ("quant_const", "quant_slope") if quantized else ("const", "slope")
        charged[name] = (
            charged.get(name, 0.0)
            + slot[const]
            + slot[slope] * _held_tokens(slot, n_ctx, prefill_chunk, True)
        )
    if not charged:
        return full_width
    return "/".join(sorted(charged, key = lambda name: charged[name], reverse = True))


def _conv_width(entry) -> int:
    import mlx.core as mx

    state = entry.state
    if not isinstance(state, (list, tuple)):
        return 0
    # mlx-lm 0.32's ArraysCache state is (arrays, left_padding, lengths).
    items = [
        sub for item in state for sub in (item if isinstance(item, (list, tuple)) else (item,))
    ]
    return sum(
        int(item.shape[-1]) for item in items if isinstance(item, mx.array) and item.ndim == 3
    )


def _tower_layers(model) -> Optional[int]:
    seen = model
    for _ in range(3):
        layers = getattr(seen, "layers", None)
        if isinstance(layers, list) and layers:
            return len(layers)
        seen = getattr(seen, "model", None) or getattr(seen, "language_model", None)
        if seen is None:
            return None
    return None


def _tower_widths(model):
    """Widths in _config_widths' order as the tower was built, or zeros."""
    node, depth = model, 0
    while node is not None and depth < 3:
        for name in ("args", "config"):
            resolved = getattr(node, name, None)
            hidden = (
                0 if resolved is None else _config_width(getattr(resolved, "hidden_size", None))
            )
            if hidden > 0:
                heads = _config_width(getattr(resolved, "num_attention_heads", None))
                return (
                    hidden,
                    _config_width(getattr(resolved, "intermediate_size", None))
                    or _config_width(getattr(resolved, "moe_intermediate_size", None)),
                    heads,
                    _config_width(getattr(resolved, "num_key_value_heads", None)) or heads,
                    _config_width(getattr(resolved, "head_dim", None))
                    or (hidden // heads if heads else 0),
                    _config_width(getattr(resolved, "v_head_dim", None)),
                )
        node = getattr(node, "model", None) or getattr(node, "language_model", None)
        depth += 1
    return (0,) * len(_config_widths({}))


def _config_widths(config: dict):
    text = config.get("text_config") or config
    hidden = _config_width(text.get("hidden_size"))
    heads = _config_width(text.get("num_attention_heads"))
    return (
        hidden,
        _config_width(text.get("intermediate_size"))
        or _config_width(text.get("moe_intermediate_size")),
        heads,
        _config_width(text.get("num_key_value_heads")) or heads,
        _config_width(text.get("head_dim")) or (hidden // heads if heads else 0),
        _config_width(text.get("v_head_dim")),
    )


def _entries(cache, quantized = None) -> list:
    entries = []
    for index, entry in enumerate(cache):
        converts = quantized is not None and quantized[index] is not entry
        for leaf in _sub_caches(entry):
            entries.append(
                {
                    "bytes": _entry_bytes(leaf),
                    "quant_bytes": _entry_bytes(leaf),
                    "bound_spec": _bound_spec(leaf),
                    "conv_width": _conv_width(leaf),
                    "block": _block(leaf),
                    "converts": converts,
                }
            )
    return entries


_DEFERRED_EVAL = threading.local()
_DEFERRABLE_LOCK = threading.Lock()
_EVALUATORS = ("eval", "async_eval")
_DEFERRING = {"active": 0, "installed": []}


def _deferrable(evaluate):
    def call(*args, **kwargs):
        if getattr(_DEFERRED_EVAL, "depth", 0):
            return None
        return evaluate(*args, **kwargs)

    return call


@contextlib.contextmanager
def weightless_forward():
    """Defers mx.eval and async_eval in this thread, so weightless towers don't materialize weights."""
    import mlx.core as mx

    with _DEFERRABLE_LOCK:
        if not _DEFERRING["active"]:
            originals = [(name, getattr(mx, name)) for name in _EVALUATORS]
            _DEFERRING["installed"] = [(n, f, _deferrable(f)) for n, f in originals]
            for name, _, wrapper in _DEFERRING["installed"]:
                setattr(mx, name, wrapper)
        _DEFERRING["active"] += 1
    _DEFERRED_EVAL.depth = getattr(_DEFERRED_EVAL, "depth", 0) + 1
    try:
        yield
    finally:
        _DEFERRED_EVAL.depth -= 1
        with _DEFERRABLE_LOCK:
            _DEFERRING["active"] -= 1
            if not _DEFERRING["active"]:
                for name, original, wrapper in _DEFERRING["installed"]:
                    if getattr(mx, name) is wrapper:
                        setattr(mx, name, original)
                _DEFERRING["installed"] = []


def _turboquant_runs(model, make_prompt_cache, kv_bits) -> bool:
    # The load keeps TurboQuant only after two decode steps over a converted cache succeed.
    import mlx.core as mx

    if not isinstance(kv_bits, MlxTurboQuant):
        return True
    try:
        trial = _quantize_like_runtime(make_prompt_cache(model), kv_bits)
        if trial is not None:
            for _ in range(2):
                model(mx.zeros((1, 1), dtype = mx.int32), cache = trial)
    except Exception as exc:
        logger.debug("MLX estimate prices a refused TurboQuant cache at full width: %s", exc)
        return False
    return True


def _probe(config: dict, dtype, n_tokens: int, kv_bits):
    import mlx.core as mx

    cache = None
    whole_prompt = False
    layers = None
    widths = (0,) * len(_config_widths({}))
    failure = ValueError("no architecture module could build this config")
    with weightless_forward():
        for build, make_prompt_cache, model_class in _probe_models(config, dtype):
            try:
                # A tower that cannot stand alone (Raon-1 Mini's flat config) leaves the whole model to try.
                model = build()
                cache = make_prompt_cache(model)
                model(mx.zeros((1, n_tokens), dtype = mx.int32), cache = cache)
            except Exception as exc:
                failure, cache = exc, None
                continue
            whole_prompt = _declines_to_chunk(model_class, model)
            layers = _tower_layers(model)
            widths = _tower_widths(model)
            break
        if cache is None:
            raise failure
        quantized = _quantize_like_runtime(cache, kv_bits)
        if quantized is not None and not _turboquant_runs(model, make_prompt_cache, kv_bits):
            quantized = None
    entries = _entries(cache, quantized)
    if quantized is not None:
        converted = [leaf for entry in quantized for leaf in _sub_caches(entry)]
        if len(converted) == len(entries):
            for slot, leaf in zip(entries, converted):
                slot["quant_bytes"] = _entry_bytes(leaf)
    return {
        "entries": entries,
        "quantized": quantized is not None,
        "whole_prompt": whole_prompt,
        "layers": layers,
        "widths": widths,
    }


def _cache_plan(config: dict, dtype, kv_bits):
    """Per-entry const + slope * T, solved from two lazy probes."""
    near = _probe(config, dtype, _PROBE_SHORT, kv_bits)
    far = _probe(config, dtype, _PROBE_LONG, kv_bits)
    if not near["entries"] or len(near["entries"]) != len(far["entries"]):
        raise ValueError("cache probe returned no comparable entries")
    plan = _solved(near["entries"], far["entries"], (_PROBE_SHORT, _PROBE_LONG), near["quantized"])
    return (
        plan,
        0 if near["quantized"] else None,
        {
            "whole_prompt": near["whole_prompt"],
            "layers": near["layers"],
            "widths": near["widths"],
        },
    )


def _solved(near: list, far: list, lengths: tuple, quantized: bool) -> list:
    short, span = lengths[0], lengths[1] - lengths[0]

    def solve(key):
        return [
            (n[key] - (f[key] - n[key]) / span * short, (f[key] - n[key]) / span)
            for n, f in zip(near, far)
        ]

    return [
        {
            "const": const,
            "slope": slope,
            "quant_const": q_const,
            "quant_slope": q_slope,
            "bound_spec": slot["bound_spec"],
            "conv_width": slot["conv_width"],
            "block": slot["block"],
            "converts": slot["converts"] and quantized,
        }
        for slot, (const, slope), (q_const, q_slope) in zip(
            near, solve("bytes"), solve("quant_bytes")
        )
    ]


def _capture_window(drafter, target) -> Optional[int]:
    """Prompt rows of the captured layers a chat's prefill keeps for the drafter; None for all, or if unknown."""
    rows = getattr(drafter, "context_rows", None)
    if not rows:
        return None
    try:
        import importlib
        from types import SimpleNamespace

        import mlx.core as mx

        from core.inference.mlx_speculative import _draft
        from unsloth_zoo.mlx.inference import layer_tap_requests

        # Asked of the prefill itself, as some unsloth_zoo releases crop only batched prompts.
        draft = _draft(drafter, False, None)
        draft.prepare([0], None)
        ar = importlib.import_module("mlx_vlm.generate.ar")
        with layer_tap_requests():
            prefill = ar.SpeculativePrefill(draft.draft_kind, draft)
            # Some targets prefill a drafted prompt in one pass, which crops nothing.
            if not ar._chunked_prefill_enabled(
                target,
                draft_model = draft,
                draft_kind = draft.draft_kind,
                prefill_kwargs = prefill.kwargs,
            ):
                return None
            layers = len(drafter.capture["capture_layer_ids"])
            prefill.append(SimpleNamespace(hidden_states = [mx.zeros((1, 2 * rows, 1))] * layers))
            kept = sum(chunk[0].shape[1] for chunk in prefill.chunks)
    except Exception as exc:
        logger.debug("MLX estimate prices a drafter's capture of the whole prompt: %s", exc)
        return None
    return kept if 0 < kept < 2 * rows else None


def _drafter_sizing(config: dict, dtype, drafter: tuple) -> tuple:
    """Returns (weight bytes, cache plan, (capture bytes per prompt row, rows kept or None for all))."""
    from unsloth_zoo.mlx.speculative import companion_drafter, native_mtp_drafter, probe_drafter

    path, builtin, *fast_verify = drafter
    if not builtin and (_snapshot_config(path) or {}).get("model_file"):
        raise ValueError("this drafter carries its own model module")
    target = _whole_model(config, dtype)
    # The stand-in is unquantized: a drafter copying part of the head reads its format from here.
    target._config = config
    decision = {"fast_verify": fast_verify[0]} if fast_verify else {}
    # The fused Qwen4 runtime evaluates eagerly and would materialize the random target weights.
    with weightless_forward():
        built = (native_mtp_drafter if builtin else companion_drafter)(
            path, target, lazy = True, **decision
        )
        if built is None:
            raise ValueError("no MTP splitter knows this checkpoint")
        near, far = [_entries(probe_drafter(target, built, length)) for length in _DRAFTER_PROBE]
        window = _capture_window(built, target)
    if len(near) != len(far):
        raise ValueError("drafter cache probe returned no comparable entries")
    # Up to three copies at once: the prefill's chunks, each layer joined, and the layers joined.
    captured = len(getattr(built, "capture", {}).get("capture_layer_ids", ()))
    hidden = _config_width((config.get("text_config") or config).get("hidden_size"))
    return (
        built.weight_bytes,
        _solved(near, far, _DRAFTER_PROBE, False),
        (3 * captured * hidden * dtype.size, window),
    )


@functools.lru_cache(maxsize = 256)
def _bounded_peak(cache_type, attribute: str, value: int, n_ctx: int, prefill_chunk: int) -> int:
    """Largest slot count a bounded cache reaches, by driving the real class."""
    import mlx.core as mx

    cache = cache_type(**{attribute: value})
    settled = value + 4 * (prefill_chunk + (getattr(cache, "step", 0) or MLX_KV_BLOCK))
    n_ctx = min(n_ctx, settled)
    peak, processed = 0, 0

    def call(width):
        nonlocal peak
        trim = getattr(cache, "maybe_trim_front", None)
        if callable(trim):
            trim()
        cache.update_and_fetch(
            mx.zeros((1, 1, width, 1), dtype = mx.bfloat16),
            mx.zeros((1, 1, width, 1), dtype = mx.bfloat16),
        )
        keys = getattr(cache, "keys", None)
        peak = max(peak, 0 if keys is None else int(keys.shape[2]))

    while n_ctx - processed > 1:
        width = min(prefill_chunk, n_ctx - processed - 1)
        call(width)
        processed += width
    call(1)
    call(1)
    return peak


def _held_tokens(
    entry,
    n_ctx: int,
    prefill_chunk: int,
    decoding: bool = True,
) -> int:
    tokens = n_ctx
    block = entry.get("block") or MLX_KV_BLOCK
    if entry["slope"] > 0:
        tokens += 1 if decoding else 0
        if block > 1:
            tokens = -(-tokens // block) * block
    spec = entry.get("bound_spec")
    if spec:
        tokens = _bounded_peak(*spec, n_ctx, prefill_chunk)
    return tokens


def _line_bytes(
    plan,
    n_ctx: int,
    prefill_chunk: int,
    quantized: bool,
    decoding: bool = True,
) -> int:
    const, slope = ("quant_const", "quant_slope") if quantized else ("const", "slope")
    return int(
        sum(
            entry[const] + entry[slope] * _held_tokens(entry, n_ctx, prefill_chunk, decoding)
            for entry in plan
        )
    )


def _kv_bytes(plan, n_ctx: int, quant_start, prefill_chunk: int):
    if quant_start is None:
        return _line_bytes(plan, n_ctx, prefill_chunk, quantized = False), None
    # The load converts the cache before prefill, so no full-width copy is ever held.
    return _line_bytes(plan, n_ctx, prefill_chunk, quantized = True), quant_start


def _growth_bytes(plan, n_ctx: int, prefill_chunk: int, quantized: bool) -> int:
    """Outgrown arrays a prefill still holds: two layers' worth, measured on Metal."""
    if n_ctx <= prefill_chunk:
        return 0
    slope = "quant_slope" if quantized else "slope"
    grown = sorted(entry[slope] * _held_tokens(entry, n_ctx, prefill_chunk) for entry in plan)
    return int(sum(grown[-2:]))


def _config_width(value) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, (list, tuple)):
        widths = [int(v) for v in value if isinstance(v, (int, float)) and not isinstance(v, bool)]
        return max(widths) if widths else 0
    return 0


def _widest_quantized_scores(n_ctx: int, boundary: int, prefill_chunk: int) -> int:
    widest = 0
    remaining = n_ctx - boundary - 1
    if remaining > 0:
        whole, rest = divmod(remaining, prefill_chunk)
        if whole:
            widest = prefill_chunk * (boundary + whole * prefill_chunk)
        if rest:
            widest = max(widest, rest * (n_ctx - 1))
    return max(widest, n_ctx + 1)


def _dequantized_row_bytes(widths, dtype_size: int, kv_bits, kv_group_size, prefill_chunk):
    """Bytes per cached token one attention call holds where the runtime dequantizes the cache."""
    _hidden, _intermediate, heads, kv_heads, head_dim, value_dim = widths
    if not (heads and kv_heads and head_dim and kv_bits):
        return None
    try:
        import mlx.core as mx

        from unsloth_zoo.mlx.attention import _row_bytes, dequantizing_is_smaller
    except Exception as exc:
        logger.debug("MLX estimate cannot reach the quantized-attention wrapper: %s", exc)
        return None
    if _zoo_route() is None:
        return None
    try:
        dtype = mx.float32 if dtype_size == 4 else mx.bfloat16
        # Chunks never fuse over fewer keys than queries, and forced routes start at a key count (#15935).
        cached = max(prefill_chunk + 1, 1 << 16)

        def rows(width):
            return mx.quantize(
                mx.zeros((1, kv_heads, cached, width), dtype = dtype),
                group_size = kv_group_size,
                bits = kv_bits,
            )

        keys, values = rows(head_dim), rows(value_dim or head_dim)
        queries = mx.zeros((1, heads, prefill_chunk, head_dim), dtype = dtype)
        if not _zoo_route()(queries, keys, values, kv_group_size, "causal"):
            return None
        if not dequantizing_is_smaller(queries, keys, values, kv_group_size):
            return None
        return kv_heads * sum(_row_bytes(cache, kv_group_size, dtype) for cache in (keys, values))
    except Exception as exc:
        logger.debug("MLX estimate cannot route the quantized attention: %s", exc)
        return None


def _compute_bytes(
    widths,
    dtype_size: int,
    prefill_chunk: int,
    plan,
    n_ctx: int,
    quant_boundary,
    kv_bits = None,
    kv_group_size: int = _KV_GROUP_SIZE,
) -> int:
    """Transient buffers a prefill step holds, on top of weights and cache."""
    hidden, intermediate, heads = widths[:3]
    if hidden <= 0:
        return 0
    intermediate = intermediate or 4 * hidden
    attention_width = (hidden + intermediate) * dtype_size * _ATTENTION_LIVE
    recurrent_width = sum(int(entry["conv_width"]) for entry in plan) * _RECURRENT_DTYPE_SIZE
    total = _COMPUTE_BASE_BYTES + prefill_chunk * (attention_width + recurrent_width)
    if quant_boundary is not None and isinstance(kv_bits, MlxTurboQuant):
        # mlx-vlm decodes on its own kernel, and prefills attending over a dequantized cache.
        kv_heads, head_dim, value_dim = widths[3:]
        copy_row = kv_heads * (head_dim + (value_dim or head_dim)) * _TURBOQUANT_DEQUANT_BYTES
        score = heads * dtype_size * _SCORE_LIVE
        cells = _widest_unfused_scores(widths, dtype_size, n_ctx, prefill_chunk)
        copy_row += _padding_row_bytes(widths, dtype_size, n_ctx)
        total += copy_row * max(n_ctx - 1, 0) + cells * score
    elif quant_boundary is not None:
        score = heads * dtype_size * _SCORE_LIVE
        row = _dequantized_row_bytes(widths, dtype_size, kv_bits, kv_group_size, prefill_chunk)
        if row is None:
            total += _widest_quantized_scores(n_ctx, quant_boundary, prefill_chunk) * score
        else:
            cells = max(n_ctx + 1, _widest_unfused_scores(widths, dtype_size, n_ctx, prefill_chunk))
            total += max(
                (row + _padding_row_bytes(widths, dtype_size, n_ctx)) * n_ctx, cells * score
            )
    elif not any(entry.get("bound_spec") for entry in plan):
        # Windowed models are skipped: the config's head_dim need not be the full-context layers' width.
        score = heads * dtype_size * _SCORE_LIVE
        cells = _widest_unfused_scores(widths, dtype_size, n_ctx, prefill_chunk)
        total += max(cells * score, _padding_row_bytes(widths, dtype_size, n_ctx) * n_ctx)
    return int(total)


def _widest_unfused_scores(widths, dtype_size: int, n_ctx: int, prefill_chunk: int) -> int:
    """Query x key cells of the widest call mlx leaves unfused over every prompt the context admits."""
    heads, kv_heads, head_dim = (*widths[2:], 0, 0, 0)[:3]
    route = _zoo_route() if heads and kv_heads and head_dim else None
    if route is None:
        return 0
    widths, chunk = tuple(widths), prefill_chunk

    def unfused(queries, keys):
        return not _attention_fuses(route, widths, dtype_size, queries, keys)

    def longest_tail(whole, limit):
        # The tail of a prompt holding no whole chunk is its first call, so it is square.
        short, first_fused = _unfused_tails(route, widths, dtype_size, whole * chunk)
        if limit > 8 and first_fused > 9:
            return min(limit, first_fused - 1)
        return max((r for r in short if r <= limit), default = 0)

    whole, rest = divmod(max(n_ctx - 1, 0), chunk)
    cells = [n_ctx + 1 if unfused(1, 2) or unfused(1, n_ctx + 1) else 0]
    if whole and unfused(chunk, chunk):
        cells.append(chunk * chunk)

    # A forced route starts at a key count, so calls may stop being unfused short of the context.
    if whole >= 2 and unfused(chunk, 2 * chunk):
        lo, hi = 2, whole + 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if unfused(chunk, mid * chunk) else (lo, mid)
        cells.append(chunk * lo * chunk)
    r = longest_tail(whole, rest)
    cells.append(r * (whole * chunk + r))
    if whole:
        far = longest_tail(whole - 1, chunk - 1)
        cells.append(far * ((whole - 1) * chunk + far))
        # The widest tail below the floor can be any of them: it shrinks as it nears the floor.
        for held in range(whole - 1):
            r = longest_tail(held, chunk - 1)
            if r <= far:
                break
            cells.append(r * (held * chunk + r))
    return max(cells)


# Past any context: a shape still unfused here never fuses.
_TAIL_MAX = 1 << 24


@functools.lru_cache(maxsize = 64)
def _unfused_tails(route, widths, dtype_size: int, later: int):
    """Unfused tails up to 8 queries, plus the first longer one that fuses; past 8, one boundary splits the two."""

    def unfused(r):
        return not _attention_fuses(route, widths, dtype_size, r, r + later)

    short = tuple(r for r in range(1, 9) if unfused(r))
    lo, hi = 8, 9
    while hi < _TAIL_MAX and unfused(hi):
        lo, hi = hi, min(hi * 2, _TAIL_MAX)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if unfused(mid) else (lo, mid)
    return short, hi


def _padding_row_bytes(widths, dtype_size: int, n_ctx: int) -> int:
    """Bytes per cached token of the padded K and V a forced route holds; 0 on an unsloth_zoo without padding."""
    _heads, kv_heads, head_dim, value_dim = (*widths[2:], 0, 0, 0, 0)[:4]
    try:
        from unsloth_zoo.mlx.attention import forced_padding_row_bytes
    except Exception:
        return 0
    return forced_padding_row_bytes(head_dim, value_dim or head_dim, kv_heads, dtype_size, n_ctx)


def _zoo_route():
    try:
        import mlx.core  # noqa: F401

        from unsloth_zoo.mlx.attention import fused_kernel_exists
    except Exception:
        return None
    try:
        from unsloth_zoo.mlx.attention import runtime_fuses
    except ImportError:
        # An older zoo leaves head_dim 256 prefill on mlx's own dispatch.
        return fused_kernel_exists
    return runtime_fuses


def _attention_fuses(route, widths, dtype_size: int, queries: int, keys: int) -> bool:
    """Whether mlx fuses a full-width causal call; elsewhere it materializes the scores."""
    import mlx.core as mx

    _heads, kv_heads, head_dim, value_dim = (*widths[2:], 0, 0, 0, 0)[:4]
    try:
        dtype = mx.float32 if dtype_size == 4 else mx.bfloat16

        # zoo reads only shapes and dtypes; a group of one makes the scales the cache's width.
        def cache(width):
            scales = mx.zeros((1, kv_heads, keys, width), dtype = dtype)
            return scales, scales, scales

        q = mx.zeros((1, widths[2], queries, head_dim), dtype = dtype)
        return bool(route(q, cache(head_dim), cache(value_dim or head_dim), 1, "causal"))
    except Exception as exc:
        logger.debug("MLX estimate cannot route the attention: %s", exc)
        return True


def _load_is_refused(model_dir: str, config: dict, load_in_4bit: bool) -> Optional[str]:
    try:
        from unsloth_zoo.mlx.loader import (
            _ensure_quantization_compatible,
            _get_existing_mlx_quantization,
            _resolve_mlx_quantization_spec,
        )
    except Exception:
        return None

    import contextlib
    import io

    existing = _get_existing_mlx_quantization(config)
    if isinstance(existing, dict) and existing.get("quant_method") == "bitsandbytes":
        return "bitsandbytes weights mlx-lm cannot read"

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            spec = _resolve_mlx_quantization_spec(
                load_in_4bit = bool(load_in_4bit),
                load_in_8bit = False,
                load_in_16bit = False,
                load_in_fp8 = False,
                load_in_mxfp4 = False,
                load_in_nvfp4 = False,
                full_finetuning = False,
                q_bits = None,
                q_group_size = None,
                q_mode = None,
                mlx_quantization_config = None,
                quantization_config = None,
                quant_predicate = None,
                quantize_modules = None,
                force_requantize = False,
            )
            _ensure_quantization_compatible(config, spec, "this checkpoint")
    except ValueError as exc:
        return str(exc)
    except Exception:
        return None

    return _refused_by_its_own_tensors(model_dir, config)


def _extra_tensors_refused(model, config: dict, extras: list) -> Optional[str]:
    try:
        from unsloth_zoo.mlx.loader import (
            _KNOWN_MLX_LM_STRICT_FALLBACKS,
            _KNOWN_VLM_EXTRA_WEIGHT_FILTERS,
            _gemma4_unused_shared_kv_weight,
            _message_matches_known_fallback,
            _raise_if_qk_norm_version_gap,
        )
    except Exception:
        return None

    model_type = config.get("model_type")
    message = f"Received {len(extras)} parameters not in model: \n{extras}."
    try:
        _raise_if_qk_norm_version_gap(model_type, message, ValueError(message))
    except ValueError as refusal:
        return str(refusal)

    vision = _builds_on_mlx_vlm(config)
    table = _KNOWN_VLM_EXTRA_WEIGHT_FILTERS if vision else _KNOWN_MLX_LM_STRICT_FALLBACKS
    rule = table.get(model_type)
    if rule is not None and _message_matches_known_fallback(message, rule):
        allowed = rule.get("allowed_extra", frozenset())
        shared_kv = rule.get("allow_shared_kv", False)
        extras = [
            name
            for name in extras
            if name not in allowed
            and not (shared_kv and _gemma4_unused_shared_kv_weight(model, name))
        ]
        if not extras:
            return None

    return f"{len(extras)} tensors this architecture has no home for, " f"beginning {extras[0]}"


def _refused_by_its_own_tensors(model_dir: str, config: dict) -> Optional[str]:
    try:
        from mlx.utils import tree_flatten
        from unsloth_zoo.mlx.loader import _raise_if_qk_norm_version_gap
    except Exception:
        return None

    import contextlib
    import io

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            dtype = _runtime_dtype()
            model = _whole_model(config, dtype)
            tensors = _checkpoint_tensors(model_dir, config, dtype)
            if not tensors:
                return None
            if hasattr(model, "sanitize"):
                tensors = model.sanitize(tensors)
            built = {name for name, _ in tree_flatten(model.parameters())}
    except Exception:
        return None

    unhoused = sorted(
        name
        for name in set(tensors) - built
        if not name.endswith((".scales", ".biases", ".weight_scale_2"))
    )
    if unhoused:
        refusal = _extra_tensors_refused(model, config, unhoused)
        if refusal:
            return refusal

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            model.load_weights(list(tensors.items()), strict = True)
    except Exception as exc:
        try:
            _raise_if_qk_norm_version_gap(config.get("model_type"), str(exc), exc)
        except ValueError as refusal:
            return str(refusal)
        except Exception:
            return None
    return None


@functools.lru_cache(maxsize = 1)
def mlx_offload_planner():
    """unsloth_zoo's offload planner, or None if it cannot offload as Studio prices it."""
    import inspect

    try:
        from unsloth_zoo.mlx import offload
        from unsloth_zoo.mlx.loader import FastMLXModel
        hook = "offload" in inspect.signature(FastMLXModel.from_pretrained).parameters
    except Exception:
        return None
    if not (hook and hasattr(offload, "plan_offload") and hasattr(offload, "offloadable")):
        return None
    return offload


def _lazy_checkpoint(model_dir: str, config: dict):
    from pathlib import Path

    # mlx-vlm imports a checkpoint's own module unasked; pricing must never run it.
    if config.get("model_file"):
        raise ValueError("this checkpoint carries its own model module")
    # Refuses an index naming a shard outside the snapshot.
    _indexed_shards(model_dir)
    # Not strict: zoo skips known unused tensors. Weightless: mlx-vlm's FP8 conversion evaluates even when lazy.
    with weightless_forward():
        if _builds_on_mlx_vlm(config):
            from mlx_vlm.utils import load_model

            _install_oq_renames(config)
            view, owner = _loader_view(model_dir, config)
            if owner is None:
                return load_model(Path(view), lazy = True, strict = False)
            model = owner.call(load_model, Path(view), lazy = True, strict = False)
            owner.transfer_to(model)
            return model
        from mlx_lm.utils import load_model
        return load_model(Path(model_dir), lazy = True, strict = False)[0]


def _loader_view(model_dir: str, config: dict) -> tuple:
    """Returns (path, owner); owner is None without unsloth_zoo."""
    import io

    try:
        from unsloth_zoo.mlx.loader import (
            _MLXVLMConfigViewOwner,
            _materialize_mlx_vlm_config_override,
        )
    except Exception:
        return model_dir, None
    with contextlib.redirect_stdout(io.StringIO()):
        view, _ = _materialize_mlx_vlm_config_override(model_dir, config)
    return view, _MLXVLMConfigViewOwner(view, model_dir)


def _install_oq_renames(config: dict) -> None:
    try:
        from unsloth_zoo.mlx import loader
    except Exception:
        return
    # Older unsloth_zoo installs its one oQ layout (DeepSeek-V4.1) by that name.
    install = getattr(loader, "_ensure_omlx_layout", None) or getattr(
        loader, "_ensure_deepseek_v41_omlx_layout", None
    )
    if install is not None:
        install(config.get("model_type"))
    # Mixed-mode and NVFP4-scaled-embedding checkpoints (Ollama's MLX tags), if this zoo can read them.
    install_quantization = getattr(loader, "_ensure_vlm_checkpoint_quantization", None)
    if install_quantization is not None:
        install_quantization()


@functools.lru_cache(maxsize = 4)
def _offloadable_cached(model_dir: str, fingerprint: tuple, cast_dtype, on_mlx_vlm: bool):
    from unsloth_zoo.mlx.offload import offloadable
    return offloadable(
        _lazy_checkpoint(model_dir, _snapshot_config(model_dir)), model_dir, cast_dtype = cast_dtype
    )


def _offloadable(model_dir: str, config: dict) -> dict:
    """What unsloth_zoo can offload, sized like all weights: shards as stored, else at the runtime width."""
    quantized = config.get("quantization") or config.get("quantization_config")
    return _offloadable_cached(
        os.path.realpath(model_dir),
        _checkpoint_fingerprint(model_dir),
        None if quantized else _runtime_dtype(),
        _builds_on_mlx_vlm(config),
    )


def mlx_offloadable_parts(model_dir: str, vision: Optional[bool] = None) -> tuple:
    if mlx_offload_planner() is None:
        return ()
    with _on_route(vision):
        found = _offloadable(model_dir, _snapshot_config(model_dir) or {})
    return tuple(key for key in ("ple", "experts") if found[key] is None)


def _offloaded(model_dir: str, config: dict, offload: Optional[tuple]) -> tuple:
    """Returns (weights change, (ple, experts) applied); a knob with nothing to take applies None."""
    planner = mlx_offload_planner()
    if not offload or not any(offload) or planner is None:
        return 0, (None, None)
    found = _offloadable(model_dir, config)
    applied = tuple(
        value if found[key] is None else None for value, key in zip(offload, ("ple", "experts"))
    )
    delta = (
        int(planner.offload_footprint(found, *applied)) - found["ple_bytes"] - found["expert_bytes"]
    )
    return delta, applied


@dataclass
class _MlxSizing:
    """Context-independent load costs, so a search over contexts probes once."""

    weights: int
    dtype: object
    plan: list
    quant_start: Optional[int]
    facts: dict
    widths: tuple
    chunk: int
    kv_bits: Optional[int]
    kv_group_size: int
    drafter_weights: int = 0
    drafter_plan: tuple = ()
    capture: tuple = (0, None)
    offload: tuple = (None, None)


_SIZING_CACHE_MAX = 16
_sizing_cache: "OrderedDict[tuple, Optional[_MlxSizing]]" = OrderedDict()
_sizing_lock = threading.Lock()


def _checkpoint_fingerprint(model_dir: str) -> tuple:
    """Includes size and mtime, so a changed download re-sizes."""
    root = os.path.realpath(model_dir)
    found = []
    for pattern in ("*.json", "**/*.safetensors"):
        for path in sorted(glob.glob(os.path.join(root, pattern), recursive = True)):
            try:
                stat = os.stat(path)
            except OSError:
                continue
            found.append((os.path.relpath(path, root), stat.st_size, stat.st_mtime_ns))
    return tuple(found)


def _size_load(
    model_dir: str,
    kv_bits: Optional[int],
    prefill_chunk: Optional[int],
    load_in_4bit: bool,
    vision: Optional[bool] = None,
    drafter: Optional[tuple] = None,
    offload: Optional[tuple] = None,
) -> Optional[_MlxSizing]:
    """Cached because every estimate and slider step would otherwise rebuild the weightless architecture."""
    try:
        key = (
            os.path.realpath(model_dir),
            kv_bits,
            prefill_chunk,
            bool(load_in_4bit),
            os.environ.get("UNSLOTH_MLX_PROMPT_CACHE_BYTES"),
            _checkpoint_fingerprint(model_dir),
            vision,
            drafter,
            drafter and _checkpoint_fingerprint(drafter[0]),
            offload,
            _DROPS_VISION.get(),
            _PROMPT_CACHE_MIB.get(),
        )
    except Exception:
        return _size_load_uncached(
            model_dir, kv_bits, prefill_chunk, load_in_4bit, vision, drafter, offload
        )
    with _sizing_lock:
        if key in _sizing_cache:
            _sizing_cache.move_to_end(key)
            return _sizing_cache[key]
    sizing = _size_load_uncached(
        model_dir, kv_bits, prefill_chunk, load_in_4bit, vision, drafter, offload
    )
    with _sizing_lock:
        _sizing_cache[key] = sizing
        while len(_sizing_cache) > _SIZING_CACHE_MAX:
            _sizing_cache.popitem(last = False)
    return sizing


def _clear_sizing_cache() -> None:
    with _sizing_lock:
        _sizing_cache.clear()
    _offloadable_cached.cache_clear()


def _size_load_uncached(
    model_dir: str,
    kv_bits: Optional[int],
    prefill_chunk: Optional[int],
    load_in_4bit: bool,
    vision: Optional[bool] = None,
    drafter: Optional[tuple] = None,
    offload: Optional[tuple] = None,
) -> Optional[_MlxSizing]:
    token = _ROUTE_VISION.set(vision)
    try:
        return _sized(model_dir, kv_bits, prefill_chunk, load_in_4bit, drafter, offload)
    finally:
        _ROUTE_VISION.reset(token)


def _sized(
    model_dir: str,
    kv_bits: Optional[int],
    prefill_chunk: Optional[int],
    load_in_4bit: bool,
    drafter: Optional[tuple],
    offload: Optional[tuple] = None,
) -> Optional[_MlxSizing]:
    """offload is the (ple, experts) fractions the load reads from disk."""
    config = _snapshot_config(model_dir)
    if config is None:
        return None
    refusal = _load_is_refused(model_dir, config, load_in_4bit)
    if refusal is not None:
        logger.debug("MLX estimate refuses %s: %s", model_dir, refusal)
        return None
    try:
        weights = mlx_weight_bytes(model_dir, config, load_in_4bit)
    except Exception as exc:
        logger.debug("MLX estimate cannot read the shards of %s: %s", model_dir, exc)
        return None
    if weights <= 0:
        return None
    try:
        delta, offload = _offloaded(model_dir, config, offload)
        weights += delta
    except Exception as exc:
        logger.debug("MLX estimate cannot size the offload of %s: %s", model_dir, exc)
        return None
    try:
        dtype = _runtime_dtype()
        loaded_chunk, loaded_group = _generation_settings(config)
        plan, quant_start, facts = _cache_plan(config, dtype, kv_bits)
        widths = tuple(
            tower or checkpoint
            for tower, checkpoint in zip(facts["widths"], _config_widths(config))
        )
        chunk = prefill_chunk or loaded_chunk
    except Exception as exc:
        logger.debug(
            "MLX estimate could not size %s (%s): %s", model_dir, config.get("model_type"), exc
        )
        return None
    try:
        drafted = (0, (), (0, None)) if drafter is None else _drafter_sizing(config, dtype, drafter)
    except Exception as exc:
        # The load itself sized; log why the drafter is unpriced, since auto otherwise gives no reason.
        logger.warning(
            "MLX estimate could not price the drafter %s beside %s (%s): %s",
            drafter[0],
            model_dir,
            config.get("model_type"),
            exc,
        )
        return None
    return _MlxSizing(
        weights = weights,
        dtype = dtype,
        plan = plan,
        quant_start = quant_start,
        facts = facts,
        widths = widths,
        chunk = chunk,
        kv_bits = kv_bits,
        kv_group_size = loaded_group,
        drafter_weights = drafted[0],
        drafter_plan = tuple(drafted[1]),
        capture = drafted[2],
        offload = offload,
    )


def _priced_at(sizing: _MlxSizing, n_ctx: int) -> Optional[MlxMemoryBreakdown]:
    try:
        context = max(int(n_ctx or 0), 1)
        whole_prompt = sizing.facts["whole_prompt"]
        chunk = context if whole_prompt else sizing.chunk
        kv, quant_boundary = _kv_bytes(sizing.plan, context, sizing.quant_start, chunk)
        compute = _compute_bytes(
            sizing.widths,
            sizing.dtype.size,
            chunk,
            sizing.plan,
            context,
            quant_boundary,
            sizing.kv_bits,
            sizing.kv_group_size,
        )
        compute += _growth_bytes(sizing.plan, context, chunk, quant_boundary is not None)
        drafter_kv = _line_bytes(list(sizing.drafter_plan), context, chunk, quantized = False)
    except Exception as exc:
        logger.debug("MLX estimate could not price %s tokens: %s", n_ctx, exc)
        return None
    row_bytes, window = sizing.capture
    # The oldest kept rows are a view that holds their whole chunk.
    capture = row_bytes * (context if window is None else min(context, window + chunk))
    total = sizing.weights + sizing.drafter_weights + kv + drafter_kv + compute + capture
    return MlxMemoryBreakdown(
        weights_bytes = sizing.weights + sizing.drafter_weights,
        kv_bytes = kv + drafter_kv,
        compute_bytes = compute + capture,
        total_bytes = total,
        gpu_bytes = total,
        n_ctx = context,
        layer_count = sizing.facts["layers"],
        cache_type_kv = _cache_width_name(
            sizing.plan,
            sizing.kv_bits,
            quant_boundary is not None,
            _width_name(sizing.dtype),
            context,
            chunk,
        ),
        ple_offload = sizing.offload[0],
        expert_offload = sizing.offload[1],
    )


def mlx_memory_breakdown(
    model_dir: str,
    *,
    n_ctx: int,
    kv_bits: Optional[int] = None,
    prefill_chunk: Optional[int] = None,
    load_in_4bit: bool = False,
    vision: Optional[bool] = None,
    drafter: Optional[tuple] = None,
    offload: Optional[tuple] = None,
) -> Optional[MlxMemoryBreakdown]:
    """None when unsizable; vision overrides the config's route, drafter is (path, builtin[, fast verify])."""
    sizing = _size_load(model_dir, kv_bits, prefill_chunk, load_in_4bit, vision, drafter, offload)
    return None if sizing is None else _priced_at(sizing, n_ctx)


def mlx_fit_outcome(
    model_dir: str,
    *,
    budget_bytes: int,
    max_ctx: int,
    min_ctx: int = MLX_FIT_MIN_CONTEXT,
    kv_bits: Optional[int] = None,
    prefill_chunk: Optional[int] = None,
    load_in_4bit: bool = False,
    vision: Optional[bool] = None,
    drafter: Optional[tuple] = None,
    offload: Optional[tuple] = None,
) -> tuple:
    """Returns ("unsizable" | "fits" | "fitted" | "no_fit", context); context is set only for "fitted"."""
    sizing = _size_load(model_dir, kv_bits, prefill_chunk, load_in_4bit, vision, drafter, offload)
    if sizing is None:
        return "unsizable", None
    budget_bytes = _fit_budget(sizing, budget_bytes)
    ceiling = max(int(max_ctx or 0), MLX_KV_BLOCK)
    at_ceiling = _priced_at(sizing, ceiling)
    if at_ceiling is None:
        return "unsizable", None
    if at_ceiling.total_bytes <= budget_bytes:
        return "fits", None
    floor = max(-(-int(min_ctx or 0) // MLX_KV_BLOCK) * MLX_KV_BLOCK, MLX_KV_BLOCK)
    low, high, best = floor, ceiling, None
    while low <= high:
        middle = (low + high) // 2
        priced = _priced_at(sizing, middle)
        if priced is None:
            return "unsizable", None
        if priced.total_bytes <= budget_bytes:
            best = middle
            low = middle + 1
        else:
            high = middle - 1
    return ("no_fit", None) if best is None else ("fitted", (best // MLX_KV_BLOCK) * MLX_KV_BLOCK)


def _fit_budget(sizing: _MlxSizing, budget_bytes: int) -> float:
    if not any(sizing.offload):
        return budget_bytes
    least, share = mlx_offload_planner().SAFETY_MARGIN
    return min(budget_bytes - least, budget_bytes / (1 + share))


def mlx_headroom(
    model_dir: str,
    *,
    budget_bytes: int,
    n_ctx: int,
    kv_bits: Optional[int] = None,
    prefill_chunk: Optional[int] = None,
    load_in_4bit: bool = False,
    vision: Optional[bool] = None,
    drafter: Optional[tuple] = None,
    offload: Optional[tuple] = None,
) -> Optional[int]:
    """Bytes of budget_bytes a load at n_ctx leaves free, or None if unsized."""
    sizing = _size_load(model_dir, kv_bits, prefill_chunk, load_in_4bit, vision, drafter, offload)
    priced = None if sizing is None else _priced_at(sizing, max(int(n_ctx or 0), MLX_KV_BLOCK))
    if priced is None:
        return None
    return max(int(_fit_budget(sizing, budget_bytes) - priced.total_bytes), 0)


def mlx_offload_plan(
    model_dir: str,
    *,
    budget_bytes: int,
    max_ctx: int,
    context: Optional[int] = None,
    ple = "auto",
    experts = "auto",
    kv_bits: Optional[int] = None,
    prefill_chunk: Optional[int] = None,
    load_in_4bit: bool = False,
    vision: Optional[bool] = None,
    drafter: Optional[tuple] = None,
) -> Optional[tuple]:
    """Returns (ple, experts, prefill_step), or None when unplannable; knobs not "auto" are kept."""
    planner = mlx_offload_planner()
    sizing = _size_load(model_dir, kv_bits, prefill_chunk, load_in_4bit, vision, drafter)
    if sizing is None and drafter is not None:
        # A drafter that cannot be sized cannot attach either, so plan the target alone.
        drafter = None
        sizing = _size_load(model_dir, kv_bits, prefill_chunk, load_in_4bit, vision)
    if planner is None or sizing is None:
        return None
    with _on_route(vision):
        found = _offloadable(model_dir, _snapshot_config(model_dir))
    sized = {None: sizing, sizing.chunk: sizing}

    def context_cost(tokens, step):
        if step not in sized:
            sized[step] = _size_load(model_dir, kv_bits, step, load_in_4bit, vision, drafter)
        priced = sized[step] and _priced_at(sized[step], tokens)
        if priced is None:
            raise ValueError(f"cannot price {tokens} tokens")
        return priced.total_bytes - sizing.weights

    plan = planner.plan_offload(
        budget = budget_bytes,
        resident = sizing.weights - found["ple_bytes"] - found["expert_bytes"],
        inventory = found,
        context_cost = context_cost,
        ceiling = max_ctx,
        minimum = MLX_FIT_MIN_CONTEXT,
        context = context,
        prefill_step = None if experts and found["expert_bytes"] else sizing.chunk,
        offload = {"ple": ple, "experts": experts},
    )
    if plan["context"] is None:
        return tuple(
            (1.0 if found[key] is None else None) if value == "auto" else value
            for value, key in ((ple, "ple"), (experts, "experts"))
        ) + (None,)
    return plan["ple"], plan["experts"], plan.get("prefill_step") if plan["experts"] else None


def mlx_fit_context(model_dir: str, **kwargs) -> Optional[int]:
    """Largest context whose footprint fits budget_bytes; None when the ceiling already fits."""
    return mlx_fit_outcome(model_dir, **kwargs)[1]
