# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import inspect
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable, Optional

from loggers import get_logger

from .diffusion_krea2 import load_krea2_text_encoder, load_krea2_tokenizer
from .diffusion_transformer_quant import mark_source_precision

logger = get_logger(__name__)

_CAUSAL_MASK_PATCHED = False


def _patch_create_causal_mask() -> None:
    global _CAUSAL_MASK_PATCHED
    if _CAUSAL_MASK_PATCHED:
        return
    import torch
    from diffusers.pipelines.ideogram4 import pipeline_ideogram4 as pipe_mod

    original = pipe_mod.create_causal_mask
    params = inspect.signature(original).parameters

    def create_causal_mask_compat(*args, **kwargs):
        if "inputs_embeds" in kwargs and "inputs_embeds" not in params and "input_embeds" in params:
            kwargs["input_embeds"] = kwargs.pop("inputs_embeds")
        # past_key_values is None, so positions run 0..seq_len-1.
        if "cache_position" in params and "cache_position" not in kwargs:
            embeds = kwargs.get("input_embeds", kwargs.get("inputs_embeds"))
            if embeds is not None:
                kwargs["cache_position"] = torch.arange(embeds.shape[1], device = embeds.device)
        return original(*args, **kwargs)

    pipe_mod.create_causal_mask = create_causal_mask_compat
    _CAUSAL_MASK_PATCHED = True


# Fused qkv order: Q, K, V stacked, hidden_size rows each.
_QKV_SPLIT = ("to_q", "to_k", "to_v")

# "1" stores the vendor fp8 DiT codes even when the widened load fits host RAM, "0" always widens at load.
FP8_STORAGE_ENV = "UNSLOTH_DIFFUSION_IDEOGRAM4_FP8_STORAGE"
IDEOGRAM4_CACHE_ROOT_ENV = "UNSLOTH_IDEOGRAM_CACHE_ROOT"
IDEOGRAM4_COMPONENT_FOLDERS = {
    "tokenizer": ("tokenizer", "transformers", "AutoTokenizer"),
    "scheduler": ("scheduler", "diffusers", "FlowMatchEulerDiscreteScheduler"),
    "text_encoder": ("text_encoder", "transformers", "Qwen3VLModel"),
    "vae": ("vae", "diffusers", "AutoencoderKLFlux2"),
    "transformer": ("transformer", "diffusers", "Ideogram4Transformer2DModel"),
    "unconditional_transformer": (
        "unconditional_transformer",
        "diffusers",
        "Ideogram4Transformer2DModel",
    ),
}
# Fractions of the bf16 DiT size: 1-byte fp8 codes, and the norms, biases and embeddings that widen.
_STORED_CODES_FRACTION = 0.50
_STORED_WIDENED_FRACTION = 0.02
_MIB = 1024 * 1024


def ideogram_cache_root_enabled() -> bool:
    return (os.environ.get(IDEOGRAM4_CACHE_ROOT_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def _live_cache_dir() -> Optional[str]:
    """Live hub root, since the import-time constant goes stale after a cache-folder change."""
    if not ideogram_cache_root_enabled():
        return None
    from utils.hf_cache_settings import active_hf_hub_cache

    return active_hf_hub_cache()


def _hub_kwargs(token: Optional[str], local_files_only: bool) -> dict[str, Any]:
    if not ideogram_cache_root_enabled():
        return {"token": token} if token else {}
    kwargs: dict[str, Any] = {"local_files_only": bool(local_files_only)}
    cache_dir = _live_cache_dir()
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    if token:
        kwargs["token"] = token
    return kwargs


class _LazyTensors(Mapping):
    """A tensor exists only while its caller holds it, so conversion never keeps the whole stored copy."""

    def __init__(self, handles: list):
        self._where: dict = {}
        for handle in handles:
            for key in handle.keys():
                self._where[key] = handle

    def __getitem__(self, key: str):
        return self._where[key].get_tensor(key)

    def __contains__(self, key: object) -> bool:
        return key in self._where

    def __iter__(self):
        return iter(sorted(self._where))

    def __len__(self) -> int:
        return len(self._where)


def _open_shards(
    stack: contextlib.ExitStack, paths: list[str], check_cancelled: Callable[[], None]
):
    import safetensors

    from .safetensors_pread import shared_memory_backend

    backend = shared_memory_backend()
    handles = []
    for path in paths:
        check_cancelled()
        handles.append(stack.enter_context(safetensors.safe_open(path, "pt", **backend)))
    return _LazyTensors(handles)


def _empty_weights():
    """With accelerate, parameters build on meta; buffers such as rotary inv_freq stay real."""
    try:
        from accelerate import init_empty_weights
    except Exception:  # noqa: BLE001 -- no accelerate: build materialised, the assign below still replaces it
        return contextlib.nullcontext()
    return init_empty_weights(include_buffers = False)


def _assign_state_dict(model: Any, state_dict: dict, skip_missing: Callable[[str], bool]) -> tuple:
    """Returns (missing, unexpected); a parameter still on meta counts as missing."""
    missing, unexpected = model.load_state_dict(state_dict, strict = False, assign = True)
    real_missing = [k for k in missing if not skip_missing(k)]
    for name, param in model.named_parameters():
        if param.device.type == "meta" and name not in real_missing:
            real_missing.append(name)
    return real_missing, list(unexpected)


def _transformer_shard_paths(
    repo_id: str,
    subfolder: str,
    token: Optional[str],
    check_cancelled: Optional[Callable[[], None]] = None,
    local_files_only: bool = False,
) -> list[str]:
    check_cancelled = check_cancelled or (lambda: None)
    check_cancelled()
    from huggingface_hub import hf_hub_download

    local_root = Path(repo_id).expanduser()
    if local_root.is_dir():
        sub = local_root / subfolder
        index = sub / "diffusion_pytorch_model.safetensors.index.json"
        if index.is_file():
            weight_map = json.loads(index.read_text(encoding = "utf-8"))["weight_map"]
            return [str(sub / name) for name in sorted(set(weight_map.values()))]
        single = sub / "diffusion_pytorch_model.safetensors"
        if single.is_file():
            return [str(single)]
        raise FileNotFoundError(f"no transformer safetensors under {sub}")

    hub_kw = _hub_kwargs(token, local_files_only)
    index_name = f"{subfolder}/diffusion_pytorch_model.safetensors.index.json"
    try:
        index_path = hf_hub_download(repo_id, index_name, **hub_kw)
        weight_map = json.loads(Path(index_path).read_text(encoding = "utf-8"))["weight_map"]
        shards = sorted(set(weight_map.values()))
    except Exception:  # noqa: BLE001 -- single-file subfolder has no index
        shards = ["diffusion_pytorch_model.safetensors"]
    paths = []
    for name in shards:
        check_cancelled()
        paths.append(hf_hub_download(repo_id, f"{subfolder}/{name}", **hub_kw))
    return paths


def _read_transformer_config(
    repo_id: str,
    subfolder: str,
    token: Optional[str],
    local_files_only: bool = False,
) -> dict[str, Any]:
    local = Path(repo_id).expanduser() / subfolder / "config.json"
    if local.is_file():
        return json.loads(local.read_text(encoding = "utf-8"))
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id, f"{subfolder}/config.json", **_hub_kwargs(token, local_files_only)
    )
    return json.loads(Path(path).read_text(encoding = "utf-8"))


def _convert_fp8_state_dict(
    raw: Mapping,
    hidden_size: int,
    dtype,
    check_cancelled: Optional[Callable[[], None]] = None,
    stored: Optional[dict] = None,
    storable: Optional[Callable[[str], bool]] = None,
) -> dict:
    """With stored given, storable 2-D fp8 weights stay as codes plus float32 row scale; others are dequantised."""
    check_cancelled = check_cancelled or (lambda: None)
    import torch

    fp8_dtypes = tuple(
        getattr(torch, name) for name in ("float8_e4m3fn", "float8_e5m2") if hasattr(torch, name)
    )

    def emit(target: str, codes, scale) -> None:
        # Scaling is row-wise, so a row slice of the codes widens to that slice of the widened whole.
        if (
            stored is not None
            and storable is not None
            and codes.ndim == 2
            and codes.dtype in fp8_dtypes
            and target.endswith(".weight")
            and storable(target)
        ):
            stored[target[: -len(".weight")]] = (codes, scale.reshape(-1))
            return
        weight = codes.to(torch.float32)
        converted[target] = (weight * scale.view(-1, *([1] * (weight.ndim - 1)))).to(dtype)

    converted: dict = {}
    for key in list(raw.keys()):
        check_cancelled()
        if key.endswith("_scale"):
            continue
        if key + "_scale" not in raw:
            converted[key] = raw[key].to(dtype)
            continue
        codes = raw[key]
        scale = raw[key + "_scale"].to(torch.float32)
        if key.endswith("attention.qkv.weight"):
            if codes.shape[0] != 3 * hidden_size:
                # equal thirds only holds for full multi-head attention; a GQA export must fail loudly
                raise RuntimeError(
                    f"fused qkv at {key} has {codes.shape[0]} rows, expected "
                    f"{3 * hidden_size}; cannot split into equal Q/K/V blocks"
                )
            base = key[: -len("qkv.weight")]
            for index, proj in enumerate(_QKV_SPLIT):
                rows = slice(index * hidden_size, (index + 1) * hidden_size)
                emit(f"{base}{proj}.weight", codes[rows], scale.reshape(-1)[rows])
        elif key.endswith("attention.o.weight"):
            emit(key[: -len("o.weight")] + "to_out.0.weight", codes, scale)
        else:
            emit(key, codes, scale)
        del codes, scale
    return converted


def _text_encoder_shard_paths(
    repo_id: str,
    token: Optional[str],
    check_cancelled: Optional[Callable[[], None]] = None,
    local_files_only: bool = False,
) -> list[str]:
    check_cancelled = check_cancelled or (lambda: None)
    check_cancelled()
    from huggingface_hub import hf_hub_download

    local_root = Path(repo_id).expanduser()
    if local_root.is_dir():
        sub = local_root / "text_encoder"
        index = sub / "model.safetensors.index.json"
        if index.is_file():
            weight_map = json.loads(index.read_text(encoding = "utf-8"))["weight_map"]
            return [str(sub / name) for name in sorted(set(weight_map.values()))]
        single = sub / "model.safetensors"
        if single.is_file():
            return [str(single)]
        raise FileNotFoundError(f"no text_encoder safetensors under {sub}")

    hub_kw = _hub_kwargs(token, local_files_only)
    try:
        index_path = hf_hub_download(repo_id, "text_encoder/model.safetensors.index.json", **hub_kw)
        weight_map = json.loads(Path(index_path).read_text(encoding = "utf-8"))["weight_map"]
        shards = sorted(set(weight_map.values()))
    except Exception:  # noqa: BLE001 -- single-file text encoder has no index
        shards = ["model.safetensors"]
    paths = []
    for name in shards:
        check_cancelled()
        paths.append(hf_hub_download(repo_id, f"text_encoder/{name}", **hub_kw))
    return paths


def _text_encoder_is_fp8(
    repo_id: str,
    token: Optional[str],
    local_files_only: bool = False,
) -> bool:
    from huggingface_hub import hf_hub_download

    local_root = Path(repo_id).expanduser()
    if local_root.is_dir():
        index = local_root / "text_encoder" / "model.safetensors.index.json"
        if index.is_file():
            return any(
                k.endswith("_scale")
                for k in json.loads(index.read_text(encoding = "utf-8"))["weight_map"]
            )
    else:
        try:
            index_path = hf_hub_download(
                repo_id,
                "text_encoder/model.safetensors.index.json",
                **_hub_kwargs(token, local_files_only),
            )
            weight_map = json.loads(Path(index_path).read_text(encoding = "utf-8"))["weight_map"]
            return any(k.endswith("_scale") for k in weight_map)
        except Exception:  # noqa: BLE001 -- single-file (nf4) text encoder, not fp8
            return False
    import safetensors

    single = local_root / "text_encoder" / "model.safetensors"
    if single.is_file():
        with safetensors.safe_open(str(single), "pt") as handle:
            return any(k.endswith("_scale") for k in handle.keys())
    return False


def load_ideogram4_text_encoder(
    repo_id: str,
    dtype,
    hf_token: Optional[str] = None,
    check_cancelled: Optional[Callable[[], None]] = None,
    local_files_only: bool = False,
):
    """The -fp8 encoder keys already match Qwen3-VL, so no qkv rename."""
    check_cancelled = check_cancelled or (lambda: None)
    check_cancelled()
    token = hf_token or None
    is_fp8 = _text_encoder_is_fp8(repo_id, token, local_files_only = local_files_only)
    check_cancelled()
    if not is_fp8:
        return load_krea2_text_encoder(
            repo_id,
            dtype,
            hf_token = token,
            check_cancelled = check_cancelled,
            local_files_only = local_files_only,
        )

    import torch
    from transformers import AutoConfig, Qwen3VLModel

    from .diffusion_krea2 import remap_rope_parameters

    config_kwargs: dict[str, Any] = {
        "subfolder": "text_encoder",
        **_hub_kwargs(token, local_files_only),
    }
    config = AutoConfig.from_pretrained(repo_id, **config_kwargs)
    check_cancelled()
    remap_rope_parameters(getattr(config, "text_config", config))

    shard_paths = _text_encoder_shard_paths(
        repo_id,
        token,
        check_cancelled = check_cancelled,
        local_files_only = local_files_only,
    )
    with contextlib.ExitStack() as stack:
        # Read lazily: holding every fp8 shard beside the widened copy would raise peak host RAM.
        raw = _open_shards(stack, shard_paths, check_cancelled)
        state_dict: dict = {}
        for key in list(raw.keys()):
            check_cancelled()
            if key.endswith("_scale"):
                continue
            if key + "_scale" in raw:
                weight = raw[key].to(torch.float32)
                scale = raw[key + "_scale"].to(torch.float32)
                state_dict[key] = (weight * scale.view(-1, *([1] * (weight.ndim - 1)))).to(dtype)
                del weight, scale
            else:
                state_dict[key] = raw[key].to(dtype)

    check_cancelled()
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with _empty_weights():
            model = Qwen3VLModel(config)
        check_cancelled()
    finally:
        torch.set_default_dtype(default_dtype)
    check_cancelled()
    real_missing, unexpected = _assign_state_dict(
        model, state_dict, lambda k: k.endswith("inv_freq")
    )
    del state_dict
    model.to(dtype)
    if real_missing or unexpected:
        raise RuntimeError(
            f"ideogram4 fp8 text_encoder remap left keys unmatched for {repo_id}: "
            f"missing={real_missing[:8]} unexpected={unexpected[:8]}"
        )
    return model


def ideogram4_repo_is_fp8(
    repo_id: str,
    hf_token: Optional[str] = None,
    local_files_only: bool = False,
) -> bool:
    try:
        shard_paths = _transformer_shard_paths(
            repo_id,
            "transformer",
            hf_token or None,
            local_files_only = local_files_only,
        )
        import safetensors
    except Exception:  # noqa: BLE001 -- treat an unreadable / absent transformer as not fp8
        return False
    for path in shard_paths:
        with safetensors.safe_open(path, "pt") as handle:
            if any(key.endswith("_scale") for key in handle.keys()):
                return True
    return False


_VENDOR_NF4_KEY = ".attention.qkv.weight.quant_map"


def _towers_and_encoder_share_host(plan: Any) -> bool:
    """False when the text encoder stays on the card, or moves to the host only after both denoisers left it."""
    if getattr(plan, "offload_policy", "none") != "group":
        return True
    if not getattr(plan, "stream_transformer", True):
        return False
    if getattr(plan, "stream_text_encoders", False):
        return True
    if getattr(plan, "requested_mode", None) != "balanced":
        return False
    # balanced is fit-checked after the load, which can offload the encoder too.
    estimates = getattr(plan, "estimates", None) or {}
    floor, budget = estimates.get("group_floor_mib"), estimates.get("safe_device_budget_mib")
    return floor is None or budget is None or floor > budget


def vendor_nf4_host_refusal(
    repo_id: str,
    plan: Any,
    *,
    text_encoder_ready: bool,
    host_total_mib: Optional[int],
    host_available_mib: Optional[int],
) -> Optional[str]:
    """Why this host cannot hold the offloaded -nf4 export (both towers load into host RAM), else None."""
    from .diffusion_small_host import _refusal, host_ram_check_disabled, host_reserve_mib

    if host_available_mib is None or host_ram_check_disabled():
        return None
    if getattr(plan, "offload_policy", "none") == "none":
        return None
    try:
        import safetensors

        paths = _transformer_shard_paths(repo_id, "transformer", None, local_files_only = True)
        with safetensors.safe_open(paths[0], "pt") as handle:
            if not any(key.endswith(_VENDOR_NF4_KEY) for key in handle.keys()):
                return None
        paths += _transformer_shard_paths(
            repo_id, "unconditional_transformer", None, local_files_only = True
        )
        if not text_encoder_ready and _towers_and_encoder_share_host(plan):
            paths += _text_encoder_shard_paths(repo_id, None, local_files_only = True)
        need = sum(os.path.getsize(p) for p in paths) >> 20
    except Exception:  # noqa: BLE001 - unreadable sizes: let the load decide
        return None
    reserve = host_reserve_mib(host_total_mib)
    if need + reserve <= host_available_mib:
        return None
    return _refusal(need, reserve, host_available_mib, "offloading its 4-bit parts to system RAM")


def _fp8_storage_env() -> Optional[bool]:
    value = (os.environ.get(FP8_STORAGE_ENV) or "").strip().lower()
    if value in ("1", "on", "true", "yes", "force"):
        return True
    if value in ("0", "off", "false", "no"):
        return False
    return None


def ideogram4_stored_saving_mib(dit_bf16_mib: int) -> int:
    """What the DiT takes less with its fp8 Linears stored; 0 if the setting keeps it widened."""
    if _fp8_storage_env() is False:
        return 0
    return int(dit_bf16_mib * (1.0 - _STORED_CODES_FRACTION - _STORED_WIDENED_FRACTION))


def ideogram4_host_plan(
    *,
    dit_bf16_mib: int,
    text_encoder_mib: int,
    vae_mib: int,
    host_total_mib: Optional[int],
    host_available_mib: Optional[int],
    lora_active: bool = False,
    compute_width: float = 1.0,
    planned_stored: bool = False,
) -> tuple[bool, Optional[str], str]:
    """dit_bf16_mib is the bf16 size; text_encoder_mib and vae_mib are already at the compute dtype."""
    from .diffusion_small_host import (
        HOST_RAM_CHECK_ENV,
        _refusal,
        host_ram_check_disabled,
        host_reserve_mib,
    )

    width = float(compute_width)
    dense = int(dit_bf16_mib * width) + int(text_encoder_mib) + int(vae_mib)
    stored_dit = dit_bf16_mib * (_STORED_CODES_FRACTION + _STORED_WIDENED_FRACTION * width)
    stored = int(stored_dit) + int(text_encoder_mib) + int(vae_mib)
    reserve = host_reserve_mib(host_total_mib)
    forced = _fp8_storage_env()
    if forced is not None and not (forced and lora_active):
        return forced, None, f"{FP8_STORAGE_ENV}={'1' if forced else '0'}"
    if planned_stored and not lora_active:
        room = host_available_mib is None or stored + reserve <= int(host_available_mib)
        refuse = None
        if not room and not host_ram_check_disabled():
            refuse = _refusal(stored, reserve, int(host_available_mib), "even the fp8-stored load")
        return True, refuse, "the memory plan counts the DiT at its stored fp8 size"
    if host_available_mib is None:
        return False, None, "host RAM unreadable: widening at load"
    available = int(host_available_mib)
    if dense + reserve <= available:
        return (
            False,
            None,
            f"widened load (~{dense} MiB + {reserve} MiB reserve) fits {available} MiB available host RAM",
        )
    check = not host_ram_check_disabled()
    if lora_active:
        refuse = (
            _refusal(dense, reserve, available, "the widened load LoRA adapters need")
            if check
            else None
        )
        return (
            False,
            refuse,
            (
                f"LoRA adapters need the widened DiTs (~{dense} MiB + {reserve} MiB reserve, {available} MiB available)"
            ),
        )
    refuse = None
    if check and stored + reserve > available:
        refuse = _refusal(stored, reserve, available, "even the fp8-stored load")
    return (
        True,
        refuse,
        (
            f"widened load needs ~{dense} MiB + {reserve} MiB reserve of host RAM, {available} MiB available: "
            f"keeping the DiTs' fp8 Linears stored (~{stored} MiB; {HOST_RAM_CHECK_ENV}=0 skips the refusal)"
        ),
    )


def _round_position_table(model: Any, table: Any = None) -> Any:
    """The checkpoint expects a bf16-rounded table; an exact or fp16 one can garble images."""
    import torch

    rotary = getattr(model, "rotary_emb", None)
    if rotary is not None:
        rotary.inv_freq = (rotary.inv_freq if table is None else table).to(torch.bfloat16)
    return model


def load_ideogram4_transformer(
    repo_id: str,
    subfolder: str,
    dtype,
    hf_token: Optional[str] = None,
    check_cancelled: Optional[Callable[[], None]] = None,
    fp8_storage: bool = False,
    model_class: Any = None,
    local_files_only: bool = False,
):
    check_cancelled = check_cancelled or (lambda: None)
    check_cancelled()
    import diffusers
    import safetensors
    import torch

    token = hf_token or None
    model_class = model_class or diffusers.Ideogram4Transformer2DModel
    config = _read_transformer_config(repo_id, subfolder, token, local_files_only = local_files_only)
    check_cancelled()
    shard_paths = _transformer_shard_paths(
        repo_id,
        subfolder,
        token,
        check_cancelled = check_cancelled,
        local_files_only = local_files_only,
    )

    # Check every shard: a multi-shard fp8 export may start with a dense one.
    is_fp8 = vendor_nf4 = False
    for path in shard_paths:
        check_cancelled()
        with safetensors.safe_open(path, "pt") as handle:
            keys = list(handle.keys())
        if any(key.endswith("_scale") for key in keys):
            is_fp8 = True
            break
        vendor_nf4 = vendor_nf4 or any(k.endswith(_VENDOR_NF4_KEY) for k in keys)
    check_cancelled()
    if not is_fp8 and vendor_nf4:
        # from_pretrained finds no split to_q/to_k/to_v in Ideogram's own -nf4 export.
        from .diffusion_ideogram4_6 import _load_nf4_transformer
        model = _load_nf4_transformer(
            repo_id,
            dtype,
            token,
            check_cancelled,
            local_files_only = local_files_only,
            subfolder = subfolder,
            model_class = model_class,
        )
        return _round_position_table(model)
    if not is_fp8:
        # Already the diffusers split layout: from_pretrained re-applies its quantization_config.
        model_kwargs: dict[str, Any] = {
            "subfolder": subfolder,
            "torch_dtype": dtype,
            **_hub_kwargs(token, local_files_only),
        }
        model = model_class.from_pretrained(repo_id, **model_kwargs)
        # Ideogram 4.6 shares this layout but expects the exact table.
        is_ideogram4 = model_class is diffusers.Ideogram4Transformer2DModel
        return _round_position_table(model) if is_ideogram4 else model

    check_cancelled()
    config.pop("quantization_config", None)
    hidden_size = int(config["attention_head_dim"]) * int(config["num_attention_heads"])
    # Parameters are built on meta, so the DiT is never materialised beside the converted tensors.
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with _empty_weights():
            model = model_class.from_config(config)
    finally:
        torch.set_default_dtype(default_dtype)
    check_cancelled()

    def storable(weight_key: str) -> bool:
        try:
            module = model.get_submodule(weight_key[: -len(".weight")])
        except AttributeError:
            return False
        return type(module) is torch.nn.Linear

    stored: dict = {}
    with contextlib.ExitStack() as stack:
        raw = _open_shards(stack, shard_paths, check_cancelled)
        state_dict = _convert_fp8_state_dict(
            raw,
            hidden_size,
            dtype,
            check_cancelled = check_cancelled,
            stored = stored if fp8_storage else None,
            storable = storable if fp8_storage else None,
        )
    check_cancelled()
    if stored:
        from .diffusion_comfy_quant import FP8_STORED_ATTR, FP8_STORED_TAKES_LORA_ATTR
        from .diffusion_native_quant import NATIVE_FP8, native_linear_class

        cls = native_linear_class()
        for fqn, (codes, scale) in stored.items():
            check_cancelled()
            parent_name, _, leaf = fqn.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            # The meta Linear gives shapes and compute dtype; its bias is assigned from the checkpoint below.
            layer = cls(getattr(parent, leaf), NATIVE_FP8, codes = codes.contiguous(), scale = scale)
            setattr(parent, leaf, layer)
        stored_names = {f"{fqn}.{b}" for fqn in stored for b in ("weight_q", "weight_scale")}
    else:
        stored_names = set()
    # inv_freq is built in __init__; any other missing or leftover key must fail loudly.
    real_missing, unexpected = _assign_state_dict(
        model,
        state_dict,
        lambda k: k.endswith("rotary_emb.inv_freq") or k in stored_names,
    )
    del state_dict
    if real_missing or unexpected:
        raise RuntimeError(
            f"ideogram4 fp8 remap left keys unmatched for {repo_id}/{subfolder}: "
            f"missing={real_missing[:8]} unexpected={unexpected[:8]}"
        )
    check_cancelled()
    # Integer-view buffers: a module-wide cast leaves the stored codes and scales untouched.
    table = model.rotary_emb.inv_freq
    model.to(dtype)
    if model_class is diffusers.Ideogram4Transformer2DModel:
        _round_position_table(model, table)  # Ideogram 4.6 restores its exact table instead
    if stored:
        setattr(model, FP8_STORED_ATTR, len(stored))
        setattr(model, FP8_STORED_TAKES_LORA_ATTR, True)
        logger.info(
            "diffusion.ideogram4: %s/%s keeps %d fp8 Linears as stored codes, widened per call to %s",
            repo_id,
            subfolder,
            len(stored),
            str(dtype).replace("torch.", ""),
        )
    return mark_source_precision(model, "fp8")


_UNCONDITIONAL_RE = re.compile(r"(?:^|[-_. ])uncond(?:itional)?(?=[-_. ]|$)", re.IGNORECASE)


def _file_key(name: str) -> str:
    """The name without the word "unconditional", folders and the kind of separator."""
    name = re.split(r"[/\\]+", str(name))[-1]
    return re.sub(r"[-_. ]+", "_", _UNCONDITIONAL_RE.sub("", name)).strip("_").lower()


def _parent_dir(name: str) -> str:
    parts = re.split(r"[/\\]+", str(name))
    return "/".join(parts[:-1]).lower()


def is_unconditional_file(name: Optional[str]) -> bool:
    return bool(_UNCONDITIONAL_RE.search(re.split(r"[/\\]+", str(name or ""))[-1]))


def unconditional_file_for(filename: str, sizes: Mapping) -> Optional[str]:
    """The second model that belongs to a picked file, out of the files beside it (name -> bytes)."""
    if is_unconditional_file(filename):
        return None
    suffix = os.path.splitext(filename)[1].lower()
    found = [
        n
        for n in sorted(sizes)
        if n != filename and is_unconditional_file(n) and n.lower().endswith(suffix)
    ]
    key, parent = _file_key(filename), _parent_dir(filename)
    exact = [name for name in found if _file_key(name) == key]
    if exact:
        return next((name for name in exact if _parent_dir(name) == parent), exact[0])
    size = sizes.get(filename)
    if suffix != ".gguf" or not found or not size:
        return None
    return min(
        found,
        key = lambda n: (abs(int(sizes[n] or 0) - int(size)), _parent_dir(n) != parent, n),
    )


def _scan_dir_sizes(entries: Any, suffix: str) -> dict[str, int]:
    sizes: dict[str, int] = {}
    for file in entries:
        try:
            if file.suffix.lower() == suffix and file.is_file():
                sizes[str(file)] = file.stat().st_size
        except OSError:
            continue
    return sizes


def unconditional_path_for(path: Any, root_dir: Any = None) -> Optional[str]:
    """The same choice on the disk: in a Hub snapshot, else beside the file (or under root_dir)."""
    path = Path(path)
    suffix = path.suffix.lower()
    root = next((p for p in path.parents if p.parent.name == "snapshots"), None)
    try:
        own_size = path.stat().st_size if path.is_file() else 0
    except OSError:
        own_size = 0
    try:
        entries = root.rglob("*") if root else path.parent.iterdir()
        sizes = _scan_dir_sizes(entries, suffix)
    except OSError:
        return None
    if own_size:
        sizes.setdefault(str(path), own_size)
    match = unconditional_file_for(str(path), sizes)
    if match or root or not root_dir:
        return match
    try:
        base = Path(root_dir).expanduser().resolve()
        resolved = path.resolve()
        if not base.is_dir() or base == path.parent.resolve() or not resolved.is_relative_to(base):
            return None
        sizes = _scan_dir_sizes(base.rglob("*"), suffix)
    except (OSError, RuntimeError, ValueError):
        return None
    if own_size:
        sizes.setdefault(str(path), own_size)
    return unconditional_file_for(str(path), sizes)


def unconditional_pick_refusal(filename: Optional[str]) -> Optional[str]:
    if not is_unconditional_file(filename):
        return None
    name = re.split(r"[/\\]+", str(filename))[-1]
    return (
        f"{name} is the second model of Ideogram 4 and makes no image alone. Pick the file without "
        "'unconditional' in its name: Unsloth loads the second one with it."
    )


def finish_single_file_transformer(model: Any) -> Any:
    """from_single_file rounds the position table to the compute dtype, and this model wants it from the exact one."""
    from .diffusion_init_buffers import restore_fp32_init_buffers

    restore_fp32_init_buffers(model)
    return _round_position_table(model)


def _hidden_states_on_mask_device(original: Callable[..., Any]) -> Callable[..., Any]:
    """Under group offload the mask is on CPU while the states return on the GPU."""

    def get_text_encoder_hidden_states(text_encoder, token_ids, attention_mask, pos_2d):
        states = original(text_encoder, token_ids, attention_mask, pos_2d)
        device = getattr(attention_mask, "device", None)
        if device is None:
            return states
        return [s.to(device) if getattr(s, "device", device) != device else s for s in states]

    get_text_encoder_hidden_states._unsloth_mask_device = True  # type: ignore[attr-defined]
    return get_text_encoder_hidden_states


def install_text_encoder_device_guard(pipe: Any) -> bool:
    original = getattr(pipe, "_get_text_encoder_hidden_states", None)
    if not callable(original):
        return False
    if getattr(original, "_unsloth_mask_device", False):
        return True
    try:
        pipe._get_text_encoder_hidden_states = _hidden_states_on_mask_device(original)
    except Exception:  # noqa: BLE001 - a frozen / slotted pipeline keeps the stock path
        return False
    return True


def load_ideogram4_pipeline(
    repo_id: str,
    dtype,
    hf_token: Optional[str] = None,
    check_cancelled: Optional[Callable[[], None]] = None,
    text_encoder: Any = None,
    fp8_storage: bool = False,
    local_files_only: bool = False,
    transformer: Any = None,
    unconditional_transformer: Any = None,
    vae: Any = None,
):
    """Ready components replace the repository's own; None loads its own."""
    check_cancelled = check_cancelled or (lambda: None)
    check_cancelled()
    import diffusers

    _patch_create_causal_mask()
    check_cancelled()

    token = hf_token or None
    hub_kw = _hub_kwargs(token, local_files_only)
    model_kwargs: dict[str, Any] = {"torch_dtype": dtype, **hub_kw}

    if text_encoder is None:
        text_encoder = load_ideogram4_text_encoder(
            repo_id,
            dtype,
            hf_token = token,
            check_cancelled = check_cancelled,
            local_files_only = local_files_only,
        )
    check_cancelled()
    tokenizer = load_krea2_tokenizer(
        repo_id,
        hf_token = token,
        check_cancelled = check_cancelled,
        local_files_only = local_files_only,
    )
    check_cancelled()
    # Pass fp8_storage only when set, so a loader stub with the old signature keeps working.
    storage_kwargs = {"fp8_storage": True} if fp8_storage else {}
    transformer = transformer or load_ideogram4_transformer(
        repo_id,
        "transformer",
        dtype,
        hf_token = token,
        check_cancelled = check_cancelled,
        local_files_only = local_files_only,
        **storage_kwargs,
    )
    check_cancelled()
    unconditional_transformer = unconditional_transformer or load_ideogram4_transformer(
        repo_id,
        "unconditional_transformer",
        dtype,
        hf_token = token,
        check_cancelled = check_cancelled,
        local_files_only = local_files_only,
        **storage_kwargs,
    )
    check_cancelled()
    vae = vae or diffusers.AutoencoderKLFlux2.from_pretrained(
        repo_id, subfolder = "vae", **model_kwargs
    )
    check_cancelled()
    scheduler = diffusers.FlowMatchEulerDiscreteScheduler.from_pretrained(
        repo_id, subfolder = "scheduler", **hub_kw
    )
    check_cancelled()
    logger.info("diffusion.ideogram4: assembled pipeline from %s per-component", repo_id)
    pipe = diffusers.Ideogram4Pipeline(
        scheduler = scheduler,
        vae = vae,
        text_encoder = text_encoder,
        tokenizer = tokenizer,
        transformer = transformer,
        unconditional_transformer = unconditional_transformer,
    )
    install_text_encoder_device_guard(pipe)
    return pipe
