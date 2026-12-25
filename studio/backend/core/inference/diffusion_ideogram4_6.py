# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Ideogram 4.6 dev: one DiT with reference-image conditioning, the Ideogram 4 Qwen3-VL-8B encoder and FLUX.2 VAE.

diffusers carries ``Ideogram46Pipeline`` on main only (huggingface/diffusers#15555); until a release does, the
pipeline and transformer load from ``vendor/diffusers_ideogram4_6`` under a private module name. The official
``-fp8`` repo stores the Ideogram 4 fp8 layout (fused ``qkv`` / ``o``, per-row ``weight_scale``) and loads through
``diffusion_ideogram4``'s converter; ``-nf4`` stores bitsandbytes NF4 states in the same fused layout with no
``quantization_config``, so its fused ``qkv`` is split here in NF4 space (rows are whole quant blocks)."""

from __future__ import annotations

import contextlib
import functools
import importlib
import importlib.util
import inspect
import json
import os
import sys
import types
import weakref
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable, Optional

from loggers import get_logger

from .diffusion_ideogram4 import (
    _assign_state_dict,
    _empty_weights,
    _hub_kwargs,
    _open_shards,
    _read_transformer_config,
    _transformer_shard_paths,
    load_ideogram4_text_encoder,
    load_ideogram4_transformer,
)
from .diffusion_krea2 import load_krea2_tokenizer

logger = get_logger(__name__)

IDEOGRAM46_PIPELINE_CLASS = "Ideogram46Pipeline"
IDEOGRAM46_TRANSFORMER_CLASS = "Ideogram46Transformer2DModel"
IDEOGRAM46_COMPONENT_FOLDERS = {
    "tokenizer": ("tokenizer", "transformers", "AutoTokenizer"),
    "scheduler": ("scheduler", "diffusers", "FlowMatchEulerDiscreteScheduler"),
    "text_encoder": ("text_encoder", "transformers", "Qwen3VLModel"),
    "vae": ("vae", "diffusers", "AutoencoderKLFlux2"),
    "transformer": ("transformer", "diffusers", IDEOGRAM46_TRANSFORMER_CLASS),
}

# The pipeline's own limits (Ideogram46Pipeline): every reference costs (w/32) * (h/32) tokens of a 20480 budget,
# each side from 256 px, so the budget (not a count) is the real cap: 20 references at 1024 x 1024.
MAX_REFERENCE_TOKENS = 20480
REFERENCE_PIXELS_PER_TOKEN_SIDE = 32
MAX_REFERENCE_PIXELS = 4096 * 4096
MIN_IMAGE_SIDE = 256
MAX_REFERENCE_IMAGES = 20

_VENDOR_DIR = Path(__file__).resolve().parents[2] / "vendor" / "diffusers_ideogram4_6"
_VENDOR_PACKAGE = "unsloth_studio_vendor_ideogram4_6"

_NF4_STATE_SUFFIX = ".quant_state.bitsandbytes__nf4"
_QKV_SPLIT = ("to_q", "to_k", "to_v")


def _vendor_package() -> types.ModuleType:
    """A namespace module for the vendored files, so their relative imports resolve without running the guard
    ``__init__.py`` (which raises on purpose)."""
    package = sys.modules.get(_VENDOR_PACKAGE)
    if package is None:
        package = types.ModuleType(_VENDOR_PACKAGE)
        package.__path__ = [str(_VENDOR_DIR)]  # type: ignore[attr-defined]
        package.__package__ = _VENDOR_PACKAGE
        sys.modules[_VENDOR_PACKAGE] = package
    return package


def _load_vendored(module: str) -> Any:
    """The vendored module by file path, registered under a private name (never on sys.path)."""
    _vendor_package()
    name = f"{_VENDOR_PACKAGE}.{module}"
    loaded = sys.modules.get(name)
    if loaded is not None:
        return loaded
    path = _VENDOR_DIR / f"{module}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"vendored Ideogram 4.6 source missing: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod


def _diffusers_class(name: str) -> Any:
    try:
        import diffusers
    except Exception:  # noqa: BLE001 - no diffusers at all: the caller reports it
        return None
    try:
        return getattr(diffusers, name, None)
    except Exception:  # noqa: BLE001 - lazy-import failure inside diffusers
        return None


def classes_source() -> str:
    """``"diffusers"`` when the installed diffusers ships the 4.6 pipeline and transformer, else ``"vendored"``."""
    both = _diffusers_class(IDEOGRAM46_PIPELINE_CLASS) and _diffusers_class(
        IDEOGRAM46_TRANSFORMER_CLASS
    )
    return "diffusers" if both else "vendored"


@functools.lru_cache(maxsize = None)
def pipeline_class() -> Any:
    """``Ideogram46Pipeline``: diffusers' when installed (with its transformer), else the vendored copy."""
    if classes_source() == "diffusers":
        return _diffusers_class(IDEOGRAM46_PIPELINE_CLASS)
    return getattr(_load_vendored("pipeline_ideogram4_6"), IDEOGRAM46_PIPELINE_CLASS)


@functools.lru_cache(maxsize = None)
def transformer_class() -> Any:
    """``Ideogram46Transformer2DModel`` from the same source as ``pipeline_class`` (never mixed)."""
    if classes_source() == "diffusers":
        return _diffusers_class(IDEOGRAM46_TRANSFORMER_CLASS)
    return getattr(_load_vendored("transformer_ideogram4_6"), IDEOGRAM46_TRANSFORMER_CLASS)


def in_tree_class(name: str) -> Any:
    """Resolve a class name the family table or a model_index names to the 4.6 class, else None."""
    if name == IDEOGRAM46_PIPELINE_CLASS:
        return pipeline_class()
    if name == IDEOGRAM46_TRANSFORMER_CLASS:
        return transformer_class()
    return None


def snapback_available() -> bool:
    """Snapback (restore the pixels an edit did not change) needs OpenCV; without it the pipeline raises on edits."""
    return importlib.util.find_spec("cv2") is not None


def reference_snap_size(width: int, height: int) -> tuple[int, int]:
    """The pipeline's ``_snap_reference_size``: sides cut to the 32 px reference grid, area at most 4096 x 4096."""
    step = REFERENCE_PIXELS_PER_TOKEN_SIDE
    scale = min(1.0, (MAX_REFERENCE_PIXELS / float(max(1, width * height))) ** 0.5)
    return (
        max(step, int(width * scale) // step * step),
        max(step, int(height * scale) // step * step),
    )


def reference_tokens(sizes: list[tuple[int, int]]) -> int:
    """Reference tokens a list of (width, height) references costs after the pipeline's snap."""
    step = REFERENCE_PIXELS_PER_TOKEN_SIDE
    total = 0
    for w, h in sizes:
        sw, sh = reference_snap_size(int(w), int(h))
        total += (sw // step) * (sh // step)
    return total


def reference_budget_error(sizes: list[tuple[int, int]]) -> Optional[str]:
    """Why the pipeline would refuse these references (token budget, side, aspect), checked before the load."""
    for index, (w, h) in enumerate(sizes):
        sw, sh = reference_snap_size(int(w), int(h))
        if min(sw, sh) < MIN_IMAGE_SIDE or max(sw, sh) > 6 * min(sw, sh):
            return (
                f"Reference image {index + 1} is {w}x{h}: Ideogram 4.6 needs every side at least "
                f"{MIN_IMAGE_SIDE} px and an aspect ratio of at most 6:1."
            )
    tokens = reference_tokens(sizes)
    if tokens > MAX_REFERENCE_TOKENS:
        return (
            f"{len(sizes)} reference images need {tokens} reference tokens; Ideogram 4.6 takes at most "
            f"{MAX_REFERENCE_TOKENS} (one per 32 x 32 px tile). Use fewer or smaller references."
        )
    return None


def edit_kwargs(
    images: list, width: Optional[int], height: Optional[int], *, size_from_source: bool
) -> dict[str, Any]:
    """Generate-call kwargs for the reference workflow: one prompt's ordered references as ``reference_images``.

    ``size_from_source``: the request named no size, so width / height are left out and the pipeline renders on the
    32 px grid and returns the first reference's exact size (and snapback can apply)."""
    out: dict[str, Any] = {"reference_images": [list(images)]}
    if not size_from_source and width is not None and height is not None:
        out["width"] = int(width)
        out["height"] = int(height)
    return out


def checkpoint_format(
    repo_id: str,
    hf_token: Optional[str] = None,
    subfolder: str = "transformer",
    check_cancelled: Optional[Callable[[], None]] = None,
    local_files_only: bool = False,
) -> str:
    """``"fp8"`` (vendor per-row scales), ``"nf4"`` (bitsandbytes states without a quantization_config) or
    ``"bf16"``, from the shard headers."""
    import safetensors

    paths = _transformer_shard_paths(
        repo_id,
        subfolder,
        hf_token or None,
        check_cancelled = check_cancelled,
        local_files_only = local_files_only,
    )
    for path in paths:
        with safetensors.safe_open(path, "pt") as handle:
            keys = list(handle.keys())
        if any(k.endswith(_NF4_STATE_SUFFIX) for k in keys):
            return "nf4"
        if any(k.endswith("_scale") for k in keys):
            return "fp8"
    return "bf16"


def repo_is_fp8(
    repo_id: str,
    hf_token: Optional[str] = None,
    local_files_only: bool = False,
) -> bool:
    """True for the vendor fp8 layout; any failure reads as not fp8 (the dense path then decides)."""
    try:
        return checkpoint_format(repo_id, hf_token, local_files_only = local_files_only) == "fp8"
    except Exception:  # noqa: BLE001 -- an unreadable / absent transformer is not fp8
        return False


def _nf4_state(raw: Mapping, key: str) -> dict:
    blob = raw[key + _NF4_STATE_SUFFIX]
    return json.loads(bytes(blob.flatten().tolist()).decode("utf-8"))


def _nf4_state_tensor(state: dict) -> Any:
    import torch
    return torch.tensor(list(json.dumps(state).encode("utf-8")), dtype = torch.uint8)


def split_nf4_rows(
    packed: Any, absmax: Any, shape: tuple[int, int], blocksize: int, row_counts: tuple[int, ...]
) -> list[tuple[Any, Any]]:
    """Split one row-major NF4 weight (packed two codes per byte, one absmax per ``blocksize`` codes) into row
    blocks. Exact (no requantisation) when a row is a whole number of quant blocks, which is checked."""
    rows, cols = int(shape[0]), int(shape[1])
    if sum(row_counts) != rows:
        raise RuntimeError(f"NF4 split {row_counts} does not cover {rows} rows")
    if cols % int(blocksize) or cols % 2:
        raise RuntimeError(
            f"NF4 rows of {cols} codes are not whole {blocksize}-code blocks; cannot split exactly"
        )
    flat = packed.reshape(-1)
    scales = absmax.reshape(-1)
    if flat.numel() * 2 != rows * cols or scales.numel() * int(blocksize) != rows * cols:
        raise RuntimeError(
            f"NF4 tensor sizes ({flat.numel()} bytes, {scales.numel()} blocks) do not match shape {shape}"
        )
    bytes_per_row = cols // 2
    blocks_per_row = cols // int(blocksize)
    out = []
    start = 0
    for count in row_counts:
        stop = start + int(count)
        out.append(
            (
                flat[start * bytes_per_row : stop * bytes_per_row].reshape(-1, 1).contiguous(),
                scales[start * blocks_per_row : stop * blocks_per_row].contiguous(),
            )
        )
        start = stop
    return out


def convert_nf4_state_dict(
    raw: Mapping,
    hidden_size: int,
    dtype: Any,
    check_cancelled: Optional[Callable[[], None]] = None,
) -> tuple[dict, dict]:
    """``(dense, quantized)`` in the diffusers module layout. ``quantized[weight_key]`` holds ``data`` (packed
    codes), ``absmax``, ``quant_map`` and ``state`` (the decoded quant-state JSON, shape rewritten for split rows);
    the fused ``attention.qkv`` splits into ``to_q`` / ``to_k`` / ``to_v`` and ``attention.o`` becomes
    ``to_out.0``. Dense tensors (norms, biases, the bf16-kept ``adaln_modulation``) cast to ``dtype``."""
    check_cancelled = check_cancelled or (lambda: None)
    dense: dict = {}
    quantized: dict = {}
    sibling = (".absmax", ".quant_map", ".nested_absmax", ".nested_quant_map")

    def emit(target: str, data, absmax, quant_map, state: dict) -> None:
        quantized[target] = {"data": data, "absmax": absmax, "quant_map": quant_map, "state": state}

    for key in list(raw.keys()):
        check_cancelled()
        if ".quant_state." in key or key.endswith(sibling):
            continue
        if key + _NF4_STATE_SUFFIX not in raw:
            dense[key] = raw[key].to(dtype)
            continue
        state = _nf4_state(raw, key)
        if state.get("quant_type") != "nf4" or key + ".nested_absmax" in raw:
            raise RuntimeError(
                f"{key}: only plain (not double-quantised) NF4 is supported, got {state}"
            )
        data = raw[key]
        absmax = raw[key + ".absmax"]
        quant_map = raw[key + ".quant_map"]
        shape = tuple(int(s) for s in state["shape"])
        if key.endswith("attention.qkv.weight"):
            if shape[0] != 3 * hidden_size:
                raise RuntimeError(
                    f"fused qkv at {key} has {shape[0]} rows, expected {3 * hidden_size}; cannot split into "
                    "equal Q/K/V blocks"
                )
            base = key[: -len("qkv.weight")]
            parts = split_nf4_rows(data, absmax, shape, int(state["blocksize"]), (hidden_size,) * 3)
            for proj, (part, part_absmax) in zip(_QKV_SPLIT, parts):
                emit(
                    f"{base}{proj}.weight",
                    part,
                    part_absmax,
                    quant_map,
                    {**state, "shape": [hidden_size, shape[1]]},
                )
        elif key.endswith("attention.o.weight"):
            emit(key[: -len("o.weight")] + "to_out.0.weight", data, absmax, quant_map, state)
        else:
            emit(key, data, absmax, quant_map, state)
    return dense, quantized


def _load_nf4_transformer(
    repo_id: str,
    dtype: Any,
    hf_token: Optional[str],
    check_cancelled: Callable[[], None],
    local_files_only: bool = False,
    subfolder: str = "transformer",
    model_class: Any = None,
) -> Any:
    """A vendor-layout -nf4 DiT (Ideogram 4.6, or an Ideogram 4 tower via ``model_class``) as bitsandbytes ``Linear4bit``
    layers built from the stored NF4 states, as the official loader does, on the diffusers module layout."""
    import bitsandbytes as bnb
    import torch

    token = hf_token or None
    config = _read_transformer_config(repo_id, subfolder, token, local_files_only = local_files_only)
    config.pop("quantization_config", None)
    hidden_size = int(config["attention_head_dim"]) * int(config["num_attention_heads"])
    shard_paths = _transformer_shard_paths(
        repo_id,
        subfolder,
        token,
        check_cancelled = check_cancelled,
        local_files_only = local_files_only,
    )
    cls = model_class or transformer_class()
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with _empty_weights():
            model = cls.from_config(config)
    finally:
        torch.set_default_dtype(default_dtype)
    check_cancelled()
    with contextlib.ExitStack() as stack:
        raw = _open_shards(stack, shard_paths, check_cancelled)
        dense, quantized = convert_nf4_state_dict(
            raw, hidden_size, dtype, check_cancelled = check_cancelled
        )
    consumed = set()
    for weight_key, item in quantized.items():
        check_cancelled()
        fqn = weight_key[: -len(".weight")]
        parent_name, _, leaf = fqn.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        old = getattr(parent, leaf)
        if not isinstance(old, torch.nn.Linear):
            raise RuntimeError(f"NF4 state {weight_key} does not name a Linear")
        layer = bnb.nn.Linear4bit(
            old.in_features,
            old.out_features,
            bias = old.bias is not None,
            compute_dtype = dtype,
            compress_statistics = False,
            quant_type = "nf4",
            device = "meta",
        )
        layer.weight = bnb.nn.Params4bit.from_prequantized(
            data = item["data"],
            quantized_stats = {
                "absmax": item["absmax"],
                "quant_map": item["quant_map"],
                "quant_state.bitsandbytes__nf4": _nf4_state_tensor(item["state"]),
            },
            requires_grad = False,
            device = "cpu",
        )
        if old.bias is not None:
            layer.bias = torch.nn.Parameter(
                torch.empty(old.out_features, dtype = dtype, device = "meta"), requires_grad = False
            )
        setattr(parent, leaf, layer)
        consumed.add(weight_key)
    real_missing, unexpected = _assign_state_dict(
        model, dense, lambda k: k.endswith("rotary_emb.inv_freq") or k in consumed
    )
    if real_missing or unexpected:
        raise RuntimeError(
            f"ideogram nf4 remap left keys unmatched for {repo_id}/{subfolder}: "
            f"missing={real_missing[:8]} unexpected={unexpected[:8]}"
        )
    # What diffusers' bitsandbytes loader stamps, so pipeline.to() / offload / the quant planner treat it as bnb.
    model.is_loaded_in_4bit = True
    try:
        from diffusers.quantizers.quantization_config import QuantizationMethod
        model.quantization_method = QuantizationMethod.BITS_AND_BYTES
    except Exception:  # noqa: BLE001 - only read by diffusers' own .to() guard
        model.quantization_method = "bitsandbytes"
    logger.info(
        "diffusion.ideogram4: %s/%s loads %d NF4 Linears (bitsandbytes), %d dense tensors",
        repo_id,
        subfolder,
        len(quantized),
        len(dense),
    )
    return model


def load_ideogram46_transformer(
    repo_id: str,
    dtype: Any,
    hf_token: Optional[str] = None,
    check_cancelled: Optional[Callable[[], None]] = None,
    fp8_storage: bool = False,
    local_files_only: bool = False,
) -> Any:
    """bf16 via ``from_pretrained``; vendor fp8 via the Ideogram 4 converter (same key / scale layout, optionally
    kept as stored fp8 codes); NF4 via bitsandbytes."""
    check_cancelled = check_cancelled or (lambda: None)
    fmt = checkpoint_format(
        repo_id,
        hf_token,
        check_cancelled = check_cancelled,
        local_files_only = local_files_only,
    )
    check_cancelled()
    if fmt == "nf4":
        model = _load_nf4_transformer(
            repo_id,
            dtype,
            hf_token,
            check_cancelled,
            local_files_only = local_files_only,
        )
    else:
        storage_kwargs = {"fp8_storage": True} if fp8_storage and fmt == "fp8" else {}
        model = load_ideogram4_transformer(
            repo_id,
            "transformer",
            dtype,
            hf_token = hf_token,
            check_cancelled = check_cancelled,
            model_class = transformer_class(),
            local_files_only = local_files_only,
            **storage_kwargs,
        )
    # The fp8 path ends in ``model.to(dtype)``, which rounds the fp32 RoPE ``inv_freq``; image positions start past
    # 65536, where a bf16 table is far off. Rebuild it before any offload hook holds a reference.
    from .diffusion_init_buffers import restore_fp32_init_buffers

    restore_fp32_init_buffers(model, logger)
    return model


def unwrap_text_encoder(encoder: Any) -> Any:
    """The pipeline's ``Qwen3VLModel`` out of a ``Qwen3VLForConditionalGeneration`` (the hosted Qwen-Image-2.1 pre-cast
    files build that class): its ``.model``, the same modules and weights. Studio's ``_unsloth*`` tags move to it, a
    full reload unwraps again, and the weight-file tag is dropped (its tensor names carry the outer ``model.`` prefix),
    so a release snapshots instead. Anything else comes back as is."""
    if encoder is None or not type(encoder).__name__.endswith("ForConditionalGeneration"):
        return encoder
    inner = getattr(encoder, "model", None)
    if inner is None:
        return encoder
    from .diffusion_te_preload import RELOAD_ATTR
    from .diffusion_te_release import WEIGHT_FILES_ATTR

    for key, value in vars(encoder).items():
        if key.startswith("_unsloth") and key not in (RELOAD_ATTR, WEIGHT_FILES_ATTR):
            setattr(inner, key, value)
    reload = getattr(encoder, RELOAD_ATTR, None)
    if callable(reload):
        setattr(inner, RELOAD_ATTR, lambda: unwrap_text_encoder(reload()))
    logger.info(
        "diffusion.ideogram4_6: running the pre-cast %s as its Qwen3VLModel", type(encoder).__name__
    )
    return inner


def load_ideogram46_pipeline(
    repo_id: str,
    dtype: Any,
    hf_token: Optional[str] = None,
    check_cancelled: Optional[Callable[[], None]] = None,
    text_encoder: Any = None,
    fp8_storage: bool = False,
    local_files_only: bool = False,
) -> Any:
    """Assemble ``Ideogram46Pipeline`` per component. ``text_encoder``: a ready (hosted pre-cast) encoder; else the
    repo's own (bf16, vendor fp8 dequantised, or bitsandbytes NF4)."""
    check_cancelled = check_cancelled or (lambda: None)
    check_cancelled()
    import diffusers

    token = hf_token or None
    hub_kw = _hub_kwargs(token, local_files_only)
    pipe_cls = pipeline_class()
    if text_encoder is None:
        text_encoder = load_ideogram4_text_encoder(
            repo_id,
            dtype,
            hf_token = token,
            check_cancelled = check_cancelled,
            local_files_only = local_files_only,
        )
    else:
        text_encoder = unwrap_text_encoder(text_encoder)
    check_cancelled()
    tokenizer = load_krea2_tokenizer(
        repo_id,
        hf_token = token,
        check_cancelled = check_cancelled,
        local_files_only = local_files_only,
    )
    check_cancelled()
    transformer = load_ideogram46_transformer(
        repo_id,
        dtype,
        hf_token = token,
        check_cancelled = check_cancelled,
        fp8_storage = fp8_storage,
        local_files_only = local_files_only,
    )
    check_cancelled()
    model_kwargs: dict[str, Any] = {"torch_dtype": dtype, **hub_kw}
    vae = diffusers.AutoencoderKLFlux2.from_pretrained(repo_id, subfolder = "vae", **model_kwargs)
    check_cancelled()
    scheduler = diffusers.FlowMatchEulerDiscreteScheduler.from_pretrained(
        repo_id, subfolder = "scheduler", **hub_kw
    )
    check_cancelled()
    logger.info(
        "diffusion.ideogram4_6: assembled %s from %s per component (%s classes)",
        IDEOGRAM46_PIPELINE_CLASS,
        repo_id,
        classes_source(),
    )
    pipe = pipe_cls(
        scheduler = scheduler,
        vae = vae,
        text_encoder = text_encoder,
        tokenizer = tokenizer,
        transformer = transformer,
    )
    track_packed_scopes(pipe)
    install_full_segment_mask_drop(pipe)
    return pipe


# "0": every call builds the block-diagonal attention mask, all True or not. "1": no card builds an all-True one.
FULL_SEGMENT_MASK_ENV = "UNSLOTH_IDEOGRAM46_DROP_FULL_MASK"
# Cards whose images were compared with and without the all-True mask and are the same bit for bit. A T4 has no flash
# attention, so both run one kernel. An L4 (sm_89) goes to flash without the mask, which changes the image slightly.
_SAME_IMAGE_WITHOUT_MASK = ("Tesla T4",)
_FULL_SEGMENT_HOOK = "_unsloth_full_segment_hook"
_FULL_SEGMENT_MEMO = "_unsloth_full_segment_memo"


def _single_segment(module: Any, segment_ids: Any) -> bool:
    """Whether every row is one segment (no padding), memoised: reading it syncs the card, and every step passes the
    same tensor. Weak references, so no render's tensor outlives it or is copied into a multi-GPU replica."""
    version = "inference" if segment_ids.is_inference() else segment_ids._version
    memo = module.__dict__.setdefault(_FULL_SEGMENT_MEMO, [])
    for held, held_version, verdict in memo:
        if held() is segment_ids and held_version == version:
            return verdict
    verdict = bool((segment_ids == segment_ids[:, :1]).all().item())
    memo.insert(0, (weakref.ref(segment_ids), version, verdict))
    del memo[2:]  # the prompt and its negative pass
    return verdict


def _full_segment_mask_setting() -> str:
    return (os.environ.get(FULL_SEGMENT_MASK_ENV) or "").strip().lower()


def _same_image_without_mask(device: Any) -> bool:
    if _full_segment_mask_setting() in ("1", "on", "true", "yes"):
        return True
    if device.type != "cuda":
        return False
    import torch

    return torch.cuda.get_device_name(device) in _SAME_IMAGE_WITHOUT_MASK


def _call_devices(module: Any, device: Any) -> set:
    """``device`` and every other card holding a block: a denoiser split over two cards runs attention on both."""
    devices = {device}
    for block in getattr(module, "layers", None) or ():
        weight = next(block.parameters(), None)
        if weight is not None and weight.device.type == "cuda":
            devices.add(weight.device)
    return devices


def _full_segment_pre_hook(module: Any, args: Any, kwargs: dict) -> Any:
    segment_ids = kwargs.get("segment_ids")
    if segment_ids is None or segment_ids.dim() != 2:
        return None
    if not all(map(_same_image_without_mask, _call_devices(module, segment_ids.device))):
        return None
    if not _single_segment(module, segment_ids):
        return None
    return args, {**kwargs, "segment_ids": None}


def install_full_segment_mask_drop(pipe: Any) -> bool:
    """Pass no ``segment_ids`` when nothing is padded, on the cards in ``_SAME_IMAGE_WITHOUT_MASK``.

    The mask would be all True, and it costs a packed_length^2 tensor that every attention call reads.
    A batch of different prompt lengths is padded and keeps it. Outside ``forward``, so the CUDA graph key (which holds
    the kwargs) separates the two. Vendored class only: diffusers' own reads ``segment_ids`` unconditionally."""
    transformer = getattr(pipe, "transformer", None)
    if _full_segment_mask_setting() in ("0", "off", "false", "no"):
        return False
    if not getattr(transformer, "_unsloth_optional_segment_ids", False):
        return False
    if getattr(transformer, _FULL_SEGMENT_HOOK, None) is None:
        handle = transformer.register_forward_pre_hook(_full_segment_pre_hook, with_kwargs = True)
        object.__setattr__(transformer, _FULL_SEGMENT_HOOK, handle)
    return True


def track_packed_scopes(pipe: Any) -> None:
    """Label each render's denoiser calls with its canvas (requested size + reference image sizes).

    The transformer's ``hidden_states`` is [conditioning][image] (cond_len + grid_h * grid_w), so its length alone
    follows the prompt; CUDA graphs seal a new prompt length per canvas (diffusion_cuda_graph._image_scope). The label
    comes from ``check_inputs``, which every call runs first; ``encode_prompt`` is skipped on a prompt cache hit."""
    from .diffusion_cuda_graph import PACKED_CANVAS_ATTR

    transformer = getattr(pipe, "transformer", None)
    original = getattr(pipe, "check_inputs", None)
    if (
        transformer is None
        or original is None
        or getattr(original, "_unsloth_packed_canvas", False)
    ):
        return

    try:
        signature = inspect.signature(original)
    except (TypeError, ValueError):
        signature = None

    @functools.wraps(original)
    def check_inputs(*args: Any, **kwargs: Any) -> Any:
        label = None
        try:
            # Keyword or positional: an unbindable call stays unlabelled (keys on its full shape, as before).
            bound = signature.bind_partial(*args, **kwargs).arguments
            refs = tuple(
                tuple(tuple(getattr(image, "size", ())) for image in sample)
                for sample in (bound.get("reference_images") or ())
            )
            label = (bound.get("height"), bound.get("width"), refs)
        except Exception:  # noqa: BLE001
            label = None
        object.__setattr__(transformer, PACKED_CANVAS_ATTR, label)
        return original(*args, **kwargs)

    check_inputs._unsloth_packed_canvas = True
    pipe.check_inputs = check_inputs
