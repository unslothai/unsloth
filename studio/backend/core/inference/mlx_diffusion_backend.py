# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MLX (mflux) image engine for Apple Silicon on Studio's GGUF."""

from __future__ import annotations

import gc
import hashlib
import importlib
import inspect
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Union

from core.inference.inference_gate import holds_inference, pauses_background_embedding
from core.inference.diffusion_families import (
    DIFFUSION_CANCELLED_MSG,
    DIFFUSION_NOT_LOADED_MSG,
    DiffusionFamily,
    DiffusionModelReplacedError,
    require_pinned_checkpoint,
    LoadIdentity,
    _cached_revisions,
    _is_local_path,
    canonical_base,
    detect_family_for_pick,
    family_mlx_supported,
    format_load_lora_specs,
    load_identity,
    load_lora_signature,
    mirror_repo,
    mlx_model_config_for,
    named_variant_base,
    normalize_load_lora_specs,
    prefer_ungated_mirror,
    resolve_base_repo,
    resolve_local_gguf_child,
    supported_family_names,
)
from core.inference import (
    diffusion_gc_settle,
    finished_images,
    hub_reachability,
    hub_replay,
    mlx_diffusion_convert as convert,
)
from core.inference.mlx_diffusion_copies import link_from_another_copy
from core.inference.mlx_diffusion_routing import mlx_capabilities, request_blocker
from core.inference.diffusion_batched import SEED_MASK
from loggers import get_logger
from utils.account_context import account_thread, current_account_id
from utils.hf_cache_settings import carry_media_hub_cache
from utils.gpu_memory_events import invalidates_gpu_memory as _invalidates_gpu_memory

logger = get_logger(__name__)

ENGINE_NAME = "mlx"

BASE_ALLOW_PATTERNS = (
    "text_encoder/*.safetensors",
    "text_encoder/*.json",
    "tokenizer/*",
    "vae/*.safetensors",
    "vae/*.json",
    "scheduler/*.json",
    "model_index.json",
)
_LINKED_SUBDIRS = ("text_encoder", "tokenizer", "vae")
_TE_GROUP_SIZE = 64
_ENCODING_CACHE_SIZE = 8
_LOW_RAM_BYTES = 16 * 1024**3
# Unset / 0: stock matmuls. auto: the zoo's int8-activation DiT route where it runs. 1: auto, loud on failure.
INT8_PREFILL_ENV = "UNSLOTH_DIFFUSION_MLX_INT8_PREFILL"
# Rows for the eager first-use check: past the zoo's small-row route, inside its int8 range.
_INT8_PREVERIFY_ROWS = 256


class MlxCancelled(Exception):
    """Raised at a weight slice or denoising step when Studio cancels the operation."""


def clear_exception_locals(exc: Optional[BaseException]) -> None:
    """Clears frame locals but keeps the traceback text."""
    import traceback

    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if exc.__traceback__ is not None:
            traceback.clear_frames(exc.__traceback__)
        exc = exc.__cause__ or exc.__context__


def drop_exception_frames(exc: Optional[BaseException]) -> None:
    """Clears frame locals along an exception chain: a retained traceback otherwise keeps the model alive."""
    import traceback

    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if exc.__traceback__ is not None:
            traceback.clear_frames(exc.__traceback__)
            exc.__traceback__ = None
        nxt = exc.__cause__ or exc.__context__
        exc.__cause__ = None
        exc.__context__ = None
        exc = nxt


def _total_ram_bytes() -> int:
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, ValueError, OSError):
        return 0


def _env_int(name: str, allowed: tuple[int, ...]) -> Optional[int]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        logger.warning("%s=%r is not an integer; ignoring it", name, raw)
        return None
    if value not in allowed:
        logger.warning("%s=%s is not one of %s; ignoring it", name, value, allowed)
        return None
    return value


def text_encoder_bits(ram_bytes: Optional[int] = None) -> Optional[int]:
    forced = _env_int("UNSLOTH_DIFFUSION_MLX_TE_BITS", (4, 8, 16))
    if forced is not None:
        return None if forced == 16 else forced
    ram = _total_ram_bytes() if ram_bytes is None else ram_bytes
    return 4 if 0 < ram <= _LOW_RAM_BYTES else 8


def dense_bits(ram_bytes: Optional[int] = None, options: Optional[tuple[int, ...]] = None) -> int:
    forced = _env_int("UNSLOTH_DIFFUSION_MLX_DENSE_BITS", (0, 4, 8))
    if forced is not None:
        return forced
    ram = _total_ram_bytes() if ram_bytes is None else ram_bytes
    pick = 4 if 0 < ram <= _LOW_RAM_BYTES else 0
    if options and pick not in options:
        return options[-1]
    return pick


# The 4-bit text encoder is the last rung, used only when nothing above it fits.
_TE_BIT_OPTIONS = (8, 4)
_DENSE_BIT_OPTIONS = (0, 8, 4)


def dense_bit_options(
    family: Optional[DiffusionFamily], model_config: Optional[str]
) -> tuple[int, ...]:
    """Drops the rungs below the config's mlx_min_dense_bits (0 = bf16 stays)."""
    floor = dict(getattr(family, "mlx_min_dense_bits", ()) or ()).get(model_config or "")
    if not floor:
        return _DENSE_BIT_OPTIONS
    return tuple(b for b in _DENSE_BIT_OPTIONS if b == 0 or b >= floor)


# Group-64 affine: one bf16 scale and one bf16 bias per 64 weights.
_TE_GROUP_OVERHEAD_BITS = 2 * 16 / _TE_GROUP_SIZE
# Live activations above the weights during a step, and a tiled VAE decode at 1024x1024.
ACTIVATION_HEADROOM_BYTES = 2 * 1024**3
# Untiled 1024x1024 VAE decode above the weights, reserved whenever the runtime cannot tile.
UNTILED_DECODE_HEADROOM_BYTES = int(6.64 * 1024**3)
_VAE_TILING_OFF = ("0", "off", "false", "no")


def decode_headroom_bytes(runtime: Any) -> int:
    can_tile = callable(getattr(runtime, "vae_tiled", None))
    forced_off = (
        os.environ.get("UNSLOTH_DIFFUSION_MLX_VAE_TILING", "").strip().lower() in _VAE_TILING_OFF
    )
    strips = getattr(runtime, "decodes_in_strips", None)
    strips = callable(strips) and bool(strips())
    if can_tile and not forced_off:
        return max(ACTIVATION_HEADROOM_BYTES, strip_decode_bytes(1024, 1024) if strips else 0)
    whole = full_decode_bytes(1024, 1024) if strips else UNTILED_DECODE_HEADROOM_BYTES
    return max(ACTIVATION_HEADROOM_BYTES, whole)


@dataclass(frozen = True)
class QuantPlan:
    te_bits: Optional[int]
    dense_bits: int
    planned_bytes: int = 0
    budget_bytes: int = 0
    fits: bool = True
    source: str = "plan"

    def as_dict(self) -> dict[str, Any]:
        return {
            "te_bits": self.te_bits,
            "dense_bits": self.dense_bits,
            "planned_bytes": self.planned_bytes,
            "budget_bytes": self.budget_bytes,
            "fits": self.fits,
            "source": self.source,
        }


def text_encoder_resident_bytes(
    bf16_bytes: int,
    bits: Optional[int],
    retained_bytes: int = 0,
) -> int:
    """retained_bytes: weights left unquantized (norms, biases, widths not a multiple of the group size)."""
    if not bits:
        return int(bf16_bytes) + int(retained_bytes)
    return int(bf16_bytes * (bits + _TE_GROUP_OVERHEAD_BITS) / 16) + int(retained_bytes)


def working_set_bytes(ram_bytes: Optional[int] = None, *, allow_import: bool = True) -> int:
    """Metal's recommendedMaxWorkingSetSize: what one process can keep resident before macOS pages it."""
    try:
        from utils.hardware.hardware import _metal_recommended_working_set_bytes
        recommended = int(_metal_recommended_working_set_bytes(allow_import = allow_import) or 0)
    except Exception:  # noqa: BLE001 -- unreadable: estimate from RAM below
        recommended = 0
    if recommended > 0:
        return recommended
    ram = _total_ram_bytes() if ram_bytes is None else ram_bytes
    # Metal's own figure is about two thirds of RAM on 8-32 GB Macs.
    return int(ram * 2 / 3) if ram > 0 else 0


def plan_quantization(
    *,
    budget_bytes: int,
    transformer_bytes: dict[int, int],
    text_encoder_bf16_bytes: int,
    vae_bytes: int = 0,
    headroom_bytes: int = ACTIVATION_HEADROOM_BYTES,
    text_encoder_retained_bytes: int = 0,
    dense_options: tuple[int, ...] = _DENSE_BIT_OPTIONS,
) -> QuantPlan:
    """Most accurate (text encoder, dense) bits fitting budget_bytes, else the smallest; env vars can pin either."""
    forced_te = _env_int("UNSLOTH_DIFFUSION_MLX_TE_BITS", (4, 8, 16))
    forced_dense = _env_int("UNSLOTH_DIFFUSION_MLX_DENSE_BITS", (0, 4, 8))
    te_options = (forced_te,) if forced_te is not None else _TE_BIT_OPTIONS
    dense_options = (forced_dense,) if forced_dense is not None else tuple(dense_options)
    rungs = [
        (None if te == 16 else te, dense)
        for te in te_options
        for dense in dense_options
        if dense in transformer_bytes
    ]
    if not rungs:
        raise ValueError("no converted transformer size for the requested dense bits")
    planned = None
    for te, dense in rungs:
        total = (
            transformer_bytes[dense]
            + text_encoder_resident_bytes(text_encoder_bf16_bytes, te, text_encoder_retained_bytes)
            + int(vae_bytes)
            + int(headroom_bytes)
        )
        planned = QuantPlan(te, dense, total, int(budget_bytes), total <= budget_bytes)
        if planned.fits:
            return planned
    return planned


def _safetensors_numel(folder: Path) -> int:
    return sum(_safetensors_numel_split(folder))


def _safetensors_numel_split(folder: Path) -> tuple[int, int]:
    """(quantizable, retained) element counts; quantizable must match what MfluxRuntime.build can quantize."""
    import struct

    quantizable = 0
    retained = 0
    for path in sorted(Path(folder).glob("*.safetensors")):
        # Match mflux's shard selection on volumes with AppleDouble metadata.
        if path.name.startswith("._"):
            continue
        with open(path, "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            if n > 100_000_000:
                raise ValueError(f"{path.name}: implausible safetensors header")
            header = json.loads(fh.read(n))
        for name, info in header.items():
            if name == "__metadata__":
                continue
            shape = [int(dim) for dim in info.get("shape", ())]
            count = 1
            for dim in shape:
                count *= dim
            if len(shape) >= 2 and shape[-1] % _TE_GROUP_SIZE == 0:
                quantizable += count
            else:
                retained += count
    return quantizable, retained


def plan_for_load(
    gguf_path: str,
    base_dir: str,
    *,
    headroom_bytes: int = ACTIVATION_HEADROOM_BYTES,
    dense_options: tuple[int, ...] = _DENSE_BIT_OPTIONS,
) -> QuantPlan:
    """Any unreadable input falls back to the RAM-size rule."""
    try:
        sizes = convert.planned_output_bytes(gguf_path)
        # mflux holds the text encoder and VAE in bf16 (2 bytes per element) before any quantization.
        te_quantizable, te_retained = _safetensors_numel_split(Path(base_dir) / "text_encoder")
        te_bf16 = 2 * te_quantizable
        te_retained_bytes = 2 * te_retained
        vae = 2 * _safetensors_numel(Path(base_dir) / "vae")
        if te_bf16 + te_retained_bytes <= 0:
            raise ValueError("no text encoder weights found")
        budget = working_set_bytes()
        if budget <= 0:
            raise ValueError("Metal working set unknown")
        return plan_quantization(
            budget_bytes = budget,
            transformer_bytes = sizes,
            text_encoder_bf16_bytes = te_bf16,
            vae_bytes = vae,
            headroom_bytes = headroom_bytes,
            text_encoder_retained_bytes = te_retained_bytes,
            dense_options = dense_options,
        )
    except Exception as exc:  # noqa: BLE001 -- the size-free rule below still loads
        logger.info("mlx_diffusion.quant_plan_fallback: %s", exc)
        return QuantPlan(text_encoder_bits(), dense_bits(options = dense_options), source = "ram_rule")


def _chip_name() -> str:
    try:
        out = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 5,
        )
        return (out.stdout or "").strip()
    except Exception:  # noqa: BLE001
        return ""


def fp16_safe_on_mlx(family: Optional[DiffusionFamily], model_config: Optional[str]) -> bool:
    if family is None or not getattr(family, "fp16_incompatible", False):
        return True
    return (model_config or "") in (getattr(family, "mlx_fp16_configs", ()) or ())


def compute_precision_name(
    chip: Optional[str] = None,
    family: Optional[DiffusionFamily] = None,
    model_config: Optional[str] = None,
) -> str:
    """M1 / M2 lack native bf16, so fp16 there, unless the family's config overflows fp16."""
    raw = os.environ.get("UNSLOTH_DIFFUSION_MLX_PRECISION", "auto").strip().lower()
    if raw in ("fp16", "float16", "half"):
        return "float16"
    if raw in ("bf16", "bfloat16"):
        return "bfloat16"
    name = (chip if chip is not None else _chip_name()).lower()
    if not ("apple m1" in name or "apple m2" in name):
        return "bfloat16"
    return "float16" if fp16_safe_on_mlx(family, model_config) else "bfloat16"


# Untiled VAE decode peak above the weights, fitted on mflux's Z-Image VAE in bf16.
_VAE_DECODE_FIXED_BYTES = int(0.44 * 1024**3)
_VAE_DECODE_BYTES_PER_PIXEL = 6350
VAE_TILING_ENV = "UNSLOTH_DIFFUSION_MLX_VAE_TILING"


# mflux >= 0.24 decode peaks above the weights: whole image (upper bound) and 128-row strips.
_FULL_DECODE_FIXED_BYTES = int(1.40 * 1024**3)
_FULL_DECODE_BYTES_PER_PIXEL = 5875
_STRIP_DECODE_FIXED_BYTES = int(0.15 * 1024**3)
_STRIP_DECODE_BYTES_PER_PIXEL = 1188


def untiled_decode_bytes(width: int, height: int) -> int:
    return _VAE_DECODE_FIXED_BYTES + _VAE_DECODE_BYTES_PER_PIXEL * int(width) * int(height)


def full_decode_bytes(width: int, height: int) -> int:
    return _FULL_DECODE_FIXED_BYTES + _FULL_DECODE_BYTES_PER_PIXEL * int(width) * int(height)


def strip_decode_bytes(width: int, height: int) -> int:
    return _STRIP_DECODE_FIXED_BYTES + _STRIP_DECODE_BYTES_PER_PIXEL * int(width) * int(height)


def vae_tiling_needed(
    width: int,
    height: int,
    free_bytes: Optional[int],
    whole_image_bytes: Optional[int] = None,
) -> bool:
    """Tile only if a whole-image decode won't fit: unified memory pages, not fails. VAE_TILING_ENV overrides."""
    raw = os.environ.get(VAE_TILING_ENV, "").strip().lower()
    if raw in ("1", "on", "true", "yes"):
        return True
    if raw in ("0", "off", "false", "no"):
        return False
    if free_bytes is None:
        return False
    if whole_image_bytes is None:
        whole_image_bytes = untiled_decode_bytes(width, height)
    return whole_image_bytes > free_bytes


def _mflux_decodes_in_strips() -> bool:
    """Strips need mflux >= 0.24; read from metadata so planning never imports mflux."""
    try:
        from importlib.metadata import version
        major, minor = (int(part) for part in version("mflux").split(".")[:2])
    except Exception:  # noqa: BLE001 -- not installed, or a version it cannot parse
        return False
    return (major, minor) >= (0, 24)


def release_text_encoder_enabled() -> bool:
    value = os.environ.get("UNSLOTH_DIFFUSION_MLX_RELEASE_TE", "1").strip().lower()
    return value not in ("0", "false", "no", "off")


def _quantize_text_encoder(nn: Any, encoder: Any, bits: int) -> None:
    def _quantizable(_path, module):
        weight = getattr(module, "weight", None)
        return (
            hasattr(module, "to_quantized")
            and weight is not None
            and weight.shape[-1] % _TE_GROUP_SIZE == 0
        )

    nn.quantize(encoder, group_size = _TE_GROUP_SIZE, bits = bits, class_predicate = _quantizable)


def _te_snapshot_path(model_path: str, te_bits: Optional[int]) -> str:
    # Keyed on the linked base snapshot: a new base revision relinks text_encoder/ every load.
    source = hashlib.sha1(str((Path(model_path) / "text_encoder").resolve()).encode()).hexdigest()
    return str(
        Path(model_path) / f"unsloth_text_encoder_q{te_bits or 16}-{source[:12]}.safetensors"
    )


def release_buffer_cache(mx: Any) -> None:
    """Synchronize first: clearing with work in flight can free buffers the GPU still writes. Must not raise."""
    try:
        mx.synchronize()
    except Exception as exc:  # noqa: BLE001
        logger.debug("mlx_diffusion.drain_skipped: %s", exc)
    try:
        mx.clear_cache()
    except Exception as exc:  # noqa: BLE001
        logger.debug("mlx_diffusion.clear_cache_skipped: %s", exc)


def int8_prefill_mode() -> tuple[str, Optional[str]]:
    """Unset is off: int8 activations redraw fine detail for a small speedup."""
    raw = os.environ.get(INT8_PREFILL_ENV)
    value = (raw or "").strip().lower()
    if value == "":
        return "off", raw
    if value == "auto":
        return "auto", raw
    if value in ("1", "on", "true", "yes"):
        return "on", raw
    if value in ("0", "off", "false", "no"):
        return "off", raw
    logger.warning(
        "mlx_diffusion.int8_prefill: %s=%r is not auto|1|0; leaving it off", INT8_PREFILL_ENV, raw
    )
    return "off", raw


def _int8_prefill_zoo() -> tuple[Any, str]:
    try:
        zoo = importlib.import_module("unsloth_zoo.mlx.inference")
    except Exception as exc:  # noqa: BLE001 -- no zoo, no mlx, or a broken install: stock path
        return None, f"zoo_unavailable: {type(exc).__name__}: {exc}"
    try:
        takes_flag = "int8_prefill" in inspect.signature(zoo.nax_quantized_linear).parameters
    except Exception:  # noqa: BLE001
        takes_flag = False
    if not takes_flag or not callable(getattr(zoo, "int8_prefill_available", None)):
        return None, "unsupported_zoo"
    return zoo, ""


def resolve_int8_prefill(runtime: Any, model: Any) -> tuple[dict[str, Any], Optional[Callable]]:
    """Never fails the load: any failure leaves the model on the stock path with the reason recorded."""
    mode, _raw = int8_prefill_mode()
    info: dict[str, Any] = {
        "mode": mode,
        "requested": mode != "off",
        "engaged": False,
        "projections": 0,
        "verified_shapes": 0,
        "reason": "",
    }
    if mode == "off":
        info["reason"] = "disabled"
        return info, None
    loud = logger.warning if mode == "on" else logger.info

    def _off(reason: str) -> tuple[dict[str, Any], None]:
        info["reason"] = reason
        loud("mlx_diffusion.int8_prefill_off: %s", reason)
        return info, None

    transformer = getattr(model, "transformer", None)
    preverify = getattr(runtime, "int8_prefill_preverify", None)
    if transformer is None or not callable(preverify):
        return _off("unsupported_runtime")
    zoo, why = _int8_prefill_zoo()
    if zoo is None:
        return _off(why)
    from utils.utils import is_metal_queue_dead

    try:
        verdict = zoo.int8_prefill_available(transformer)
        available, reason, projections = (
            bool(verdict[0]),
            str(verdict[1] or ""),
            int(verdict[2] or 0),
        )
    except Exception as exc:  # noqa: BLE001
        if is_metal_queue_dead(exc):
            raise
        return _off(f"probe_failed: {type(exc).__name__}: {exc}")
    info["projections"] = projections
    if not available:
        return _off(reason or "unavailable")
    scope = zoo.nax_quantized_linear
    was_training = getattr(transformer, "training", None)

    def _restore() -> None:
        if was_training is not None and hasattr(transformer, "train"):
            try:
                transformer.train(bool(was_training))
            except Exception:  # noqa: BLE001
                pass

    try:
        transformer.eval()
        checked = preverify(model, scope) or {}
    except Exception as exc:  # noqa: BLE001
        if is_metal_queue_dead(exc):
            raise
        _restore()
        info["reason"] = f"preverify_failed: {type(exc).__name__}: {exc}"
        logger.warning("mlx_diffusion.int8_prefill_off: %s", info["reason"])
        return info, None
    info["verified_shapes"] = int(checked.get("verified") or 0)
    info["shapes"] = int(checked.get("shapes") or 0)
    if checked.get("projections"):
        info["projections"] = int(checked["projections"])
    if not info["verified_shapes"]:
        _restore()
        return _off("verify_failed")
    info["engaged"] = True
    logger.info(
        "mlx_diffusion.int8_prefill_on: projections=%d shapes=%d/%d",
        info["projections"],
        info["verified_shapes"],
        info["shapes"],
    )
    return info, scope


def _int8_prefill_resolved(info: Optional[dict[str, Any]]) -> dict[str, Any]:
    info = info or {}
    mode = info.get("mode", "auto")
    raw = os.environ.get(INT8_PREFILL_ENV)
    engaged = bool(info.get("engaged"))
    reason = info.get("reason") or ""
    if mode == "on" and not engaged:
        failed = reason.startswith(("preverify_failed", "verify_failed", "probe_failed"))
        status = "fell_back" if failed else "unsupported"
    else:
        status = "applied"
    return {
        "value": engaged,
        "requested": raw if raw not in (None, "") else None,
        "source": "explicit" if raw not in (None, "") else "auto",
        "status": status,
        "reason": (
            f"int8 activations on {info.get('projections', 0)} DiT projections"
            if engaged
            else reason
        ),
    }


# LyCORIS LoKr tensors sit under the same module stem a LoRA's lora_B / lora_up does.
_LOKR_SUFFIXES = (
    "lokr_w1",
    "lokr_w2",
    "lokr_w1_a",
    "lokr_w1_b",
    "lokr_w2_a",
    "lokr_w2_b",
    "lokr_t2",
)
_LORA_UP_SUFFIXES = (
    ".lora_B.weight",
    ".lora_B.default.weight",
    ".lora_up.weight",
    ".lora_up.default.weight",
    ".lora.up.weight",
)


def _adapter_keys(path: str) -> list[str]:
    import struct
    with open(path, "rb") as fh:
        (n,) = struct.unpack("<Q", fh.read(8))
        if n > 100_000_000:
            raise ValueError(f"{Path(path).name}: implausible safetensors header")
        header = json.loads(fh.read(n))
    return [key for key in header if key != "__metadata__"]


def adapter_has_lokr(path: str) -> bool:
    return any(key.rsplit(".", 1)[-1] in _LOKR_SUFFIXES for key in _adapter_keys(path))


def _plain_lora_name(name: str) -> str:
    from core.inference.diffusion_lora import native_lora_key
    from core.inference.diffusion_lora_files import _strip

    name = _strip(native_lora_key(name, "z-image")).replace(".default.", ".")
    name = name.replace(".attention.out.", ".attention.to_out.0.")
    name = re.sub(r"\.lora(?:_A|\.down)(?=\.|$)", ".lora_down", name)
    name = re.sub(r"\.lora(?:_B|\.up)(?=\.|$)", ".lora_up", name)
    return re.sub(r"(\.lora_(?:down|up))$", r"\1.weight", name)


def with_published_names(targets: list[Any], keys: list[str]) -> list[Any]:
    """mflux skips a layer spelled in a way it does not list: add the spellings of this file that it lacks."""
    import dataclasses

    fields = ("possible_up_patterns", "possible_down_patterns", "possible_alpha_patterns")
    names = {
        re.sub(r"((?:layers|refiner)[._])\d+", r"\1{block}", key, count = 1): None for key in keys
    }
    known, filled = set(), set()
    for target in targets:
        for field in fields:
            for pattern in getattr(target, field):
                spellings = {pattern, pattern.removesuffix(".weight")}
                known |= spellings
                if not names.keys().isdisjoint(spellings):
                    filled.add((target.model_path, field))
    missing: dict[str, str] = {}
    for name in names:
        if name not in known:
            missing.setdefault(_plain_lora_name(name.replace("{block}", "0")), name)
    if not missing:
        return targets
    out = []
    for target in targets:
        added = {}
        for field in fields:
            have = getattr(target, field)
            if (target.model_path, field) not in filled:
                plain = dict.fromkeys(_plain_lora_name(p.replace("{block}", "0")) for p in have)
                have = have + [missing[name] for name in plain if name in missing]
            added[field] = have
        out.append(dataclasses.replace(target, **added))
    return out


def _lycoris_names(stem: str) -> list[str]:
    """Includes the lycoris__ spelling, which mflux's Flux mapping reads."""
    if stem.startswith("lora_unet_"):
        rest = stem[len("lora_unet_") :]
    else:
        rest = stem
        for prefix in ("diffusion_model.", "transformer."):
            if rest.startswith(prefix):
                rest = rest[len(prefix) :]
                break
        rest = rest.replace(".", "_")
    return ["lycoris_" + rest, "lycoris__" + rest]


def with_lokr_patterns(targets: list[Any]) -> list[Any]:
    """mflux 0.22/0.24 Z-Image mapping names only LoRA tensors. Fused qkv gets no LoKr: factors can't be split."""
    import dataclasses

    out = []
    for target in targets:
        if (
            target.up_transform is not None
            or target.down_transform is not None
            or target.possible_lokr_w1_patterns
            or target.possible_lokr_w2_patterns
        ):
            out.append(target)
            continue
        stems: list[str] = []
        for pattern in target.possible_up_patterns:
            for suffix in _LORA_UP_SUFFIXES:
                if not pattern.endswith(suffix):
                    continue
                stem = pattern[: -len(suffix)]
                names = [stem, *_lycoris_names(stem)]
                stems.extend(name for name in names if name not in stems)
                break
        if not stems:
            out.append(target)
            continue
        alpha = list(target.possible_alpha_patterns)
        alpha.extend(f"{stem}.alpha" for stem in stems if f"{stem}.alpha" not in alpha)
        out.append(
            dataclasses.replace(
                target,
                possible_alpha_patterns = alpha,
                possible_lokr_w1_patterns = [f"{stem}.lokr_w1" for stem in stems],
                possible_lokr_w2_patterns = [f"{stem}.lokr_w2" for stem in stems],
            )
        )
    return out


# Every tensor name mflux's LoRALoader derives from a lokr_w1 / lokr_w2 pattern.
_LOKR_FACTORS = {
    "lokr_w1": ("lokr_w1", "lokr_w1_a", "lokr_w1_b"),
    "lokr_w2": ("lokr_w2", "lokr_w2_a", "lokr_w2_b", "lokr_t2"),
}
_FUSED_QKV = re.compile(r"(?:^|[._])attention[._]qkv\.")


def check_lokr_adapter(path: str, targets: list[Any]) -> None:
    """Refuse a LoKr file mflux would only partly apply (it skips unnamed tensors with a warning)."""
    name = Path(path).name
    keys = _adapter_keys(path)
    lokr = sorted(key for key in keys if key.rsplit(".", 1)[-1] in _LOKR_SUFFIXES)
    if not lokr:
        return
    dora = sorted(key for key in keys if key.endswith(".dora_scale"))
    if dora:
        # mflux applies the user scale and alpha / dim outside the DoRA norm, LyCORIS inside it.
        raise ValueError(
            f"{name}: LoKr modules trained with DoRA (dora_scale) are not supported "
            f"({len(dora)} tensors, e.g. {dora[0]})"
        )
    fused = [key for key in lokr if _FUSED_QKV.search(key)]
    if fused:
        raise ValueError(
            f"{name}: a fused attention.qkv LoKr layer cannot be split into to_q / to_k / to_v "
            f"({len(fused)} tensors, e.g. {fused[0]})"
        )
    alternatives = []
    for target in targets:
        for patterns, full in (
            (target.possible_lokr_w1_patterns, "lokr_w1"),
            (target.possible_lokr_w2_patterns, "lokr_w2"),
        ):
            for pattern in patterns:
                if not pattern.endswith("." + full):
                    alternatives.append(pattern)
                    continue
                base = pattern[: -len(full)]
                alternatives.extend(base + factor for factor in _LOKR_FACTORS[full])
    # mflux's _match_pattern fills {block} with a number from the key, without leading zeros.
    regex = re.compile(
        "|".join(
            re.escape(p).replace(re.escape("{block}"), "(?:0|[1-9][0-9]*)")
            for p in dict.fromkeys(alternatives)
        )
    )
    unmatched = [key for key in lokr if not regex.fullmatch(key)]
    if unmatched:
        raise ValueError(
            f"{name}: {len(unmatched)} LoKr tensors name no layer of this model "
            f"(e.g. {unmatched[0]}); the rest would apply only part of the adapter"
        )


_LOKR_INIT_PARAMS = (
    "linear",
    "output_dims",
    "input_dims",
    "lokr_w1",
    "lokr_w2",
    "dora_scale",
    "scale",
)


@contextmanager
def exact_lokr_width(lokr_cls: type, quantized_cls: type):
    """mflux's from_linear uses packed_cols * (32 // bits), which is wrong for 5-bit layers."""
    try:
        params = tuple(inspect.signature(lokr_cls.__init__).parameters)[1:]
    except (TypeError, ValueError):
        params = ()
    original = lokr_cls.__dict__.get("from_linear")
    if params != _LOKR_INIT_PARAMS or not isinstance(original, staticmethod):
        yield False  # another mflux layout: leave its own sizing alone
        return

    def from_linear(
        linear,
        lokr_w1,
        lokr_w2,
        dora_scale = None,
        scale = 1.0,
    ):
        output_dims, input_dims = linear.weight.shape
        if isinstance(linear, quantized_cls):
            input_dims = input_dims * 32 // linear.bits
        return lokr_cls(
            linear = linear,
            output_dims = output_dims,
            input_dims = input_dims,
            lokr_w1 = lokr_w1,
            lokr_w2 = lokr_w2,
            dora_scale = dora_scale,
            scale = scale,
        )

    lokr_cls.from_linear = staticmethod(from_linear)
    try:
        yield True
    finally:
        lokr_cls.from_linear = original


def _set_text_window(model: Any, prompts: list) -> None:
    """mflux cuts a Z-Image prompt at 512 tokens: widen the window for a longer one."""
    from core.inference.diffusion_text_length import (
        ZIMAGE_DEFAULT_TOKENS,
        zimage_sequence_length,
    )
    try:
        tokenizer = model.tokenizers["z_image"]
        positions = model.transformer.rope_embedder.freqs_cis[0].shape[0]
        length = zimage_sequence_length(tokenizer.tokenizer, [p or "" for p in prompts], positions)
        tokenizer.max_length = length or ZIMAGE_DEFAULT_TOKENS
    except Exception as exc:  # noqa: BLE001 - another mflux layout keeps its own window
        logger.debug("mlx_diffusion.text_window: %s", exc)


class MfluxRuntime:
    """The only code that imports mlx / mflux; tests replace it through backend.runtime_factory."""

    def build(
        self,
        model_path: str,
        *,
        model_config: str,
        precision: str,
        te_bits: Optional[int],
        cancel_event: Optional[threading.Event] = None,
    ) -> Any:
        import mlx.core as mx
        import mlx.nn as nn
        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.z_image import ZImage

        def check_cancelled() -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise MlxCancelled("cancelled")

        check_cancelled()
        config = getattr(ModelConfig, model_config.replace("-", "_"))()
        model = ZImage(
            model_config = config,
            model_path = model_path,
            quantize = None,
            compute_precision = mx.float16 if precision == "float16" else None,
        )
        check_cancelled()
        if te_bits:
            _quantize_text_encoder(nn, model.text_encoder, te_bits)
        # Materialize in slices so peak memory stays near the quantized size, not the bf16 checkpoint.
        from mlx.utils import tree_flatten

        for component in (model.transformer, model.vae, model.text_encoder):
            arrays = [a for _name, a in tree_flatten(component.parameters())]
            for start in range(0, len(arrays), 32):
                check_cancelled()
                mx.eval(arrays[start : start + 32])
        check_cancelled()
        mx.eval(model.parameters())
        model._unsloth_te_bits = te_bits
        try:  # mflux without this module cannot rebuild the encoder, so never release it
            importlib.import_module("mflux.models.z_image.model.z_image_text_encoder.text_encoder")
        except ImportError:
            model._unsloth_te_snapshot = None
        else:
            model._unsloth_te_snapshot = _te_snapshot_path(model_path, te_bits)
        return model

    def release_text_encoder(self, model: Any) -> bool:
        import mlx.core as mx
        from mlx.utils import tree_flatten

        snapshot = getattr(model, "_unsloth_te_snapshot", None)
        if not snapshot or getattr(model, "text_encoder", None) is None:
            return False
        path = Path(snapshot)
        if not path.exists() and not link_from_another_copy(path):
            tmp = path.with_name(path.name + ".partial.safetensors")
            try:
                mx.save_safetensors(str(tmp), dict(tree_flatten(model.text_encoder.parameters())))
                os.replace(tmp, path)
            except Exception as exc:  # noqa: BLE001 -- keep the encoder, never fail the render
                tmp.unlink(missing_ok = True)
                model._unsloth_te_snapshot = None
                logger.warning(
                    "mlx_diffusion.te_snapshot_failed: keeping the text encoder: %s", exc
                )
                return False
        model.text_encoder = None
        gc.collect()
        release_buffer_cache(mx)
        return True

    def restore_text_encoder(self, model: Any) -> None:
        import mlx.core as mx
        import mlx.nn as nn
        from mflux.models.z_image.model.z_image_text_encoder.text_encoder import TextEncoder

        t0 = time.perf_counter()
        encoder = TextEncoder()
        bits = getattr(model, "_unsloth_te_bits", None)
        if bits:
            _quantize_text_encoder(nn, encoder, bits)
        encoder.load_weights(str(model._unsloth_te_snapshot))
        mx.eval(encoder.parameters())
        model.text_encoder = encoder
        self.last_te_restore_s = round(time.perf_counter() - t0, 3)

    def materialize(self, value: Any) -> None:
        import mlx.core as mx
        mx.eval([v for v in (value if isinstance(value, tuple) else (value,)) if v is not None])

    def int8_prefill_preverify(self, model: Any, scope: Callable) -> dict[str, int]:
        """Runs eagerly because the zoo's first-use check cannot run inside mflux's mx.compile."""
        import mlx.core as mx
        import mlx.nn as nn

        transformer = model.transformer
        seen: dict[tuple, tuple[Any, int, int, Any]] = {}
        projections = 0
        with scope(transformer, int8_prefill = True):
            for _name, module in transformer.named_modules():
                if not isinstance(module, nn.QuantizedLinear):
                    continue
                rows = int(getattr(module, "_unsloth_nax_int8_prefill_rows", 0) or 0)
                if not rows:
                    continue
                projections += 1
                weight, dtype = module.weight, module.scales.dtype
                k_dim = weight.shape[-1] * 32 // module.bits
                key = ("dense", weight.shape[0], k_dim, module.group_size, module.bits, dtype)
                seen.setdefault(key, (module, max(rows, _INT8_PREVERIFY_ROWS), k_dim, dtype))
            rng = mx.random.key(
                0
            )  # leaves the global generator, and with it the render seeds, alone
            for module, rows, k_dim, dtype in seen.values():
                mx.eval(module(mx.random.normal((1, rows, k_dim), key = rng).astype(dtype)))
        verified = getattr(sys.modules.get(scope.__module__), "_NAX_INT8_QMM_VERIFIED", None)
        if isinstance(verified, dict):
            ok = sum(1 for key in seen if verified.get(key) is True)
        else:  # a zoo that keeps its checks elsewhere: trust the scope
            ok = len(seen)
        return {"shapes": len(seen), "verified": ok, "projections": projections}

    def apply_loras(self, model: Any, loras: list[tuple[str, float]]) -> None:
        """LoRAs stay unbaked, since baking requantizes; [] restores the base layers."""
        import mlx.core as mx
        from core.inference.diffusion_lora import _check_native_lora
        from mflux.models.common.lora.mapping.lora_loader import LoRALoader
        from mflux.models.z_image.weights.z_image_lora_mapping import ZImageLoRAMapping

        self.strip_loras(model)
        if not loras:
            return
        mapping = ZImageLoRAMapping.get_mapping()
        lokr = any(adapter_has_lokr(path) for path, _scale in loras)
        try:
            with ExitStack() as stack:
                if lokr:
                    # Only for LoKr files, so a plain LoRA keeps mflux's stock mapping and sizing.
                    import mlx.nn as nn
                    from mflux.models.common.lora.layer.linear_lokr_layer import LoKrLinear

                    mapping = with_lokr_patterns(mapping)
                    for path, _scale in loras:
                        check_lokr_adapter(path, mapping)
                    stack.enter_context(exact_lokr_width(LoKrLinear, nn.QuantizedLinear))
                for path, scale in loras:
                    keys = _adapter_keys(path)
                    _check_native_lora(
                        dict.fromkeys(keys, {}), "z-image", Path(path).name, engine = "MLX"
                    )
                    LoRALoader.load_and_apply_lora(
                        lora_mapping = with_published_names(mapping, keys),
                        transformer = model.transformer,
                        lora_paths = [path],
                        lora_scales = [float(scale)],
                        bake_lora = False,
                    )
            mx.eval(model.transformer.parameters())
        except BaseException:
            self.strip_loras(model)
            raise

    def strip_loras(self, model: Any) -> None:
        from mflux.models.common.lora.layer.fused_linear_lora_layer import FusedLoRALinear
        from mflux.models.common.lora.layer.linear_lokr_layer import LoKrLinear
        from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear
        from mflux.models.common.lora.mapping.lora_loader import LoRALoader

        transformer = model.transformer
        wrapped = [
            name
            for name, module in transformer.named_modules()
            if isinstance(module, (LoRALinear, LoKrLinear, FusedLoRALinear))
        ]
        # A fused layer lists its adapters as children: restore only the outermost wrapper.
        for name in wrapped:
            if any(name.startswith(outer + ".") for outer in wrapped):
                continue
            module = LoRALoader._get_target_module(transformer, name)
            base = module.base_linear if isinstance(module, FusedLoRALinear) else module.linear
            LoRALoader._replace_target_module(transformer, name, base)

    def generate(
        self,
        model: Any,
        *,
        prompt: str,
        negative_prompt: Optional[str],
        seed: int,
        steps: int,
        width: int,
        height: int,
        guidance: Optional[float],
        on_step: Callable[[int], None],
    ) -> Any:
        import mlx.core as mx
        from mflux.utils.exceptions import StopImageGenerationException

        class _StepCallback:
            def call_in_loop(self, t, seed, prompt, latents, config, time_steps):  # noqa: ARG002
                mx.eval(latents)
                try:
                    on_step(int(t) + 1)
                except MlxCancelled as exc:
                    raise StopImageGenerationException(str(exc)) from exc

        self._plan_vae_tiling(model, width, height)
        callback = _StepCallback()
        model.callbacks.register(callback)
        cancelled = False
        image = None
        try:
            image = model.generate_image(
                seed = int(seed),
                prompt = prompt,
                negative_prompt = negative_prompt,
                num_inference_steps = int(steps),
                width = int(width),
                height = int(height),
                guidance = guidance,
            ).image
        except StopImageGenerationException as exc:
            # The unwound mflux frames hold the model; uncleared, it survives unload().
            drop_exception_frames(exc)
            cancelled = True
        except BaseException as exc:
            # Same for a real failure, but keep the traceback for the caller's log.
            clear_exception_locals(exc)
            raise
        finally:
            try:
                model.callbacks.in_loop.remove(callback)
            except (AttributeError, ValueError):
                pass
            # Cached activations are idle system RAM on unified memory; live weights are untouched.
            release_buffer_cache(mx)
        if cancelled:
            raise MlxCancelled("cancelled")
        return image

    def free_working_set_bytes(self) -> Optional[int]:
        """Metal working set minus live MLX, capped by system headroom less a chat worker's reserved growth."""
        import mlx.core as mx

        try:
            info = mx.device_info()
            budget = int(info.get("max_recommended_working_set_size") or 0)
        except Exception:  # noqa: BLE001 -- no Metal reading: leave the decode untiled
            return None
        if budget <= 0:
            return None
        free = budget - int(mx.get_active_memory())
        try:
            from core.inference.gpu_residency import shared_metal_headroom_bytes
            shared = shared_metal_headroom_bytes()
        except Exception:  # noqa: BLE001 -- this process's reading alone, as before
            shared = None
        return free if shared is None else min(free, shared)

    def _plan_vae_tiling(self, model: Any, width: int, height: int) -> None:
        try:
            from core.inference.gpu_residency import metal_media_priced

            # A chat model may join mid-generation on the reserved low-memory headroom.
            priced = metal_media_priced()
        except Exception:  # noqa: BLE001
            priced = False
        vae = getattr(model, "vae", None)
        if isinstance(getattr(vae, "decode_mode", None), str):
            # mflux >= 0.24 ignores tiling; decode_mode picks whole image or strips.
            from mflux.models.common.vae.block_decoder import VAEBlockDecoder

            strips = vae_tiling_needed(
                width,
                height,
                0 if priced else self.free_working_set_bytes(),
                whole_image_bytes = full_decode_bytes(width, height),
            )
            vae.decode_mode = (
                VAEBlockDecoder.LOW_MEMORY if strips else VAEBlockDecoder.FULL_PRECISION
            )
            model.tiling_config = None
            self.last_vae_tiled = strips
            return
        from mflux.models.common.vae.tiling_config import TilingConfig

        tiled = TilingConfig.may_tile_implicitly(model) and vae_tiling_needed(
            width, height, 0 if priced else self.free_working_set_bytes()
        )
        model.tiling_config = TilingConfig() if tiled else None
        self.last_vae_tiled = tiled

    def vae_tiled(self) -> bool:
        return bool(getattr(self, "last_vae_tiled", False))

    def decodes_in_strips(self) -> bool:
        return _mflux_decodes_in_strips()

    def cache_text_encodings(
        self,
        model: Any,
        size: int = _ENCODING_CACHE_SIZE,
    ) -> None:
        original = model._encode_prompts
        cache: OrderedDict = OrderedDict()
        release = release_text_encoder_enabled()

        def _cached(*, prompt, negative_prompt, guidance):
            cfg = float(guidance or 0.0) > 1.0
            key = (prompt, negative_prompt if cfg else None, cfg)
            if key in cache:
                cache.move_to_end(key)
                return cache[key]
            if getattr(model, "text_encoder", None) is None:
                self.restore_text_encoder(model)
            _set_text_window(model, [prompt, negative_prompt] if cfg else [prompt])
            value = original(prompt = prompt, negative_prompt = negative_prompt, guidance = guidance)
            if release:
                # Materialized first: lazy embeddings would keep the encoder's weights alive.
                self.materialize(value)
                self.release_text_encoder(model)
            cache[key] = value
            while len(cache) > size:
                cache.popitem(last = False)
            return value

        model._encode_prompts = _cached

    def free(self) -> None:
        gc.collect()
        try:
            import mlx.core as mx
        except Exception:  # noqa: BLE001
            return
        release_buffer_cache(mx)

    def supports_guidance(self, model: Any) -> bool:
        return bool(getattr(getattr(model, "model_config", None), "supports_guidance", False))


@dataclass
class _MlxState:
    repo_id: str
    display_repo_id: Optional[str]
    gguf_filename: str
    base_repo: str
    family: DiffusionFamily
    model: Any
    model_config: str
    precision: str
    te_bits: Optional[int]
    dense_bits: int
    convert_dir: str
    timings: dict = field(default_factory = dict)
    gguf_path: Optional[str] = None
    hf_token: Optional[str] = None
    loras: tuple = ()
    lora_files: dict = field(default_factory = dict)
    load_lora_specs: tuple[tuple[str, float], ...] = ()
    int8_prefill: dict = field(default_factory = dict)
    int8_scope: Optional[Callable] = None
    # Dropped with the last user of this state, so a render that outlives an unload keeps its files.
    copy_lease: Any = None


@dataclass
class _MlxLoading:
    repo_id: str
    base_repo: str
    fetch_repo: Optional[str] = None
    phase: str = "downloading"
    downloaded_bytes: int = 0
    expected_bytes: int = 0
    fraction: float = 0.0
    error: Optional[str] = None


@dataclass
class _MlxGen:
    total_steps: int
    step: int = 0
    first_step_at: float = 0.0
    eta_seconds: Optional[float] = None


def _snapshot_revision(path: str) -> Optional[str]:
    parts = Path(path).parts
    if "snapshots" in parts:
        index = parts.index("snapshots")
        if index + 1 < len(parts):
            return parts[index + 1]
    return None


def fetch_gguf(
    repo_id: str,
    gguf_filename: str,
    hf_token: Optional[str],
    *,
    cancel_event: threading.Event,
    local_files_only: bool,
) -> str:
    local_root = Path(repo_id).expanduser()
    if local_root.exists():
        return str(resolve_local_gguf_child(local_root, gguf_filename))
    from utils.hf_xet_fallback import hf_hub_download_with_xet_fallback

    return hf_hub_download_with_xet_fallback(
        repo_id,
        gguf_filename,
        hf_token,
        cancel_event = cancel_event,
        reuse_other_cache_root = True,
        local_files_only = local_files_only,
    )


def _holds_base_components(snapshot: str) -> bool:
    root = Path(snapshot)
    if not all((root / sub).is_dir() for sub in _LINKED_SUBDIRS):
        return False
    if not all(
        (root / "tokenizer" / f).is_file() for f in ("tokenizer.json", "tokenizer_config.json")
    ):
        return False
    for sub in ("text_encoder", "vae"):
        folder = root / sub
        shards: set[str] = set()
        for index in folder.glob("*.safetensors.index.json"):
            if index.name.startswith("._"):
                continue
            try:
                shards.update(json.loads(index.read_text(encoding = "utf-8"))["weight_map"].values())
            except (OSError, ValueError, KeyError, AttributeError):
                return False
        if shards:
            if not all((folder / shard).is_file() for shard in shards):
                return False
        elif not any(not p.name.startswith("._") for p in folder.glob("*.safetensors")):
            return False
    return True


def _offline_cache_enabled() -> bool:
    return os.environ.get("UNSLOTH_DIFFUSION_MLX_OFFLINE_CACHE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def fetch_base_snapshot(
    base_repo: str,
    hf_token: Optional[str],
    *,
    local_files_only: bool,
    cancel_event: Optional[threading.Event] = None,
) -> str:
    """Online, files go through the cancellable downloader, so an unload stops the transfer."""
    local_root = Path(base_repo).expanduser()
    if local_root.is_dir():
        return str(local_root)
    from huggingface_hub import snapshot_download

    if local_files_only:
        from huggingface_hub import constants
        from huggingface_hub.errors import LocalEntryNotFoundError
        from utils.hf_cache_settings import active_hf_hub_cache

        pinned: dict[tuple[str, str], str] = {}
        missing: Optional[Exception] = None
        incomplete: Optional[Exception] = None
        # The plan may have staged the mirror even when the upstream holds some weights: try both.
        repos = [prefer_ungated_mirror(base_repo, hf_token), base_repo]
        if not os.environ.get("UNSLOTH_DIFFUSION_NO_MIRROR", "").strip():
            repos.append(mirror_repo(base_repo))
        for repo in dict.fromkeys(r for r in repos if r):
            for cache_dir in dict.fromkeys((active_hf_hub_cache(), constants.HF_HUB_CACHE)):
                try:
                    snapshot = snapshot_download(
                        repo,
                        allow_patterns = list(BASE_ALLOW_PATTERNS),
                        token = hf_token,
                        local_files_only = True,
                        cache_dir = cache_dir,
                    )
                except LocalEntryNotFoundError as exc:
                    missing = exc
                    # Online we fetch by info.sha, which leaves no refs/main on a fresh cache.
                    root = Path(cache_dir)
                    ref = root / ("models--" + repo.replace("/", "--")) / "refs" / "main"
                    if _offline_cache_enabled() and not ref.exists():
                        for rev in _cached_revisions(root, repo):
                            if not re.fullmatch(r"[0-9a-f]{40}", rev.name):
                                continue
                            if _holds_base_components(str(rev)):
                                pinned.setdefault((repo, rev.name), cache_dir)
                    continue
                if _holds_base_components(snapshot):
                    return snapshot
                incomplete = incomplete or LocalEntryNotFoundError(
                    f"'{repo}' is cached without a complete text_encoder / tokenizer / vae"
                )
        if len(pinned) == 1:
            # Never guess between revisions or assemble files across roots.
            (repo, revision), cache_dir = next(iter(pinned.items()))
            snapshot = snapshot_download(
                repo,
                revision = revision,
                allow_patterns = list(BASE_ALLOW_PATTERNS),
                token = hf_token,
                local_files_only = True,
                cache_dir = cache_dir,
            )
            if _holds_base_components(snapshot):
                return snapshot
        raise incomplete or missing
    import fnmatch

    from huggingface_hub import HfApi
    from utils.hf_xet_fallback import hf_hub_download_with_xet_fallback

    def _listing(repo: str) -> tuple[Any, list[str]]:
        info = HfApi().model_info(repo, token = hf_token, files_metadata = False)
        return info, [
            s.rfilename
            for s in info.siblings or ()
            if any(fnmatch.fnmatch(s.rfilename, pattern) for pattern in BASE_ALLOW_PATTERNS)
        ]

    info, wanted = _listing(base_repo)
    # Must match the repo the delegated download plan staged from.
    fetch_repo = prefer_ungated_mirror(base_repo, hf_token, files = wanted) if wanted else base_repo
    if fetch_repo != base_repo:
        info, wanted = _listing(fetch_repo)
    if not wanted:
        raise FileNotFoundError(f"'{fetch_repo}' has no text_encoder / tokenizer / vae files")
    from huggingface_hub import constants, try_to_load_from_cache
    from utils.hf_cache_settings import active_hf_hub_cache

    def _holds_all(root: str) -> bool:
        return all(
            isinstance(
                try_to_load_from_cache(fetch_repo, f, revision = info.sha, cache_dir = root), str
            )
            for f in wanted
        )

    from functools import partial

    from .diffusion_download_pool import run_downloads

    # One root for every file: mflux reads the three directories out of a single snapshot.
    cache_dir = active_hf_hub_cache()
    cached = _holds_all(cache_dir)
    if not cached and _holds_all(constants.HF_HUB_CACHE):
        cache_dir = constants.HF_HUB_CACHE
        cached = True

    def _fetch(filename: str, stop: threading.Event) -> str:
        return hf_hub_download_with_xet_fallback(
            fetch_repo,
            filename,
            hf_token,
            cancel_event = stop,
            revision = info.sha,
            cache_dir = cache_dir,
        )

    paths = run_downloads(
        [partial(_fetch, filename) for filename in wanted],
        cancel = cancel_event if cancel_event is not None else threading.Event(),
        cancelled = lambda: MlxCancelled("load cancelled"),
        workers = 1 if cached else None,
    )
    return str(Path(paths[0]).parents[len(Path(wanted[0]).parts) - 1])


def resolve_variant_base(
    repo_id: str,
    fam: DiffusionFamily,
    hf_token: Optional[str],
    gguf_filename: Optional[str],
    *,
    fallback: str,
    local_files_only: bool = False,
) -> str:
    """Same base as the diffusers loader: trusted base_model tag, variant name, default; cache-only: recorded first."""
    if local_files_only or (_offline_cache_enabled() and hub_reachability.offline_mode()):
        from core.inference.diffusion_compat import klein_base_for_pick
        base = _cached_variant_base(repo_id, fam, gguf_filename, fallback)
        return klein_base_for_pick(fam, base, repo_id, gguf_filename, allow_network = False)
    if Path(repo_id).expanduser().exists():
        named = _named_mlx_base(fam, repo_id, gguf_filename)
        if named:
            return named
    try:
        from core.inference.diffusion import _hf_base_model, _resolve_base_repo
    except Exception as exc:  # noqa: BLE001 -- no diffusers stack: the family default stands
        logger.debug("mlx_diffusion.base_resolver_unavailable: %s", exc)
        return fallback
    named = _named_mlx_base(fam, repo_id, gguf_filename)
    try:
        # No card tag (none set, or the Hub read failed): the named variant decides, as offline.
        explicit = named if named and _hf_base_model(repo_id, hf_token) is None else None
        return _resolve_base_repo(repo_id, explicit, fam, hf_token, gguf_filename)
    except Exception as exc:  # noqa: BLE001 -- a metadata failure keeps the named variant or default
        logger.debug("mlx_diffusion.base_resolve_failed: %s", exc)
        return named or fallback


def _cached_variant_base(
    repo_id: str, fam: DiffusionFamily, gguf_filename: Optional[str], fallback: str
) -> str:
    candidates = {
        b.lower()
        for b in (
            fam.base_repo,
            *(getattr(fam, "named_variant_bases", ()) or ()),
            *(b for b, _name in getattr(fam, "mlx_model_config_by_base", ()) or ()),
        )
        if b
    }
    try:
        from hub.utils.companion_assets import read_companion_links
        recorded = read_companion_links().get(repo_id.strip().lower(), ())
    except Exception as exc:  # noqa: BLE001 -- no record: the name decides
        logger.debug("mlx_diffusion.companion_links_unreadable: %s", exc)
        recorded = ()
    named = _named_mlx_base(fam, repo_id, gguf_filename)
    for base in reversed(recorded):
        upstream = canonical_base(base)
        # A recorded family default may be an earlier offline fallback, so it cannot overrule a name.
        if upstream.lower() in candidates and not (
            named and upstream.lower() == fam.base_repo.lower()
        ):
            return upstream
    return named or named_variant_base(fam, repo_id, gguf_filename) or fallback


def _named_mlx_base(fam: DiffusionFamily, *names: Optional[str]) -> Optional[str]:
    """The longest spelling wins per name: a Turbo name also spells the undistilled Z-Image."""

    def fold(text: str) -> str:
        return "".join(c for c in text.lower() if c.isalnum())

    keyed = [
        (b, fold(b.rsplit("/", 1)[-1]))
        for b in (
            fam.base_repo,
            *(b for b, _name in getattr(fam, "mlx_model_config_by_base", ()) or ()),
        )
        if b
    ]
    found = None
    for name in reversed([n for n in names if n]):
        identity = fold(name.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1])
        hits = [(len(key), b) for b, key in keyed if key and key in identity]
        if hits:
            best = max(hits)[1]
            if best == fam.base_repo:
                return None
            found = found or best
    return found


def mlx_config_for_base(fam: DiffusionFamily, base: str) -> Optional[str]:
    """A local base directory is named by its folder."""
    named = _named_mlx_base(fam, base) if _is_local_path(base) else None
    return mlx_model_config_for(fam, named or base)


def _companion_mirror(base: str) -> Optional[str]:
    if os.environ.get("UNSLOTH_DIFFUSION_NO_MIRROR", "").strip():
        return None
    return mirror_repo(base)


def _link_base_components(model_dir: Path, base_dir: str) -> None:
    """Relinked every load: a new revision moves the snapshot."""
    for sub in _LINKED_SUBDIRS:
        source = Path(base_dir) / sub
        if not source.is_dir():
            raise FileNotFoundError(f"base repo snapshot has no {sub}/ directory")
        link = model_dir / sub
        if link.is_symlink() or link.is_file():
            link.unlink()
        elif link.is_dir():
            import shutil
            shutil.rmtree(link)
        os.symlink(str(source.resolve()), str(link), target_is_directory = True)


def _eta(total: int, step: int, first_at: float, now: float) -> Optional[float]:
    if step <= 1 or first_at <= 0 or total <= step:
        return 0.0 if total and step >= total else None
    per_step = (now - first_at) / (step - 1)
    return max(0.0, per_step * (total - step))


def _round16(value: Optional[int], default: int) -> int:
    v = int(value or default)
    return max(64, (v // 16) * 16)


class MlxDiffusionBackend:
    runs_off_torch_device = False

    def __init__(self, runtime_factory: Optional[Callable[[], Any]] = None) -> None:
        self._lock = threading.Lock()
        self._generate_lock = threading.Lock()
        self.runtime_factory = runtime_factory or MfluxRuntime
        self._runtime: Any = None
        self._state: Optional[_MlxState] = None
        self._loading: Optional[_MlxLoading] = None
        self._load_token = 0
        self._cancel_event = threading.Event()
        self._active_generate_cancel: Optional[threading.Event] = None
        self._active_generate_account: Optional[str] = None
        self._gen: Optional[_MlxGen] = None
        self._load_thread: Optional[threading.Thread] = None
        self._unloading = 0
        self._teardown_lock = threading.Lock()
        self._free_pending = False
        # Repos a cancelled load may still be reading until its worker is joined.
        self._draining_repos: dict[int, tuple[str, ...]] = {}
        self.last_timings: dict[str, Any] = {}
        diffusion_gc_settle.register_busy(self._gc_settle_busy)

    def _gc_settle_busy(self) -> bool:
        loading = self._loading
        return self._generate_lock.locked() or (loading is not None and loading.error is None)

    def _rt(self) -> Any:
        if self._runtime is None:
            self._runtime = self.runtime_factory()
        return self._runtime

    @property
    def is_loaded(self) -> bool:
        return self._state is not None

    @pauses_background_embedding
    @diffusion_gc_settle.quiet_load_request
    def begin_load(
        self,
        repo_id: str,
        *,
        local_files_only: bool = False,
        display_repo_id: Optional[str] = None,
        gguf_filename: Optional[str] = None,
        base_repo: Optional[str] = None,
        family_override: Optional[str] = None,
        hf_token: Optional[Union[str, bool]] = None,
        # Accepted and ignored: uniform route call.
        cpu_offload: bool = False,
        memory_mode: Optional[str] = None,
        speed_mode: Optional[str] = None,
        text_encoder_quant: Optional[str] = None,
        transformer_quant: Optional[str] = None,
        transformer_quant_fast_accum: Optional[bool] = None,
        transformer_prequant_path: Optional[str] = None,
        attention_backend: Optional[str] = None,
        transformer_cache: Optional[str] = None,
        transformer_cache_threshold: Optional[float] = None,
        model_kind: Optional[str] = None,
        loras: Optional[list[tuple[str, float]]] = None,
        gpu_ids: Optional[list[int]] = None,
        gpu_ordinal: Optional[int] = None,
        allow_oversized_load: bool = False,
        # Accepted and ignored: MLX has no Studio INT8 attention kernel and merges no LoRA for speed.
        int8_attention: Optional[str] = None,
        lora_fuse: Optional[str] = None,
        on_load_ready: Optional[Callable[[DiffusionFamily], None]] = None,
        **_ignored: Any,
    ) -> dict[str, Any]:
        if isinstance(hf_token, str):
            hf_token = hf_token.strip() or None
        if not gguf_filename:
            raise ValueError(
                "gguf_filename is required: the MLX engine loads GGUF checkpoints only."
            )
        if model_kind and model_kind != "gguf":
            raise ValueError("The MLX engine loads GGUF checkpoints only.")
        if _offline_cache_enabled() and hub_reachability.offline_mode():
            local_files_only = True
        fam = detect_family_for_pick(repo_id, gguf_filename, family_override)
        if fam is None:
            raise ValueError(
                f"'{repo_id}' is not a supported diffusion image model. Supported families: "
                f"{', '.join(supported_family_names())}."
            )
        if not family_mlx_supported(fam):
            raise ValueError(f"Family '{fam.name}' has no MLX implementation.")
        convertible, why = convert.quant_convertible(gguf_filename)
        if not convertible:
            raise ValueError(why or "This GGUF quant is not convertible to MLX.")
        if loras and not mlx_capabilities(fam.name).loras:
            raise ValueError(
                f"LoRA adapters are not supported on the MLX engine for {fam.name} yet."
            )
        base = resolve_base_repo(fam, base_repo)
        model_config = mlx_config_for_base(fam, base)
        with self._lock:
            if self._loading is not None and self._loading.error is None:
                raise RuntimeError("A diffusion load is already in progress.")
            if self._unloading:
                raise RuntimeError("A diffusion unload is in progress.")
            if self._active_generate_cancel is not None:
                self._active_generate_cancel.set()
            self._load_token += 1
            token = self._load_token
            cancel_event = threading.Event()
            self._cancel_event = cancel_event
            self._loading = _MlxLoading(
                repo_id = repo_id, base_repo = base, fetch_repo = _companion_mirror(base)
            )
            worker = account_thread(
                target = carry_media_hub_cache(hub_replay.carry(self._run_load)),
                kwargs = dict(
                    repo_id = repo_id,
                    display_repo_id = display_repo_id,
                    gguf_filename = gguf_filename,
                    base = base,
                    fam = fam,
                    model_config = model_config,
                    hf_token = hf_token,
                    local_files_only = local_files_only,
                    _load_token = token,
                    _cancel_event = cancel_event,
                    explicit_base = bool((base_repo or "").strip()),
                    loras = normalize_load_lora_specs(loras),
                    on_load_ready = on_load_ready,
                ),
                daemon = True,
            )
            self._load_thread = worker
            worker.start()
        return self.status()

    def _set_phase(
        self,
        token: int,
        phase: str,
        fraction: float = 0.0,
    ) -> None:
        with self._lock:
            if self._load_token == token and self._loading is not None:
                self._loading.phase = phase
                self._loading.fraction = fraction

    @_invalidates_gpu_memory("mlx diffusion load")
    @diffusion_gc_settle.quiet_load
    def _run_load(
        self,
        *,
        repo_id: str,
        display_repo_id: Optional[str],
        gguf_filename: str,
        base: str,
        fam: DiffusionFamily,
        model_config: str,
        hf_token: Optional[str],
        local_files_only: bool,
        _load_token: int,
        _cancel_event: threading.Event,
        explicit_base: bool = True,
        loras: Optional[tuple[tuple[str, float], ...]] = None,
        on_load_ready: Optional[Callable[[DiffusionFamily], None]] = None,
    ) -> None:
        timings: dict[str, Any] = {}
        model = state = displaced = lease = None
        building = published = False
        try:
            from utils.torch_warmup import hand_media_imports_to_load

            hand_media_imports_to_load("image load", logger)
            if not explicit_base:
                # The base_model card tag can name the undistilled base: resolve it before picking the mflux config.
                base = resolve_variant_base(
                    repo_id,
                    fam,
                    hf_token,
                    gguf_filename,
                    fallback = base,
                    local_files_only = local_files_only,
                )
                model_config = mlx_model_config_for(fam, base)
                with self._lock:
                    if self._load_token == _load_token and self._loading is not None:
                        self._loading.base_repo = base
                        self._loading.fetch_repo = _companion_mirror(base)
            t0 = time.perf_counter()
            gguf_path = fetch_gguf(
                repo_id,
                gguf_filename,
                hf_token,
                cancel_event = _cancel_event,
                local_files_only = local_files_only,
            )
            base_dir = fetch_base_snapshot(
                base,
                hf_token,
                local_files_only = local_files_only,
                cancel_event = _cancel_event,
            )
            timings["fetch_s"] = round(time.perf_counter() - t0, 3)
            if _cancel_event.is_set():
                return
            plan = plan_for_load(
                gguf_path,
                base_dir,
                headroom_bytes = decode_headroom_bytes(self._rt()),
                dense_options = dense_bit_options(fam, model_config),
            )
            bits = plan.dense_bits
            timings["quant_plan"] = plan.as_dict()
            if not plan.fits:
                logger.warning(
                    "mlx_diffusion.quant_plan_over_budget: planned %.2f GiB > working set %.2f GiB "
                    "even at te_bits=%s dense_bits=%s",
                    plan.planned_bytes / 1024**3,
                    plan.budget_bytes / 1024**3,
                    plan.te_bits,
                    plan.dense_bits,
                )
            revision = _snapshot_revision(gguf_path)
            if revision is None:
                st = os.stat(gguf_path)
                revision = f"local-{st.st_size}-{int(st.st_mtime)}"
            out_dir, lease = convert.claim_copy(
                convert.cache_dir_for(repo_id, revision, gguf_filename, dense_bits = bits),
                source_path = gguf_path,
            )
            self._set_phase(_load_token, "finalizing", 0.0)
            t1 = time.perf_counter()
            if convert.conversion_complete(out_dir, source_path = gguf_path):
                timings["convert_cached"] = True
            else:

                def _progress(done: int, total: int) -> None:
                    self._set_phase(_load_token, "finalizing", (done / total) if total else 0.0)

                summary = convert.convert_gguf_to_mflux(
                    gguf_path,
                    out_dir,
                    dense_bits = bits,
                    cancel_event = _cancel_event,
                    progress = _progress,
                )
                timings["convert_cached"] = False
                timings["convert_summary"] = {
                    k: v
                    for k, v in (summary or {}).items()
                    if isinstance(v, (int, float, str, dict))
                }
            timings["convert_s"] = round(time.perf_counter() - t1, 3)
            _link_base_components(Path(out_dir), base_dir)
            if _cancel_event.is_set():
                return
            precision = compute_precision_name(family = fam, model_config = model_config)
            te_bits = plan.te_bits
            t2 = time.perf_counter()
            runtime = self._rt()
            # Free the replaced model first: two resident DiTs do not fit a small Mac.
            with self._lock:
                displaced = self._state if self._load_token == _load_token else None
                if displaced is not None:
                    self._state = None
            if displaced is not None:
                del displaced
                with self._generate_lock:
                    pass
                runtime.free()
            if _cancel_event.is_set():
                return
            building = True
            # The runtime outlives its models, so the last decode's tiling must be reset.
            if hasattr(runtime, "last_vae_tiled"):
                runtime.last_vae_tiled = False
            model = runtime.build(
                str(out_dir),
                model_config = model_config,
                precision = precision,
                te_bits = te_bits,
                cancel_event = _cancel_event,
            )
            if _cancel_event.is_set():
                return
            runtime.cache_text_encodings(model)
            timings["build_s"] = round(time.perf_counter() - t2, 3)
            t3 = time.perf_counter()
            int8_info, int8_scope = resolve_int8_prefill(runtime, model)
            timings["int8_prefill_s"] = round(time.perf_counter() - t3, 3)
            state = _MlxState(
                repo_id = repo_id,
                display_repo_id = display_repo_id,
                gguf_filename = gguf_filename,
                base_repo = base,
                family = fam,
                model = model,
                model_config = model_config,
                precision = precision,
                te_bits = te_bits,
                dense_bits = bits,
                convert_dir = str(out_dir),
                timings = timings,
                gguf_path = str(gguf_path),
                hf_token = hf_token,
                load_lora_specs = normalize_load_lora_specs(loras),
                int8_prefill = int8_info,
                int8_scope = int8_scope,
                copy_lease = lease,
            )
            with self._lock:
                if self._load_token != _load_token:
                    superseded = True
                else:
                    superseded = False
                    self._state = state
                    self._loading = None
                    if on_load_ready is not None:
                        on_load_ready(fam)
            published = True
            if superseded:
                del state, model
                runtime.free()
                return
            logger.info(
                "mlx_diffusion.loaded: repo=%s gguf=%s config=%s precision=%s te_bits=%s dense_bits=%s "
                "int8_prefill=%s timings=%s",
                repo_id,
                gguf_filename,
                model_config,
                precision,
                te_bits,
                bits,
                int8_info,
                timings,
            )
            convert.remove_replaced_copies(out_dir, source_path = gguf_path)
        except Exception as exc:  # noqa: BLE001 -- surfaced via load_progress
            clear_exception_locals(exc)
            if self._load_token != _load_token or _cancel_event.is_set():
                return
            try:
                logger.error("mlx_diffusion.load_failed: %s", exc, exc_info = True)
            except Exception:  # noqa: BLE001 - an unencodable console must not lose the error the client polls for
                pass
            if self._state is not None:
                from .gpu_arbiter import DIFFUSION, restore_media_need, restore_owner_account
                from hub.services.models.account_access import restore_resident_metadata

                restore_owner_account(DIFFUSION)
                restore_media_need(DIFFUSION)
                restore_resident_metadata("diffusion")
            from utils.native_path_leases import redact_native_paths

            with self._lock:
                if self._load_token == _load_token and self._loading is not None:
                    self._loading.error = redact_native_paths(str(exc))
        finally:
            # A cached exception can retain this frame, keeping any model in its locals alive.
            model = state = displaced = lease = int8_scope = None
            if building and not published and self._runtime is not None:
                self._runtime.free()

    def download_plan(self, repo_id: str, **kwargs: Any) -> dict[str, Any]:
        """The diffusers GGUF plan stages the files this engine opens; its memory verdict does not apply."""
        from core.inference.diffusion import get_diffusion_backend

        kwargs["memory_verdict"] = False
        if not (kwargs.get("base_repo") or "").strip():
            gguf_filename = kwargs.get("gguf_filename")
            fam = detect_family_for_pick(repo_id, gguf_filename, kwargs.get("family_override"))
            if fam is not None and gguf_filename and family_mlx_supported(fam):
                kwargs["base_repo"] = resolve_variant_base(
                    repo_id,
                    fam,
                    kwargs.get("hf_token"),
                    gguf_filename,
                    fallback = fam.base_repo,
                    local_files_only = bool(kwargs.get("local_files_only")),
                )
        # The loader always opens the base repo's text_encoder/ and vae/, never a single-file component.
        kwargs.pop("text_encoder_files", None)
        kwargs.pop("vae_file", None)
        return get_diffusion_backend().download_plan(
            repo_id, discover_text_encoders = False, **kwargs
        )

    def preflight_base_access(
        self, repo_id: str, fam: Optional[DiffusionFamily], **kwargs: Any
    ) -> None:
        from core.inference.diffusion import get_diffusion_backend
        get_diffusion_backend().preflight_base_access(repo_id, fam, **kwargs)

    def load_progress(self) -> dict[str, Any]:
        loading = self._loading
        if loading is not None and loading.error:
            return _progress("error", error = loading.error)
        if loading is None:
            return _progress("ready" if self._state is not None else None)
        return _progress(
            loading.phase,
            loading.downloaded_bytes,
            loading.expected_bytes,
            loading.fraction,
        )

    def loading_repo_ids(self) -> tuple[str, ...]:
        with self._lock:
            loading = self._loading
            if loading is None or loading.error is not None:
                return ()
            return tuple(
                dict.fromkeys(
                    r for r in (loading.repo_id, loading.base_repo, loading.fetch_repo) if r
                )
            )

    def draining_repo_ids(self) -> tuple[str, ...]:
        """For the cache-deletion guards only: loading_repo_ids() reads as ownership elsewhere."""
        with self._lock:
            return tuple(dict.fromkeys(r for repos in self._draining_repos.values() for r in repos))

    def loaded_repo_ids(self) -> tuple[str, ...]:
        with self._lock:
            state = self._state
            if state is None:
                return ()
            return tuple(dict.fromkeys((state.repo_id, state.base_repo)))

    @holds_inference
    @diffusion_gc_settle.quiet_first_render
    def generate(
        self,
        *,
        prompt: str,
        negative_prompt: Optional[str] = None,
        width: Optional[int] = 1024,
        height: Optional[int] = 1024,
        steps: int = 9,
        guidance: float = 0.0,
        seed: Optional[int] = None,
        batch_size: int = 1,
        prompts: Optional[list[str]] = None,
        seeds: Optional[list[int]] = None,
        init_image: Optional[str] = None,
        mask_image: Optional[str] = None,
        strength: Optional[float] = None,
        upscale: Optional[float] = None,
        reference_images: Optional[list[str]] = None,
        workflow: Optional[str] = None,
        reference_resolution: Optional[int] = None,
        localized_edit: Any = None,
        loras: Optional[list[tuple[str, float]]] = None,
        controlnet: Optional[tuple[str, str, str, float, float, float]] = None,
        expected_load: Optional[LoadIdentity] = None,
        expected_load_loras: Optional[tuple] = None,
        allow_oversized: bool = False,
        # Interface parity with the other engines; a Hires fix request is refused.
        hires: Any = None,
        sampler: Optional[str] = None,
        schedule_type: Optional[str] = None,
        live_preview: Optional[bool] = None,  # noqa: ARG002
        mask_blur: Optional[int] = None,  # noqa: ARG002
        extending: bool = False,  # noqa: ARG002
    ) -> dict[str, Any]:
        """Generate MLX images and reject sampler choices the runtime cannot apply."""
        blocker = request_blocker({"sampler": sampler, "schedule_type": schedule_type})
        if blocker:
            raise ValueError(f"{blocker.capitalize()} is not supported on the MLX engine.")
        if hires is not None:
            raise ValueError("Hires fix is not available on the MLX engine.")
        if (
            init_image is not None
            or mask_image is not None
            or reference_images
            or workflow not in (None, "txt2img")
            or reference_resolution is not None
            or localized_edit is not None
            or (upscale is not None and upscale > 1)
        ):
            raise ValueError(
                "The MLX engine runs text-to-image only; unset UNSLOTH_DIFFUSION_MLX (or set it to "
                "auto) for img2img / inpaint / edit / reference / upscale."
            )
        if prompts is not None or seeds is not None:
            raise ValueError(
                "Batched prompt/seed lists are not supported on the MLX engine; use batch_size."
            )
        if controlnet is not None and controlnet[3] not in (None, 0, 0.0):
            raise ValueError("ControlNet is not supported on the MLX engine.")
        specs = [(i, w) for (i, w) in (loras or []) if w != 0]
        steps = int(steps)
        if steps < 1:
            raise ValueError("steps must be at least 1")
        batch = max(1, int(batch_size or 1))
        base_seed = int(seed) if seed is not None else random.randint(0, 2**31 - 1)
        w = _round16(width, 1024)
        h = _round16(height, 1024)
        family = getattr(self._state, "family", None)
        if family is not None:
            from core.inference.diffusion_conditioning import check_output_size
            check_output_size(family, w, h)

        cancel = threading.Event()
        from core.inference.generation_ticket import (
            bind_generation_cancel,
            generation_lock,
        )

        bind_generation_cancel(cancel)
        from hub.services.models.account_access import media_generation_slot

        with generation_lock(self._generate_lock), media_generation_slot("diffusion"):
            with self._lock:
                state = self._state
                if state is None:
                    raise RuntimeError(DIFFUSION_NOT_LOADED_MSG)
                loaded_id = load_identity(state.repo_id, state.base_repo, state.family.name)
                if expected_load is not None and expected_load != loaded_id:
                    raise DiffusionModelReplacedError(expected_load, loaded_id)
                if expected_load_loras is not None and tuple(
                    expected_load_loras
                ) != load_lora_signature(format_load_lora_specs(state.load_lora_specs)):
                    raise DiffusionModelReplacedError(expected_load or loaded_id, loaded_id)
                require_pinned_checkpoint(loaded_id, getattr(state, "gguf_filename", None))
                self._active_generate_cancel = cancel
                self._active_generate_account = current_account_id()
                self._gen = _MlxGen(total_steps = steps * batch)
            try:
                from core.inference.flux3_prompt_upsampler import make_room_for_render

                make_room_for_render(w * h, cancel)
                runtime = self._rt()
                self._apply_loras(runtime, state, specs, cancel)
                cfg = float(guidance or 0.0) if runtime.supports_guidance(state.model) else None
                if negative_prompt is None and cfg and cfg > 1.0:
                    from core.inference.diffusion import _default_negative_prompt
                    negative_prompt = _default_negative_prompt(state)
                images = []
                seeds_out = []
                per_image: list[dict[str, float]] = []
                finished = finished_images.current()

                def result_so_far() -> dict[str, Any]:
                    return {
                        "images": list(images),
                        "seed": base_seed,
                        "seeds": list(seeds_out),
                        "negative_prompt": (negative_prompt or None) if cfg and cfg > 1.0 else None,
                        "repo_id": state.display_repo_id or state.repo_id,
                        "model_kind": "gguf",
                        "gguf_filename": state.gguf_filename,
                        # On-load quantization varies with RAM and env.
                        "transformer_quant": _dense_quant_name(state.dense_bits),
                        "text_encoder_quant": _te_quant_name(state.te_bits),
                        "memory_mode": None,
                        "offload_policy": "none",
                        "speed_mode": None,
                        "cpu_offload": False,
                        "workflow": "txt2img",
                        "reference_resolution": None,
                        "localized_edit": None,
                    }

                for index in range(batch):
                    image_seed = (base_seed + index) & SEED_MASK
                    offset = index * steps
                    started = time.perf_counter()
                    marks: list[float] = []

                    def _on_step(
                        done: int,
                        offset = offset,
                        marks = marks,
                    ) -> None:
                        marks.append(time.perf_counter())
                        gen = self._gen
                        if gen is not None:
                            now = time.time()
                            gen.step = min(offset + done, gen.total_steps)
                            if gen.first_step_at == 0.0:
                                gen.first_step_at = now
                            gen.eta_seconds = _eta(
                                gen.total_steps, gen.step, gen.first_step_at, now
                            )
                        if cancel.is_set():
                            raise MlxCancelled("cancelled")

                    if cancel.is_set():
                        raise MlxCancelled("cancelled")
                    with _int8_prefill_scope(state) as int8_on:
                        image = runtime.generate(
                            state.model,
                            prompt = prompt,
                            negative_prompt = negative_prompt,
                            seed = image_seed,
                            steps = steps,
                            width = w,
                            height = h,
                            guidance = cfg,
                            on_step = _on_step,
                        )
                    total = time.perf_counter() - started
                    timing = {"total_s": round(total, 3), "int8_prefill": int8_on}
                    vae_tiled = getattr(runtime, "vae_tiled", None)
                    if callable(vae_tiled):
                        timing["vae_tiled"] = bool(vae_tiled())
                    if len(marks) >= 2:
                        # Exclude the first step: it includes prompt encoding.
                        timing["s_per_step"] = round((marks[-1] - marks[0]) / (len(marks) - 1), 4)
                        timing["first_step_s"] = round(marks[0] - started, 3)
                        timing["decode_s"] = round(time.perf_counter() - marks[-1], 3)
                    per_image.append(timing)
                    images.append(image)
                    seeds_out.append(image_seed)
                    if finished is not None and index + 1 < batch:
                        finished.offer(images, result_so_far)
                with self._lock:
                    if cancel.is_set():
                        raise RuntimeError(DIFFUSION_CANCELLED_MSG)
                    if self._active_generate_cancel is cancel:
                        self._active_generate_cancel = None
                        self._active_generate_account = None
                self.last_timings = {"width": w, "height": h, "steps": steps, "images": per_image}
                logger.info(
                    "mlx_diffusion.generated: %dx%d steps=%d batch=%d timings=%s",
                    w,
                    h,
                    steps,
                    batch,
                    per_image,
                )
                return result_so_far()
            except MlxCancelled as exc:
                drop_exception_frames(exc)
                raise RuntimeError(DIFFUSION_CANCELLED_MSG) from None
            except BaseException as exc:
                clear_exception_locals(exc)
                raise
            finally:
                state = runtime = None
                self._gen = None
                with self._lock:
                    if self._active_generate_cancel is cancel:
                        self._active_generate_cancel = None
                        self._active_generate_account = None

    @staticmethod
    def _apply_loras(
        runtime: Any, state: _MlxState, specs: list[tuple[str, float]], cancel: threading.Event
    ) -> None:
        from core.inference import diffusion_lora

        if specs and not mlx_capabilities(state.family.name).loras:
            raise ValueError(
                f"LoRA adapters are not supported on the MLX engine for {state.family.name} yet."
            )
        resolved = diffusion_lora.resolve_specs(
            specs, family = state.family.name, hf_token = state.hf_token, cancel_event = cancel
        )
        bad = [r.id for r in resolved if r.fmt != "safetensors"]
        if bad:
            raise ValueError(
                "GGUF LoRA adapters are not supported on the MLX engine "
                f"({', '.join(bad)}); use a .safetensors adapter, or the native engine."
            )
        desired = tuple((r.path, float(r.weight)) for r in resolved)
        paths = [path for path, _weight in desired]
        replaced = diffusion_lora.replaced_files(state.lora_files, paths)
        if desired == state.loras and not replaced:
            return
        state.loras, state.lora_files = (), {}
        files = {p: s for p in paths if (s := diffusion_lora.file_stamp(p)) is not None}
        try:
            runtime.apply_loras(state.model, list(desired))
        except Exception as exc:  # noqa: BLE001 -- surface as a clean 400; the base layers are restored
            raise ValueError(f"Failed to apply LoRA: {exc}") from exc
        try:
            diffusion_lora.refuse_rewritten(files)
        except diffusion_lora.LoraSelectionError:
            runtime.apply_loras(state.model, [])
            raise
        state.loras, state.lora_files = desired, files

    def generate_progress(self) -> dict[str, Any]:
        gen = self._gen
        if gen is None or gen.total_steps <= 0:
            return {
                "active": False,
                "step": 0,
                "total_steps": 0,
                "fraction": 0.0,
                "eta_seconds": None,
            }
        return {
            "active": True,
            "step": gen.step,
            "total_steps": gen.total_steps,
            "fraction": min(gen.step / gen.total_steps, 1.0),
            "eta_seconds": gen.eta_seconds,
        }

    def cancel_generate(self, expected_account: Optional[str] = None) -> bool:
        with self._lock:
            cancel = self._active_generate_cancel
            if cancel is None:
                return False
            if expected_account is not None and self._active_generate_account not in (
                None,
                expected_account,
            ):
                return False
            cancel.set()
            return True

    @_invalidates_gpu_memory("mlx diffusion unload")
    def unload(
        self,
        *,
        expected_account: Optional[str] = None,
        only_if: Optional[Callable[[], bool]] = None,
    ) -> Optional[dict[str, Any]]:
        with self._lock:
            # Rechecked under the load worker's lock, so a load that ended since costs nothing.
            if only_if is not None and not only_if():
                return None
            if expected_account is not None:
                from .gpu_arbiter import DIFFUSION, GpuBusyForAnotherAccountError
                from hub.services.models.account_access import require_resident_control

                if (
                    self._active_generate_cancel is not None
                    and self._active_generate_account != expected_account
                ):
                    raise GpuBusyForAnotherAccountError(DIFFUSION, 1)
                require_resident_control(
                    DIFFUSION, self._state.repo_id if self._state is not None else None
                )
            self._cancel_event.set()
            if self._active_generate_cancel is not None:
                self._active_generate_cancel.set()
            if self._state is not None:
                self._free_pending = True
            self._state = None
            self._load_token += 1
            # Left visible until joined: a concurrent unload must wait for the same worker.
            worker = self._load_thread
            if self._loading is not None and worker is not None:
                self._draining_repos[id(worker)] = tuple(
                    dict.fromkeys(
                        r
                        for r in (
                            self._loading.repo_id,
                            self._loading.base_repo,
                            self._loading.fetch_repo,
                        )
                        if r
                    )
                )
            self._loading = None
            # Held until the join and free below: a load started meanwhile would build beside the superseded one.
            self._unloading += 1
        try:
            # Serialized so every unload returns only after the whole teardown, whichever caller runs it.
            with self._teardown_lock:
                # Barrier: on return the cancelled generation has released the model.
                with self._generate_lock:
                    pass
                # Wait for the active build slice and cleanup before reporting memory free.
                if worker is not None and worker is not threading.current_thread():
                    worker.join()
                with self._lock:
                    if self._load_thread is worker:
                        self._load_thread = None
                    if worker is not None:
                        self._draining_repos.pop(id(worker), None)
                    free, self._free_pending = self._free_pending, False
                if free and self._runtime is not None:
                    self._runtime.free()
        finally:
            with self._lock:
                self._unloading -= 1
        return self.status()

    def status(self) -> dict[str, Any]:
        state = self._state
        if state is None:
            return {
                "loaded": False,
                "repo_id": None,
                "display_repo_id": None,
                "family": None,
                "base_repo": None,
                "device": None,
                "dtype": None,
                "gguf_variant": None,
                "cpu_offload": False,
                "offload_policy": None,
                "vae_tiling": False,
                "memory_mode": None,
                "speed_mode": None,
                "speed_optims": [],
                "text_encoder_quant": None,
                "transformer_quant": None,
                "attention_backend": None,
                "transformer_cache": None,
                "resolved": None,
                "engine": ENGINE_NAME,
                "native_mode": None,
                "supports_lora": False,
                "supports_controlnet": False,
                "workflows": [],
                "conditioning": None,
            }
        from core.inference.diffusion_conditioning import conditioning_capabilities
        from core.inference.diffusion_lora import lora_unavailable_reason
        from hub.utils.gguf import extract_quant_token

        from .diffusion import file_generation_defaults

        conditioning = conditioning_capabilities(state.family, ["txt2img"])
        conditioning["reference_resolutions"] = []
        conditioning["notes"] = []
        from core.inference.diffusion import _default_negative_prompt

        try:
            guided = bool(self._rt().supports_guidance(state.model))
        except Exception:  # noqa: BLE001
            guided = False
        lora_reason = lora_unavailable_reason(
            engine = ENGINE_NAME, family = state.family.name, model_kind = "gguf", transformer_quant = None
        )
        return {
            "loaded": True,
            "repo_id": state.repo_id,
            "display_repo_id": state.display_repo_id,
            "family": state.family.name,
            "base_repo": state.base_repo,
            "device": "mps",
            "dtype": state.precision,
            "model_kind": "gguf",
            "gguf_filename": state.gguf_filename,
            "gguf_variant": extract_quant_token(state.gguf_filename),
            **file_generation_defaults(state),
            "cpu_offload": False,
            "offload_policy": "none",
            # Decided per generation; this is the last one's.
            "vae_tiling": bool(getattr(self._runtime, "last_vae_tiled", False)),
            "memory_mode": None,
            "speed_mode": None,
            "speed_optims": ["mlx_int8_prefill"] if state.int8_prefill.get("engaged") else [],
            "text_encoder_quant": _te_quant_name(state.te_bits),
            "transformer_quant": _dense_quant_name(state.dense_bits),
            "attention_backend": None,
            "transformer_cache": None,
            "resolved": {"mlx_int8_prefill": _int8_prefill_resolved(state.int8_prefill)},
            "engine": ENGINE_NAME,
            "native_mode": None,
            "mlx": {
                "model_config": state.model_config,
                "precision": state.precision,
                "text_encoder_bits": state.te_bits,
                "dense_bits": state.dense_bits,
                "int8_prefill": dict(state.int8_prefill),
                "timings": dict(state.timings),
            },
            "supports_lora": lora_reason is None,
            "lora_unavailable_reason": lora_reason,
            "load_lora_specs": format_load_lora_specs(state.load_lora_specs),
            "supports_controlnet": False,
            "supports_negative_prompt": guided,
            # CFG, and with it the negative prompt, engages only above guidance 1.
            "negative_prompt_min_guidance": 1.0 if guided else None,
            "default_negative_prompt": _default_negative_prompt(state) if guided else None,
            "default_negative_prompt_workflows": list(
                state.family.default_negative_prompt_workflows
            ),
            "supports_guidance": guided,
            "supports_live_preview": False,
            "prompt_hint": state.family.prompt_hint,
            "workflows": ["txt2img"],
            "conditioning": conditioning,
        }


@contextmanager
def _int8_prefill_scope(state: _MlxState):
    """A scope that fails to open renders stock; the render's own errors propagate unchanged."""
    scope = state.int8_scope
    transformer = getattr(state.model, "transformer", None)
    if scope is None or transformer is None:
        yield False
        return
    stack = ExitStack()
    try:
        # LoRA wrappers swapped in after the load start in training mode, which the route skips.
        transformer.eval()
        stack.enter_context(scope(transformer, int8_prefill = True))
    except Exception as exc:  # noqa: BLE001
        stack.close()
        logger.warning(
            "mlx_diffusion.int8_prefill_scope_failed: rendering stock: %s: %s",
            type(exc).__name__,
            exc,
        )
        yield False
        return
    with stack:
        yield True


def _dense_quant_name(bits: Optional[int]) -> Optional[str]:
    return f"mlx_int{bits}_dense" if bits else None


def _te_quant_name(bits: Optional[int]) -> Optional[str]:
    return f"mlx_int{bits}" if bits else None


def _progress(
    phase: Optional[str],
    bytes_downloaded: int = 0,
    bytes_total: int = 0,
    fraction: float = 0.0,
    *,
    error: Optional[str] = None,
) -> dict[str, Any]:
    return {
        "phase": phase,
        "bytes_downloaded": bytes_downloaded,
        "bytes_total": bytes_total,
        "fraction": fraction,
        "error": error,
    }


_mlx_diffusion_backend: Optional[MlxDiffusionBackend] = None
_mlx_diffusion_backend_lock = threading.RLock()


def get_mlx_diffusion_backend() -> MlxDiffusionBackend:
    global _mlx_diffusion_backend
    if _mlx_diffusion_backend is None:
        # Polls build it from worker threads; two cold callers must not each construct one.
        with _mlx_diffusion_backend_lock:
            if _mlx_diffusion_backend is None:
                _mlx_diffusion_backend = MlxDiffusionBackend()
    return _mlx_diffusion_backend


def generation_in_flight() -> bool:
    backend = _mlx_diffusion_backend
    return backend is not None and backend._gen is not None
