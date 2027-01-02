# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Device/dtype policy: ROCm maps to cuda; torch imported lazily."""

from __future__ import annotations

import os
import sys
import threading
import types
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Optional

from .media_plan import cuda_media_plan, media_plan_scope


@dataclass(frozen = True)
class DiffusionDeviceTarget:
    device: str
    dtype: Any
    backend: str
    vendor: Optional[str]
    supports_model_cpu_offload: bool
    supports_default_torch_compile: bool
    supports_pinned_transfer: bool
    supports_float64: bool = True
    # Kept out of device: policies compare it to "cuda", so "cuda:1" would disable them.
    ordinal: Optional[int] = None

    @property
    def is_cuda_torch_device(self) -> bool:
        return self.device == "cuda"

    @property
    def torch_device(self) -> str:
        return f"{self.device}:{self.ordinal}" if self.ordinal is not None else self.device

    def as_public_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "dtype": str(self.dtype).replace("torch.", ""),
            "backend": self.backend,
            "vendor": self.vendor,
            "supports_model_cpu_offload": self.supports_model_cpu_offload,
            "supports_default_torch_compile": self.supports_default_torch_compile,
            "supports_pinned_transfer": self.supports_pinned_transfer,
            "supports_float64": self.supports_float64,
            "ordinal": self.ordinal,
        }


def force_float32_rope(
    pipe: Any,
    target: DiffusionDeviceTarget,
    *,
    logger: Any = None,
) -> int:
    if target.supports_float64:
        return 0
    changed = 0
    for component in getattr(pipe, "components", {}).values() or ():
        modules = getattr(component, "modules", None)
        if not callable(modules):
            continue
        for module in modules():
            if getattr(module, "double_precision", False):
                module.double_precision = False
                changed += 1
    if changed and logger is not None:
        logger.info("video.rope_float32: %d module(s) demoted (no float64 on this device)", changed)
    return changed


_FRAME_PAD_CLASSES = frozenset({"QwenImage21AvgDown3D", "AvgDown3D"})


def _prepend_zero_frames(module: Any, args: tuple) -> Optional[tuple]:
    x = args[0]
    pad_t = -x.shape[2] % module.factor_t
    if not pad_t:
        return None
    import torch

    zeros = x.new_zeros((*x.shape[:2], pad_t, *x.shape[3:]))
    return (torch.cat([zeros, x], dim = 2), *args[1:])


_CAUSAL_PAD_CLASSES = frozenset({"WanCausalConv3d", "QwenImageCausalConv3d"})


def _zero_buffer_causal_conv(
    module: Any,
    x: Any,
    cache_x: Any = None,
) -> Any:
    """Pads into zero buffer: MPS F.pad leaks driver memory before torch 2.15 (pytorch#195368)."""
    import torch

    padding = list(module._padding)
    lead = None
    if cache_x is not None and padding[4] > 0:
        lead = cache_x.to(x.device)
        padding[4] -= lead.shape[2]
    if (
        x.dim() != 5
        or min(padding) < 0
        or padding[5]
        or (lead is not None and (lead.dim() != 5 or lead.dtype != x.dtype))
    ):
        return type(module).forward(module, x, cache_x)
    left, right, top, bottom, front, _back = padding
    lead_t = 0 if lead is None else lead.shape[2]
    batch, channels, frames, height, width = x.shape
    buffer = x.new_zeros(
        (batch, channels, front + lead_t + frames, top + height + bottom, left + width + right)
    )
    rows, cols = slice(top, top + height), slice(left, left + width)
    if lead is not None:
        buffer[:, :, front : front + lead_t, rows, cols] = lead
    buffer[:, :, front + lead_t :, rows, cols] = x
    return torch.nn.Conv3d.forward(module, buffer)


def _zero_buffer_qwen_conv(
    module: Any,
    x: Any,
    cache_x: Any = None,
) -> Any:
    """Multi-frame and cached calls keep the stock forward: their MPS numerics here are unmeasured."""
    if cache_x is not None or x.dim() != 5 or x.shape[2] != 1:
        return type(module).forward(module, x, cache_x)
    return _zero_buffer_causal_conv(module, x, cache_x)


_CAUSAL_PAD_FORWARDS = {"QwenImageCausalConv3d": _zero_buffer_qwen_conv}

_H3_CAUSAL_CLASSES = frozenset({"MiniMaxH3VideoCausalConv3d", "MiniMaxH3ImageCausalConv3d"})


def h3_causal_pad(x: Any, spatial: int, mode: str, front: int) -> Any:
    """On MPS (torch 2.13) a 5-D frame-axis F.pad returns wrong data."""
    import torch
    import torch.nn.functional as F

    if spatial > 0:
        x = F.pad(x, (spatial, spatial, spatial, spatial, 0, 0), mode = mode)
    if front > 0:
        x = torch.cat([x.new_zeros((*x.shape[:2], front, *x.shape[3:])), x], dim = 2)
    return x


def _cat_front_h3_conv(module: Any, hidden_states: Any) -> Any:
    front = int(getattr(module, "temporal_padding", 0) or 0)
    if front <= 0 or hidden_states.dim() != 5:
        return type(module).forward(module, hidden_states)
    import torch.nn.functional as F

    padded = h3_causal_pad(
        hidden_states, int(module.spatial_padding or 0), module.spatial_padding_mode, front
    )
    if getattr(module.__dict__.get("_conv_forward"), "_unsloth_mps_pertap", False) and tuple(
        module.padding
    ) == (0, 0, 0):
        return module._conv_forward(padded, module.weight, module.bias)
    return F.conv3d(
        padded,
        module.weight,
        module.bias,
        stride = module.stride,
        padding = 0,
        dilation = module.dilation,
    )


def install_frame_pad_fix(
    pipe: Any,
    target: DiffusionDeviceTarget,
    *,
    logger: Any = None,
) -> int:
    """On MPS F.pad returns wrong data for large 5-D frame-axis pads."""
    if target.device != "mps":
        return 0
    patched = 0
    for component in getattr(pipe, "components", {}).values() or ():
        modules = getattr(component, "modules", None)
        if not callable(modules):
            continue
        for module in modules():
            if getattr(module, "_unsloth_frame_pad_fix", False):
                continue
            name = type(module).__name__
            if name in _FRAME_PAD_CLASSES:
                module.register_forward_pre_hook(_prepend_zero_frames)
            elif (
                name in _CAUSAL_PAD_CLASSES
                and len(getattr(module, "_padding", ())) == 6
                and "forward" not in module.__dict__
            ):
                forward = _CAUSAL_PAD_FORWARDS.get(name, _zero_buffer_causal_conv)
                module.forward = types.MethodType(forward, module)
            elif (
                name in _H3_CAUSAL_CLASSES
                and hasattr(module, "temporal_padding")
                and hasattr(module, "spatial_padding_mode")
                and "forward" not in module.__dict__
            ):
                module.forward = types.MethodType(_cat_front_h3_conv, module)
            else:
                continue
            module._unsloth_frame_pad_fix = True
            patched += 1
    if patched and logger is not None:
        logger.info(
            "diffusion.vae_frame_pad: %d module(s) pad by concatenation or into a zero buffer (MPS pad defects)",
            patched,
        )
    return patched


def mps_synchronize() -> None:
    """torch.mps.synchronize() (torch <= 2.13) aborts with a concurrent copy (pytorch#197836)."""
    import torch
    torch.zeros(1, device = "mps").cpu()


def install_vae_sync(
    pipe: Any,
    target: DiffusionDeviceTarget,
    *,
    logger: Any = None,
) -> bool:
    """Queued work pins Metal buffers, and empty_cache can't free them."""
    if target.device != "mps":
        return False
    vae = getattr(pipe, "vae", None)
    modules = [
        module
        for module in (getattr(vae, "decoder", None), getattr(vae, "encoder", None))
        if callable(getattr(module, "register_forward_hook", None))
    ]
    if not modules:
        return False

    def _sync(_module, _args, _output) -> None:
        try:
            mps_synchronize()
        except Exception:  # noqa: BLE001 -- a decode is worth more than the bound
            pass

    for module in modules:
        module.register_forward_hook(_sync)
    if logger is not None:
        logger.info("diffusion.vae_sync: VAE synchronises after every decoder / encoder call")
    return True


VAE_BF16_DECODE_ENV = "UNSLOTH_VIDEO_VAE_BF16_DECODE"
# RDNA3 and RDNA4 have bf16 WMMA; RDNA2 and older do not.
_ROCM_BF16_DECODE_ARCH_PREFIXES = ("gfx11", "gfx12")


def _rocm_bf16_decode_arch(torch: Any, target: DiffusionDeviceTarget) -> Optional[str]:
    try:
        index = target.ordinal if target.ordinal is not None else torch.cuda.current_device()
        arch = str(getattr(torch.cuda.get_device_properties(index), "gcnArchName", "") or "")
    except Exception:  # noqa: BLE001 -- unreadable arch: keep fp32
        return None
    return arch if arch.startswith(_ROCM_BF16_DECODE_ARCH_PREFIXES) else None


def _as_float32(value: Any, torch: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.float() if value.is_floating_point() else value
    if isinstance(value, tuple):
        return tuple(_as_float32(v, torch) for v in value)
    if isinstance(value, list):
        return [_as_float32(v, torch) for v in value]
    sample = getattr(value, "sample", None)
    if isinstance(sample, torch.Tensor):
        value.sample = _as_float32(sample, torch)
    return value


_VAE_BF16_OFF = ("0", "false", "off", "no")
_VAE_BF16_FORCE = ("1", "true", "on", "yes")
VAE_BF16_DECODE_MODES = ("weights", "autocast")


def _vae_bf16_decode_request(gate: str) -> tuple[str, bool]:
    if gate in VAE_BF16_DECODE_MODES:
        return gate, False
    return "weights", gate in _VAE_BF16_FORCE


def _cast_float_args(torch: Any, dtype: Any) -> Any:
    def _hook(module: Any, args: tuple) -> tuple:
        return tuple(
            a.to(dtype)
            if isinstance(a, torch.Tensor) and a.is_floating_point() and a.dtype != dtype
            else a
            for a in args
        )

    return _hook


def install_rocm_vae_bf16_decode(
    pipe: Any,
    target: DiffusionDeviceTarget,
    *,
    logger: Any = None,
) -> Optional[str]:
    gate = os.environ.get(VAE_BF16_DECODE_ENV, "auto").strip().lower()
    if gate in _VAE_BF16_OFF or target.device != "cuda":
        return None
    vae = getattr(pipe, "vae", None)
    decode = getattr(vae, "decode", None)
    if not callable(decode) or getattr(decode, "_unsloth_bf16_decode", False):
        return None
    # NVIDIA's fp16 decode owns the decoder dtype and recasts it to fp32 on non-finite output.
    if getattr(vae, "_unsloth_half_decode", False):
        return None
    import torch

    if getattr(vae, "dtype", None) is not torch.float32:
        return None
    mode, forced = _vae_bf16_decode_request(gate)
    if forced:
        if not torch.cuda.is_bf16_supported():
            return None
        arch = "forced"
    else:
        if target.backend != "rocm":
            return None
        arch = _rocm_bf16_decode_arch(torch, target)
        if arch is None:
            return None

    parts = [
        m
        for m in (getattr(vae, "post_quant_conv", None), getattr(vae, "decoder", None))
        if isinstance(m, torch.nn.Module)
    ]
    if mode == "weights" and not parts:
        mode = "autocast"

    # Decode sits in a mutable slot so a compiled guard under this cast can be rewrapped.
    slot = types.SimpleNamespace(decode = decode)
    if mode == "weights":
        for part in parts:
            part.to(torch.bfloat16)
            # Covers paths that reach the decoder without vae.decode.
            part.register_forward_pre_hook(_cast_float_args(torch, torch.bfloat16))

        def _bf16_decode(z: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(z, torch.Tensor) and z.is_floating_point():
                z = z.to(torch.bfloat16)
            return _as_float32(slot.decode(z, *args, **kwargs), torch)

    else:

        def _bf16_decode(*args: Any, **kwargs: Any) -> Any:
            with torch.autocast(device_type = "cuda", dtype = torch.bfloat16):
                out = slot.decode(*args, **kwargs)
            return _as_float32(out, torch)

    _bf16_decode._unsloth_bf16_decode = True  # type: ignore[attr-defined]
    _bf16_decode._unsloth_decode_slot = slot  # type: ignore[attr-defined]
    _bf16_decode.__wrapped__ = decode  # type: ignore[attr-defined]
    vae.decode = _bf16_decode
    vae._unsloth_bf16_decode_mode = mode
    if logger is not None:
        logger.info("video.vae_decode: bf16 %s on %s", mode, arch)
    return mode


def _studio_device_is(studio_device: Any, device_type: Any, name: str) -> bool:
    member = getattr(device_type, name, None)
    return member is not None and studio_device == member


def resolve_selected_cuda_ordinal(
    gpu_ids: Optional[list[int]], *, allow_ranking: bool = True
) -> Optional[int]:
    """Torch ordinal for one diffusion load: resolve once and carry it, since free VRAM moves."""
    ordinals = resolve_selected_cuda_ordinals(gpu_ids)
    if not ordinals:
        return None
    if len(ordinals) == 1:
        return ordinals[0]
    if not allow_ranking:
        return None
    return rank_cuda_ordinals(ordinals)[0]


def _ranking_room_mib(free_mib: int, total_mib: Optional[int]) -> int:
    from .diffusion_memory import DeviceMemory, _safe_device_budget_mib, _user_budget_reserve_mib

    if _user_budget_reserve_mib(1 << 20) <= 0:
        return int(free_mib)
    memory = DeviceMemory("cuda", "cuda", "discrete_vram", int(free_mib), total_mib)
    return int(_safe_device_budget_mib(memory) or 0)


RANK_OUTGOING_ENV = "UNSLOTH_DIFFUSION_RANK_OUTGOING"


def _outgoing_vram_bytes() -> dict[int, int]:
    if (os.environ.get(RANK_OUTGOING_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return {}
    try:
        from .gpu_residency import media_load_frees_vram_mib
        return {gpu: mib << 20 for gpu, mib in media_load_frees_vram_mib().items()}
    except Exception:  # noqa: BLE001
        return {}


RANK_FASTER_ENV = "UNSLOTH_DIFFUSION_RANK_FASTER"
_FASTER_CARD_ROOM = 0.9
# bf16 and INT8 run natively from Ampere on; an older card down to here renders the same.
_AMPERE = (8, 0)
_OLDER_CARD_COMPUTE = 1.25
_NEWER_CORES = ("fp8", "nvfp4", "mxfp8")
_NEVER_CUT_MIB = 1 << 40


def _gguf_mib(request: Any, fam: Any, bf16_gb: float) -> tuple[int, int]:
    from .diffusion_auto_policy import _MIB_PER_GB, _QUANT_STEADY_FACTOR
    from .diffusion_gguf_route import _GGUF_BITS_RE, gguf_quant_token
    from .diffusion_memory import estimate_gguf_resident_mib, file_size_mib
    from .gpu_residency import _cached_pick

    repo = str(getattr(request, "model_path", None) or "")
    name = getattr(request, "gguf_filename", None)
    path = _cached_pick(repo, name)
    size = file_size_mib(path) if path else None
    if size is not None:
        size *= 2 if getattr(fam, "is_moe", False) else 1
        return size, estimate_gguf_resident_mib(size)
    token = (gguf_quant_token(name or os.path.basename(repo)) or "").removeprefix("UD-")
    bits = _GGUF_BITS_RE.match(token)
    dense = "F16" in token or "F32" in token
    bits = 16 if dense else int(bits.group(1)) if bits else 0
    if not bits:
        return 0, int(bf16_gb * _QUANT_STEADY_FACTOR["int8"] * _MIB_PER_GB)
    # Bits per weight; files that keep layers dense store more.
    if dense:
        least, most = 0.98 * bits, 1.01 * bits
    elif token.endswith(("_M", "_XL")):
        least, most = bits + 0.5, bits + 1.8
    else:
        least, most = bits, bits + 2.7
    whole = bf16_gb * _MIB_PER_GB / 16
    return int(whole * least), estimate_gguf_resident_mib(int(whole * most))


def _h3_encoder_fits_ram(request: Any, small: bool) -> bool:
    """RAM can hold MiniMax-H3's text encoder beside the streamed denoiser."""
    from .diffusion_memory import _allocatable_host_memory_mib
    from .diffusion_minimax_h3_image import dit_gb_for, h3_image_te_scheme, te_gb_for

    encoder = h3_image_te_scheme(getattr(request, "text_encoder_quant", None))
    need_gb = dit_gb_for("int8" if small else None) + te_gb_for(encoder) + 4.0  # as plan_placement
    return (_allocatable_host_memory_mib() or 0) * 2**20 >= need_gb * 1e9


def card_rule(request: Any, fam: Any) -> dict[str, Any]:
    rule: dict[str, Any] = {}
    try:
        from .diffusion_families import named_variant_base
        from .model_ids import hf_cache_repo_id

        repo = str(getattr(request, "model_path", None) or "")
        name = str(getattr(request, "gguf_filename", None) or "").lower()
        if not name and repo.lower().endswith((".safetensors", ".gguf")):
            name = os.path.basename(repo).lower()
        quant = str(getattr(request, "transformer_quant", None) or "auto").strip().lower()
        encoder = str(getattr(request, "text_encoder_quant", None) or "").strip().lower()
        if (
            quant.startswith(_NEWER_CORES)
            or encoder.startswith(("fp8_dynamic", "nvfp4"))
            or any(tag in f"{repo}/{name}".lower() for tag in _NEWER_CORES)
        ):
            rule["keep_generation"] = True
        from .diffusion_auto_policy import (
            _MIB_PER_GB,
            _QUANT_STEADY_FACTOR,
            base_repo_bf16_components_gb,
            family_bf16_components_gb,
            policy_steady_factor,
        )
        from .diffusion_memory import (
            DISCRETE_RESERVE_FLOOR_MIB,
            calibrated_image_activation,
            estimate_image_runtime_mib,
            estimate_video_runtime_mib,
        )
        from .diffusion_nvfp4_flag import nvfp4_diffusion_enabled

        display = getattr(request, "display_repo_id", None)
        base = getattr(request, "base_repo", None)
        if not base:
            from .diffusion_compat import klein_base_for_pick
            base = klein_base_for_pick(
                fam,
                named_variant_base(fam, display, repo, name),
                repo,
                getattr(request, "gguf_filename", None),
                allow_network = False,
            )
        sizes = (
            getattr(fam, "bf16_components_gb", None)
            or base_repo_bf16_components_gb(hf_cache_repo_id(repo) or repo)
            or family_bf16_components_gb(fam, base)
        )
        if not sizes:
            return rule
        if name:
            small = any(t in name for t in ("int8", *_NEWER_CORES)) or (
                name.endswith(".gguf") and "f16" not in name and "f32" not in name
            )
        else:
            small = (
                quant not in ("none", "off")
                and bool(getattr(fam, "prequant_repos", None))
                and getattr(request, "speed_mode", None) not in ("off", "eager")
                and not getattr(request, "loras", None)
            )
        presets = getattr(fam, "resolution_presets", None)
        if presets:
            work = estimate_video_runtime_mib(
                width = presets[0][0], height = presets[0][1], num_frames = fam.default_num_frames
            )
        else:
            work = estimate_image_runtime_mib(width = None, height = None, family = fam.name)
        factor = _QUANT_STEADY_FACTOR["int8"] if small else 1.0
        if "nvfp4" in f"{quant}/{repo}/{name}".lower() and nvfp4_diffusion_enabled():
            factor = policy_steady_factor(fam, base) or _QUANT_STEADY_FACTOR["nvfp4"]
        rule["need_mib"] = int(sizes[0] * factor * _MIB_PER_GB) + work
        gguf = name.endswith(".gguf")
        if gguf:
            from .diffusion import _references_unpriced

            least, most = _gguf_mib(request, fam, sizes[0])
            beside = int(sizes[2] * _MIB_PER_GB) + 2 * DISCRETE_RESERVE_FLOOR_MIB
            measured = calibrated_image_activation(fam.name)
            low = measured.headroom(tiled = True) if measured else work
            high = work if _references_unpriced(fam) else low
            if not getattr(request, "loras", None):
                rule["need_mib"] = min(rule["need_mib"], most + beside + high)
            rule["split_mib"] = least + beside + low
        if fam.name == ("minimax-h3" if gguf else "minimax-h3-image"):
            rule["split_mib"] = _NEVER_CUT_MIB
            rule["needs_helper"] = not _h3_encoder_fits_ram(request, small)
    except Exception:  # noqa: BLE001
        pass
    return rule


def _faster_card(
    chosen: int,
    free: dict[int, float],
    total: dict[int, float],
    room: dict[int, float],
    caps: dict[int, tuple[int, int]],
    *,
    keep_generation: bool = False,
    need_mib: Optional[int] = None,
    split_mib: Optional[int] = None,
    needs_helper: bool = False,
    links: Optional[dict[int, int]] = None,
    quiet: bool = False,
) -> int:
    """needs_helper: a second card, no older than the first, must hold the text encoder."""
    if (os.environ.get(RANK_FASTER_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return chosen

    def takes(i: int) -> bool:
        if room[i] >= 2 * room[chosen]:
            return True
        if need_mib is None or (needs_helper and caps[i] > caps[chosen]):
            return False
        if room[i] >= need_mib * 1024**2:
            return True
        if split_mib is None or sum(room.values()) >= split_mib * 1024**2:
            return False
        link, today = ((links or {}).get(card, 0) for card in (i, chosen))
        return room[chosen] < need_mib * 1024**2 and link >= today > 0

    try:
        floor = caps[chosen] if keep_generation else min(caps[chosen], _AMPERE)
        rivals = [
            i
            for i in free
            if i != chosen
            and caps.get(i, (0, 0)) >= floor
            and room[i] >= _FASTER_CARD_ROOM * room[chosen]
            and takes(i)
        ]
        if not rivals:
            return chosen
        from utils.hardware import hardware as hw
        from utils.hardware import nvidia

        from .auto_one_card import lead_card

        if hw._cuda_cards_identical([chosen, *rivals]) is True:
            return chosen
        speeds = nvidia.get_cuda_card_speeds(timeout = 5)
        rows = [
            (i, int(free[i]))
            for i in (chosen, *rivals)
            if caps[i] >= caps[chosen] or speeds[i][1] >= _OLDER_CARD_COMPUTE * speeds[chosen][1]
        ]
        card = lead_card(rows, total, room, speeds, chosen)
        if card != chosen and not quiet:
            from loggers import get_logger
            get_logger(__name__).info(
                "diffusion.device: GPU %d is faster than GPU %d for this model, so it goes there (%s=0: most free memory)",
                card,
                chosen,
                RANK_FASTER_ENV,
            )
        return card
    except Exception:  # noqa: BLE001
        return chosen


# The oldest capability our stable-diffusion.cpp CUDA build has code for: a GTX 900 / 10 is below it.
_ENGINE_MIN_CAPABILITY = (7, 0)


def cuda_ordinals_older_than_engine() -> set[int]:
    """GTX 900 / 10 cards beside a newer NVIDIA card; empty when all cards are old, all are new, or it is unknown."""
    try:
        from utils.hardware import hardware as hw
        from utils.hardware import nvidia

        cards = torchless_cuda_cards()
        if cards is not None:
            visible = [card["index"] for card in cards]
        elif hw.IS_ROCM or hw._cuda_instance_ids_active() or not hw._cuda_order_matches_smi():
            return set()
        else:
            visible = hw.get_parent_visible_gpu_ids()
        if len(visible) < 2:
            return set()
        caps = nvidia.get_compute_capabilities()
        old = {
            ordinal
            for ordinal, index in enumerate(visible)
            if index in caps and caps[index] < _ENGINE_MIN_CAPABILITY
        }
        newer = any(caps.get(index, (0, 0)) >= _ENGINE_MIN_CAPABILITY for index in visible)
        return old if newer else set()
    except Exception:  # noqa: BLE001 -- unknown cards: nothing is left out
        return set()


def refuse_card_older_than_engine(ordinal: Optional[int]) -> None:
    """The native engine ends with a crash on such a card, so a pick by hand is answered here."""
    if ordinal is None or ordinal not in cuda_ordinals_older_than_engine():
        return
    from utils.hardware import hardware as hw

    cards = torchless_cuda_cards()
    index = hw.get_parent_visible_gpu_ids()[ordinal] if cards is None else cards[ordinal]["index"]
    raise ValueError(
        f"GPU {index} is too old for the native image and video engine, which has no code for it. "
        "Choose the newer NVIDIA card or let Unsloth pick the GPU."
    )


def rank_cuda_ordinals(ordinals: list[int]) -> list[int]:
    missing = _ordinals_without_torch_kernels()
    if len(ordinals) > 1:
        missing = missing | cuda_ordinals_older_than_engine()
    return _rank_by_free_vram([o for o in ordinals if o not in missing]) + sorted(
        o for o in ordinals if o in missing
    )


def _rank_by_free_vram(ordinals: list[int]) -> list[int]:
    if len(ordinals) < 2:
        return ordinals
    outgoing = _outgoing_vram_bytes()

    def _free_vram(ordinal: int) -> int:
        try:
            import torch

            # For a load too, so that it takes the card its plan was made for.
            with media_plan_scope():
                free, total = planned_mem_get_info(torch.cuda.mem_get_info, ordinal)
            free = min(free + outgoing.get(physical_gpu_id_for_ordinal(ordinal), 0), total)
            from .diffusion_memory import _user_budget_reserve_mib

            if _user_budget_reserve_mib(1 << 20) <= 0:
                return int(free)
            return _ranking_room_mib(int(free) >> 20, int(total) >> 20) << 20
        except Exception:  # noqa: BLE001 -- an unreadable card sorts last rather than failing the load
            return -(1 << 62)

    return sorted(ordinals, key = lambda ordinal: (-_free_vram(ordinal), ordinal))


def _ordinals_without_torch_kernels() -> set[int]:
    try:
        from utils.hardware import hardware as hw
        return hw.rocm_ordinals_without_torch_kernels() if hw.IS_ROCM else set()
    except Exception:  # noqa: BLE001
        return set()


def _kernels_for_unlike_cards() -> bool:
    # Windows only: a Linux RX 9000 build always has two packs.
    if sys.platform != "win32":
        return False
    try:
        import torch

        from utils.hardware import hardware as hw

        packs = hw._torch_kernel_pack_arches(torch) if hw.IS_ROCM else None
        cards = {
            hw._props_gfx_arch(torch.cuda.get_device_properties(o))
            for o in range(int(torch.cuda.device_count()))
        }
        return len((packs or set()) & cards) > 1
    except Exception:  # noqa: BLE001
        return False


def _ordinals_on_another_arch_pack() -> set[int]:
    try:
        from utils.hardware import hardware as hw
        return hw.rocm_ordinals_on_another_arch_pack()[1] if hw.IS_ROCM else set()
    except Exception:  # noqa: BLE001
        return set()


def rocm_card_with_torch_kernels() -> Optional[int]:
    missing = _ordinals_without_torch_kernels() | _ordinals_on_another_arch_pack()
    # Among unlike cards the first may be the smallest.
    if not _kernels_for_unlike_cards():
        if not missing:
            return None
        if 0 not in missing:
            return 0
    try:
        import torch

        from .host_pinning import device_integrated_status

        covered = [o for o in range(int(torch.cuda.device_count())) if o not in missing]
        # An APU's free reading is the host pool, so it would outbid a discrete card.
        discrete = [o for o in covered if device_integrated_status(o) is False]
        ranked = _rank_by_free_vram(discrete or covered)
        return ranked[0] if ranked else None
    except Exception:  # noqa: BLE001
        return None


def refuse_card_without_torch_kernels(ordinal: Optional[int]) -> None:
    """The first op on such a card is a native crash that ends the server, so it cannot be caught later."""
    missing = _ordinals_without_torch_kernels()
    if not missing:
        return
    try:
        import torch
        index = int(torch.cuda.current_device()) if ordinal is None else int(ordinal)
    except Exception:  # noqa: BLE001
        return
    if index in missing:
        from utils.hardware.hardware import torch_kernels_refusal
        raise ValueError(torch_kernels_refusal(index))


def resolve_selected_cuda_ordinals(gpu_ids: Optional[list[int]]) -> list[int]:
    wanted = sorted({int(gpu_id) for gpu_id in gpu_ids or ()})
    if not wanted:
        return []
    try:
        from utils.hardware.hardware import (
            get_parent_visible_gpu_ids,
            reject_ordinals_on_another_arch_pack,
            resolve_requested_gpu_ids,
        )
    except Exception as exc:  # noqa: BLE001 -- without the hardware layer the mask is unknowable
        raise ValueError(f"GPU selection is unavailable on this host: {exc}") from exc
    if (cards := torchless_cuda_cards()) is not None:
        from utils.hardware.hardware import resolve_torchless_cuda_gpu_ids
        visible = [card["index"] for card in cards]
        return [visible.index(i) for i in resolve_torchless_cuda_gpu_ids(wanted, visible)]
    allowed = resolve_requested_gpu_ids(wanted)
    visible = get_parent_visible_gpu_ids()
    ordinals = [visible.index(gpu_id) for gpu_id in allowed if gpu_id in visible]
    if not ordinals:
        raise ValueError(
            f"Requested GPU {wanted} but none of them are visible to this process "
            f"(visible: {visible}). Clear the GPU selection to use the default device."
        )
    ordinals = sorted(dict.fromkeys(ordinals))
    reject_ordinals_on_another_arch_pack(ordinals)
    return ordinals


def torchless_cuda_cards() -> Optional[list[dict]]:
    """The NVIDIA cards a native engine can be pinned to without PyTorch, in nvidia-smi order; None with PyTorch."""
    from core.inference.torch_free import torch_absent

    if not torch_absent():
        return None
    from utils.hardware.hardware import _nvidia_inference_devices, torchless_cuda_gpu_ids

    allowed = torchless_cuda_gpu_ids() or []
    if not allowed:
        return []
    return [d for d in _nvidia_inference_devices(launcher_orders_pci = True) if d["index"] in allowed]


def physical_gpu_id_for_ordinal(ordinal: Optional[int]) -> Optional[int]:
    """Physical ids are the UI's index space."""
    if ordinal is None:
        return None
    try:
        from utils.hardware.hardware import get_parent_visible_gpu_ids

        visible = get_parent_visible_gpu_ids()
        index = int(ordinal)
        return int(visible[index]) if 0 <= index < len(visible) else None
    except Exception:  # noqa: BLE001 -- an unreadable mask names no card
        return None


_UNPLANNED = object()
# Pins the locality check and its load to one card; None keeps the current device.
_PLANNED_ORDINAL: ContextVar[Any] = ContextVar("media_planned_gpu_ordinal", default = _UNPLANNED)

_AUTO_FREE_TIE_BYTES = 256 * 1024**2
# Set once any thread was pinned to a card other than 0: pooled workers may then sit elsewhere.
_PINNED_AWAY_FROM_ZERO = False


def resolve_auto_cuda_ordinal(**rule: Any) -> Optional[int]:
    """Ordinal for an automatic diffusion load; None keeps the current device."""
    planned = _PLANNED_ORDINAL.get()
    if planned is not _UNPLANNED:
        return planned
    try:
        from utils.hardware import hardware as hw

        if hw.IS_ROCM:
            return rocm_card_with_torch_kernels()
        # Without PyTorch an ordinal is a row of nvidia-smi, whatever order CUDA counts in.
        torchless = torchless_cuda_cards()
        if torchless is None:
            visible = hw.get_parent_visible_gpu_ids()
        else:
            visible = [card["index"] for card in torchless]
        if len(visible) < 2:
            return None
        if hw._cuda_instance_ids_active():
            # MIG instance ordinals are not nvidia-smi rows; keep card 0 explicit.
            return 0
        if torchless is None and not hw._cuda_order_matches_smi():
            # Rows are not ordinals: keep card 0 unless cards are provably identical.
            return None if hw._cuda_cards_identical() is True else 0
        if hw._integrated_cuda_rows(visible)[0]:
            return None
        spec = hw._get_parent_visible_gpu_spec()
        if torchless is not None:
            spec = {**spec, "numeric_ids": visible}
        result = hw._smi_visible_utilization(spec)
        devices = (result or {}).get("devices", [])
        from utils.hardware import nvidia

        caps = nvidia.get_compute_capabilities()
    except Exception:  # noqa: BLE001 -- automatic placement falls back to the current device
        return None
    # CUDA stops a mask at an entry naming no card, so later ids are not ordinals.
    if not {d.get("index") for d in devices} >= set(visible):
        return None
    # Cards older than ordinal 0 may lack torch kernels/precision.
    floor = caps.get(visible[0])
    if floor is None:
        return None
    try:
        from .diffusion_memory import _user_budget_reserve_mib
        budgeted = _user_budget_reserve_mib(1 << 20) > 0
    except Exception:  # noqa: BLE001 -- unreadable setting: the default ranking
        budgeted = False
    outgoing = _outgoing_vram_bytes()
    left_out = {visible[ordinal] for ordinal in cuda_ordinals_older_than_engine()}
    free_by_ordinal: dict[int, float] = {}
    free, totals_by_index, room, links = {}, {}, {}, {}
    for device in devices:
        index, total, used = (
            device.get("index"),
            device.get("vram_total_gb"),
            device.get("vram_used_gb"),
        )
        if index not in visible or index in left_out or total is None or used is None:
            continue
        free_bytes = max(float(total) - float(used), 0.0) * 1024**3
        free_bytes = min(free_bytes + outgoing.get(index, 0), float(total) * 1024**3)
        free[index], totals_by_index[index] = free_bytes, float(total) * 1024**3
        if budgeted:
            try:
                free_bytes = float(
                    _ranking_room_mib(int(free_bytes) >> 20, int(float(total) * 1024)) << 20
                )
            except Exception:  # noqa: BLE001 -- never raises: keep the raw reading
                pass
        room[index] = free_bytes
        links[index] = (device.get("pcie_link_width") or 0) << (device.get("pcie_link_gen") or 0)
        if caps.get(index, (0, 0)) >= floor:
            free_by_ordinal[visible.index(index)] = free_bytes
    if not free_by_ordinal:
        return None
    best = max(free_by_ordinal.values())
    winner = min(o for o, left in free_by_ordinal.items() if best - left <= _AUTO_FREE_TIE_BYTES)
    winner = visible.index(
        _faster_card(visible[winner], free, totals_by_index, room, caps, links = links, **rule)
    )
    if winner:
        # Physical rows hide MIG slices, so a row-ranked winner may not be a CUDA ordinal.
        mig = hw._nvidia_mig_gpu_indices_or_none()
        if mig is None or set(visible) & mig:
            return 0
        return winner
    # Mixed cards or a thread pinned elsewhere keep 0 explicit so preflight and load agree.
    if _PINNED_AWAY_FROM_ZERO:
        return 0
    totals = {d.get("vram_total_gb") for d in devices if d.get("index") in visible}
    if len({caps.get(i) for i in visible}) == 1 and len(totals) == 1:
        # Physical rows hide MIG slice sizes, so a MIG card makes the set mixed.
        mig = hw._nvidia_mig_gpu_indices_or_none()  # None (unknown) keeps card 0 explicit
        if mig is not None and not set(visible) & mig:
            return None
    return 0


_SMI_ROWS: ContextVar[Optional[dict]] = ContextVar("unsloth_diffusion_smi_rows", default = None)


@contextmanager
def smi_rows_snapshot():
    token = _SMI_ROWS.set({})
    try:
        yield
    finally:
        _SMI_ROWS.reset(token)


def _smi_rows(hw: Any) -> Optional[dict]:
    spec = hw._get_parent_visible_gpu_spec()
    memo = _SMI_ROWS.get()
    if memo is None:
        return hw._smi_visible_utilization(spec)
    key = repr(spec)
    if key not in memo:
        result = hw._smi_visible_utilization(spec)
        if result is None:
            return None
        memo[key] = result
    return memo[key]


def smi_free_total_mib(
    ordinal: int, *, unreserved: bool = False
) -> tuple[Optional[int], Optional[int]]:
    """unreserved reads memory.free: total minus used counts driver-reserved memory as free."""
    try:
        from utils.hardware import hardware as hw

        if hw.IS_ROCM:
            return None, None
        if hw._cuda_instance_ids_active():
            return hw._cuda_instance_free_total_mib(int(ordinal))
        if not hw._cuda_order_matches_smi():
            return None, None
        visible = hw.get_parent_visible_gpu_ids()
        if not 0 <= int(ordinal) < len(visible):
            return None, None
        index = visible[int(ordinal)]
        if hw._integrated_cuda_rows(visible)[0]:
            return None, None
        mig = hw._nvidia_mig_gpu_indices_or_none()
        if mig is None or index in mig:
            return None, None
        result = _smi_rows(hw)
        for device in (result or {}).get("devices", []):
            if device.get("index") != index:
                continue
            total, used = device.get("vram_total_gb"), device.get("vram_used_gb")
            if total is None or used is None:
                return None, None
            if unreserved:
                free = device.get("vram_free_bytes")
                return None if free is None else int(free) >> 20, int(float(total) * 1024)
            return int(max(float(total) - float(used), 0.0) * 1024), int(float(total) * 1024)
    except Exception:  # noqa: BLE001 -- an unreadable card is simply not used
        pass
    return None, None


def smi_util_pct(ordinal: int) -> Optional[float]:
    try:
        from utils.hardware import hardware as hw

        if hw.IS_ROCM or hw._cuda_instance_ids_active() or not hw._cuda_order_matches_smi():
            return None
        visible = hw.get_parent_visible_gpu_ids()
        if not 0 <= int(ordinal) < len(visible):
            return None
        index = visible[int(ordinal)]
        result = _smi_rows(hw)
        for device in (result or {}).get("devices", []):
            if device.get("index") == index:
                util = device.get("gpu_utilization_pct")
                return None if util is None else float(util)
    except Exception:  # noqa: BLE001 -- unknown utilisation: the memory test alone decides
        pass
    return None


def _torch_absent() -> bool:
    from core.inference.torch_free import torch_absent
    return torch_absent()


def auto_cuda_ranking_possible_cached() -> Optional[bool]:
    """For the event loop: None means nvidia-smi may run, so ask a worker thread."""
    try:
        from utils.hardware import hardware as hw

        if hw.DEVICE is None or _torch_absent():
            return None
        # get_device() waits on _DETECT_LOCK during detection.
        if hw.IS_ROCM or hw.DEVICE != hw.DeviceType.CUDA:
            return False
        if not hw.DETECTION_COMPLETE.is_set():
            return None
        mask = os.environ.get("CUDA_VISIBLE_DEVICES")
        if mask is None:
            # A stray HIP/ROCR mask is read as the mask: ask the worker.
            if hw._physical_gpu_count is None or {
                "HIP_VISIBLE_DEVICES",
                "ROCR_VISIBLE_DEVICES",
            } & set(os.environ):
                return None
            return hw._physical_gpu_count >= 2
        if not all(token.strip().isdigit() for token in mask.split(",") if token.strip()):
            return None
        # Must match get_parent_visible_gpu_ids: empty entries end the list, repeats empty it.
        ids: list[int] = []
        for token in (token.strip() for token in mask.split(",")):
            if not token:
                break
            if int(token) in ids:
                return False
            ids.append(int(token))
        return len(ids) >= 2
    except Exception:  # noqa: BLE001 -- let the worker-thread gate decide
        return None


def auto_cuda_ranking_possible() -> bool:
    """Cached device and mask only: no torch, no capability or dtype probe."""
    try:
        from utils.hardware import hardware as hw

        # Resolve first: a cold get_device() sets IS_ROCM.
        device = hw.get_device()
        if _torch_absent():
            from core.inference.video_sd_cpp import host_device
            return host_device() == "cuda" and len(torchless_cuda_cards() or ()) >= 2
        if hw.IS_ROCM or device != hw.DeviceType.CUDA:
            return False
        return len(hw.get_parent_visible_gpu_ids()) >= 2
    except Exception:  # noqa: BLE001 -- unknown host keeps the current device
        return False


def auto_cuda_ordinal_for_load(**rule: Any) -> Optional[int]:
    planned = _PLANNED_ORDINAL.get()
    if planned is not _UNPLANNED:
        return planned
    if not auto_cuda_ranking_possible():
        return rocm_card_with_torch_kernels()
    if resolve_diffusion_device_target().device != "cuda" and not _torch_absent():
        return None
    return resolve_auto_cuda_ordinal(**rule)


def preview_memory(ordinal: int) -> tuple[Optional[int], int]:
    import torch
    from utils.hardware.hardware import _context_free_cuda_memory_info
    from utils.hardware.nvidia import nvml_free_bytes

    props = torch.cuda.get_device_properties(ordinal)
    total = int(props.total_memory)
    # By UUID, so no visibility mask or card order can name another card.
    free = nvml_free_bytes(getattr(props, "uuid", None), total)
    if free is None:
        free = _context_free_cuda_memory_info(ordinal, total)
    return free, total


def planned_mem_get_info(
    live: Callable[..., tuple[int, int]], device: Any = None
) -> tuple[int, int]:
    """``live(device)``; a plan asks the driver's telemetry first, and ``live`` only if that has no answer."""
    if cuda_media_plan():
        import torch

        ordinal = device
        if device is not None and not isinstance(device, int):
            ordinal = torch.device(device).index
        try:
            free, total = preview_memory(
                torch.cuda.current_device() if ordinal is None else ordinal
            )
        except Exception:  # noqa: BLE001 -- no answer either: read the card live
            free = None
        if free is not None:
            return free, total
    return live() if device is None else live(device)


def _select_lazily(ordinal: int) -> None:
    import torch
    torch.cuda._maybe_exchange_device(ordinal)
    if torch.cuda.current_device() != ordinal:
        # The thread is on this card, but PyTorch still remembers another one to change to: this only drops that.
        # torch.cuda.set_device would open the card (since 2.8 it always calls cudaSetDevice).
        accelerator = getattr(torch, "accelerator", None)
        (accelerator.set_device_index if accelerator else torch.cuda.set_device)(ordinal)


@contextmanager
def _lazy_cuda_device(ordinal: int):
    """``torch.cuda.device`` without the CUDA context that one opens on the card."""
    import torch

    before = torch.cuda.current_device()
    _select_lazily(ordinal)
    try:
        yield
    finally:
        _select_lazily(before)


@contextmanager
def diffusion_device_scope(ordinal: Optional[int]):
    if ordinal is None:
        yield
        return
    # Only entry may fail: body exceptions must propagate untouched.
    try:
        import torch
        scope = _lazy_cuda_device(ordinal) if cuda_media_plan() else torch.cuda.device(ordinal)
        scope.__enter__()
    except Exception:  # noqa: BLE001 -- an unreadable index still runs the probe, unpinned
        yield
        return
    try:
        yield
    finally:
        try:
            scope.__exit__(None, None, None)
        except Exception:  # noqa: BLE001 -- restoring is best effort; never mask the body
            pass


def apply_diffusion_device_ordinal(target: DiffusionDeviceTarget) -> None:
    """Thread-local: each loading or running thread must call it."""
    if not target.is_cuda_torch_device:
        return
    pin_cuda_ordinal(target.ordinal)


def pin_cuda_ordinal(ordinal: Optional[int]) -> None:
    global _PINNED_AWAY_FROM_ZERO
    if ordinal is None:
        return
    try:
        import torch
        torch.cuda.set_device(ordinal)
        if ordinal != 0:
            _PINNED_AWAY_FROM_ZERO = True
    except Exception:  # noqa: BLE001 -- placement still works off torch_device; never fail a load here
        pass


def placed_cuda_ordinal(target: DiffusionDeviceTarget) -> Optional[int]:
    if not target.is_cuda_torch_device:
        return None
    if target.ordinal is not None:
        return target.ordinal
    try:
        import torch
        return int(torch.cuda.current_device())
    except Exception:  # noqa: BLE001 -- an unreadable device simply leaves the worker alone
        return None


def resolve_diffusion_device_target(*, ordinal: Optional[int] = None) -> DiffusionDeviceTarget:
    try:
        import torch
    except Exception:
        return DiffusionDeviceTarget(
            device = "cpu",
            dtype = None,
            backend = "cpu",
            vendor = None,
            supports_model_cpu_offload = False,
            supports_default_torch_compile = False,
            supports_pinned_transfer = False,
        )

    try:
        from utils.hardware import DeviceType, get_device
        from utils.hardware import hardware as hardware_mod

        studio_device = get_device()
        is_rocm = bool(getattr(hardware_mod, "IS_ROCM", False))
    except Exception:
        DeviceType = None
        studio_device = None
        from .rocm_bf16 import is_rocm_torch

        # Tag-aware: AMD SDK / Radeon wheels leave torch.version.hip unset.
        is_rocm = is_rocm_torch(torch)

    if DeviceType is not None and studio_device is not None:
        if _studio_device_is(studio_device, DeviceType, "CUDA"):
            if torch.cuda.is_available():
                return _cuda_or_rocm_target(torch, is_rocm = is_rocm, ordinal = ordinal)
            return _cpu_target(torch)
        if _studio_device_is(studio_device, DeviceType, "XPU"):
            return _xpu_target(torch)

    if torch.cuda.is_available():
        return _cuda_or_rocm_target(torch, is_rocm = is_rocm, ordinal = ordinal)

    xpu = getattr(torch, "xpu", None)
    if xpu is not None and callable(getattr(xpu, "is_available", None)):
        try:
            if xpu.is_available():
                return _xpu_target(torch)
        except Exception:
            pass

    return _mps_or_cpu_target(torch)


def diffusion_target_is_cpu() -> bool:
    """Avoids dtype probes: they initialise CUDA / MPS in the server."""
    try:
        import torch
    except Exception:
        return True
    try:
        try:
            from utils.hardware import DeviceType, get_device
            studio_device = get_device()
        except Exception:
            DeviceType = studio_device = None
        if DeviceType is not None and studio_device is not None:
            if _studio_device_is(studio_device, DeviceType, "CUDA"):
                return not torch.cuda.is_available()
            if _studio_device_is(studio_device, DeviceType, "XPU"):
                return False
        if torch.cuda.is_available():
            return False
        xpu = getattr(torch, "xpu", None)
        if xpu is not None and callable(getattr(xpu, "is_available", None)):
            try:
                if xpu.is_available():
                    return False
            except Exception:
                pass
        mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
        try:
            mps_available = bool(
                mps_backend is not None
                and callable(getattr(mps_backend, "is_available", None))
                and mps_backend.is_available()
            )
        except Exception:
            mps_available = False
        return not mps_available
    except Exception:  # noqa: BLE001
        return False


def diffusion_device_target_from_torch_device(
    torch_device: str, dtype: Any
) -> DiffusionDeviceTarget:
    device, _, index = str(torch_device).partition(":")
    if device == "cuda":
        try:
            import torch

            from .rocm_bf16 import is_rocm_torch
            is_rocm = is_rocm_torch(torch)
        except Exception:
            is_rocm = False
        return DiffusionDeviceTarget(
            device = "cuda",
            dtype = dtype,
            backend = "rocm" if is_rocm else "cuda",
            vendor = "amd" if is_rocm else "nvidia",
            supports_model_cpu_offload = True,
            supports_default_torch_compile = (not is_rocm) or _rocm_compile_allowed(),
            supports_pinned_transfer = True,
            ordinal = int(index) if index.isdigit() else None,
        )
    if device == "xpu":
        try:
            import torch
            xpu = getattr(torch, "xpu", None)
        except Exception:
            xpu = None
        return DiffusionDeviceTarget(
            device = "xpu",
            dtype = dtype,
            backend = "xpu",
            vendor = "intel",
            supports_model_cpu_offload = True,
            supports_default_torch_compile = False,
            supports_pinned_transfer = False,
            supports_float64 = _xpu_has_fp64(xpu, int(index) if index.isdigit() else None)
            if xpu is not None
            else True,
        )
    if device == "mps":
        return DiffusionDeviceTarget(
            device = "mps",
            dtype = dtype,
            backend = "mps",
            vendor = "apple",
            supports_model_cpu_offload = False,
            supports_default_torch_compile = False,
            supports_pinned_transfer = False,
            supports_float64 = False,
        )
    return _cpu_target(torch = None, dtype = dtype)


def float64_device(device: Any) -> Any:
    target = diffusion_device_target_from_torch_device(str(device), None)
    return device if target.supports_float64 else "cpu"


def _rocm_compile_allowed() -> bool:
    try:
        from .diffusion_rocm_compile import rocm_compile_allowed
        return rocm_compile_allowed()
    except Exception:  # noqa: BLE001
        return False


def _cuda_or_rocm_target(
    torch: Any,
    *,
    is_rocm: bool,
    ordinal: Optional[int] = None,
) -> DiffusionDeviceTarget:
    if is_rocm:
        # is_bf16_supported() takes no device: make the selected card current.
        from .rocm_bf16 import rocm_bf16_supported
        try:
            with diffusion_device_scope(ordinal):
                bf16_ok = rocm_bf16_supported(torch, ordinal)
        except Exception:
            bf16_ok = False
        dtype = torch.bfloat16 if bf16_ok else torch.float16
    else:
        # Pre-Ampere claims bf16 support but emulates slowly.
        try:
            major = (
                torch.cuda.get_device_capability()
                if ordinal is None
                else torch.cuda.get_device_capability(ordinal)
            )[0]
        except Exception:
            major = 0
        dtype = torch.bfloat16 if major >= 8 else torch.float16
    return DiffusionDeviceTarget(
        device = "cuda",
        dtype = dtype,
        backend = "rocm" if is_rocm else "cuda",
        vendor = "amd" if is_rocm else "nvidia",
        supports_model_cpu_offload = True,
        supports_default_torch_compile = (not is_rocm) or _rocm_compile_allowed(),
        supports_pinned_transfer = True,
        ordinal = ordinal,
    )


XPU_FP64_PROBE_ENV = "UNSLOTH_DIFFUSION_XPU_FP64_PROBE"


def _xpu_has_fp64(xpu: Any, index: Optional[int] = None) -> bool:
    if (os.environ.get(XPU_FP64_PROBE_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return True
    try:
        idx = xpu.current_device() if index is None else index
        return bool(getattr(xpu.get_device_properties(idx), "has_fp64", True))
    except Exception:
        return True


def _xpu_target(torch: Any) -> DiffusionDeviceTarget:
    bf16_ok = False
    xpu = getattr(torch, "xpu", None)
    try:
        bf16_ok = bool(xpu.is_bf16_supported()) if xpu is not None else False
    except Exception:
        bf16_ok = False
    return DiffusionDeviceTarget(
        device = "xpu",
        dtype = torch.bfloat16 if bf16_ok else torch.float16,
        backend = "xpu",
        vendor = "intel",
        supports_model_cpu_offload = True,
        supports_default_torch_compile = False,
        supports_pinned_transfer = False,
        supports_float64 = _xpu_has_fp64(xpu) if xpu is not None else True,
    )


_MPS_BF16_LOCK = threading.Lock()
_mps_bf16_probe: Optional[tuple[Any, bool]] = None


def _mps_supports_bfloat16(torch: Any) -> bool:
    """Locked: concurrent MPS ops crash the process (pytorch/pytorch#197805)."""
    global _mps_bf16_probe
    cached = _mps_bf16_probe
    if cached is not None and cached[0] is torch:
        return cached[1]
    with _MPS_BF16_LOCK:
        cached = _mps_bf16_probe
        if cached is None or cached[0] is not torch:
            try:
                x = torch.ones(2, dtype = torch.bfloat16, device = "mps")
                ok = bool(torch.isfinite((x + x).float()).all().item())
            except Exception:
                ok = False
            cached = _mps_bf16_probe = (torch, ok)
        return cached[1]


MPS_HIGH_WATERMARK_ENV = "PYTORCH_MPS_HIGH_WATERMARK_RATIO"
_MPS_RATIO_MAX = 2.0
_MPS_CAP_OS_RESERVE_MIN = 1536 * 1024**2
_MPS_CAP_OS_RESERVE_FRAC = 0.10


def mps_high_watermark_ratio(
    recommended_bytes: Optional[int], total_ram_bytes: Optional[int]
) -> Optional[float]:
    """A finite cap raises an OOM callers can handle; torch's 1.7x default swaps."""
    try:
        recommended = int(recommended_bytes or 0)
        total = int(total_ram_bytes or 0)
    except (TypeError, ValueError):
        return None
    if recommended <= 0 or total <= 0:
        return None
    reserve = max(_MPS_CAP_OS_RESERVE_MIN, int(total * _MPS_CAP_OS_RESERVE_FRAC))
    cap = max(recommended, total - reserve)
    return round(min(_MPS_RATIO_MAX, cap / recommended), 4)


def _total_ram_bytes() -> Optional[int]:
    try:
        import psutil
        return int(psutil.virtual_memory().total)
    except Exception:  # noqa: BLE001 -- fall back to sysconf
        pass
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except Exception:  # noqa: BLE001
        return None


def _mps_cap_disabled() -> bool:
    if MPS_HIGH_WATERMARK_ENV in os.environ and os.environ.get(MPS_HIGH_WATERMARK_ENV) != "0.0":
        return True
    # The oversized-load opt-in leaves the allocator unbounded.
    return os.environ.get("UNSLOTH_DIFFUSION_ALLOW_OVERSIZED_LOAD", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def apply_mps_memory_cap(torch: Any, logger: Any = None) -> Optional[float]:
    """Set at runtime: the allocator reads its env once and may already exist."""
    if _mps_cap_disabled():
        return None
    try:
        mps = torch.mps
        ratio = mps_high_watermark_ratio(mps.recommended_max_memory(), _total_ram_bytes())
        if ratio is None:
            return None
        mps.set_per_process_memory_fraction(float(ratio))
    except Exception as exc:  # noqa: BLE001 -- old torch / no reading: keep the unbounded allocator
        if logger is not None:
            logger.info("diffusion: MPS memory cap not set (%s)", exc)
        return None
    if logger is not None:
        logger.info("diffusion: MPS allocations capped at %.3fx the recommended working set", ratio)
    return ratio


def _mps_or_cpu_target(torch: Any) -> DiffusionDeviceTarget:
    mps_available = False
    try:
        mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
        mps_available = bool(
            mps_backend is not None
            and callable(getattr(mps_backend, "is_available", None))
            and mps_backend.is_available()
        )
    except Exception:
        mps_available = False

    if mps_available:
        user_ratio = MPS_HIGH_WATERMARK_ENV in os.environ
        # Read once, when torch builds the allocator.
        os.environ.setdefault(MPS_HIGH_WATERMARK_ENV, "0.0")
        # Never silent float16: DiT activations overflow to inf, then NaN.
        dtype = torch.bfloat16 if _mps_supports_bfloat16(torch) else torch.float32
        if not user_ratio:
            apply_mps_memory_cap(torch)
        return DiffusionDeviceTarget(
            device = "mps",
            dtype = dtype,
            backend = "mps",
            vendor = "apple",
            supports_model_cpu_offload = False,
            supports_default_torch_compile = False,
            supports_pinned_transfer = False,
            supports_float64 = False,
        )
    return _cpu_target(torch)


def apply_cpu_render_threads(device: Any) -> Optional[int]:
    """Per-thread: call from the render thread."""
    if str(device).split(":")[0] != "cpu":
        return None
    if any(os.environ.get(name, "").strip() for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")):
        return None
    try:
        import torch

        from .sd_cpp_backend import _default_threads

        threads = int(_default_threads())
        if threads > 0 and torch.get_num_threads() != threads:
            torch.set_num_threads(threads)
            return threads
    except Exception:  # noqa: BLE001 -- a thread count is an optimisation only
        return None
    return None


def _cpu_target(torch: Any, dtype: Any = None) -> DiffusionDeviceTarget:
    if dtype is None and torch is not None:
        dtype = torch.float32
    return DiffusionDeviceTarget(
        device = "cpu",
        dtype = dtype,
        backend = "cpu",
        vendor = None,
        supports_model_cpu_offload = False,
        supports_default_torch_compile = False,
        supports_pinned_transfer = False,
    )
