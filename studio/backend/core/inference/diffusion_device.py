# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Device/dtype policy: Apple Silicon maps to MPS and ROCm to cuda; torch imported lazily."""

from __future__ import annotations

import os
import threading
import types
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen = True)
class DiffusionDeviceTarget:
    """Resolved torch device + compute dtype + per-backend capability flags."""

    device: str
    dtype: Any
    backend: str
    vendor: Optional[str]
    supports_model_cpu_offload: bool
    supports_default_torch_compile: bool
    supports_pinned_transfer: bool
    supports_float64: bool = True
    # Kept out of device: policies compare device to "cuda", so "cuda:1" would disable them.
    ordinal: Optional[int] = None

    @property
    def is_cuda_torch_device(self) -> bool:
        return self.device == "cuda"

    @property
    def torch_device(self) -> str:
        """The device string to PLACE weights on, indexed when one card was selected."""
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
    """Metal has no float64, so RoPE tables drop their float64 intermediate; a no-op where float64 works."""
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


# Downsample shortcuts that zero-pad only the frame axis in front, to a multiple of ``factor_t``.
_FRAME_PAD_CLASSES = frozenset({"QwenImage21AvgDown3D", "AvgDown3D"})


def _prepend_zero_frames(module: Any, args: tuple) -> Optional[tuple]:
    x = args[0]
    pad_t = -x.shape[2] % module.factor_t
    if not pad_t:
        return None
    import torch

    zeros = x.new_zeros((*x.shape[:2], pad_t, *x.shape[3:]))
    return (torch.cat([zeros, x], dim = 2), *args[1:])


# Same causal ``_padding`` + F.pad forward: Wan 2.x and the Qwen-Image VAE.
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
    """Qwen-Image VAE: the zero buffer only on one-frame, no-cache calls (the measured image path); multi-frame
    and cached calls keep the stock forward, whose MPS numerics against the zero buffer are unmeasured."""
    if cache_x is not None or x.dim() != 5 or x.shape[2] != 1:
        return type(module).forward(module, x, cache_x)
    return _zero_buffer_causal_conv(module, x, cache_x)


_CAUSAL_PAD_FORWARDS = {"QwenImageCausalConv3d": _zero_buffer_qwen_conv}

# MiniMax-H3's VAE conv (and the image VAE's copy of it): spatial F.pad, then the causal frames as a second F.pad.
_H3_CAUSAL_CLASSES = frozenset({"MiniMaxH3VideoCausalConv3d", "MiniMaxH3ImageCausalConv3d"})


def h3_causal_pad(x: Any, spatial: int, mode: str, front: int) -> Any:
    """The H3 conv input: ``spatial`` pixels each side in ``mode``, then ``front`` zero frames concatenated ahead.
    The same values as the stock frame-axis F.pad, which on MPS (torch 2.13) returns wrong data for a 5-D tensor:
    max |diff| 3.1 against CPU on a [1, 64, 5, 256, 544] decoder activation, 99.8% of elements off."""
    import torch
    import torch.nn.functional as F

    if spatial > 0:
        x = F.pad(x, (spatial, spatial, spatial, spatial, 0, 0), mode = mode)
    if front > 0:
        x = torch.cat([x.new_zeros((*x.shape[:2], front, *x.shape[3:])), x], dim = 2)
    return x


def _cat_front_h3_conv(module: Any, hidden_states: Any) -> Any:
    """``MiniMaxH3VideoCausalConv3d.forward`` with the causal zero frames concatenated instead of F.pad-ed."""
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
        # video_vae_mps_pertap's wrap: the same F.conv3d (padding 0, zeros mode) or its per-tap form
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
    """MPS F.pad returns wrong data for large 5-D frame-axis pads, so shortcuts concatenate zero frames."""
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
    """Sync per VAE call: queued work pins Metal buffers, and empty_cache can't free them."""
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
# RDNA3 / RDNA3.5 / RDNA4: bf16 WMMA. Measured on gfx1151 (Strix Halo); RDNA2 and older have no bf16 matrix path.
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
    """(mode, forced) for a non-off UNSLOTH_VIDEO_VAE_BF16_DECODE; unknown values cast weights, "1" also forces."""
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
    """fp32 Wan VAE decode is very slow on ROCm gfx11/12; UNSLOTH_VIDEO_VAE_BF16_DECODE selects bf16."""
    gate = os.environ.get(VAE_BF16_DECODE_ENV, "auto").strip().lower()
    if gate in _VAE_BF16_OFF or target.device != "cuda":
        return None
    vae = getattr(pipe, "vae", None)
    decode = getattr(vae, "decode", None)
    if not callable(decode) or getattr(decode, "_unsloth_bf16_decode", False):
        return None
    # NVIDIA's fp16 decode (diffusion_speed) owns the decoder dtype and recasts it to fp32 on a non-finite output.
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
        mode = "autocast"  # no separable decode half: cast nothing

    # Decode sits in a mutable slot so a compiled guard under this cast can be rewrapped.
    slot = types.SimpleNamespace(decode = decode)
    if mode == "weights":
        for part in parts:
            part.to(torch.bfloat16)
            # A path that reaches the decoder without vae.decode (a custom tiled / untiled decode) still gets bf16.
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
    """True if ``studio_device`` equals ``DeviceType.<name>`` (when that member exists)."""
    member = getattr(device_type, name, None)
    return member is not None and studio_device == member


def resolve_selected_cuda_ordinal(
    gpu_ids: Optional[list[int]], *, allow_ranking: bool = True
) -> Optional[int]:
    """The torch ordinal one diffusion load should run on, or None for automatic.

    ``gpu_ids`` carries PHYSICAL ids, as chat, training and the UI use. Torch indexes only the
    parent-visible subset, so under a ``CUDA_VISIBLE_DEVICES`` mask the two differ in value and
    order (``4,5`` -> torch 0,1; ``1,0`` reverses them), hence going through the hardware layer
    that owns the mask.

    Neither engine shards a checkpoint, so several cards resolve to one PRIMARY card (the
    multi-GPU layer, diffusion_multigpu, may place companions or a denoiser replica on the
    others, see :func:`resolve_selected_cuda_ordinals`): most free VRAM wins, as ``auto_select_gpu_ids`` already does for training, ties to the lowest ordinal. Taking
    the FIRST id instead would land on ordinal 0 whenever everything is selected, i.e. the small
    card on the mixed boxes this exists for. Resolved ONCE per load and carried, never re-derived:
    free VRAM moves the moment the checkpoint lands.

    Raises ValueError for a selection this host cannot honour, so the load is refused with a
    reason rather than quietly running somewhere the user did not choose.

    ``allow_ranking = False`` drops only the free-VRAM probe, for a caller that must not open a
    CUDA context (the plan routes while a trainer holds the cards). Validation and translation
    still run -- they read the mask and nvidia-smi -- so the single card the UI sends resolves and
    only a multi-card pick comes back None.
    """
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
    """{physical GPU id: bytes} of the models this load unloads first. Never raises."""
    if (os.environ.get(RANK_OUTGOING_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return {}
    try:
        from .gpu_residency import media_load_frees_vram_mib
        return {gpu: mib << 20 for gpu, mib in media_load_frees_vram_mib().items()}
    except Exception:  # noqa: BLE001
        return {}


RANK_FASTER_ENV = "UNSLOTH_DIFFUSION_RANK_FASTER"
# A faster card may show the desktop, but must have about the room of the roomiest one.
_FASTER_CARD_ROOM = 0.9
# bf16 and INT8 run natively from Ampere on; an older card down to here renders the same.
_AMPERE = (8, 0)
# Memory speed alone misleads: a 3090 has 1.4x an RTX 5070's and is no faster on FLUX.3 klein.
_OLDER_CARD_COMPUTE = 1.25
_NEWER_CORES = ("fp8", "nvfp4", "mxfp8")
# MiniMax-H3-Image and the MiniMax-H3 GGUF run every block on the first card, whatever the second one has free.
_NEVER_CUT_MIB = 1 << 40


def _gguf_mib(request: Any, fam: Any, bf16_gb: float) -> tuple[int, int]:
    """(least, most) MiB of a GGUF denoiser, which stays packed on the card: its file, or before the download a guess
    from its name."""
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
    # Bits per weight over all our files: those that keep layers dense (Z-Image Q4_0 6.0, Q4_K_M 5.0) store more.
    if dense:
        least, most = 0.98 * bits, 1.01 * bits
    elif token.endswith(("_M", "_XL")):
        least, most = bits + 0.5, bits + 1.8
    else:
        least, most = bits, bits + 2.7
    whole = bf16_gb * _MIB_PER_GB / 16
    return int(whole * least), estimate_gguf_resident_mib(int(whole * most))


def _h3_encoder_fits_ram(request: Any, small: bool) -> bool:
    """RAM can hold MiniMax-H3's text encoder beside the streamed denoiser, so no second card has to."""
    from .diffusion_memory import _available_system_memory_mib
    from .diffusion_minimax_h3_image import dit_gb_for, h3_image_te_scheme, te_gb_for

    encoder = h3_image_te_scheme(getattr(request, "text_encoder_quant", None))
    need_gb = dit_gb_for("int8" if small else None) + te_gb_for(encoder) + 4.0  # as plan_placement
    return (_available_system_memory_mib() or 0) * 2**20 >= need_gb * 1e9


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

        # A Hub id and its snapshot folder must size the same variant (klein 9B).
        display = getattr(request, "display_repo_id", None)
        base = getattr(request, "base_repo", None) or named_variant_base(fam, display, repo, name)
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

            # On top the planner asks for the decoder, two reserves and the measured working memory (FLUX.2 klein: not).
            least, most = _gguf_mib(request, fam, sizes[0])
            beside = int(sizes[2] * _MIB_PER_GB) + 2 * DISCRETE_RESERVE_FLOOR_MIB
            measured = calibrated_image_activation(fam.name)
            low = measured.headroom(tiled = True) if measured else work
            high = work if _references_unpriced(fam) else low
            if not getattr(request, "loras", None):  # an adapter of unknown size may need the slack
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
    """``chosen`` (an nvidia-smi index), or a faster rival (chat's rule, #25189) with 0.9x its room, and either twice
    the room or room for the denoiser (``need_mib``): a cut across two cards leaves the first card fewer blocks.
    A denoiser too large for all cards together (``split_mib``) streams on the first one alone, so the rival also takes
    that, unless its PCIe link is slower. ``needs_helper``: a second card has to hold the text encoder, which a loader
    refuses to a card older than the first."""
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


def rank_cuda_ordinals(ordinals: list[int]) -> list[int]:
    outgoing = _outgoing_vram_bytes()

    def _free_vram(ordinal: int) -> int:
        try:
            import torch

            free, total = torch.cuda.mem_get_info(ordinal)
            free = min(free + outgoing.get(physical_gpu_id_for_ordinal(ordinal), 0), total)
            from .diffusion_memory import _user_budget_reserve_mib

            if _user_budget_reserve_mib(1 << 20) <= 0:
                return int(free)
            return _ranking_room_mib(int(free) >> 20, int(total) >> 20) << 20
        except Exception:  # noqa: BLE001 -- an unreadable card sorts last rather than failing the load
            return -(1 << 62)

    return sorted(ordinals, key = lambda ordinal: (-_free_vram(ordinal), ordinal))


def resolve_selected_cuda_ordinals(gpu_ids: Optional[list[int]]) -> list[int]:
    """Every torch ordinal of the selection, in ascending order (validated and translated through the mask exactly as
    :func:`resolve_selected_cuda_ordinal` does). Empty for no selection; raises ValueError for one this host cannot
    honour. The multi-GPU layer (diffusion_multigpu) uses the cards beyond the primary."""
    wanted = sorted({int(gpu_id) for gpu_id in gpu_ids or ()})
    if not wanted:
        return []
    try:
        from utils.hardware.hardware import (
            get_parent_visible_gpu_ids,
            resolve_requested_gpu_ids,
        )
    except Exception as exc:  # noqa: BLE001 -- without the hardware layer the mask is unknowable
        raise ValueError(f"GPU selection is unavailable on this host: {exc}") from exc
    allowed = resolve_requested_gpu_ids(wanted)
    visible = get_parent_visible_gpu_ids()
    # Patched forwards mirroring diffusers semantics with a fused fast path, e.g. addcmul(input, t1, t2) == input + t1 * t2
    ordinals = [visible.index(gpu_id) for gpu_id in allowed if gpu_id in visible]
    if not ordinals:
        raise ValueError(
            f"Requested GPU {wanted} but none of them are visible to this process "
            f"(visible: {visible}). Clear the GPU selection to use the default device."
        )
    return sorted(dict.fromkeys(ordinals))


def physical_gpu_id_for_ordinal(ordinal: Optional[int]) -> Optional[int]:
    """The PHYSICAL GPU id (the UI's and ``gpu_ids``' index space) of torch ``ordinal``, the inverse of
    :func:`resolve_selected_cuda_ordinals`: under ``CUDA_VISIBLE_DEVICES=1,0`` ordinal 0 is physical 1. None when the
    ordinal is unknown or the mask cannot be read as numeric ids; never raises (status reads it)."""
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
# Set by an auto-switch for its locality check and the load it starts (both copy this context), so free VRAM
# moving in between cannot rank the load onto a card whose precision picks an artifact the check never saw.
# A pinned None is a decision too (keep the current device), so the backend fallbacks honour it.
_PLANNED_ORDINAL: ContextVar[Any] = ContextVar("media_planned_gpu_ordinal", default = _UNPLANNED)

# Free-VRAM readings this close are noise, so the lower ordinal keeps an idle uniform host on card 0.
_AUTO_FREE_TIE_BYTES = 256 * 1024**2
# Set once any thread was pinned to a card other than 0: pooled workers may then sit elsewhere.
_PINNED_AWAY_FROM_ZERO = False


def resolve_auto_cuda_ordinal(**rule: Any) -> Optional[int]:
    """The torch ordinal an AUTOMATIC diffusion load should run on, or None to keep the current device.

    Bare "cuda" is the current device, PCI slot 0 under Studio's PCI_BUS_ID order, so on a multi-GPU host
    the load budgeted against that card alone and offloaded to RAM beside an idle bigger one (#8235). Neither
    engine shards, so this picks ONE card: most free VRAM, like ``auto_select_gpu_ids`` and Ollama's
    single-GPU fit, ties to the lowest ordinal. nvidia-smi only, no CUDA context per card; keyed by the parent-visible list.

    None when card 0 wins (ties included) on identical cards, on one visible card (unchanged),
    a UUID/MIG mask (no physical ids), ROCm (an APU's free reading is the
    shared host pool, which would outrank a discrete card), a CUDA order other than nvidia-smi's (its rows are
    then not torch's ordinals), an integrated GPU (its rows are a carve-out or N/A, and its real budget is the
    shared host pool), missing nvidia-smi telemetry and any failure. Never raises. Only cards at least as
    capable as the current one compete for the most room; :func:`_faster_card` may then move
    to a faster one with enough room.
    """
    planned = _PLANNED_ORDINAL.get()
    if planned is not _UNPLANNED:
        return planned
    try:
        from utils.hardware import hardware as hw

        if hw.IS_ROCM:
            return None
        visible = hw.get_parent_visible_gpu_ids()
        if len(visible) < 2:
            return None
        if hw._cuda_instance_ids_active():
            # MIG instance ordinals are not nvidia-smi rows; keep card 0 explicit.
            return 0
        if not hw._cuda_order_matches_smi():
            # Rows are not ordinals: keep card 0 unless cards are provably identical.
            return None if hw._cuda_cards_identical() is True else 0
        if hw._integrated_cuda_rows(visible)[0]:
            return None
        result = hw._smi_visible_utilization(hw._get_parent_visible_gpu_spec())
        devices = (result or {}).get("devices", [])
        from utils.hardware import nvidia

        caps = nvidia.get_compute_capabilities()
    except Exception:  # noqa: BLE001 -- automatic placement falls back to the current device
        return None
    # CUDA stops a mask at an entry naming no card ("0,99,1" is just 0), so later ids are not ordinals.
    if not {d.get("index") for d in devices} >= set(visible):
        return None
    # Only cards at least as capable as ordinal 0; older ones may lack torch kernels/precision.
    floor = caps.get(visible[0])
    if floor is None:
        return None
    try:
        from .diffusion_memory import _user_budget_reserve_mib
        budgeted = _user_budget_reserve_mib(1 << 20) > 0
    except Exception:  # noqa: BLE001 -- unreadable setting: the default ranking
        budgeted = False
    outgoing = _outgoing_vram_bytes()
    free_by_ordinal: dict[int, float] = {}
    free, totals_by_index, room, links = {}, {}, {}, {}
    for device in devices:
        index, total, used = (
            device.get("index"),
            device.get("vram_total_gb"),
            device.get("vram_used_gb"),
        )
        if index not in visible or total is None or used is None:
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
        # Physical rows hide MIG slices (CUDA ordinals are slices or absent before R570), so a
        # row-ranked winner is not a CUDA card; unknown MIG status or MIG in the set keeps card 0.
        mig = hw._nvidia_mig_gpu_indices_or_none()
        if mig is None or set(visible) & mig:
            return 0
        return winner
    # Card 0 won: identical cards (same capability and size) return None, while mixed cards or a
    # pooled thread elsewhere keep 0 explicit so preflight and load read the ranked card.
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
    """smi_free_total_mib and smi_util_pct share one nvidia-smi reading inside this block; failures are not cached."""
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
    """(free, total) MiB of torch ordinal ``ordinal`` from nvidia-smi, so a card can be sized without a CUDA context
    on it. (None, None) wherever ``resolve_auto_cuda_ordinal`` would not trust the rows (ROCm, a CUDA order other
    than nvidia-smi's, a mask naming no card, an integrated or MIG card, missing telemetry). An R570+ MIG instance
    ordinal is sized from that instance's own slice row, or (None, None) when it was not read. Total minus used counts
    what the driver reserves as free (413 MiB on an RTX 5090); ``unreserved`` reads memory.free instead. Never raises."""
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
    """nvidia-smi utilization.gpu (percent) of torch ordinal ``ordinal``, without a CUDA context; None wherever
    :func:`smi_free_total_mib` would not trust the rows. Never raises."""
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


def auto_cuda_ranking_possible_cached() -> Optional[bool]:
    """``auto_cuda_ranking_possible`` when it can be answered from state already in memory, else None.

    For the event loop: a cold device detection, an uncounted unmasked host or a non-numeric mask may run
    nvidia-smi, so those go to a worker thread instead.
    """
    try:
        from utils.hardware import hardware as hw

        if hw.DEVICE is None:
            return None
        # Memory only: get_device() waits on _DETECT_LOCK in detection; runs on the event loop.
        if hw.IS_ROCM or hw.DEVICE != hw.DeviceType.CUDA:
            return False
        if not hw.DETECTION_COMPLETE.is_set():
            return None
        mask = os.environ.get("CUDA_VISIBLE_DEVICES")
        if mask is None:
            # A stray HIP/ROCR mask is then read as the mask: leave that to the worker gate.
            if hw._physical_gpu_count is None or {
                "HIP_VISIBLE_DEVICES",
                "ROCR_VISIBLE_DEVICES",
            } & set(os.environ):
                return None
            # The count in memory: get_physical_gpu_count() may re-read nvidia-smi, the worker gate does.
            return hw._physical_gpu_count >= 2
        if not all(token.strip().isdigit() for token in mask.split(",") if token.strip()):
            return None
        # get_parent_visible_gpu_ids' CUDA rule, without its get_device(): an empty entry ends the
        # list and a repeat empties it.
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
    """Whether an automatic load could pick another card: NVIDIA CUDA with 2+ parent-visible GPUs.

    Read from the cached device and mask only (no torch, no capability or dtype probe), so zero / one GPU,
    ROCm, XPU, MPS and CPU keep the pre-ranking fast path. Never raises.
    """
    try:
        from utils.hardware import hardware as hw

        # Resolve first: a cold get_device() is what sets IS_ROCM.
        device = hw.get_device()
        if hw.IS_ROCM or device != hw.DeviceType.CUDA:
            return False
        return len(hw.get_parent_visible_gpu_ids()) >= 2
    except Exception:  # noqa: BLE001 -- unknown host keeps the current device
        return False


def auto_cuda_ordinal_for_load(**rule: Any) -> Optional[int]:
    """``resolve_auto_cuda_ordinal`` behind the cheap gate and the CUDA target check, for automatic loads."""
    planned = _PLANNED_ORDINAL.get()
    if planned is not _UNPLANNED:
        return planned
    if not auto_cuda_ranking_possible():
        return None
    if resolve_diffusion_device_target().device != "cuda":
        return None
    return resolve_auto_cuda_ordinal(**rule)


@contextmanager
def diffusion_device_scope(ordinal: Optional[int]):
    """Restores the prior CUDA device so a pooled worker's pin does not leak into the next request."""
    if ordinal is None:
        yield
        return
    # Only entering may fail; body exceptions must propagate untouched (yield-after-throw).
    try:
        import torch
        scope = torch.cuda.device(ordinal)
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
    """Thread-local, so each loading or running thread must call it; offload reads the current device."""
    if not target.is_cuda_torch_device:
        return
    pin_cuda_ordinal(target.ordinal)


def pin_cuda_ordinal(ordinal: Optional[int]) -> None:
    """``torch.cuda.set_device``, thread-local, never fatal. A no-op for None."""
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
    """Returns the card weights actually sit on; a pooled worker's pin would go stale."""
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
    """Honours ordinal only on CUDA/ROCm; a missing torch yields a torch-free CPU target, not a crash."""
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
    """``resolve_diffusion_device_target().backend == "cpu"`` without its dtype probes, which initialise CUDA / MPS in
    the server: a status poll asks this. Never raises; an unreadable probe reads as not cpu."""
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
    """Reconstruct a target from a (device, dtype) pair, so a caller overriding the tuple (the
    ``_pick_device_and_dtype`` shim / monkeypatch path) can still recover the capability flags."""
    device, _, index = str(torch_device).partition(":")
    if device == "cuda":
        try:
            import torch

            from .rocm_bf16 import is_rocm_torch

            # Tag-aware: AMD SDK / Radeon wheels leave torch.version.hip unset.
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
            # An overriding caller's "cuda:1" is a device choice to keep, not one to drop back to ordinal 0.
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
            # float64_device() (VAE tiling blend weights) comes through here, not _xpu_target.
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
    """Device to build float64 values on before moving the result to ``device``: itself, or CPU when it has no float64."""
    target = diffusion_device_target_from_torch_device(str(device), None)
    return device if target.supports_float64 else "cpu"


def _rocm_compile_allowed() -> bool:
    """Kill switch only; the install probe runs at compile time (``diffusion_rocm_compile``)."""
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
        # is_bf16_supported() takes no device argument: scope the selected card current.
        from .rocm_bf16 import rocm_bf16_supported
        try:
            with diffusion_device_scope(ordinal):
                bf16_ok = rocm_bf16_supported(torch, ordinal)
        except Exception:
            bf16_ok = False
        dtype = torch.bfloat16 if bf16_ok else torch.float16
    else:
        # bf16 needs Ampere+ by capability: pre-Ampere reports supported but emulates slowly.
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


# Arc A-series has no fp64 ("Required aspect fp64"); 0 skips the probe.
XPU_FP64_PROBE_ENV = "UNSLOTH_DIFFUSION_XPU_FP64_PROBE"


def _xpu_has_fp64(xpu: Any, index: Optional[int] = None) -> bool:
    """True when the probe is off or unanswerable."""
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
# (torch module, answer): keyed on the module so a stand-in torch gets its own probe.
_mps_bf16_probe: Optional[tuple[Any, bool]] = None


def _mps_supports_bfloat16(torch: Any) -> bool:
    """bfloat16 probe (macOS 14+; older raises): tiny forced compute, not a macOS / chip guess. Run once per process
    under a lock: status polls resolve the target from several threads, and concurrent MPS ops crash the process
    (pytorch/pytorch#197805)."""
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
# torch's accepted range for the high watermark ratio (MPSAllocator default_high_watermark_upper_bound).
_MPS_RATIO_MAX = 2.0
# Room left outside the cap for macOS, the window server and this process's own CPU-side memory.
_MPS_CAP_OS_RESERVE_MIN = 1536 * 1024**2
_MPS_CAP_OS_RESERVE_FRAC = 0.10


def mps_high_watermark_ratio(
    recommended_bytes: Optional[int], total_ram_bytes: Optional[int]
) -> Optional[float]:
    """Caps Metal at RAM minus OS reserve, not below the working set (None if unread); 0.0 lifts it
    (torch's 1.7x default swaps); finite caps raise OOM that backoff and tile retry handle."""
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
    # The oversized-load opt-in asks to run past the unified-memory guard, so it keeps the unbounded allocator too.
    return os.environ.get("UNSLOTH_DIFFUSION_ALLOW_OVERSIZED_LOAD", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def apply_mps_memory_cap(torch: Any, logger: Any = None) -> Optional[float]:
    """Cap MPS allocations below physical RAM (``mps_high_watermark_ratio``). Returns the ratio set, or None when
    nothing was changed: a user-set PYTORCH_MPS_HIGH_WATERMARK_RATIO, the oversized-load opt-in, or torch without
    ``recommended_max_memory`` (< 2.5) / ``set_per_process_memory_fraction``. Set at runtime because the allocator
    may already exist (its env reading is one-shot), and best-effort: a failure keeps today's allocator."""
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
        # torch reads PYTORCH_MPS_HIGH_WATERMARK_RATIO once, when the allocator is built (the probe below, or an earlier
        # recommended_max_memory() reading). 0.0 here only lifts torch's 1.7x-of-working-set default, which sits above
        # physical RAM; apply_mps_memory_cap() then sets the finite cap. setdefault respects an override.
        os.environ.setdefault(MPS_HIGH_WATERMARK_ENV, "0.0")
        # Prefer bfloat16 (macOS 14+, fp32's exponent range), else float32; never silent float16,
        # DiT activations overflow it (Z-Image MLP peaks near 9e5 -> inf -> NaN).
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
    """Match torch CPU threads to sd.cpp's ``_default_threads``; per thread, so call from the render thread. An explicit
    OMP_NUM_THREADS / MKL_NUM_THREADS (torch sizes its intra-op pool from them) is kept, as configure_cpu_threads does."""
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
    # torch is None on the no-torch CPU fallback; leave dtype=None rather than crash.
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
