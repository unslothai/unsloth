# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import contextvars
import functools
import math
import os
import platform
import re
import tempfile
import threading
import time
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from utils.audio_resampler import AudioResampler, freed_encoders

from .video_frames import decoded_frames, frame_threads_first

# Must equal the minimax-h3 family gguf_repo, or downloads come from a community repack.
H3_GGUF_REPO = "unsloth/MiniMax-H3-GGUF"
# Video loads never read the Comfy-Org repack, cached or not.
H3_COMPONENT_REPO = "unsloth/MiniMax-H3-GGUF"
# Official MiniMaxAI weights in sd.cpp layout; identical repack copies in vae/ stay for released builds.
H3_VIDEO_VAE = "vae/official/minimax_h3_video_vae_fp16.safetensors"
H3_AUDIO_VAE = "vae/official/minimax_h3_audio_vae_fp32.safetensors"
H3_QWEN_Q2 = "qwen3vl_32b_minimax_h3-Q2_K_M.gguf"
H3_QWEN_Q4 = "qwen3vl_32b_minimax_h3-Q4_K_M.gguf"

# diffusers' grid of n points runs n - 1 evaluations; SGLang/ComfyUI/sd.cpp run n. "0" = old grid.
H3_STEP_EVALUATIONS_ENV = "UNSLOTH_H3_STEP_EVALUATIONS"


def h3_step_evaluations_enabled() -> bool:
    return os.environ.get(H3_STEP_EVALUATIONS_ENV, "").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def h3_num_inference_steps(steps: int) -> int:
    return int(steps) + 1 if h3_step_evaluations_enabled() else int(steps)


# Measured with component CPU offload; the base is the largest component plus overhead.
H3_DIFFUSERS_VRAM_BASE_GB = 68.5
H3_DIFFUSERS_VRAM_GB_PER_MPIXEL_FRAME = 0.08

# A pinned torchao denoiser cannot move mid-block, so its size adds to the floor.
H3_DIFFUSERS_VRAM_OVERHEAD_GB = 1.8
H3_DIFFUSERS_VRAM_PINNED_OVERHEAD_GB = 2.6
H3_TEXT_ENCODER_BF16_GB = 66.7
H3_TRANSFORMER_BF16_GB = 66.3
# Video + audio VAE (bf16_components_gb), a floor so a tiny conditioner can't claim an unfit base.
H3_VAE_RESIDENT_GB = 11.1
# Both VAEs as this loader builds them: video bf16, audio fp32.
H3_VAE_BUILT_GB = 6.2
# Streamed denoiser on the device: running and prefetched groups plus top-level modules.
H3_TRANSFORMER_STREAMED_GB = 3.0


# Hosted prequant denoisers are pruned (curve-form adaLN), so well under half the bf16 size.
H3_TRANSFORMER_PREQUANT_GB: dict[str, float] = {"int8": 20.3, "fp8": 20.3}


def h3_transformer_resident_gb(scheme: Optional[str]) -> float:
    """Resident GB: the hosted pre-quantized size for an engaged scheme, else the bf16 size."""
    return H3_TRANSFORMER_PREQUANT_GB.get(scheme or "", H3_TRANSFORMER_BF16_GB)


def h3_diffusers_vram_base_gb(
    *,
    text_encoder_gb: Optional[float] = None,
    transformer_gb: Optional[float] = None,
    transformer_pinned: bool = False,
    vae_gb: Optional[float] = None,
) -> float:
    text_encoder = H3_TEXT_ENCODER_BF16_GB if text_encoder_gb is None else float(text_encoder_gb)
    transformer = H3_TRANSFORMER_BF16_GB if transformer_gb is None else float(transformer_gb)
    if transformer_pinned:
        vae = H3_VAE_RESIDENT_GB if vae_gb is None else min(H3_VAE_RESIDENT_GB, float(vae_gb))
        offloaded = max(text_encoder, vae)
        return transformer + offloaded + H3_DIFFUSERS_VRAM_PINNED_OVERHEAD_GB
    return max(text_encoder, transformer) + H3_DIFFUSERS_VRAM_OVERHEAD_GB


def estimate_h3_diffusers_vram_gb(
    width: int,
    height: int,
    num_frames: int,
    *,
    reference_volume: float = 0.0,
    text_encoder_gb: Optional[float] = None,
    transformer_gb: Optional[float] = None,
    transformer_pinned: bool = False,
    transformer_streamed: bool = False,
    text_encoder_streamed: bool = False,
    activation_gb_per_mpixel_frame: Optional[float] = None,
    vae_gb: Optional[float] = None,
    sink_vae_gb: Optional[float] = None,
) -> float:
    """Unset sizes keep the released bf16 floor."""
    volume_mpixel_frames = width * height * num_frames / 1_000_000
    if text_encoder_streamed:
        from .video_minimax_h3_te import H3_TE_STREAMED_GB
        text_encoder_gb = H3_TE_STREAMED_GB
        if transformer_streamed:
            # Nothing big is resident: the largest phase plus the top-level group.
            from .video_minimax_h3_residency import H3_TOP_LEVEL_GB, h3_phase_need_gb
            return h3_phase_need_gb(
                width,
                height,
                num_frames,
                reference_volume = reference_volume,
                te_streamed_gb = H3_TE_STREAMED_GB,
                fragmentation = False,
                top_gb = H3_TOP_LEVEL_GB,
                activation_gb_per_mpixel_frame = activation_gb_per_mpixel_frame,
                sink_vae_gb = sink_vae_gb,
            )
    if transformer_streamed:
        text_encoder = (
            H3_TEXT_ENCODER_BF16_GB if text_encoder_gb is None else float(text_encoder_gb)
        )
        activations = H3_DIFFUSERS_VRAM_GB_PER_MPIXEL_FRAME * volume_mpixel_frames
        from .video_minimax_h3_sol_vae import sol_decode_need_gb

        return max(
            text_encoder + H3_DIFFUSERS_VRAM_OVERHEAD_GB,
            max(H3_TRANSFORMER_STREAMED_GB, H3_VAE_RESIDENT_GB)
            + H3_DIFFUSERS_VRAM_OVERHEAD_GB
            + max(activations, sol_decode_need_gb(width, height, num_frames)),
        )
    base = h3_diffusers_vram_base_gb(
        text_encoder_gb = text_encoder_gb,
        transformer_gb = transformer_gb,
        transformer_pinned = transformer_pinned,
        vae_gb = vae_gb,
    )
    from .video_minimax_h3_sol_vae import sol_decode_need_gb

    # With UNSLOTH_H3_SOL_VAE=1, the Sol decode runs after the denoise, so a max, not a sum.
    return base + max(
        H3_DIFFUSERS_VRAM_GB_PER_MPIXEL_FRAME * volume_mpixel_frames,
        sol_decode_need_gb(width, height, num_frames),
    )


H3_DIFFUSERS_HOST_RAM_TIER_VRAM_GB = 132.0
H3_DIFFUSERS_HOST_RAM_HIGH_VRAM_GB = 85.0
# The offload tier parks every component in host RAM, so the floor is their sum plus this.
H3_DIFFUSERS_HOST_RAM_HEADROOM_GB = 5.9
# "0" prices a load wholly resident on the GPU as if its weights were parked in host RAM.
H3_HOST_RESIDENT_FLOOR_ENV = "UNSLOTH_H3_HOST_RESIDENT_FLOOR"


def h3_whole_set_host_ram_gb() -> Optional[float]:
    """Host-RAM floor with the whole set on the GPU: VAEs (built in host RAM) plus headroom."""
    if str(os.environ.get(H3_HOST_RESIDENT_FLOOR_ENV, "1")).strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return None
    return H3_VAE_RESIDENT_GB + H3_DIFFUSERS_HOST_RAM_HEADROOM_GB


# "0" restores MemAvailable plus the whole RSS.
H3_HOST_GUARD_HELD_ENV = "UNSLOTH_H3_HOST_GUARD_HELD"


def _proc_status_kb(fields: tuple[str, ...]) -> Optional[dict[str, int]]:
    try:
        with open("/proc/self/status", encoding = "utf-8") as handle:
            found = {}
            for line in handle:
                key, _, value = line.partition(":")
                if key in fields:
                    found[key] = int(value.split()[0])
    except (OSError, ValueError, IndexError):
        return None
    return found if len(found) == len(fields) else None


def h3_native_host_available_bytes() -> int:
    """A native render is a separate process, so nothing this one holds is added back."""
    from utils import host_memory

    usable_mib = host_memory.usable_host_ram_mib()
    if usable_mib is None:
        raise RuntimeError("available host RAM could not be read")
    return max(int(usable_mib), 0) << 20


def h3_process_held_host_bytes() -> int:
    """RssAnon + RssShmem, not file pages (MemAvailable counts those); whole RSS off Linux."""
    import psutil

    fields = _proc_status_kb(("RssAnon", "RssShmem"))
    if fields is None or str(os.environ.get(H3_HOST_GUARD_HELD_ENV, "1")).strip() == "0":
        return int(psutil.Process().memory_info().rss)
    return (fields["RssAnon"] + fields["RssShmem"]) * 1024


# "0" restores the uncredited cgroup headroom.
H3_HOST_GUARD_CREDIT_MAPPED_ENV = "UNSLOTH_H3_HOST_GUARD_CREDIT_MAPPED"


def h3_host_capacity_bytes(outgoing_bytes: int = 0) -> int:
    """Clean mapped pages count as reclaimable, else MGLRU list moves flip the reading."""
    import psutil
    from utils import host_memory

    available = int(psutil.virtual_memory().available)
    credit = str(os.environ.get(H3_HOST_GUARD_CREDIT_MAPPED_ENV, "1")).strip() != "0"
    budgets = host_memory.cgroup_memory_budgets(credit_mapped = credit)
    headroom_mib = host_memory.cgroup_headroom_mib(budgets)
    if headroom_mib is not None:
        available = min(available, int(headroom_mib) << 20)
    capacity = available + outgoing_bytes + h3_process_held_host_bytes()
    limit_mib = host_memory.cgroup_limit_mib(budgets)
    if limit_mib is not None:
        capacity = min(capacity, int(limit_mib) << 20)
    return capacity


# Measured as non-reclaimable memory, not RSS, which counts reclaimable mmap'd pages.
H3_DIFFUSERS_HOST_RAM_STREAMED_SET_GB = 40.0
# RSS-based floor for streamed sets larger than the measured one.
H3_DIFFUSERS_HOST_RAM_STREAMED_RSS_GB = 70.0
# A denoiser block kept on the card gives its host copy back.
H3_HOST_RELEASED_FLOOR_ENV = "UNSLOTH_H3_HOST_RELEASED_FLOOR"
# Floor when the load pins only streaming blocks, measured with card-kept copies added back.
H3_DIFFUSERS_HOST_RAM_RELEASED_SET_GB = 34.0
# Below this many GB given back, the released-set floor is unused.
H3_RELEASED_SET_MIN_GB = 4.0
# With few host copies given back, pins stop at the reserve and other blocks stream from the mapped file.
H3_BUDGETED_PINS_GB = 29.0
# Pin reserve H3_BUDGETED_PINS_GB assumes, above a 32 GB PC's usual one.
H3_BUDGETED_PINS_RESERVE_MIB = 5800
# A clip asks for less than its load, or a load at the limit would refuse its own clips.
H3_BUDGETED_PINS_CLIP_SLACK_GB = 1.0
# No lower than the least free RAM a default clip was measured with (24 GB card).
H3_RELEASED_SET_LEAST_GB = 26.0
# "0" restores H3_DIFFUSERS_HOST_RAM_STREAMED_SET_GB as the floor.
H3_HOST_RELEASED_SET_ENV = "UNSLOTH_H3_HOST_RELEASED_SET"
# Smallest host measured with a load using the released-set floor.
H3_RELEASED_LOAD_HOST_GB = 32.0
# Of the card's total, before a load: driver, CUDA context, a desktop.
H3_RELEASED_CARD_OTHER_GB = 2.0


def h3_host_released_floor_enabled() -> bool:
    from .video_minimax_h3_residency import h3_dit_resident_enabled, h3_resident_unpin_enabled
    value = os.environ.get(H3_HOST_RELEASED_FLOOR_ENV, "").strip().lower()
    return (
        platform.system() == "Linux"
        and value not in ("0", "off", "false", "no")
        and h3_dit_resident_enabled()
        and h3_resident_unpin_enabled()
    )


def h3_small_plan_exists() -> bool:
    from utils.paths.path_utils import _is_wsl
    value = os.environ.get(H3_HOST_RELEASED_SET_ENV, "").strip().lower()
    # WSL2 is unmeasured: there card memory counts against the PC's RAM too.
    return value not in ("0", "off", "false", "no") and not _is_wsl()


# Settled by the load that places its weights, and kept for its clips: pins, blocks and RAM limits belong together.
_small_plan_by_free_ram = False


def h3_settle_small_plan(small: bool) -> None:
    global _small_plan_by_free_ram
    _small_plan_by_free_ram = bool(small)


def h3_released_set_gb(small: Optional[bool] = None) -> float:
    if small is None:
        small = (
            _small_plan_by_free_ram
            or h3_host_total_bytes() / 1e9 < H3_DIFFUSERS_HOST_RAM_STREAMED_SET_GB
        )
    if small and h3_small_plan_exists():
        return H3_DIFFUSERS_HOST_RAM_RELEASED_SET_GB
    return H3_DIFFUSERS_HOST_RAM_STREAMED_SET_GB


def h3_small_plan_wanted(
    capacity_gb: float,
    released_gb: float,
    adapter_gb: float = 0.0,
) -> Optional[bool]:
    """None: neither plan has the RAM. The 0.5 GB margins: a clip finds up to 1 GB less than its load did."""
    whole = h3_released_host_ram_gb(released_gb, 0.0, adapter_gb = adapter_gb, small = False)
    if capacity_gb >= whole + 0.5 or not h3_small_host(True):
        return False
    need_gb = h3_released_host_ram_gb(
        released_gb, adapter_gb = adapter_gb, budgeted_pins = True, small = True
    )
    if need_gb < whole and capacity_gb + 0.5 >= need_gb:
        return True
    return False if capacity_gb + 0.5 >= whole else None


def _h3_budgeted_pins_apply(small: Optional[bool] = None) -> bool:
    from .diffusion_prequant import prequant_mmap_enabled

    # Unmapped, an unpinned block is a private copy too.
    return h3_small_host(small) and prequant_mmap_enabled("cuda")


def h3_budgeted_pins_spare_bytes() -> int:
    """Pin reserve beyond the usual one when every block streams; 0 in a larger PC."""
    from .diffusion_memory import _pin_reserve_mib

    if not _h3_budgeted_pins_apply():
        return 0
    usual = _pin_reserve_mib(h3_host_total_bytes() >> 20)
    return max(0, H3_BUDGETED_PINS_RESERVE_MIB - usual) << 20


def h3_released_host_ram_gb(
    released_gb: float,
    clip_gb: Optional[float] = None,
    *,
    adapter_gb: float = 0.0,
    budgeted_pins: bool = False,
    small: Optional[bool] = None,
) -> float:
    """``clip_gb``: frames beyond the default clip's, in RAM twice at most (the frames and the encoder's queue)."""
    whole = H3_DIFFUSERS_HOST_RAM_STREAMED_SET_GB - released_gb + adapter_gb
    lowered = whole
    kept = released_gb >= H3_RELEASED_SET_MIN_GB
    if kept:
        lowered = h3_released_set_gb(small) - released_gb + adapter_gb
    # A load keeping that much on the card never copies it; only the line above judges its clips.
    if budgeted_pins and not (kept and clip_gb is None) and _h3_budgeted_pins_apply(small):
        slack = 0.0 if clip_gb is None else H3_BUDGETED_PINS_CLIP_SLACK_GB
        lowered = min(lowered, H3_BUDGETED_PINS_GB - slack + adapter_gb)
    if lowered == whole:
        return whole
    return min(whole, max(lowered + 2 * (clip_gb or 0.0), H3_RELEASED_SET_LEAST_GB))


def h3_small_host(small: Optional[bool] = None) -> bool:
    return (
        h3_host_released_floor_enabled()
        and h3_released_set_gb(small) < H3_DIFFUSERS_HOST_RAM_STREAMED_SET_GB
    )


# RX 9060 XT 16 GB, RX 9070 (XT). A 32 GB card uploads straight from the mapped file, which on ROCm costs private memory.
_H3_RADEON_ARCHS = frozenset({"gfx1200", "gfx1201"})
_H3_RADEON_GIB = (15.5, 17)


def h3_radeon_16gb(device: Any = None) -> bool:
    """On ROCm only. Without an index in ``device``: the card this thread uses."""
    import torch

    from utils.paths.path_utils import _is_wsl

    from .rocm_bf16 import _device_gfx_arch

    ordinal = None if device is None else torch.device(device).index
    if _is_wsl() or _device_gfx_arch(torch, ordinal) not in _H3_RADEON_ARCHS:
        return False
    if ordinal is None:
        ordinal = torch.cuda.current_device()
    total = torch.cuda.get_device_properties(ordinal).total_memory
    return _H3_RADEON_GIB[0] <= total / 1024**3 <= _H3_RADEON_GIB[1]


def h3_clip_beyond_default_gb(width: int, height: int, frames: int) -> float:
    from .video_families import detect_video_family

    fam = detect_video_family("MiniMaxAI/MiniMax-H3")
    usual_w, usual_h = fam.ui_default_resolution
    return max(0, width * height * frames - usual_w * usual_h * fam.default_num_frames) * 3 / 1e9


def h3_streamed_card_gib() -> float:
    return H3_8GB_TIER_GPU_GIB if h3_sink_decode_floor_enabled() else H3_12GB_TIER_GPU_GIB


def h3_card_renders_default_clip(
    total_gib: float,
    free_gb: float,
    *,
    rocm: bool = False,
) -> bool:
    """Keep in step with ``_h3_sink_decode_vae_gb``, which prices the decode before a clip."""
    if not rocm and total_gib < H3_12GB_TIER_GPU_GIB and h3_sink_decode_floor_enabled():
        return total_gib >= H3_8GB_TIER_GPU_GIB
    from .video_families import detect_video_family

    fam = detect_video_family("MiniMaxAI/MiniMax-H3")
    need_gb = estimate_h3_diffusers_vram_gb(
        *fam.ui_default_resolution,
        fam.default_num_frames,
        transformer_streamed = True,
        text_encoder_streamed = True,
    )
    # Generate allows the same 0.25 GB.
    return free_gb + 0.25 >= need_gb


def h3_predicted_released_gb(card_gb: float) -> Optional[float]:
    """None: the card is too small for any clip."""
    if card_gb * 1e9 / 2**30 < h3_streamed_card_gib():
        return None
    from .video_families import detect_video_family
    from .video_minimax_h3_residency import H3_TOP_LEVEL_GB, h3_phase_need_gb
    from .video_minimax_h3_te import H3_TE_STREAMED_GB

    fam = detect_video_family("MiniMaxAI/MiniMax-H3")
    need = h3_phase_need_gb(
        *fam.ui_default_resolution, fam.default_num_frames, te_streamed_gb = H3_TE_STREAMED_GB
    )
    room = card_gb - H3_RELEASED_CARD_OTHER_GB - need
    return max(0.0, min(room, H3_TRANSFORMER_PREQUANT_GB["int8"]) - H3_TOP_LEVEL_GB)


def estimate_h3_diffusers_host_ram_gb(
    available_vram_gb: float,
    *,
    text_encoder_gb: Optional[float] = None,
    transformer_gb: Optional[float] = None,
    transformer_streamed: bool = False,
    text_encoder_streamed: bool = False,
    whole_set_resident: bool = False,
    shared_render_gb: float = 0.0,
    released_gb: float = 0.0,
    clip_gb: float = 0.0,
    budgeted_pins: bool = False,
) -> float:
    """A streamed denoiser counts twice; a slab-arena pin passes ``transformer_streamed`` False."""
    if whole_set_resident:
        resident_floor = h3_whole_set_host_ram_gb()
        if resident_floor is not None:
            offload_floor = estimate_h3_diffusers_host_ram_gb(
                available_vram_gb,
                text_encoder_gb = text_encoder_gb,
                transformer_gb = transformer_gb,
                transformer_streamed = transformer_streamed,
                text_encoder_streamed = text_encoder_streamed,
            )
            return min(offload_floor, resident_floor + max(0.0, float(shared_render_gb)))
    if available_vram_gb >= H3_DIFFUSERS_HOST_RAM_TIER_VRAM_GB and not transformer_streamed:
        return H3_DIFFUSERS_HOST_RAM_HIGH_VRAM_GB
    text_encoder = H3_TEXT_ENCODER_BF16_GB if text_encoder_gb is None else float(text_encoder_gb)
    transformer = H3_TRANSFORMER_BF16_GB if transformer_gb is None else float(transformer_gb)
    if (
        text_encoder_streamed
        and not transformer_streamed
        and _within_measured_streamed_set(text_encoder, transformer)
    ):
        # Both stream from reclaimable page cache, so the component sum overstates the floor.
        return h3_released_host_ram_gb(released_gb, clip_gb, budgeted_pins = budgeted_pins)
    if transformer_streamed:
        transformer *= 2
    total = text_encoder + transformer + H3_VAE_RESIDENT_GB + H3_DIFFUSERS_HOST_RAM_HEADROOM_GB
    if text_encoder_streamed:
        total = max(total, H3_DIFFUSERS_HOST_RAM_STREAMED_RSS_GB)
    return total


def _within_measured_streamed_set(text_encoder_gb: float, transformer_gb: float) -> bool:
    from .video_minimax_h3_te import H3_TE_QUANT_RESIDENT_GB
    return (
        text_encoder_gb <= H3_TE_QUANT_RESIDENT_GB["int8"] + 1e-6
        and transformer_gb <= max(H3_TRANSFORMER_PREQUANT_GB.values()) + 1e-6
    )


def h3_whole_gb(need_gb: float, free_gb: float) -> tuple[int, int]:
    free = int(free_gb)
    return max(round(need_gb), free + 1), free


def h3_host_ram_shortfall(
    available_vram_gb: float,
    *,
    text_encoder_gb: Optional[float] = None,
    transformer_gb: Optional[float] = None,
    transformer_streamed: bool = False,
    text_encoder_streamed: bool = False,
    whole_set_resident: bool = False,
    shared_render_gb: float = 0.0,
    released_gb: float = 0.0,
    clip_gb: float = 0.0,
    budgeted_pins: bool = False,
    fits: Any = None,
) -> Optional[str]:
    """``fits()`` names a smaller clip this PC renders, as (width, height, frames), or None."""
    required_host_gb = estimate_h3_diffusers_host_ram_gb(
        available_vram_gb,
        text_encoder_gb = text_encoder_gb,
        transformer_gb = transformer_gb,
        transformer_streamed = transformer_streamed,
        text_encoder_streamed = text_encoder_streamed,
        whole_set_resident = whole_set_resident,
        shared_render_gb = shared_render_gb,
        released_gb = released_gb,
        clip_gb = clip_gb,
        budgeted_pins = budgeted_pins,
    )
    host_capacity_gb = h3_host_capacity_bytes() / 1_000_000_000
    if host_capacity_gb + 0.5 < required_host_gb:
        need, free = h3_whole_gb(required_host_gb, host_capacity_gb)
        advice = h3_gguf_host_advice(h3_gguf_host_room_bytes())
        clip = fits() if fits is not None else None
        if clip is not None:
            width, height, frames = clip
            gguf = (
                " Or" + advice.replace("Load", "load", 1)
                if advice.startswith(" Load the GGUF")
                else ""
            )
            advice = f" A clip of {frames / H3_FPS:.0f} s at {width}x{height} fits.{gguf}"
        return (
            f"MiniMax-H3 needs about {need} GB available "
            f"system RAM at this VRAM tier; {free} GB is available.{advice}"
        )
    return None


# Published sizes of the pair the bare repo defaults to (minimax_h3_fl2va_pruned-UD-Q3_K_XL,
# video_gguf_default) with the Q4_K_M encoder, and both VAEs; priced as h3_native_memory_fit's
# "total".
H3_NATIVE_AUTO_PAIR_BYTES = (int(8.90 * 1024**3), int(16.97 * 1024**3))
H3_NATIVE_VAE_PAIR_BYTES = int(5.41 * 1024**3)


def h3_gguf_host_room_bytes() -> Optional[int]:
    """RAM plus swap, plus what this process holds (unloading the Diffusers build frees it); None if RAM unreadable."""
    ram, swap = h3_native_host_budgets()
    if ram is None:
        return None
    try:
        held = h3_process_held_host_bytes()
    except Exception:  # noqa: BLE001 - no reading credits nothing
        held = 0
    return int(ram) + int(swap) + int(held)


class _TorchlessCards:
    """nvidia-smi asked once per step of a clip; a driver that does not answer in time is left alone for a while."""

    WAIT_S, KEEP_S, PAUSE_S = 3.0, 2.0, 600.0

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._kept: Optional[tuple[float, int, list[dict[str, Any]]]] = None
        self._paused_until = 0.0

    def forget(self) -> None:
        self._kept = None

    def read(self) -> list[dict[str, Any]]:
        from utils import gpu_memory_events

        from .diffusion_device import torchless_cuda_cards
        with self._lock:
            now = time.monotonic()
            if now < self._paused_until:
                return []
            kept, generation = self._kept, gpu_memory_events.generation()
            if kept is not None and now < kept[0] and kept[1] == generation:
                return kept[2]
            found: list[list[dict[str, Any]]] = []

            def ask() -> None:
                try:
                    found.append(torchless_cuda_cards() or [])
                except Exception:  # noqa: BLE001 -- unreadable cards leave the plan as it is
                    found.append([])

            reader = threading.Thread(
                target = contextvars.copy_context().run, args = (ask,), daemon = True
            )
            reader.start()
            reader.join(self.WAIT_S)
            if not found:
                self._paused_until = time.monotonic() + self.PAUSE_S
                return []
            self._kept = (time.monotonic() + self.KEEP_S, generation, found[0])
            return found[0]


_torchless_cards = _TorchlessCards()


def h3_visible_cards(*, no_context: bool = True) -> list[dict[str, Any]]:
    """Without PyTorch the hardware reading lists no card, so the NVIDIA cards come from nvidia-smi."""
    from .torch_free import torch_absent

    if not torch_absent():
        from utils.hardware import get_visible_gpu_utilization
        return get_visible_gpu_utilization(no_context = no_context).get("devices", [])
    return [
        {**card, "vram_total_gb": card.get("memory_total_gb")} for card in _torchless_cards.read()
    ]


def _h3_gguf_fits_a_gpu() -> bool:
    """Auto renders from a GPU that holds the whole default GGUF pair, and needs no RAM for it."""
    try:
        devices = h3_visible_cards()
        need = sum(H3_NATIVE_AUTO_PAIR_BYTES) + H3_NATIVE_VAE_PAIR_BYTES
        return any(float(d.get("vram_total_gb") or 0) * 1024**3 >= need for d in devices)
    except Exception:  # noqa: BLE001 - unreadable: judge by RAM alone
        return False


# Shared-memory GPUs measured faster than their processor; a desktop Ryzen's 2-core graphics may well be slower.
H3_VULKAN_SHARED_MEASURED = re.compile(r"gfx1151|80[456]0s|8065s", re.IGNORECASE)


def h3_mapping_radeon_shares_ram(device: Any = None) -> Optional[bool]:
    """None: unreadable, or shared-memory graphics no clip was measured on; its files must fit RAM."""
    from .host_pinning import device_integrated_status

    shares_ram = device_integrated_status(device)
    if shares_ram is not True:
        return shares_ram
    import torch

    props = torch.cuda.get_device_properties(device)
    names = f"{getattr(props, 'gcnArchName', '')} {getattr(props, 'name', '')}"
    return True if H3_VULKAN_SHARED_MEASURED.search(names) else None


def _h3_gguf_maps_from_disk(room_bytes: Optional[int] = None) -> bool:
    try:
        import torch

        from .sd_cpp_args import _runs_on_apple_metal, gpu_offload_maps_weights, metal_maps_weights
        from .sd_cpp_engine import find_sd_cpp_binary

        if _runs_on_apple_metal():
            enough = room_bytes is None or room_bytes >= H3_NATIVE_METAL_MIN_RAM_BYTES
            return enough and metal_maps_weights(find_sd_cpp_binary(), to_install = True)
        if not torch.cuda.is_available():
            return False
        shares_ram = False if torch.version.cuda else h3_mapping_radeon_shares_ram()
        if shares_ram is None:
            return False
        least = H3_NATIVE_HOST_OVERHEAD_BYTES + H3_NATIVE_SHARED_CARD_MIN_BYTES
        if shares_ram and room_bytes is not None and room_bytes < least:
            return False
        return gpu_offload_maps_weights(find_sd_cpp_binary(), to_install = True)
    except Exception:  # noqa: BLE001 - unsure keeps the RAM-only advice
        return False


def h3_gguf_host_advice(room_bytes: Optional[int], maps_from_disk: Optional[bool] = None) -> str:
    vae_overhead = H3_NATIVE_VAE_PAIR_BYTES + H3_NATIVE_HOST_OVERHEAD_BYTES
    auto_need = sum(H3_NATIVE_AUTO_PAIR_BYTES) + vae_overhead
    q2_need = sum(H3_NATIVE_Q2_PAIR_BYTES) + vae_overhead
    if room_bytes is None or auto_need <= room_bytes or _h3_gguf_fits_a_gpu():
        return " Load the GGUF artifact instead."
    # Mapped weights never swap, so the load asks for RAM alone.
    ram = room_bytes - h3_native_host_budgets()[1]
    if ram >= H3_NATIVE_HOST_OVERHEAD_BYTES and (
        _h3_gguf_maps_from_disk(ram) if maps_from_disk is None else maps_from_disk
    ):
        return " Load the GGUF artifact instead: it reads the weights that RAM cannot hold from disk as needed."
    if q2_need <= room_bytes:
        return (
            f" The GGUF artifact's default quant (UD-Q3_K_XL) needs about {_gib(auto_need)} of system RAM, so it does"
            f" not fit here either; only the UD-Q2_K_XL denoiser (with its Q2_K_M encoder) fits, at about {_gib(q2_need)}."
            " Auto never picks it, as its output is visibly worse, so to run it here choose UD-Q2_K_XL in the GGUF"
            " artifact's quant list."
        )
    return (
        f" The GGUF artifact does not fit either: even its smallest usable pair, the UD-Q2_K_XL denoiser with its Q2_K_M encoder,"
        f" needs about {_gib(q2_need)} of system RAM."
    )


def h3_or_gguf_advice(outgoing_bytes: int = 0) -> str:
    room = h3_gguf_host_room_bytes()
    advice = h3_gguf_host_advice(None if room is None else room + outgoing_bytes)
    return advice.replace(" Load the GGUF", " Or load the GGUF", 1)


# "0" skips the pre-download refusal, so the load succeeds and every render is refused.
H3_PRELOAD_HOST_RAM_ENV = "UNSLOTH_H3_PRELOAD_HOST_RAM_CHECK"


def h3_diffusers_min_host_ram_gb() -> float:
    """Smallest floor of any load, hosted pre-quantized or bf16; the floor never reads the resolution."""
    from .video_minimax_h3_te import H3_TE_QUANT_RESIDENT_GB

    encoders = (*H3_TE_QUANT_RESIDENT_GB.values(), H3_TEXT_ENCODER_BF16_GB)
    denoisers = (*H3_TRANSFORMER_PREQUANT_GB.values(), H3_TRANSFORMER_BF16_GB)
    return min(
        estimate_h3_diffusers_host_ram_gb(
            0.0,
            text_encoder_gb = te,
            transformer_gb = dit,
            transformer_streamed = dit_streamed,
            text_encoder_streamed = te_streamed,
        )
        for te in encoders
        for dit in denoisers
        for dit_streamed in (False, True)
        for te_streamed in (False, True)
    )


def h3_shared_memory_host_floor_gb() -> float:
    """Windows keeps the offload floor, see _h3_unified_pool_holds_whole_set."""
    whole_set = None if platform.system() == "Windows" else h3_whole_set_host_ram_gb()
    return h3_diffusers_min_host_ram_gb() if whole_set is None else whole_set


def h3_host_total_bytes() -> int:
    import psutil
    from utils import host_memory

    total = int(psutil.virtual_memory().total)
    limit_mib = host_memory.cgroup_limit_mib(host_memory.cgroup_memory_budgets())
    if limit_mib is not None:
        total = min(total, int(limit_mib) << 20)
    return total


def h3_diffusers_preload_host_shortfall(
    env: Optional[dict] = None,
    *,
    whole_set_resident: bool = False,
    released_gb: Optional[float] = None,
    adapter_gb: float = 0.0,
    outgoing_bytes: int = 0,
    large_pc_small_plan: Optional[bool] = None,
    whole_pc: bool = False,
) -> Optional[str]:
    """With released_gb only free RAM counts: so small a host is killed if others hold the rest.
    ``large_pc_small_plan``: the plan by which a PC of 40 GB or more is judged; None: its total is enough.
    ``whole_pc``: with all of its RAM free."""
    environ = os.environ if env is None else env
    if str(environ.get(H3_PRELOAD_HOST_RAM_ENV, "1")).strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return None
    try:
        resident_floor = h3_whole_set_host_ram_gb() if whole_set_resident else None
        floor_gb = h3_diffusers_min_host_ram_gb() if resident_floor is None else resident_floor
        total_gb = h3_host_total_bytes() / 1_000_000_000
        capacity_gb = total_gb if whole_pc else h3_host_capacity_bytes() / 1_000_000_000
    except Exception:  # noqa: BLE001 - a probe must never refuse a load it cannot size
        return None
    large = max(total_gb, capacity_gb) + 0.5 >= floor_gb
    if large and large_pc_small_plan is None:
        return None
    need_gb = floor_gb
    if released_gb is not None:
        need_gb = h3_released_host_ram_gb(
            released_gb,
            adapter_gb = adapter_gb,
            budgeted_pins = True,
            small = large_pc_small_plan if large else None,
        )
    if (large or need_gb < floor_gb) and total_gb + 0.5 >= max(H3_RELEASED_LOAD_HOST_GB, need_gb):
        if capacity_gb + 0.5 >= need_gb:
            return None
        state, advice = "is free", "Close other programs or unload other models and load it again."
        if outgoing_bytes:
            from .gpu_arbiter import VIDEO, residents

            # No tolerance while other models are loaded: the post-unload check must not refuse what passed.
            slack_gb = 0.0 if {*residents()} - {VIDEO} else 0.5
            capacity_gb = min(total_gb, h3_host_capacity_bytes(outgoing_bytes) / 1_000_000_000)
            if capacity_gb + slack_gb >= need_gb:
                return None
            state = "would be free once Studio unloads the model it has loaded"
            advice = "Close other programs and load it again."
        need, free = h3_whole_gb(need_gb, capacity_gb)
        return (
            f"MiniMax-H3 needs about {need} GB of free system RAM on this GPU; {free} GB of {total_gb:.0f} GB {state}, "
            f"so it was not downloaded or loaded. {advice}{h3_or_gguf_advice(outgoing_bytes)}"
        )
    why = (
        "its text encoder and denoiser weights stay in host RAM between steps"
        if resident_floor is None
        else "the load builds its video decoder there before moving it to the GPU"
    )
    # The advice reads the cards and the engine, and a question about the whole PC shows no text.
    advice = "" if whole_pc else h3_gguf_host_advice(h3_gguf_host_room_bytes())
    return (
        f"MiniMax-H3 needs about {floor_gb:.0f} GB of system RAM to render at any resolution ({why}); this "
        f"machine has {total_gb:.1f} GB in total, so it was not downloaded or loaded.{advice}"
    )


H3_DIFFUSERS_FIT_TIERS_ENV = "UNSLOTH_H3_DIFFUSERS_WIDE_TIERS"
H3_DIFFUSERS_CATALOG_TIER_GPU_GIB = 30.0
H3_DIFFUSERS_CATALOG_TIER_RAM_GIB = 80.0
# Windows, WSL2 and laptops are unmeasured, so off unless the switch is "1".
H3_12GB_TIER_ENV = "UNSLOTH_H3_DIFFUSERS_12GB_TIER"
H3_12GB_TIER_GPU_GIB = 11.5
# Larger clips in a 32 GB PC were measured on 16 GB cards; a bigger card keeps its plan.
H3_SMALL_HOST_CLIP_GPU_GIB = 17.0
# 8 and 10 GB cards render only with the streamed decode's price.
H3_8GB_TIER_GPU_GIB = 7.5
# "0" charges every decode as a whole clip on the card and drops the 8 GB row.
H3_SINK_DECODE_FLOOR_ENV = "UNSLOTH_H3_SINK_DECODE_FLOOR"


def h3_sink_decode_floor_enabled() -> bool:
    """On Windows and WSL2, card memory also counts against the PC's RAM."""
    value = os.environ.get(H3_SINK_DECODE_FLOOR_ENV, "").strip().lower()
    if value in ("0", "off", "false", "no") or platform.system() != "Linux":
        return False
    from utils.paths.path_utils import _is_wsl

    from .video_stream_encode import h3_stream_switches_on

    return h3_stream_switches_on() and not _is_wsl()


def h3_12gb_tier_applies(laptop: bool = False) -> bool:
    value = os.environ.get(H3_12GB_TIER_ENV, "").strip().lower()
    if value in ("0", "off", "false", "no"):
        return False
    if value in ("1", "on", "true", "yes"):
        return True
    if laptop or platform.system() != "Linux":
        return False
    from utils.paths.path_utils import _is_wsl

    return not _is_wsl()


def _h3_streamed_default_request_gpu_gib() -> float:
    from .video_families import detect_video_family
    from .video_minimax_h3_residency import H3_PICKER_ACTIVATION_GB_PER_MPIXEL_FRAME

    fam = detect_video_family("MiniMaxAI/MiniMax-H3")
    width, height = fam.resolution_presets[0]
    floor_gb = estimate_h3_diffusers_vram_gb(
        width,
        height,
        fam.default_num_frames,
        transformer_streamed = True,
        text_encoder_streamed = True,
        activation_gb_per_mpixel_frame = H3_PICKER_ACTIVATION_GB_PER_MPIXEL_FRAME,
    )
    # Total VRAM in GiB.
    return math.ceil(floor_gb * 1e9 / 2**30 * 2) / 2


def _h3_streamed_host_floor_gib(
    single_host_copy: bool, text_encoder_streamed: bool = False
) -> float:
    from .video_minimax_h3_te import H3_TE_QUANT_RESIDENT_GB
    floor_gb = estimate_h3_diffusers_host_ram_gb(
        0.0,
        text_encoder_gb = H3_TE_QUANT_RESIDENT_GB["int8"],
        transformer_gb = H3_TRANSFORMER_PREQUANT_GB["int8"],
        transformer_streamed = not single_host_copy,
        text_encoder_streamed = text_encoder_streamed,
    )
    return float(math.ceil(floor_gb * 1e9 / 2**30))


def h3_small_pc_ram_gib() -> Optional[float]:
    """Free RAM (GiB) with which a PC too small for the whole floor loads the streamed int8 model; None: not at all, or
    the whole floor counts."""
    from .video_minimax_h3_te import h3_te_stream_enabled

    if not h3_te_stream_enabled():
        return None
    if (
        not _h3_budgeted_pins_apply()
        or h3_host_total_bytes() / 1e9 + 0.5 < H3_RELEASED_LOAD_HOST_GB
    ):
        return None
    # 0.5 GB: the load's own tolerance
    return float(math.ceil((H3_BUDGETED_PINS_GB - 0.5) * 1e9 / 2**30))


def h3_diffusers_fit_tiers(nvidia: bool = False, laptop: bool = False) -> list[dict]:
    """Must stay torch-free: /api/system polls it."""
    import os

    flag = os.environ.get(H3_DIFFUSERS_FIT_TIERS_ENV, "1").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return []
    from .diffusion_pinned_arena import pin_arena_enabled
    from .video_minimax_h3_te import h3_te_stream_enabled

    te_streamed = h3_te_stream_enabled()
    single_copy = pin_arena_enabled()
    if not te_streamed and not single_copy:
        return []
    gpu_gib = (
        _h3_streamed_default_request_gpu_gib() if te_streamed else H3_DIFFUSERS_CATALOG_TIER_GPU_GIB
    )
    ram_gib = (
        _h3_streamed_host_floor_gib(True, text_encoder_streamed = te_streamed)
        if single_copy
        else H3_DIFFUSERS_CATALOG_TIER_RAM_GIB
    )
    tiers = [{"gpu_gb": gpu_gib, "system_ram_gb": ram_gib, "requires_quantised_streaming": True}]
    if nvidia and te_streamed and single_copy and h3_12gb_tier_applies(laptop):
        tiers.append(
            {
                "gpu_gb": h3_streamed_card_gib(),
                "system_ram_gb": ram_gib,
                "requires_quantised_streaming": True,
            }
        )
    if (
        nvidia
        and te_streamed
        and single_copy
        and h3_host_released_floor_enabled()
        and h3_host_total_bytes() / 1e9 + 0.5 >= H3_RELEASED_LOAD_HOST_GB
    ):
        tiers.append({"gpu_gb": 22.0, "system_ram_gb": 26.0, "requires_quantised_streaming": True})
        # The page compares these with the free RAM, by which a larger PC takes the same plan.
        if not laptop and h3_small_host(True):
            # 16 GB cards report 15.5 to 16.0 GiB.
            smaller = h3_12gb_tier_applies() and _h3_budgeted_pins_apply(True)
            tiers.append(
                {
                    "gpu_gb": h3_streamed_card_gib() if smaller else 15.4,
                    "system_ram_gb": 27.0,
                    "requires_quantised_streaming": True,
                }
            )
    return tiers


# autocast casts these modules' weights; norms and bare params must keep source precision.
_AUTOCAST_WEIGHT_MODULE_NAMES = ("Linear", "Conv1d", "Conv2d", "Conv3d")


def _module_bytes(module: Any) -> int:
    seen: set[int] = set()
    total = 0
    for tensor in list(module.parameters()) + list(module.buffers()):
        if id(tensor) in seen:
            continue
        seen.add(id(tensor))
        total += tensor.numel() * tensor.element_size()
    return total


def trim_h3_video_vae(vae: Any, *, workflow: str) -> dict[str, int]:
    """Pre-casts to float16 so autocast keeps no float32 twin."""
    import torch

    report = {"encoder_freed": 0, "decoder_freed": 0}

    if workflow == "t2va":
        for name in ("encoder", "quant_conv"):
            module = getattr(vae, name, None)
            if module is None:
                continue
            report["encoder_freed"] += _module_bytes(module)
            setattr(vae, name, None)

    for holder in ("decoder", "post_quant_conv"):
        module = getattr(vae, holder, None)
        if module is None:
            continue
        before = _module_bytes(module)
        for sub in module.modules():
            if type(sub).__name__ not in _AUTOCAST_WEIGHT_MODULE_NAMES:
                continue
            for name, param in list(sub.named_parameters(recurse = False)):
                if param.dtype is not torch.float32:
                    continue
                setattr(
                    sub,
                    name,
                    torch.nn.Parameter(param.data.to(torch.float16), requires_grad = False),
                )
        report["decoder_freed"] += before - _module_bytes(module)

    return report


H3_CANVAS_SHORT_EDGE = 768
H3_CANVAS_MAX_PIXELS = 768 * 1344
H3_CANVAS_MULTIPLE = 32
H3_MIN_ASPECT_RATIO = 1 / 4
H3_MAX_ASPECT_RATIO = 4

H3_ANCHOR_FIRST = "first"
H3_ANCHOR_LAST = "last"


def h3_canvas_for_aspect(aspect_width: float, aspect_height: float) -> tuple[int, int]:
    if aspect_width <= 0 or aspect_height <= 0:
        raise ValueError(
            f"The source image has no usable aspect ratio ({aspect_width}x{aspect_height})."
        )
    ratio = aspect_width / aspect_height
    if not H3_MIN_ASPECT_RATIO <= ratio <= H3_MAX_ASPECT_RATIO:
        raise ValueError(
            f"MiniMax-H3 supports aspect ratios from 1:4 to 4:1; this image is "
            f"{aspect_width:g}x{aspect_height:g} ({ratio:.2f}:1). Crop it first."
        )
    if ratio >= 1.0:
        width, height = H3_CANVAS_SHORT_EDGE * ratio, float(H3_CANVAS_SHORT_EDGE)
    else:
        width, height = float(H3_CANVAS_SHORT_EDGE), H3_CANVAS_SHORT_EDGE / ratio
    area = width * height
    if area > H3_CANVAS_MAX_PIXELS:
        scale = math.sqrt(H3_CANVAS_MAX_PIXELS / area)
        width, height = width * scale, height * scale
    from .video_families import snap_canvas_within_cap

    return snap_canvas_within_cap(width, height, H3_CANVAS_MULTIPLE, H3_CANVAS_MAX_PIXELS)


def h3_start_shape_enabled() -> bool:
    raw = (os.environ.get("UNSLOTH_H3_START_SHAPE") or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def h3_keyframe_canvas(image: Any) -> tuple[int, int]:
    """The makers' canvas for a request without a size; past 1:4 or 4:1 the nearest trained shape."""
    ratio = image.size[0] / image.size[1]
    return h3_canvas_for_aspect(min(max(ratio, H3_MIN_ASPECT_RATIO), H3_MAX_ASPECT_RATIO), 1.0)


def fit_h3_keyframe(image: Any, width: int, height: int, *, anchor: str) -> Any:
    from PIL import Image

    target = (max(1, int(width)), max(1, int(height)))
    if anchor == H3_ANCHOR_FIRST:
        return image.resize(target, Image.LANCZOS)
    if anchor != H3_ANCHOR_LAST:
        raise ValueError(f"Unknown keyframe anchor {anchor!r}.")
    source_w, source_h = image.size
    old_aspect, new_aspect = source_w / source_h, target[0] / target[1]
    left = top = 0
    if old_aspect > new_aspect:
        left = round((source_w - source_w * (new_aspect / old_aspect)) / 2)
    elif old_aspect < new_aspect:
        top = round((source_h - source_h * (old_aspect / new_aspect)) / 2)
    if (2 * left == source_w or 2 * top == source_h) and os.environ.get(
        "UNSLOTH_H3_NONEMPTY_CROP", "1"
    ) != "0":
        left = min(left, (source_w - 1) // 2)
        top = min(top, (source_h - 1) // 2)
    # Cropped first: a resize box would let LANCZOS read pixels beyond the crop.
    return image.crop((left, top, source_w - left, source_h - top)).resize(target, Image.LANCZOS)


H3_TASK_KEYFRAMES = "fl2va"
H3_TASK_REFERENCES = "ref2va"

H3_MAX_REF_IMAGES = 9
H3_MAX_REF_VIDEOS = 3
H3_MAX_REF_AUDIOS = 3
H3_MAX_REFERENCES = 12
H3_REF_VIDEO_MIN_SECONDS = 2.0
H3_REF_VIDEO_MAX_SECONDS = 15.0
# Containers report the longest track, so allow this slack and hold the last frame.
H3_REF_TRIM_COVERAGE_SLACK_SECONDS = 0.5
H3_FPS = 24

# "match" uses the generation area; "max", Diffusers-only, a 2048px short edge.
H3_REF_SIZE_MATCH = "match"
H3_REF_SIZE_MAX = "max"
H3_REF_IMAGE_SHORT_EDGE = 2048
H3_REF_IMAGE_SOURCE_MAX_SIDE = 8192
H3_REF_IMAGE_SOURCE_MAX_PIXELS = 32_000_000


def validate_h3_reference_trim(
    start_seconds: Optional[float], end_seconds: Optional[float]
) -> Optional[tuple[float, float]]:
    if start_seconds is None and end_seconds is None:
        return None
    if start_seconds is None or end_seconds is None:
        raise ValueError("Reference video trim start and end must be provided together.")
    start, end = float(start_seconds), float(end_seconds)
    if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
        raise ValueError("Reference video trim must satisfy 0 <= start < end.")
    duration = end - start
    if duration + 1e-6 < H3_REF_VIDEO_MIN_SECONDS or duration - 1e-6 > H3_REF_VIDEO_MAX_SECONDS:
        raise ValueError(
            f"MiniMax-H3 reference video trims must be {H3_REF_VIDEO_MIN_SECONDS:g} to "
            f"{H3_REF_VIDEO_MAX_SECONDS:g} seconds; this one is {duration:.1f}s."
        )
    return start, end


def h3_transformer_task(filename: str, asked: Optional[str] = None) -> str:
    """The mode in the name, else the one asked for: a file that names none (or both) runs in either."""
    from utils.gguf_names import h3_named_task

    task = h3_named_task(filename) or str(asked or "").strip().lower()
    return H3_TASK_REFERENCES if task == H3_TASK_REFERENCES else H3_TASK_KEYFRAMES


def h3_denoiser_component(task: Optional[str]) -> str:
    """A wrong subfolder pulls the dense 66.28 GB partition."""
    return (
        "transformer_ref" if (task or "").strip().lower() == H3_TASK_REFERENCES else "transformer"
    )


def fit_h3_reference_image(
    image: Any,
    *,
    width: int,
    height: int,
    policy: str,
    guard_aspect: bool = False,
) -> Any:
    from PIL import Image

    source_w, source_h = image.size
    if policy == H3_REF_SIZE_MAX:
        scale = min(1.0, H3_REF_IMAGE_SHORT_EDGE / max(1, min(source_w, source_h)))
    elif policy == H3_REF_SIZE_MATCH:
        scale = min(1.0, math.sqrt((width * height) / max(1, source_w * source_h)))
    else:
        raise ValueError(f"Unknown reference image size policy {policy!r}.")
    snap = lambda v: max(  # noqa: E731
        H3_CANVAS_MULTIPLE, round(v * scale / H3_CANVAS_MULTIPLE) * H3_CANVAS_MULTIPLE
    )
    fitted_w, fitted_h = snap(source_w), snap(source_h)
    # Grid rounding can break the 4:1 limit, which Diffusers checks before its resize hook.
    if (
        guard_aspect
        and max(source_w, source_h) <= H3_MAX_ASPECT_RATIO * min(source_w, source_h)
        and os.environ.get("UNSLOTH_H3_REF_ASPECT_GUARD", "1") != "0"
    ):
        limit = H3_MAX_ASPECT_RATIO * min(fitted_w, fitted_h)
        fitted_w, fitted_h = min(fitted_w, limit), min(fitted_h, limit)
    return image.resize((fitted_w, fitted_h), Image.LANCZOS)


@functools.lru_cache(maxsize = None)
def _h3_sized_reference_setup_class(base: type) -> type:
    """Ref2VA setup: request images and frames keep Studio's size, soundtracks full length."""

    class StudioSizedRef2VASetupStep(base):
        def __call__(self, components: Any, state: Any) -> Any:
            refs = tuple(state.get("references") or ())
            own = {id(ref.image) for ref in refs if getattr(ref, "kind", None) == "image"}
            self.__dict__["_studio_own_frames"] = {
                id(ref.frames)
                for ref in refs
                if getattr(ref, "kind", None) == "video" and isinstance(ref.frames, list)
            }
            processor = components.image_processor
            stock_resize = processor.resize
            shadowed = vars(processor).get("resize")
            processor.resize = lambda image, *a, **k: (
                image if id(image) in own else stock_resize(image, *a, **k)
            )
            try:
                return super().__call__(components, state)
            finally:
                self.__dict__.pop("_studio_own_frames", None)
                if shadowed is None:
                    del processor.resize
                else:
                    processor.resize = shadowed

        def _normalize_video_condition(
            self, frames: Any, fps: float, num_frames: int, *canvas: Any
        ) -> Any:
            # The stock step would rescale fitted frames to the full canvas, upscaling a small reference.
            multiple, target_fps = canvas[0], canvas[-1]
            if id(frames) in self.__dict__.get("_studio_own_frames", ()) and fps == target_fps:
                import numpy as np
                kept = np.stack([np.asarray(frame.convert("RGB")) for frame in frames[:num_frames]])
                if not (kept.shape[1] % multiple or kept.shape[2] % multiple):
                    return kept
            return base._normalize_video_condition(frames, fps, num_frames, *canvas)

        def _normalize_audio_condition(
            self, waveform: Any, sample_rate: int, target_sample_rate: int, max_duration: float
        ) -> Any:
            # A soundtrack is encoded whole, not cut to the generated length.
            whole = (waveform.shape[-1] + 1) / max(1, int(sample_rate))
            return base._normalize_audio_condition(
                waveform, sample_rate, target_sample_rate, max(max_duration, whole)
            )

    StudioSizedRef2VASetupStep.__qualname__ = StudioSizedRef2VASetupStep.__name__
    return StudioSizedRef2VASetupStep


def keep_h3_reference_image_sizes(pipe: Any) -> int:
    try:
        from diffusers.modular_pipelines.minimax_h3.before_encoder import (
            MiniMaxH3Ref2VASetupStep,
        )
    except ImportError:
        return 0
    sized = _h3_sized_reference_setup_class(MiniMaxH3Ref2VASetupStep)
    # pipe.blocks is a deep copy; the pipeline runs pipe._blocks.
    stack, seen, found = [getattr(pipe, "_blocks", None)], set(), 0
    while stack:
        block = stack.pop()
        if block is None or id(block) in seen:
            continue
        seen.add(id(block))
        if isinstance(block, MiniMaxH3Ref2VASetupStep):
            if not isinstance(block, sized):
                block.__class__ = sized
            found += 1
        stack.extend((getattr(block, "sub_blocks", None) or {}).values())
    return found


def h3_reference_video_canvas(source_w: float, source_h: float) -> tuple[int, int]:
    """Per-axis rounding (halves to even) can overshoot the 768x1344 cap."""
    h3_canvas_for_aspect(source_w, source_h)
    ratio = source_w / source_h
    if ratio >= 1.0:
        width, height = H3_CANVAS_SHORT_EDGE * ratio, H3_CANVAS_SHORT_EDGE
    else:
        width, height = H3_CANVAS_SHORT_EDGE, H3_CANVAS_SHORT_EDGE / ratio
    if width * height > H3_CANVAS_MAX_PIXELS:
        scale = math.sqrt(H3_CANVAS_MAX_PIXELS / (width * height))
        width, height = width * scale, height * scale
    snap = lambda v: max(  # noqa: E731
        H3_CANVAS_MULTIPLE, round(v / H3_CANVAS_MULTIPLE) * H3_CANVAS_MULTIPLE
    )
    return snap(width), snap(height)


def h3_reference_frame_size(source_w: float, source_h: float) -> tuple[int, int]:
    width, height = h3_reference_video_canvas(source_w, source_h)
    if source_w * source_h < width * height:
        snap = lambda v: max(  # noqa: E731
            H3_CANVAS_MULTIPLE, round(v / H3_CANVAS_MULTIPLE) * H3_CANVAS_MULTIPLE
        )
        width, height = snap(source_w), snap(source_h)
    return width, height


# Every pixel format not listed goes through float RGB, as the reference decode does.
_H3_RGB24_FORMATS = ("yuvj420p", "yuvj422p", "yuvj444p", "rgb24", "rgba", "pal8")


def h3_float_rgb_to_uint8(pixels: Any) -> Any:
    """Truncated, not rounded, as the reference's LANCZOS helper quantises."""
    import numpy as np
    return np.clip(255.0 * pixels, 0, 255).astype(np.uint8)


def h3_video_frame_rgb(frame: Any, *, alignment: Optional[dict] = None) -> Any:
    """YUV is smear-padded to 32 px, then cropped so swscale padding stays out."""
    import numpy as np
    from PIL import Image

    from .video_color import filter_graph, tagged_rgb_kwargs

    name = frame.format.name
    color = tagged_rgb_kwargs(frame)
    if name in _H3_RGB24_FORMATS:
        image = frame.to_image(**color)
        return image if image.mode == "RGB" else image.convert("RGB")
    source = frame
    if frame.width % 32:
        from fractions import Fraction

        import av

        key = (frame.width, frame.height, name, frame.time_base)
        cached = alignment.get(key) if alignment is not None else None
        if cached is None:
            pad_w, pad_h = -(-frame.width // 32) * 32, -(-frame.height // 32) * 32
            with filter_graph() as graph:
                src = graph.add_buffer(
                    width = frame.width,
                    height = frame.height,
                    format = name,
                    time_base = frame.time_base or Fraction(1, H3_FPS),
                )
                pad = graph.add("pad", f"{pad_w}:{pad_h}:0:0")
                fill = graph.add(
                    "fillborders",
                    f"left=0:right={pad_w - frame.width}:top=0:bottom={pad_h - frame.height}:mode=smear",
                )
                sink = graph.add("buffersink")
                src.link_to(pad)
                pad.link_to(fill)
                fill.link_to(sink)
            if alignment is not None:
                alignment.clear()
                alignment[key] = (graph, src, sink)
        else:
            graph, src, sink = cached
        src.push(frame)
        source = sink.pull()
    rgb = source.to_ndarray(format = "gbrpf32le", **color)[: frame.height, : frame.width]
    pixels = h3_float_rgb_to_uint8(np.asarray(rgb, dtype = np.float32)[..., :3])
    # swscale 8 (PyAV 15.1) tints gray -> gbrpf32le green; a monochrome frame has no chroma.
    if (
        name.startswith(("gray", "ya"))
        and os.environ.get("UNSLOTH_H3_REF_VIDEO_GRAY", "1") != "0"
        and (
            not np.array_equal(pixels[..., 0], pixels[..., 1])
            or not np.array_equal(pixels[..., 0], pixels[..., 2])
        )
    ):
        return frame.to_image()
    return Image.fromarray(pixels, "RGB")


def h3_rotation_quarter_turns(rotation: Any) -> int:
    return int(round(rotation // 90)) % 4 if rotation else 0


def rotate_h3_video_frame(image: Any, rotation: Any) -> Any:
    from PIL import Image

    turns = h3_rotation_quarter_turns(rotation)
    if not turns:
        return image
    return image.transpose((Image.ROTATE_90, Image.ROTATE_180, Image.ROTATE_270)[turns - 1])


H3_AUDIO_SAMPLE_RATE = 32_000
H3_AUDIO_HOP = 800
H3_AUDIO_CHANNELS = 2


# Above this dense-kernel size only windowed taps are built.
_H3_RESAMPLE_DENSE_MAX_ELEMENTS = 1 << 22
_H3_RESAMPLE_TAPS_CHUNK = 1 << 16


def _resample_h3_audio_taps(
    waveform: Any, orig: int, new: int, base_freq: float, width: int, lowpass_filter_width: int
) -> Any:
    """Taps outside the window are below 1e-20, so output matches the dense path to float rounding."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    dtype, device = waveform.dtype, waveform.device
    shape = waveform.shape
    length = shape[-1]
    flat = F.pad(waveform.reshape(-1, length), (width, width + orig))
    target_length = math.ceil(np.float32(new * length / orig))
    taps = torch.arange(2 * width + 1, device = device)
    out = flat.new_empty((flat.shape[0], target_length))
    for begin in range(0, target_length, _H3_RESAMPLE_TAPS_CHUNK):
        n = torch.arange(begin, min(begin + _H3_RESAMPLE_TAPS_CHUNK, target_length), device = device)
        frame, phase = n // new, n % new
        start = (phase * orig) // new
        offset = (start[:, None] + taps[None]) - width
        t = (-phase.to(dtype) / new)[:, None] + offset.to(dtype) / orig
        t = (t * base_freq).clamp_(-lowpass_filter_width, lowpass_filter_width)
        window = torch.cos(t * math.pi / lowpass_filter_width / 2) ** 2
        t *= math.pi
        kernel = torch.where(t == 0, 1.0, t.sin() / t)
        kernel *= window * (base_freq / orig)
        index = (frame * orig + start)[:, None] + taps[None]
        out[:, begin : begin + n.shape[0]] = (flat[:, index] * kernel).sum(-1)
    return out.reshape(*shape[:-1], -1)


def resample_h3_audio(waveform: Any, orig_freq: int, new_freq: int) -> Any:
    """torchaudio's default kernel (hann window, width 6, rolloff 0.99), without torchaudio."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    if orig_freq == new_freq:
        return waveform
    lowpass_filter_width, rolloff = 6, 0.99
    divisor = math.gcd(int(orig_freq), int(new_freq))
    orig = int(orig_freq) // divisor
    new = int(new_freq) // divisor
    base_freq = min(orig, new) * rolloff
    width = math.ceil(lowpass_filter_width * orig / base_freq)
    dtype, device = waveform.dtype, waveform.device
    if new * (2 * width + orig) > _H3_RESAMPLE_DENSE_MAX_ELEMENTS:
        return _resample_h3_audio_taps(waveform, orig, new, base_freq, width, lowpass_filter_width)
    idx = torch.arange(-width, width + orig, dtype = dtype, device = device)[None, None] / orig
    t = torch.arange(0, -new, -1, dtype = dtype, device = device)[:, None, None] / new + idx
    t = (t * base_freq).clamp_(-lowpass_filter_width, lowpass_filter_width)
    window = torch.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    t *= math.pi
    kernel = torch.where(t == 0, 1.0, t.sin() / t)
    kernel *= window * (base_freq / orig)
    shape = waveform.shape
    length = shape[-1]
    flat = F.pad(waveform.reshape(-1, length), (width, width + orig))
    out = F.conv1d(flat[:, None], kernel, stride = orig)
    out = out.transpose(1, 2).reshape(flat.shape[0], -1)
    # torchaudio sizes the output in float32
    target_length = math.ceil(np.float32(new * length / orig))
    return out[..., :target_length].reshape(*shape[:-1], -1)


def _resample_h3_audio_numpy(samples: Any, orig_freq: int, new_freq: int) -> Any:
    """_resample_h3_audio_taps for (frames, channels) without PyTorch, off by float32 rounding alone."""
    import numpy as np

    divisor = math.gcd(orig_freq, new_freq)
    orig, new = orig_freq // divisor, new_freq // divisor
    lowpass_filter_width = 6
    base_freq = min(orig, new) * 0.99
    width = math.ceil(lowpass_filter_width * orig / base_freq)
    taps = np.arange(-width, width + 1)

    def kernel(phase: Any) -> Any:
        offset = (phase * orig // new)[:, None] + taps
        t = -phase[:, None].astype(np.float32) / new + offset.astype(np.float32) / orig
        t = np.clip(t * base_freq, -lowpass_filter_width, lowpass_filter_width)
        window = np.cos(t * math.pi / lowpass_filter_width / 2) ** 2
        return np.sinc(t) * window * (base_freq / orig)

    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(samples, ((width, width + orig), (0, 0))), len(taps), axis = 0
    )
    out = np.empty((math.ceil(np.float32(new * len(samples) / orig)), samples.shape[1]), np.float32)
    block = max(1, _H3_RESAMPLE_TAPS_CHUNK * 4 // len(taps))
    table = kernel(np.arange(new)) if new <= block else None
    for begin in range(0, len(out), block):
        n = np.arange(begin, min(begin + block, len(out)))
        weights = kernel(n % new) if table is None else table[n % new]
        out[begin : begin + len(n)] = np.einsum("nct,nt->nc", windows[n * orig // new], weights)
    return out


def conform_h3_reference_audio(waveform: Any, sample_rate: int) -> tuple[Any, int]:
    """Shared so both engines get the same samples."""
    import numpy as np

    from .torch_free import torch_absent

    samples = np.asarray(waveform, dtype = np.float32)
    if samples.ndim == 1:
        samples = samples[:, None]
    if int(sample_rate) != H3_AUDIO_SAMPLE_RATE:
        if torch_absent():
            samples = _resample_h3_audio_numpy(samples, int(sample_rate), H3_AUDIO_SAMPLE_RATE)
        else:
            import torch

            channels = torch.from_numpy(np.ascontiguousarray(samples.T))
            channels = resample_h3_audio(channels, int(sample_rate), H3_AUDIO_SAMPLE_RATE)
            samples = channels.numpy().T
    length = len(samples)
    kept = (length // H3_AUDIO_HOP) * H3_AUDIO_HOP
    if kept and kept != length:
        offset = (length % H3_AUDIO_HOP) // 2
        samples = samples[offset : offset + kept]
    if samples.shape[1] < H3_AUDIO_CHANNELS:
        samples = np.repeat(samples, H3_AUDIO_CHANNELS, axis = 1)
    stereo = np.ascontiguousarray(samples[:, :H3_AUDIO_CHANNELS], dtype = np.float32)
    if (
        os.environ.get("UNSLOTH_H3_CHECK_REFERENCE_AUDIO", "1") != "0"
        and not np.isfinite(stereo).all()
    ):
        raise ValueError(
            "MiniMax-H3 reference audio contains non-finite samples. Re-export the audio as PCM16."
        )
    return stereo, H3_AUDIO_SAMPLE_RATE


def h3_output_audio_samples(sample_rate: int, fps: int, frames: int) -> int:
    return -(-int(sample_rate) * int(frames) // int(fps))


def h3_output_audio(audio: Any, sample_rate: int, fps: int, frames: int) -> Any:
    """Divided by max(1, 5 * std), as the reference saves it, so loud tracks do not clip."""
    import torch

    std = torch.std(audio.float()) * 5.0
    if float(std) > 1.0:
        audio = audio / std.to(audio.dtype)
    return audio[..., : h3_output_audio_samples(sample_rate, fps, frames)]


@contextlib.contextmanager
def _named_when_unreadable(what: str) -> Iterator[None]:
    from av.error import FFmpegError
    try:
        yield
    except MemoryError:  # PyAV's is an FFmpegError too
        raise
    except FFmpegError as exc:
        raise ValueError(
            f"That reference {what} could not be read. The file is damaged or not a supported format."
        ) from exc


def _open_reference_media(av: Any, blob: bytes) -> Any:
    import io

    from utils.media_playlist import refuse_playlist

    refuse_playlist(blob)
    return av.open(io.BytesIO(blob), container_options = {"protocol_whitelist": "none"})


# The queue may stop this request before the backend has a generation event to signal.
reference_start_check: contextvars.ContextVar[Optional[Callable[[], None]]] = (
    contextvars.ContextVar("h3_reference_start_check", default = None)
)


def _check_reference_start() -> None:
    check = reference_start_check.get()
    if check is not None:
        check()


@frame_threads_first
@_named_when_unreadable("video")
def decode_h3_reference_video(
    blob: bytes,
    *,
    trim_start_seconds: Optional[float] = None,
    trim_end_seconds: Optional[float] = None,
    decode_audio: bool = True,
    frame_limit: Optional[int] = None,
) -> tuple[list, Optional[Any], Optional[int]]:
    """frame_limit applies on the timestamp path; duration and audio cover the whole selection."""
    import av
    import numpy as np

    trim = validate_h3_reference_trim(trim_start_seconds, trim_end_seconds)
    # "0" fits every selected frame, not the frame_limit prefix the model consumes.
    if os.environ.get("UNSLOTH_H3_REF_FIT_PREFIX", "1") == "0":
        frame_limit = None
    try:
        frames, video_timeline_start, duration = _decode_h3_video_by_timestamp(
            blob, av, trim, frame_limit
        )
    except _H3MediaTimestampsUnavailable:
        frame_limit = None
        # Ordinal selection must restart: a seek makes frame zero keyframe-relative.
        if trim is None:
            frames, duration, video_timeline_start = _decode_h3_video_without_trim(blob, av)
        else:
            frames, video_timeline_start = _decode_h3_video_trim_by_ordinal(blob, av, trim)
            duration = trim[1] - trim[0]
    else:
        if trim is None:
            trim = (0.0, duration)
    if not frames or duration + 1e-6 < H3_REF_VIDEO_MIN_SECONDS:
        raise ValueError(
            f"MiniMax-H3 reference videos run {H3_REF_VIDEO_MIN_SECONDS:g} to "
            f"{H3_REF_VIDEO_MAX_SECONDS:g} seconds; this one is {duration:.1f}s."
        )
    expected_frames = int(round(duration * H3_FPS))
    if frame_limit is not None:
        expected_frames = min(expected_frames, frame_limit)
    if trim is not None and len(frames) < expected_frames:
        if len(frames) + math.ceil(H3_REF_TRIM_COVERAGE_SLACK_SECONDS * H3_FPS) < expected_frames:
            raise ValueError("That reference video did not cover the selected range.")
        frames.extend([frames[-1]] * (expected_frames - len(frames)))
    frames = frames[:expected_frames]

    waveform, sample_rate = (None, None)
    if decode_audio:
        with _named_when_unreadable("video's sound"), _open_reference_media(av, blob) as container:
            if container.streams.audio:
                waveform, sample_rate = _decode_audio_stream(
                    container,
                    np,
                    trim_start_seconds = trim[0] if trim else None,
                    trim_end_seconds = trim[1] if trim else None,
                    timeline_start_seconds = video_timeline_start,
                    untrimmed_duration_seconds = len(frames) / H3_FPS if trim is None else None,
                )
    return frames, waveform, sample_rate


class _H3MediaTimestampsUnavailable(Exception):
    """Internal signal to retry a trim from the beginning using the declared rate."""


def _stream_start_seconds(stream: Any) -> Optional[float]:
    start_time = getattr(stream, "start_time", None)
    time_base = getattr(stream, "time_base", None)
    if start_time is None or time_base is None:
        return None
    return float(start_time * time_base)


def _frame_timestamp_seconds(frame: Any) -> Optional[float]:
    pts = getattr(frame, "pts", None)
    time_base = getattr(frame, "time_base", None)
    if pts is None or time_base is None:
        return None
    return float(pts * time_base)


def _seek_media(container: Any, stream: Any, absolute_seconds: float, *, label: str) -> bool:
    time_base = getattr(stream, "time_base", None)
    if time_base is None:
        return False
    offset = math.floor(absolute_seconds / float(time_base) + 1e-6)
    try:
        container.seek(offset, backward = True, any_frame = False, stream = stream)
    except Exception as exc:  # noqa: BLE001 -- decoder-specific seek errors become input feedback
        raise ValueError(f"Could not seek to the requested reference {label} trim start.") from exc
    return True


def _fit_h3_video_frame(
    frame: Any,
    fitted_size: Optional[tuple[int, int]],
    stream: Any,
    *,
    alignment: Optional[dict] = None,
) -> tuple[Any, tuple[int, int]]:
    from PIL import Image

    from .video_color import sdr_image
    from .video_frames import frame_rotation, pixel_aspect

    image = h3_video_frame_rgb(frame, alignment = alignment)
    rotation = frame_rotation(frame, stream)
    if fitted_size is None:
        shown = (image.width * pixel_aspect(stream), image.height)
        if h3_rotation_quarter_turns(rotation) % 2:
            shown = shown[::-1]
        fitted_size = h3_reference_frame_size(*shown)
    image = rotate_h3_video_frame(image, rotation)
    if image.size != fitted_size:
        image = image.resize(fitted_size, Image.LANCZOS)
    return sdr_image(image, stream), fitted_size


def _h3_video_track(container: Any) -> int:
    from .video_frames import default_video_track
    return default_video_track(container, "UNSLOTH_H3_DEFAULT_VIDEO_TRACK")


def _decode_h3_video_without_trim(blob: bytes, av: Any) -> tuple[list, float, Optional[float]]:
    with _open_reference_media(av, blob) as container:
        if not container.streams.video:
            raise ValueError("That reference file carries no video track.")
        track = _h3_video_track(container)
        stream = container.streams.video[track]
        timeline_start = _stream_start_seconds(stream)
        source_fps = float(stream.average_rate or stream.guessed_rate or H3_FPS)
        if source_fps <= 0:
            source_fps = float(H3_FPS)
        max_source_frames = math.floor(H3_REF_VIDEO_MAX_SECONDS * source_fps + 1e-6)
        frames = []
        decoded_count = 0
        next_target = 0
        fitted_size = None
        for source_index, frame in enumerate(decoded_frames(container, stream)):
            _check_reference_start()
            decoded_count = source_index + 1
            if decoded_count > max_source_frames:
                raise ValueError(
                    f"MiniMax-H3 reference videos run {H3_REF_VIDEO_MIN_SECONDS:g} to "
                    f"{H3_REF_VIDEO_MAX_SECONDS:g} seconds; this one is longer than "
                    f"{H3_REF_VIDEO_MAX_SECONDS:g}s. Trim it first."
                )
            target_source = int(next_target * source_fps / H3_FPS)
            if target_source > source_index:
                continue
            image, fitted_size = _fit_h3_video_frame(frame, fitted_size, stream)
            while int(next_target * source_fps / H3_FPS) <= source_index:
                frames.append(image)
                next_target += 1
    if decoded_count == 0:
        raise ValueError("That reference video decoded to no frames.")
    return frames, decoded_count / source_fps, timeline_start


def _decode_h3_video_by_timestamp(
    blob: bytes,
    av: Any,
    trim: Optional[tuple[float, float]],
    frame_limit: Optional[int] = None,
) -> tuple[list, Optional[float], float]:
    try:
        return _read_h3_video_timestamps(blob, av, trim, frame_limit, seek_lead = 0.0)
    except _H3LateVideoSeek:
        pass
    lead = H3_LATE_SEEK_FIRST_LEAD_SECONDS
    while trim is not None and lead < trim[0]:
        try:
            return _read_h3_video_timestamps(blob, av, trim, frame_limit, seek_lead = lead)
        except _H3LateVideoSeek:
            lead *= 4
    return _read_h3_video_timestamps(blob, av, trim, frame_limit, seek_lead = None)


H3_LATE_SEEK_FIRST_LEAD_SECONDS = 1.0


class _H3LateVideoSeek(Exception):
    """A backwards seek yielded no picture at or before the requested start."""


def _read_h3_video_timestamps(
    blob: bytes,
    av: Any,
    trim: Optional[tuple[float, float]],
    frame_limit: Optional[int] = None,
    *,
    seek_lead: Optional[float],
) -> tuple[list, Optional[float], float]:
    whole_clip = trim is None
    start, end = trim or (0.0, H3_REF_VIDEO_MAX_SECONDS)
    target_count = int(round((end - start) * H3_FPS))
    too_long = (
        f"MiniMax-H3 reference videos run {H3_REF_VIDEO_MIN_SECONDS:g} to "
        f"{H3_REF_VIDEO_MAX_SECONDS:g} seconds; this one is longer than "
        f"{H3_REF_VIDEO_MAX_SECONDS:g}s. Trim it first."
    )
    with _open_reference_media(av, blob) as container:
        if not container.streams.video:
            raise ValueError("That reference file carries no video track.")
        track = _h3_video_track(container)
        stream = container.streams.video[track]
        timeline_start = _stream_start_seconds(stream)
        stream_time_base = getattr(stream, "time_base", None)
        duration_ticks = getattr(stream, "duration", None)
        declared_duration = (
            float(duration_ticks * stream_time_base)
            if duration_ticks and stream_time_base
            else None
        )
        if whole_clip and declared_duration is not None and declared_duration - 1e-6 > end:
            raise ValueError(too_long)
        source_fps = float(stream.guessed_rate or stream.average_rate or H3_FPS)
        if source_fps <= 0:
            source_fps = H3_FPS
        # Broken timestamps must not make a short reference's decode unbounded.
        max_source_frames = math.ceil(
            end * max(source_fps, float(stream.average_rate or 0), H3_FPS) * 2
        )
        check_seek = False
        if seek_lead is not None and timeline_start is not None and start > 0:
            target = timeline_start + max(0.0, start - seek_lead)
            did_seek = _seek_media(container, stream, target, label = "video")
            check_seek = did_seek and os.environ.get("UNSLOTH_H3_RETRY_LATE_SEEK", "1") != "0"

        frames = []
        fitted_size = None
        candidate = None
        alignment = {} if os.environ.get("UNSLOTH_H3_REUSE_PAD_GRAPH", "1") != "0" else None
        last_relative = None
        last_duration = None

        correct_rounding = os.environ.get("UNSLOTH_H3_REFERENCE_PTS_ROUNDING", "1") != "0"

        # Coverage counts past frame_limit: capping it would fail the coverage check below.
        covered = 0

        def _fill_until(relative_limit: float) -> None:
            nonlocal fitted_size, covered
            if candidate is None:
                return
            wanted = min(
                target_count,
                max(0, math.ceil((relative_limit - start) * H3_FPS - 1e-6)),
            )
            covered = max(covered, wanted)
            if frame_limit is not None:
                wanted = min(wanted, frame_limit)
            if wanted <= len(frames):
                return
            image, fitted_size = _fit_h3_video_frame(
                candidate, fitted_size, stream, alignment = alignment
            )
            frames.extend([image] * (wanted - len(frames)))

        for decoded_count, frame in enumerate(decoded_frames(container, stream), 1):
            _check_reference_start()
            if whole_clip and decoded_count > max_source_frames:
                raise _H3MediaTimestampsUnavailable
            timestamp = _frame_timestamp_seconds(frame)
            if timestamp is None:
                raise _H3MediaTimestampsUnavailable
            if timeline_start is None:
                timeline_start = timestamp
            relative = timestamp - timeline_start
            if check_seek and candidate is None and relative > start + 1e-6:
                raise _H3LateVideoSeek
            if whole_clip and relative - 1e-6 > end:
                raise ValueError(too_long)
            if last_relative is not None and relative < last_relative:
                raise _H3MediaTimestampsUnavailable
            time_base = getattr(frame, "time_base", None)
            if candidate is not None:
                # Matroska/WebM store 1/24 s as 42 ms: allow half a tick, only on nominal source frames.
                tolerance = 0.0
                if time_base and (correct_rounding or (whole_clip and source_fps == H3_FPS)):
                    slot = round((relative - start) * H3_FPS)
                    source_frame = (start + slot / H3_FPS) * source_fps
                    if abs(source_frame - round(source_frame)) <= 1e-6:
                        tolerance = min(float(time_base), 1 / H3_FPS) / 2
                _fill_until(relative - tolerance)
                if not whole_clip and covered >= target_count:
                    return frames, timeline_start, end - start
            candidate = frame
            last_relative = relative
            duration = getattr(frame, "duration", None)
            last_duration = (
                float(duration * time_base)
                if duration is not None and time_base is not None and duration > 0
                else None
            )

        if candidate is None or last_relative is None:
            if check_seek:
                raise _H3LateVideoSeek
            raise ValueError("That reference video decoded to no frames in the selected range.")
        source_end = declared_duration or (last_relative + (last_duration or 1 / source_fps))
        if whole_clip:
            if declared_duration is None and stream_time_base is not None:
                # Coarse time bases round each frame timestamp and its duration separately.
                nearest_frame_end = round(source_end * source_fps) / source_fps
                if abs(source_end - nearest_frame_end) <= float(stream_time_base) + 1e-6:
                    source_end = nearest_frame_end
            if source_end - 1e-6 > end:
                raise ValueError(too_long)
            end = source_end
            target_count = int(round(end * H3_FPS))
        if source_end + H3_REF_TRIM_COVERAGE_SLACK_SECONDS < end:
            raise ValueError("Reference video trim ends after the source video.")
        _fill_until(end)
        if covered < target_count:
            raise ValueError("That reference video decoded to no frames in the selected range.")
        return frames, timeline_start, end - start


def _decode_h3_video_trim_by_ordinal(
    blob: bytes, av: Any, trim: tuple[float, float]
) -> tuple[list, Optional[float]]:
    with _open_reference_media(av, blob) as container:
        if not container.streams.video:
            raise ValueError("That reference file carries no video track.")
        track = _h3_video_track(container)
        stream = container.streams.video[track]
        source_fps = float(stream.average_rate or stream.guessed_rate or H3_FPS)
        if source_fps <= 0:
            source_fps = float(H3_FPS)
        start_source_frame = math.floor(trim[0] * source_fps + 1e-6)
        end_source_frame = math.ceil(trim[1] * source_fps - 1e-6)
        target_count = int(round((trim[1] - trim[0]) * H3_FPS))
        keep_phase = os.environ.get("UNSLOTH_H3_ORDINAL_TRIM_PHASE", "1") != "0"

        def _source_frame(slot: int) -> int:
            # Round once on the source clock; separate floors lose the fractional frame at mixed rates.
            if keep_phase:
                return math.floor((trim[0] + slot / H3_FPS) * source_fps + 1e-6)
            return start_source_frame + int(slot * source_fps / H3_FPS)

        frames = []
        decoded_count = 0
        next_target = 0
        fitted_size = None
        for source_index, frame in enumerate(decoded_frames(container, stream)):
            _check_reference_start()
            decoded_count = source_index + 1
            if source_index < start_source_frame:
                continue
            if source_index >= end_source_frame:
                break
            if _source_frame(next_target) > source_index:
                continue
            image, fitted_size = _fit_h3_video_frame(frame, fitted_size, stream)
            while len(frames) < target_count and _source_frame(next_target) <= source_index:
                frames.append(image)
                next_target += 1
        slack_frames = math.ceil(H3_REF_TRIM_COVERAGE_SLACK_SECONDS * source_fps)
        if decoded_count + slack_frames < end_source_frame:
            raise ValueError("Reference video trim ends after the source video.")
        if not frames:
            raise ValueError("That reference video decoded to no frames in the selected range.")
        return frames, _stream_start_seconds(stream)


@_named_when_unreadable("sound")
def decode_h3_reference_audio(
    blob: bytes,
    *,
    trim_start_seconds: Optional[float] = None,
    trim_end_seconds: Optional[float] = None,
) -> tuple[Any, int]:
    import av
    import numpy as np

    with _open_reference_media(av, blob) as container:
        if not container.streams.audio:
            raise ValueError("That reference file carries no audio track.")
        waveform, sample_rate = _decode_audio_stream(
            container,
            np,
            trim_start_seconds = trim_start_seconds,
            trim_end_seconds = trim_end_seconds,
        )
    if waveform is None:
        raise ValueError("That reference audio decoded to no samples.")
    return waveform, sample_rate


def _h3_downmix_reference(samples: Any, layout: Any) -> Any:
    if layout.name not in ("3.0", "5.0", "5.0(side)", "5.1", "5.1(side)", "7.0", "7.1"):
        return samples
    if os.environ.get("UNSLOTH_H3_SURROUND_DOWNMIX", "1") == "0":
        return samples

    # swresample's stereo fold at rematrix_maxval=1 (no LFE): headroom for the native PCM16 WAV.
    index = {channel.name: i for i, channel in enumerate(layout.channels)}
    weight = math.sqrt(0.5)
    stereo = samples[:, :2].copy()
    stereo += samples[:, index["FC"], None] * weight
    scale = 1 + weight
    for left, right in (("BL", "BR"), ("SL", "SR")):
        if left in index:
            stereo[:, 0] += samples[:, index[left]] * weight
            stereo[:, 1] += samples[:, index[right]] * weight
            scale += weight
    stereo /= scale
    return stereo


def _decode_audio_stream(
    container: Any,
    np: Any,
    *,
    trim_start_seconds: Optional[float] = None,
    trim_end_seconds: Optional[float] = None,
    timeline_start_seconds: Optional[float] = None,
    untrimmed_duration_seconds: Optional[float] = None,
) -> tuple[Optional[Any], Optional[int]]:
    import av

    from core.inference.audio_inputs import default_audio_stream

    trim = validate_h3_reference_trim(trim_start_seconds, trim_end_seconds)
    stream = default_audio_stream(container)
    sample_rate = int(stream.codec_context.sample_rate or 48_000)
    if trim is not None:
        try:
            return _decode_audio_trim_by_timestamp(
                container,
                stream,
                np,
                av,
                sample_rate,
                trim,
                timeline_start_seconds = timeline_start_seconds,
            )
        except _H3MediaTimestampsUnavailable:
            start_time = getattr(stream, "start_time", None)
            time_base = getattr(stream, "time_base", None)
            if time_base is None:
                raise ValueError(
                    "Reference audio timestamps are unavailable and its stream cannot be reset."
                ) from None
            try:
                container.seek(int(start_time or 0), backward = True, any_frame = False, stream = stream)
            except Exception as exc:  # noqa: BLE001 -- decoder-specific reset errors
                raise ValueError(
                    "Reference audio timestamps are unavailable and its stream cannot be reset."
                ) from exc

    resampler = AudioResampler(av, format = "flt", layout = stream.layout.name, rate = sample_rate)
    channels = len(stream.layout.channels)
    max_samples = math.floor(H3_REF_VIDEO_MAX_SECONDS * sample_rate + 1e-6)
    start_sample = math.floor(trim[0] * sample_rate + 1e-6) if trim else 0
    untrimmed_end_sample = (
        int(round(untrimmed_duration_seconds * sample_rate))
        if untrimmed_duration_seconds is not None
        else None
    )
    end_sample = math.floor(trim[1] * sample_rate + 1e-6) if trim else untrimmed_end_sample
    chunks = []
    source_total = 0
    # Untrimmed: keep pauses between packets as silence, never leading silence.
    keep_gaps = (
        trim is None
        and untrimmed_duration_seconds is None
        and os.environ.get("UNSLOTH_H3_AUDIO_GAPS", "1") != "0"
    )
    previous_end = None
    tick = max(1, math.ceil(float(stream.time_base or 0) * sample_rate)) if keep_gaps else 0

    aac_end = None
    if (
        trim is None
        and untrimmed_duration_seconds is None
        and os.environ.get("UNSLOTH_H3_AAC_TAIL", "1") != "0"
        and stream.codec_context.name == "aac"
        and "mp4" in container.format.name.split(",")
        and stream.time_base is not None
        and stream.time_base * sample_rate == 1
        and stream.start_time is not None
        and stream.duration is not None
    ):
        aac_end = stream.start_time + stream.duration

    def _take(resampled: Any, source: Any = None) -> bool:
        nonlocal source_total, previous_end
        block = resampled.to_ndarray().reshape(-1, channels)
        # PyAV 15 pads a short last AAC packet to a full frame; keep only its real duration.
        if (
            aac_end is not None
            and source is not None
            and source.pts is not None
            and source.time_base == stream.time_base
            and source.sample_rate == sample_rate
            and source.samples == resampled.samples
            and 0 < (getattr(source, "duration", None) or 0) < source.samples
            and source.pts + source.duration == aac_end
        ):
            block = block[: source.duration]
        gap = 0
        if keep_gaps:
            timestamp = _frame_timestamp_seconds(resampled)
            if timestamp is None:
                previous_end = None
            else:
                position = round(timestamp * sample_rate)
                # Adjacent stamps can each round half a source tick in opposite directions.
                if previous_end is not None and position - previous_end > tick:
                    gap = position - previous_end
                previous_end = position + block.shape[0]
        block_start = source_total + gap
        block_end = block_start + block.shape[0]
        source_total = block_end
        if trim is None and untrimmed_duration_seconds is None and source_total > max_samples:
            raise ValueError(
                f"MiniMax-H3 reference audio runs up to {H3_REF_VIDEO_MAX_SECONDS:g} seconds; "
                f"this one is longer. Trim it first."
            )
        if gap:  # After the duration check: a huge timestamp jump must not allocate.
            chunks.append(np.zeros((gap, channels), dtype = "float32"))
        take_start = max(block_start, start_sample)
        take_end = min(block_end, end_sample) if end_sample is not None else block_end
        if take_start < take_end:
            chunks.append(block[take_start - block_start : take_end - block_start])
        # Clamp, not refuse: encoder padding overshoots routinely.
        return end_sample is not None and block_end >= end_sample

    stopped = False
    for frame in container.decode(stream):
        _check_reference_start()
        for resampled in resampler.resample(frame):
            if _take(resampled, frame):
                stopped = True
                break
        if stopped:
            break
    if not stopped:
        for resampled in resampler.resample(None):
            _take(resampled)
    if not chunks:
        return None, None
    samples = np.concatenate(chunks, axis = 0).astype("float32")
    return _h3_downmix_reference(samples, stream.layout), sample_rate


def _decode_audio_trim_by_timestamp(
    container: Any,
    stream: Any,
    np: Any,
    av: Any,
    sample_rate: int,
    trim: tuple[float, float],
    *,
    timeline_start_seconds: Optional[float],
) -> tuple[Any, int]:
    start, end = trim
    origin = timeline_start_seconds
    if origin is None:
        origin = _stream_start_seconds(stream)
    if origin is not None and start > 0:
        _seek_media(container, stream, origin + start, label = "audio")

    channels = len(stream.layout.channels)
    target_count = int(round((end - start) * sample_rate))
    output = np.zeros((target_count, channels), dtype = "float32")
    resampler = AudioResampler(av, format = "flt", layout = stream.layout.name, rate = sample_rate)
    copied_any = False
    stopped = False
    next_sample = None
    source_time_base = getattr(stream, "time_base", None)
    samples_per_tick = float(source_time_base) * sample_rate if source_time_base else 0.0
    timestamp_tolerance = math.ceil(samples_per_tick) if samples_per_tick > 1.0 + 1e-6 else 0

    def _take(resampled: Any) -> bool:
        nonlocal origin, copied_any, next_sample
        timestamp = _frame_timestamp_seconds(resampled)
        if timestamp is None:
            raise _H3MediaTimestampsUnavailable
        if origin is None:
            origin = timestamp
        block = resampled.to_ndarray().reshape(-1, channels)
        block_start = int(round((timestamp - origin - start) * sample_rate))
        if next_sample is not None and abs(block_start - next_sample) <= timestamp_tolerance:
            block_start = next_sample
        if block_start >= target_count:
            return True
        next_sample = block_start + block.shape[0]
        source_start = max(0, -block_start)
        destination_start = max(0, block_start)
        take = min(block.shape[0] - source_start, target_count - destination_start)
        if take > 0:
            output[destination_start : destination_start + take] = block[
                source_start : source_start + take
            ]
            copied_any = True
        return next_sample >= target_count

    for frame in container.decode(stream):
        _check_reference_start()
        for resampled in resampler.resample(frame):
            if _take(resampled):
                stopped = True
                break
        if stopped:
            break
    if not stopped:
        for resampled in resampler.resample(None):
            if _take(resampled):
                break
    # No copied samples means no soundtrack; silence would hide the gap from positional pairing.
    if not copied_any:
        return None, None
    return _h3_downmix_reference(output, stream.layout), sample_rate


def write_h3_reference_wav(path: Path, waveform: Any, sample_rate: int) -> None:
    import wave

    import numpy as np

    samples = np.clip(np.asarray(waveform, dtype = "float32"), -1.0, 1.0)
    if samples.ndim == 1:
        samples = samples[:, None]
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(int(samples.shape[1]))
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes((samples * 32767.0).astype("<i2").tobytes())


@dataclass(frozen = True)
class MiniMaxH3References:
    images: tuple = ()
    # (frames, waveform, sample_rate) per <Video k>; waveform is None when silent.
    videos: tuple = ()
    audios: tuple = ()

    def __bool__(self) -> bool:
        return bool(self.images or self.videos or self.audios)

    def count(self) -> int:
        return len(self.images) + len(self.videos) + len(self.audios)


@dataclass(frozen = True)
class DecodedReferenceAudios:
    sources: tuple = ()
    decoded: tuple = ()

    def for_inputs(self, audios: list) -> Optional[tuple]:
        return self.decoded if tuple(audios) == self.sources else None


@dataclass(frozen = True)
class DecodedReferenceImages:
    entries: tuple = ()

    def pool(self) -> list:
        return list(self.entries)


def take_decoded_image(
    pool: Optional[list],
    source: str,
    *,
    max_side: int,
    max_pixels: Optional[int],
    srgb: bool = False,
) -> Any:
    from .diffusion import decode_b64_image, refuse_oversized_image
    from .image_color import condition_srgb

    if pool:
        for index, (known, size, image) in enumerate(pool):
            if known is source or known == source:
                del pool[index]
                refuse_oversized_image(*size, max_side, max_pixels)
                return condition_srgb(image) if srgb else image
    image = decode_b64_image(source, mode = "RGB", max_side = max_side, max_pixels = max_pixels)
    return condition_srgb(image, in_place = True) if srgb else image


@dataclass(frozen = True)
class MiniMaxH3StagedReferences:
    images: tuple[str, ...] = ()
    # frame DIRECTORIES: sd-cli reads a reference video as images sorted lexicographically
    videos: tuple[str, ...] = ()
    video_audios: tuple[str, ...] = ()
    audios: tuple[str, ...] = ()
    # 0-based index into videos of each video_audios entry; () pairs by position.
    video_audio_indices: tuple[int, ...] = ()


# Pillow's zlib encoder releases the GIL.
H3_REF_FRAME_WRITERS = 4


def _write_h3_reference_frames(directory: Path, frames: Any) -> None:
    import io
    from concurrent.futures import ThreadPoolExecutor

    # Keyed by identity: ``frames`` holds every object, so no id is reused meanwhile.
    slots: dict[int, tuple[Any, list[Path]]] = {}
    for frame_index, frame in enumerate(frames):
        slots.setdefault(id(frame), (frame, []))[1].append(directory / f"{frame_index:05d}.png")

    def write(slot: tuple[Any, list[Path]]) -> None:
        frame, paths = slot
        if len(paths) == 1:
            frame.save(paths[0], format = "PNG", compress_level = 1)
            return
        buffer = io.BytesIO()
        frame.save(buffer, format = "PNG", compress_level = 1)
        data = buffer.getvalue()
        for path in paths:
            path.write_bytes(data)

    work = list(slots.values())
    workers = min(H3_REF_FRAME_WRITERS, len(work), os.cpu_count() or 1)
    if workers <= 1:
        for slot in work:
            write(slot)
        return
    pool = ThreadPoolExecutor(max_workers = workers, thread_name_prefix = "h3-ref-frames")
    try:
        futures = [pool.submit(write, slot) for slot in work]
        for future in futures:
            future.result()
    finally:
        pool.shutdown(wait = True, cancel_futures = True)


def stage_h3_references(
    references: MiniMaxH3References,
    scratch: Path,
    *,
    explicit_pairing: bool = False,
) -> MiniMaxH3StagedReferences:
    """explicit_pairing needs a build that takes --ref-video-audio-index."""
    images: list[str] = []
    for index, image in enumerate(references.images):
        path = scratch / f"ref-image-{index:02d}.png"
        image.save(path, format = "PNG", compress_level = 1)
        images.append(str(path))

    videos: list[str] = []
    video_audios: list[str] = []
    video_audio_indices: list[int] = []
    pairing_holds = True
    for index, (frames, waveform, sample_rate) in enumerate(references.videos):
        directory = scratch / f"ref-video-{index:02d}"
        directory.mkdir()
        _write_h3_reference_frames(directory, frames)
        videos.append(str(directory))
        if waveform is None:
            # Positional pairing cannot say "skip this one", so stop pairing here.
            pairing_holds = False
            continue
        if not pairing_holds and not explicit_pairing:
            raise ValueError(
                "stable-diffusion.cpp reference-video soundtracks must form a leading "
                "sequence without silent gaps."
            )
        path = scratch / f"ref-video-audio-{index:02d}.wav"
        write_h3_reference_wav(path, waveform, sample_rate)
        video_audios.append(str(path))
        video_audio_indices.append(index)

    audios: list[str] = []
    for index, (waveform, sample_rate) in enumerate(references.audios):
        path = scratch / f"ref-audio-{index:02d}.wav"
        write_h3_reference_wav(path, waveform, sample_rate)
        audios.append(str(path))

    return MiniMaxH3StagedReferences(
        images = tuple(images),
        videos = tuple(videos),
        video_audios = tuple(video_audios),
        audios = tuple(audios),
        # Positional pairing needs no indices, so older builds still accept the argv.
        video_audio_indices = ()
        if video_audio_indices == list(range(len(video_audio_indices)))
        else tuple(video_audio_indices),
    )


def h3_diffusers_references(references: MiniMaxH3References) -> list:
    import torch
    from diffusers.modular_pipelines.minimax_h3 import (
        MiniMaxH3AudioReference,
        MiniMaxH3ImageReference,
        MiniMaxH3VideoReference,
    )

    def waveform_tensor(waveform: Any) -> Any:
        return torch.from_numpy(waveform).transpose(0, 1).contiguous()

    built: list = []
    for image in references.images:
        built.append(MiniMaxH3ImageReference(image = image))
    for frames, waveform, sample_rate in references.videos:
        built.append(
            MiniMaxH3VideoReference(
                frames = list(frames),
                fps = float(H3_FPS),
                audio = None if waveform is None else waveform_tensor(waveform),
                sample_rate = sample_rate,
            )
        )
    for waveform, sample_rate in references.audios:
        built.append(
            MiniMaxH3AudioReference(audio = waveform_tensor(waveform), sample_rate = sample_rate)
        )
    return built


H3_REFERENCE_PRICE_ENV = "UNSLOTH_H3_REFERENCE_VRAM_PRICE"
# Qwen3-VL's pixel limit per picture, in 32 px cells.
_H3_VISION_MAX_CELLS = 12_845_056 // H3_CANVAS_MULTIPLE**2


def h3_reference_rows(references: Any, num_frames: int) -> int:
    """Excludes labels and timestamps."""
    from .video_minimax_h3_sampling import h3_vision_frame_indices

    rows = 0
    for image in references.images:
        cells = (image.size[0] // H3_CANVAS_MULTIPLE) * (image.size[1] // H3_CANVAS_MULTIPLE)
        rows += cells + min(cells, _H3_VISION_MAX_CELLS)
    for frames, _audio, _rate in references.videos:
        count = min(len(frames), int(num_frames))
        if count < 5:
            continue
        # 17 frames make 5 latent frames; the first 5 make 2.
        latents = (count - 5) // 17 * 5 + 2
        blocks = len(h3_vision_frame_indices(count, H3_FPS)[1])
        width, height = frames[0].size
        cells = (width // H3_CANVAS_MULTIPLE) * (height // H3_CANVAS_MULTIPLE)
        rows += cells * (latents + blocks)
    for waveform, rate in [(a, r) for _f, a, r in references.videos] + list(references.audios):
        if waveform is not None and rate:
            samples = waveform.shape[0] * H3_AUDIO_SAMPLE_RATE / float(rate)
            rows += H3_AUDIO_CHANNELS * math.ceil(samples / H3_AUDIO_HOP)
    return rows


def h3_reference_mpixel_frames(references: Any, num_frames: int) -> float:
    if not references or os.environ.get(H3_REFERENCE_PRICE_ENV, "").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return 0.0
    rows_per_mpixel_frame = 1e6 / H3_CANVAS_MULTIPLE**2 * 5 / 17
    return h3_reference_rows(references, num_frames) / rows_per_mpixel_frame


def h3_conditioning_mode(
    *,
    has_first: bool = False,
    has_last: bool = False,
    has_references: bool = False,
) -> str:
    if has_references:
        return H3_TASK_REFERENCES
    if has_first and has_last:
        return H3_TASK_KEYFRAMES
    if has_first:
        return "i2va"
    if has_last:
        return "l2va"
    return "t2va"


def is_h3_native(family: Any, kind: str) -> bool:
    return getattr(family, "name", None) == "minimax-h3" and kind == "gguf"


def h3_text_encoder_filename(transformer_filename: str) -> str:
    return H3_QWEN_Q2 if "-q2_" in transformer_filename.lower() else H3_QWEN_Q4


def validate_h3_transformer_filename(filename: str, header: Any = None) -> None:
    """``header``: what the file itself says (gguf_header_facts); it outranks a name that says nothing."""
    from utils.gguf_names import is_h3_gguf
    if not is_h3_gguf(filename) and getattr(header, "family", None) != "minimax-h3":
        raise ValueError(
            "MiniMax-H3 needs a minimax_h3_fl2va*.gguf transformer (text-to-video and "
            "first/last-frame video) or a minimax_h3_ref2va*.gguf one (reference video). The "
            "Qwen encoder and the VAEs are companion models, not picks for either."
        )


def _h3_role(filename: str) -> str:
    return {
        H3_VIDEO_VAE: "video VAE",
        H3_AUDIO_VAE: "audio VAE",
        H3_QWEN_Q2: "text encoder",
        H3_QWEN_Q4: "text encoder",
    }.get(filename, "denoiser")


def h3_offline_miss_error(repo_id: str, filename: str) -> RuntimeError:
    return RuntimeError(
        f"MiniMax-H3 needs its {_h3_role(filename)} ({filename}) from {repo_id}, and it is not in the local "
        "Hugging Face cache. This load may only use cached files (offline, or a load Studio started on its own), "
        "so it could not download it. Load MiniMax-H3 once while online (or reconnect) so Studio can fetch it; "
        "after that it loads offline."
    )


def h3_download_error(repo_id: str, filename: str, exc: Exception) -> Exception:
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    if not isinstance(exc, (RepositoryNotFoundError, GatedRepoError)):
        return exc

    role = _h3_role(filename)
    gated = isinstance(exc, GatedRepoError)
    detail = (
        "accept its licence on the Hub, then set a token in Settings"
        if gated
        else "it may be private or not published yet, or your token may not cover it"
    )
    return RuntimeError(
        f"MiniMax-H3 could not download its {role} ({filename}) from {repo_id}: {detail}. "
        f"The other H3 components are unaffected."
    )


def h3_component_source(*files: str) -> str:
    """Never reads from a Comfy repack, even one already cached."""
    del files
    return H3_COMPONENT_REPO


def h3_component_metadata_repo(repo_id: str) -> str:
    return repo_id


H3_NATIVE_RESIDENT_ENV = "UNSLOTH_H3_NATIVE_RESIDENT"
# Unsloth sd.cpp fork: quantized matmuls with at least this many rows run BF16 cuBLAS.
H3_QUANT_CUBLAS_ENV = "GGML_CUDA_QUANT_CUBLAS_MIN_BATCH"
H3_QUANT_CUBLAS_MIN_BATCH = "1024"
# The fork's own floor (bf16_mma_hardware_available); below it the env changes nothing.
H3_QUANT_CUBLAS_MIN_CC = (8, 0)


def h3_quant_cublas_env(
    cuda_cc: "Optional[tuple[int, int]]",
    *,
    sage: bool,
    environ: Optional[dict] = None,
) -> tuple[tuple[str, str], ...]:
    """Unknown compute capability counts as supported only with sage; an exported value wins."""
    environ = os.environ if environ is None else environ
    if H3_QUANT_CUBLAS_ENV in environ:
        return ()
    if cuda_cc is not None:
        take = tuple(cuda_cc) >= H3_QUANT_CUBLAS_MIN_CC
    else:
        take = sage
    return ((H3_QUANT_CUBLAS_ENV, H3_QUANT_CUBLAS_MIN_BATCH),) if take else ()


# Denoiser compute buffer at 960x544x124, from sd-cli's log.
H3_NATIVE_DIT_COMPUTE_BYTES_H1 = int(5.4 * 1024**3)
H3_NATIVE_H1_PIXEL_VOLUME = 960 * 544 * 124
H3_NATIVE_RESIDENT_MARGIN_BYTES = 2 * 1024**3
_H3_STREAM_ONLY_FLAGS = ("--offload-to-cpu", "--stream-layers")


def h3_native_compute_bytes(width: int, height: int, frames: int) -> int:
    volume = max(1, int(width)) * max(1, int(height)) * max(1, int(frames))
    return math.ceil(H3_NATIVE_DIT_COMPUTE_BYTES_H1 * max(1.0, volume / H3_NATIVE_H1_PIXEL_VOLUME))


# One attention's scores without flash attention: the engine cuts at 2^29 fp32 values.
H3_NATIVE_PLAIN_ATTN_BYTES = 2 << 30


def h3_native_resident_bytes(file_bytes: int, width: int, height: int, frames: int) -> int:
    return (
        int(file_bytes)
        + h3_native_compute_bytes(width, height, frames)
        + H3_NATIVE_RESIDENT_MARGIN_BYTES
    )


def h3_native_render_flags(
    offload_flags: "tuple[str, ...] | list[str]",
    *,
    memory_mode: Optional[str],
    free_bytes: Optional[int],
    need_bytes: Optional[int],
    env: Optional[dict] = None,
) -> tuple[list[str], bool]:
    flags = list(offload_flags)
    environ = env if env is not None else os.environ
    if str(environ.get(H3_NATIVE_RESIDENT_ENV, "")).strip().lower() in ("0", "false", "no", "off"):
        return flags, False
    if (memory_mode or "auto") != "auto" or "--offload-to-cpu" not in flags:
        return flags, False
    if free_bytes is None or need_bytes is None or int(free_bytes) < int(need_bytes):
        return flags, False
    return [f for f in flags if f not in _H3_STREAM_ONLY_FLAGS], True


# --offload-to-cpu pins GPU-run weights in the host buffer: GTT on Vulkan/radv, overflow loses the device.
H3_NATIVE_PINNED_MARGIN_BYTES = 1 << 30
H3_NATIVE_HOST_OVERHEAD_BYTES = 3 << 30
# Apple Silicon: the GPU's working copy is RAM too, even with weights read from disk.
H3_NATIVE_METAL_MIN_RAM_BYTES = 10 << 30
# On a Radeon that shares the RAM the working copy of mapped weights is RAM too: 6 GiB cost 2% of a step on an 8060S.
H3_NATIVE_SHARED_CARD_MIN_BYTES = 6 << 30
H3_NATIVE_SHARED_CARD_LAYER_BYTES = H3_NATIVE_SHARED_CARD_MIN_BYTES - H3_NATIVE_DIT_COMPUTE_BYTES_H1
H3_NATIVE_FIT_ENV = "UNSLOTH_H3_NATIVE_FIT_CHECK"
# Exact file sizes: rounded ones let a refused UD-Q2_K_XL load suggest itself.
H3_NATIVE_Q2_PAIR_BYTES = (8_063_029_344, 13_102_161_024)


def _sysfs_int(path: Path) -> Optional[int]:
    try:
        return int(path.read_text(encoding = "utf-8").strip(), 0)
    except (OSError, ValueError):
        return None


def _sysfs_pci_slot(device_dir: Path) -> Optional[str]:
    try:
        for line in (device_dir / "uevent").read_text(encoding = "utf-8").splitlines():
            if line.startswith("PCI_SLOT_NAME="):
                return line.split("=", 1)[1].strip().lower() or None
    except OSError:
        pass
    try:
        name = Path(os.path.realpath(device_dir)).name.lower()
    except OSError:
        return None
    return name if name.count(":") == 2 else None


def h3_native_fit_check_enabled(env: Optional[dict] = None) -> bool:
    environ = env if env is not None else os.environ
    return str(environ.get(H3_NATIVE_FIT_ENV, "")).strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def amdgpu_gtt_reading(
    pci_slot: Optional[str] = None, sysfs_root: str = "/sys"
) -> "tuple[Optional[int], bool]":
    """All amdgpu devices share TTM's page limit, so sum GTT use over every card."""
    want = pci_slot.lower() if pci_slot else None
    selected_total: Optional[int] = None
    smallest_total: Optional[int] = None
    used_all = 0
    known = True
    for total_path in Path(sysfs_root, "class", "drm").glob("card*/device/mem_info_gtt_total"):
        device = total_path.parent
        if _sysfs_int(device / "vendor") != 0x1002:
            continue
        total = _sysfs_int(total_path)
        if not total or total <= 0:
            continue
        used = _sysfs_int(device / "mem_info_gtt_used")
        if used is None or used < 0:
            known = False
            used = 0
        used_all += used
        smallest_total = total if smallest_total is None else min(smallest_total, total)
        if want is not None:
            slot = _sysfs_pci_slot(device)
            if slot == want or (slot or "").startswith(want + "."):
                selected_total = total if selected_total is None else min(selected_total, total)
    pool = selected_total if want is not None else smallest_total
    if pool is None:
        return None, True
    return max(pool - used_all, 0), known


def amdgpu_vram_free_bytes(
    pci_slot: Optional[str] = None, sysfs_root: str = "/sys"
) -> Optional[int]:
    return amdgpu_vram_reading(pci_slot, sysfs_root)[0]


def amdgpu_vram_reading(
    pci_slot: Optional[str] = None, sysfs_root: str = "/sys"
) -> "tuple[Optional[int], Optional[int]]":
    want = pci_slot.lower() if pci_slot else None
    found: list[tuple[int, int]] = []
    for total_path in Path(sysfs_root, "class", "drm").glob("card*/device/mem_info_vram_total"):
        device = total_path.parent
        if _sysfs_int(device / "vendor") != 0x1002:
            continue
        if want is not None:
            slot = _sysfs_pci_slot(device)
            if not (slot == want or (slot or "").startswith(want + ".")):
                continue
        total = _sysfs_int(total_path)
        used = _sysfs_int(device / "mem_info_vram_used")
        if total is None or used is None:
            return None, None
        found.append((max(total - used, 0), total))
    return found[0] if len(found) == 1 else (None, None)


def amdgpu_gtt_free_bytes(
    pci_slot: Optional[str] = None, sysfs_root: str = "/sys"
) -> Optional[int]:
    return amdgpu_gtt_reading(pci_slot, sysfs_root)[0]


def amdgpu_gtt_used_unknown(pci_slot: Optional[str] = None, sysfs_root: str = "/sys") -> bool:
    return not amdgpu_gtt_reading(pci_slot, sysfs_root)[1]


def vulkan_device_is_amd(description: Optional[str]) -> bool:
    text = (description or "").lower()
    return any(token in text for token in ("radv", "amd", "radeon"))


class H3MemoryRefusal(RuntimeError):
    """The message is built only from fixed text and sizes, so it is shown in full."""


class H3NativeMemoryRefusal(H3MemoryRefusal):
    pass


def h3_native_offloaded_render_flags(
    render_flags: "list[str]",
    *,
    render_resident: bool,
    offloaded_flags: Optional["tuple[str, ...]"],
    offload_refusal: Optional[str],
) -> list[str]:
    if render_resident or "--offload-to-cpu" not in render_flags:
        return list(render_flags)
    if offload_refusal:
        raise H3NativeMemoryRefusal(offload_refusal)
    return list(offloaded_flags) if offloaded_flags else list(render_flags)


@dataclass(frozen = True)
class H3NativeFit:
    flags: tuple[str, ...]
    note: Optional[str] = None
    refusal: Optional[str] = None
    max_vram: Optional[str] = None
    notice: Optional[str] = None


def h3_mac_speed_notice() -> Optional[str]:
    """Only the M5 Max is measured; llama.cpp's published prompt speeds scale the listed chips."""
    from .diffusion_probe_cache import _mac_read
    from .sd_cpp_args import _runs_on_apple_metal

    if not _runs_on_apple_metal():
        return None
    chip = _mac_read(["sysctl", "-n", "machdep.cpu.brand_string"])
    if not re.fullmatch(r"Apple M(?:[12](?: Pro| Max)?|[34](?: Pro)?|5)", chip):
        return None
    return (
        f"One MiniMax-H3 video may take an hour or more on this Mac ({chip}). This is an estimate, not a measurement "
        f"on this chip: an M5 Max needs about 15 minutes for a 5 second video at 864x480."
    )


def h3_native_with_max_vram(
    flags: "tuple[str, ...] | list[str]", value: Optional[str]
) -> list[str]:
    out = list(flags)
    if value is not None:
        for i in range(len(out) - 1):
            if out[i] == "--max-vram":
                out[i + 1] = value
    return out


def _gib(value: int) -> str:
    return f"{value / 1024**3:.1f} GiB"


def h3_native_memory_fit(
    flags: "tuple[str, ...] | list[str]",
    *,
    accelerator: Optional[str],
    memory_mode: Optional[str],
    dit_bytes: int,
    te_bytes: int,
    vae_bytes: int,
    pinned_free_bytes: Optional[int],
    host_ram_bytes: Optional[int],
    host_swap_bytes: int = 0,
    pinned_used_unknown: bool = False,
    device_spill_bytes: int = 0,
    compute_bytes: int = 0,
    reserve_pinned: bool = False,
    pageable_offload: bool = False,
    mappable: bool = False,
    references: bool = False,
    env: Optional[dict] = None,
) -> H3NativeFit:
    """Pinned weights must fit RAM alone; swap cannot hold them. ``references``: that file has no UD-Q2_K_XL to suggest."""
    flags = tuple(flags)
    if not h3_native_fit_check_enabled(env):
        return H3NativeFit(flags)
    if "--offload-to-cpu" not in flags:
        return H3NativeFit(flags)
    from .sd_cpp_args import metal_text_encoder_flags

    mode = memory_mode or "auto"
    vae_on_cpu = "--vae-on-cpu" in flags
    metal = (accelerator or "").strip().lower() == "metal"
    te_forced = metal and "--clip-on-cpu" in metal_text_encoder_flags()
    te_given = te_forced or "--clip-on-cpu" in flags
    total = dit_bytes + te_bytes + vae_bytes
    overhead = H3_NATIVE_HOST_OVERHEAD_BYTES
    swap = max(int(host_swap_bytes or 0), 0)
    vulkan_gtt = (accelerator or "").strip().lower() == "vulkan" and pinned_free_bytes is not None
    mapped_need = H3_NATIVE_METAL_MIN_RAM_BYTES if metal else overhead
    budget = int(pinned_free_bytes) - H3_NATIVE_PINNED_MARGIN_BYTES if vulkan_gtt else None
    spill = max(int(device_spill_bytes or 0), 0) if vulkan_gtt else 0
    # With pageable weights GTT holds only the running module, so the largest must fit.
    pageable = bool(pageable_offload) and vulkan_gtt
    # Windows reads no GTT, but its shared card works the same way.
    shared = bool(pageable_offload) and reserve_pinned and mappable
    card = max(H3_NATIVE_SHARED_CARD_MIN_BYTES, compute_bytes + H3_NATIVE_SHARED_CARD_LAYER_BYTES)
    card_in_ram = card - max(compute_bytes - max(int(device_spill_bytes or 0), 0), 0)
    # A build pinning its Vulkan weights cannot leave them in the file.
    mappable = mappable and (pageable or not vulkan_gtt)
    activations = (
        f" That includes about {_gib(spill)} of activations, which this GPU keeps in the same memory as the "
        f"weights; they grow with resolution and length."
        if spill
        else ""
    )
    mapped = "weights and activations" if spill else "weights"

    def mapped_for(dit: int, te_on_cpu: bool) -> int:
        te = 0 if te_on_cpu else te_bytes
        vae = 0 if vae_on_cpu else vae_bytes
        if pageable:
            # A discrete card holds the running module in VRAM; only excess activations spill to GTT.
            return max(spill + dit, te, vae) if reserve_pinned else spill
        return spill + dit + te + vae

    def pinned(te_on_cpu: bool) -> int:
        return mapped_for(dit_bytes, te_on_cpu)

    def host_problem(te_on_cpu: bool) -> Optional[str]:
        if host_ram_bytes is None:
            return None
        if metal:
            # Mapped weights never swap, so only RAM counts; a user-set CPU encoder is loaded, so then swap counts too.
            room = host_ram_bytes if mappable and not te_given else host_ram_bytes + swap
            return "total" if total + overhead > room else None
        if pinned(te_on_cpu) + overhead > host_ram_bytes:
            return "pinned"
        # Pageable weights sit in RAM beside the GPU's own copy.
        if total + (pinned(te_on_cpu) if pageable else spill) + overhead > host_ram_bytes + swap:
            return "total"
        return None

    def gtt_ok(te_on_cpu: bool) -> bool:
        if budget is None:
            return True
        # Unreadable GTT use: the pool is only an upper bound, so admit only a user-chosen small set (Low VRAM).
        return pinned(te_on_cpu) <= budget and (te_given or not pinned_used_unknown)

    def ok(te_on_cpu: bool) -> bool:
        return host_problem(te_on_cpu) is None and gtt_ok(te_on_cpu)

    def admit(
        fitted: tuple[str, ...],
        te_on_cpu: bool,
        note: Optional[str] = None,
    ) -> H3NativeFit:
        # A pageable build pins nothing in GTT, so its --max-vram stands.
        if pageable or not (reserve_pinned and vulkan_gtt and "--max-vram" in fitted):
            return H3NativeFit(fitted, note = note)
        # A negative --max-vram reserves that much of the free memory sd.cpp reads at startup.
        reserve = pinned(te_on_cpu) - spill + H3_NATIVE_PINNED_MARGIN_BYTES
        value = f"-{reserve / 1024**3:.2f}"
        return H3NativeFit(tuple(h3_native_with_max_vram(fitted, value)), note = note, max_vram = value)

    if ok(te_given):
        return admit(flags, te_given)
    ram = _gib(int(host_ram_bytes)) if host_ram_bytes is not None else "unknown"

    def mapped_ram(te_on_cpu: bool) -> int:
        # CPU-run weights are repacked, so sd.cpp loads them into RAM.
        loaded = (te_bytes if te_on_cpu else 0) + (vae_bytes if vae_on_cpu else 0)
        return loaded + mapped_need + (card_in_ram if shared else spill)

    def mapped_gtt_ok(te_on_cpu: bool) -> bool:
        if not shared or budget is None:
            return gtt_ok(te_on_cpu)
        return card_in_ram <= budget and (te_given or not pinned_used_unknown)

    def from_disk() -> Optional[H3NativeFit]:
        if (
            not mappable
            or not mapped_gtt_ok(te_given)
            or mapped_ram(te_given) > (host_ram_bytes or 0)
        ):
            return None
        note = (
            f"weights read from disk as needed (--mmap): they take {_gib(total)} and {ram} of RAM is available, "
            f"so steps depend on the disk's speed"
        )
        notice = (
            f"MiniMax-H3 GGUF runs here, but slowly: its weights take {_gib(total)} and {ram} of RAM is available, so "
            f"Studio reads them from the disk again while it renders. On a slow disk one video can take very long. "
            f"Closing other applications or a smaller quant helps."
        )
        launch, value = flags, None
        if shared:
            value = f"{card / 1024**3:.2f}"
            launch = tuple(h3_native_with_max_vram(flags, value))
        return H3NativeFit(
            launch if metal or "--mmap" in launch else launch + ("--mmap",),
            note = note,
            notice = notice,
            max_vram = value,
        )

    limit = _gib(int(pinned_free_bytes)) if vulkan_gtt else None
    if (
        pinned_used_unknown
        and budget is not None
        and not te_given
        and host_problem(True) is None
        and pinned(True) <= budget
    ):
        # Fail closed (Auto included) while the encoder stays on the GPU: free GTT is unknowable.
        return H3NativeFit(
            flags,
            refusal = (
                f"MiniMax-H3 GGUF could not read how much of this card's GPU-accessible system memory (GTT) is in "
                f"use, so it cannot check that the {_gib(pinned(False))} it maps here fits the {limit} pool. Set "
                f"Memory mode to Low VRAM, which runs the text encoder on the CPU ({_gib(pinned(True))})."
            ),
        )
    if not te_given and ok(True):
        if not gtt_ok(False):
            note = (
                f"text encoder on the CPU: the Vulkan build keeps GPU-run weights in GPU-mapped system memory "
                f"(GTT), {_gib(pinned(False))} here against {limit} free"
            )
            refusal = (
                f"MiniMax-H3 GGUF cannot run in this memory mode on the Vulkan build: it maps "
                f"{_gib(pinned(False))} of {mapped} into GPU-accessible system memory (GTT), and {limit} of it is "
                f"free. Set Memory mode to Auto or Low VRAM, which runs the text encoder on the CPU "
                f"({_gib(pinned(True))}).{activations}"
            )
        else:
            note = (
                f"text encoder on the CPU: GPU-run weights are held in page-locked system RAM that cannot be "
                f"swapped, {_gib(pinned(False) + overhead)} here against {ram} of RAM available"
            )
            refusal = (
                f"MiniMax-H3 GGUF cannot run in this memory mode: it locks {_gib(pinned(False) + overhead)} of "
                f"{mapped} in system RAM, which cannot be swapped, and {ram} of RAM is available. Set Memory mode "
                f"to Auto or Low VRAM, which runs the text encoder on the CPU ({_gib(pinned(True) + overhead)} "
                f"locked)."
            )
        if mode == "auto":
            return admit(flags + ("--clip-on-cpu",), True, note)
        return from_disk() or H3NativeFit(flags, refusal = refusal)
    mapped_fit = from_disk()
    if mapped_fit is not None:
        return mapped_fit
    q2_dit, q2_te = H3_NATIVE_Q2_PAIR_BYTES
    q2_pinned = mapped_for(q2_dit, True)
    gpu_copy = pinned(True) if pageable else spill
    q2_total = (q2_pinned if pageable else spill) + q2_dit + q2_te + vae_bytes + overhead
    problem = host_problem(True)
    from_disk_hint = (
        " Or set Memory mode to Auto, which reads the weights from disk as needed."
        if te_given
        and not te_forced
        and mappable
        and mapped_gtt_ok(False)
        and mapped_need + (card_in_ram if shared else spill) <= (host_ram_bytes or 0)
        else ""
    )
    if metal and mappable and not from_disk_hint:
        need = mapped_need + (te_bytes if te_forced else 0)
        return H3NativeFit(
            flags,
            refusal = (
                f"MiniMax-H3 GGUF needs about {_gib(need)} of free memory on a Mac even when it reads its "
                f"weights from disk, and {ram} is available. Close other applications and try again."
            ),
        )
    if shared and not from_disk_hint and mapped_gtt_ok(te_given):
        return H3NativeFit(
            flags,
            refusal = (
                f"MiniMax-H3 GGUF needs about {_gib(mapped_ram(te_given))} of free RAM on a GPU that shares it, even "
                f"when it reads its weights from disk, and {ram} is available. Close other applications and try again."
            ),
        )
    if problem == "total":
        smaller = (
            f" The UD-Q2_K_XL denoiser (with its Q2_K_M encoder) needs about {_gib(q2_total)}; Auto never picks it, as its"
            f" output is visibly worse, so to run it here choose UD-Q2_K_XL in the model's quant list."
            if not references and q2_total < total + gpu_copy + overhead
            else ""
        )
        return H3NativeFit(
            flags,
            refusal = (
                f"MiniMax-H3 GGUF keeps its denoiser, text encoder and VAEs in system RAM while it renders: about "
                f"{_gib(total + gpu_copy + overhead)} for this quant, and {ram} of RAM plus {_gib(swap)} of swap is "
                f"available. Close other applications or load a smaller quant.{from_disk_hint}{smaller}{activations}"
            ),
        )
    if problem == "pinned":
        smaller = (
            f" The UD-Q2_K_XL denoiser locks about {_gib(q2_pinned + overhead)} with Memory mode Low VRAM."
            if not references and q2_pinned < pinned(True)
            else ""
        )
        return H3NativeFit(
            flags,
            refusal = (
                f"MiniMax-H3 GGUF locks the {mapped} of its GPU-run parts in system RAM, which cannot be swapped: "
                f"about {_gib(pinned(True) + overhead)} even with the text encoder on the CPU, and {ram} of RAM "
                f"is available. Close other applications or load a smaller quant.{from_disk_hint}{smaller}{activations}"
            ),
        )
    smaller = (
        f" The UD-Q2_K_XL denoiser needs about {_gib(q2_pinned)} with Memory mode Low VRAM."
        if not references and budget is not None and q2_pinned <= budget
        else ""
    )
    return H3NativeFit(
        flags,
        refusal = (
            f"MiniMax-H3 GGUF does not fit this system on the Vulkan build: even with the text encoder on the CPU it "
            f"maps {_gib(pinned(True))} of {mapped} into GPU-accessible system memory (GTT), and {limit} of it is free "
            f"(the pool is half of system RAM by default; raise it with the ttm.pages_limit kernel parameter).{smaller}"
            f"{activations}"
        ),
    )


@dataclass(frozen = True)
class H3NativeFitInputs:
    base_flags: tuple[str, ...]  # the committed offload flags BEFORE the device pin
    accelerator: Optional[str]
    check_gtt: bool
    gtt_pci_slot: Optional[str]
    dit_bytes: int
    te_bytes: int
    vae_bytes: int
    device_name: Optional[str]
    # ggml-vulkan's "uma: 1": device memory and the pinned weights come from one pool.
    uma: bool = False
    pageable_offload: bool = False
    mappable: bool = False
    plain_attn_bytes: int = 0
    references: bool = False
    split: Any = field(default = None, compare = False, hash = False)


def h3_native_host_budgets() -> "tuple[Optional[int], int]":
    """(None, 0) means RAM is unreadable."""
    try:
        ram = h3_native_host_available_bytes()
    except Exception:  # noqa: BLE001 - an unreadable reading skips the host check
        return None, 0
    from utils.host_memory import cgroup_swap_allowance_bytes, cgroup_v1_memsw_headroom_bytes

    try:
        combined = cgroup_v1_memsw_headroom_bytes()
    except Exception:  # noqa: BLE001
        combined = None
    if combined is not None:
        ram = min(ram, combined)
    try:
        import psutil
        free_swap = int(psutil.swap_memory().free)
    except Exception:  # noqa: BLE001 - no swap reading: count none, keep the RAM check
        free_swap = 0
    try:
        swap = cgroup_swap_allowance_bytes(free_swap, ram_budget = ram)
    except Exception:  # noqa: BLE001
        swap = 0
    return ram, swap


def h3_native_live_fit(
    inputs: H3NativeFitInputs,
    memory_mode: Optional[str],
    compute_bytes: Optional[int] = None,
) -> H3NativeFit:
    """compute_bytes None leaves activations out."""
    if compute_bytes:
        compute_bytes += inputs.plain_attn_bytes
    ram, swap = h3_native_host_budgets()
    gtt_free, gtt_known = (
        amdgpu_gtt_reading(inputs.gtt_pci_slot) if inputs.check_gtt else (None, True)
    )
    if inputs.check_gtt and gtt_free is None and inputs.gtt_pci_slot:
        gtt_free, gtt_known = amdgpu_gtt_reading(None)
    spill = 0
    if inputs.check_gtt and inputs.uma and compute_bytes:
        # Compute buffer beyond the carve-out comes from GTT; an unreadable or ambiguous carve-out counts as empty.
        vram_free = amdgpu_vram_free_bytes(inputs.gtt_pci_slot) or 0
        spill = max(int(compute_bytes) - vram_free, 0)
    elif inputs.check_gtt and inputs.pageable_offload and compute_bytes:
        # Discrete card: GTT holds only what free VRAM cannot; unreadable VRAM charges none.
        vram_free = amdgpu_vram_free_bytes(inputs.gtt_pci_slot)
        if vram_free is not None:
            spill = max(int(compute_bytes) - int(vram_free), 0)
    return h3_native_memory_fit(
        inputs.base_flags,
        accelerator = inputs.accelerator,
        memory_mode = memory_mode,
        dit_bytes = inputs.dit_bytes,
        te_bytes = inputs.te_bytes,
        vae_bytes = inputs.vae_bytes,
        pinned_free_bytes = gtt_free,
        pinned_used_unknown = not gtt_known,
        host_ram_bytes = ram,
        host_swap_bytes = swap,
        device_spill_bytes = spill,
        compute_bytes = int(compute_bytes or 0),
        reserve_pinned = inputs.check_gtt and inputs.uma,
        pageable_offload = inputs.check_gtt and inputs.pageable_offload,
        mappable = inputs.mappable,
        references = inputs.references,
    )


def _h3_ram_with_mapped_credit() -> Optional[int]:
    from utils import host_memory

    try:
        mib = host_memory.usable_mib(
            host_memory.system_available_mib(), host_memory.credited_cgroup_headroom_mib()
        )
        memsw = host_memory.cgroup_v1_memsw_headroom_bytes(credit_mapped = True)
    except Exception:  # noqa: BLE001 - the uncredited reading stands
        return None
    if mib is None:
        return None
    return (int(mib) << 20) if memsw is None else min(int(mib) << 20, memsw)


def h3_native_render_overhead_refusal(from_disk: bool = False) -> Optional[str]:
    if not h3_native_fit_check_enabled():
        return None
    ram, _swap = h3_native_host_budgets()
    if from_disk and ram is not None:
        ram = max(ram, _h3_ram_with_mapped_credit() or 0)
    if ram is None or ram >= H3_NATIVE_HOST_OVERHEAD_BYTES:
        return None
    return (
        f"A MiniMax-H3 render needs about {_gib(H3_NATIVE_HOST_OVERHEAD_BYTES)} of free system RAM for its frames, "
        f"audio and CPU buffers, and {_gib(ram)} is available. Close other applications and try again."
    )


H3_NATIVE_RENDER_RUNNING_HINT = " A render on the model being replaced is still running and holds that memory; try again after it finishes."


def h3_native_hub_files(transformer_filename: str) -> tuple[tuple[str, str], ...]:
    validate_h3_transformer_filename(transformer_filename)
    return (
        (H3_GGUF_REPO, transformer_filename),
        (H3_GGUF_REPO, h3_text_encoder_filename(transformer_filename)),
        (h3_component_source(H3_VIDEO_VAE), H3_VIDEO_VAE),
        (h3_component_source(H3_AUDIO_VAE), H3_AUDIO_VAE),
    )


@dataclass(frozen = True)
class MiniMaxH3NativeRuntime:
    engine: Any
    files: Any
    offload_flags: tuple[str, ...]
    # An install can replace the binary in place; None means it cannot be vouched for.
    binary_identity: Optional[tuple[int, int]] = None
    # Re-resolving the card at failure time can read None.
    selected_card: Optional[str] = None
    env: tuple[tuple[str, str], ...] = ()
    cudnn: Any = None
    server_slot: Any = None
    offloaded_flags: Optional[tuple[str, ...]] = None
    offload_refusal: Optional[str] = None
    fit_inputs: Any = None
    # Free VRAM now (bytes or {device: bytes}), read per launch for the explicit --max-vram budget.
    vram_free_probe: Optional[Callable[[], Any]] = None
    vram_reserve_probe: Optional[Callable[[], Optional[int]]] = None
    multi_gpu: Optional[dict] = field(default = None, compare = False, hash = False)
    sage_refused: bool = field(default = False, compare = False, hash = False)


H3_NATIVE_SERVER_ENV = "UNSLOTH_H3_NATIVE_SERVER"
H3_NATIVE_SERVER_IDLE_ENV = "UNSLOTH_H3_NATIVE_SERVER_IDLE_S"
H3_NATIVE_SERVER_IDLE_DEFAULT_S = 180.0
# VRAM and RAM an idle server must leave free; must match _PIN_RESERVE_*.
H3_NATIVE_SERVER_RESERVE_MIN_BYTES = 4 << 30
H3_NATIVE_SERVER_RESERVE_FRACTION = 0.15


def h3_native_server_enabled() -> bool:
    value = os.environ.get(H3_NATIVE_SERVER_ENV, "").strip().lower()
    return value not in ("0", "false", "no", "off")


def h3_native_server_idle_s(env: Optional[dict] = None) -> float:
    environ = env if env is not None else os.environ
    raw = str(environ.get(H3_NATIVE_SERVER_IDLE_ENV, "") or "").strip()
    if not raw:
        return H3_NATIVE_SERVER_IDLE_DEFAULT_S
    try:
        value = float(raw)
    except ValueError:
        return H3_NATIVE_SERVER_IDLE_DEFAULT_S
    if value != value or value < 0:
        return H3_NATIVE_SERVER_IDLE_DEFAULT_S
    return value


def h3_native_server_reserve_bytes(total_bytes: Optional[int]) -> int:
    total = int(total_bytes or 0)
    return max(H3_NATIVE_SERVER_RESERVE_MIN_BYTES, int(total * H3_NATIVE_SERVER_RESERVE_FRACTION))


def h3_native_server_pressure(
    *,
    vram_free: Optional[int],
    vram_total: Optional[int],
    host_available: Optional[int],
    host_total: Optional[int],
) -> Optional[str]:
    """An unknown VRAM or RAM reading never counts against keeping the server."""
    if vram_free is not None and vram_total:
        floor = h3_native_server_reserve_bytes(vram_total)
        if int(vram_free) < floor:
            return f"free VRAM {int(vram_free) >> 20} MiB below the {floor >> 20} MiB reserve"
    if host_available is not None and host_total:
        floor = h3_native_server_reserve_bytes(host_total)
        if int(host_available) < floor:
            return f"available host RAM {int(host_available) >> 20} MiB below the {floor >> 20} MiB reserve"
    return None


def h3_sibling_server_binary(cli_binary: Optional[str]) -> Optional[str]:
    """Not find_sd_server_binary: that may pick an unvetted sd-server from SD_SERVER_PATH or PATH."""
    if not cli_binary:
        return None
    cli = Path(cli_binary)
    suffix = ".exe" if cli.suffix.lower() == ".exe" else ""
    candidate = cli.with_name("sd-server" + suffix)
    return str(candidate) if candidate.is_file() else None


_LIVE_SLOTS: "weakref.WeakSet[H3NativeServerSlot]" = weakref.WeakSet()


def release_h3_native_servers(reason: str) -> int:
    """Never raises; a busy server stops after its render."""
    count = 0
    for slot in list(_LIVE_SLOTS):
        try:
            if slot.release(reason):
                count += 1
        except Exception:  # noqa: BLE001 -- a release must never break the caller that needs the memory
            continue
    return count


class H3NativeServerSlot:
    """Registered as a managed-tree holder while alive, so installs stand down."""

    def __init__(
        self,
        server_binary: str,
        files: Any,
        offload_flags: "tuple[str, ...] | list[str]" = (),
        *,
        pressure_probe: Optional[Callable[[], Optional[str]]] = None,
        extra_args: "tuple[str, ...]" = (),
    ) -> None:
        self.server_binary = server_binary
        self.files = files
        self.offload_flags = tuple(offload_flags)
        self.pressure_probe = pressure_probe
        self.extra_args = tuple(extra_args)
        self.disabled_reason: Optional[str] = None
        self.last_release_reason: Optional[str] = None
        self._server: Any = None
        self._stopping: Any = None
        self._signature: Optional[tuple] = None
        self.launched_flags: Optional[tuple[str, ...]] = None
        self.attempted_flags: Optional[tuple[str, ...]] = None
        self.render_flags: Optional[tuple[str, ...]] = None
        self.limit_to_room = True
        self._lock = threading.RLock()
        self._busy = 0
        self._release_pending: Optional[str] = None
        self._timer: Any = None
        # Bumped on every arm / cancel so a timer firing as it is cancelled sees it is stale.
        self._timer_token = 0
        _LIVE_SLOTS.add(self)

    def is_alive(self) -> bool:
        # A server mid-stop still runs out of the managed tree.
        return any(s is not None and s.is_alive() for s in (self._server, self._stopping))

    @property
    def signature(self) -> Optional[tuple]:
        return self._signature

    def _signature_for(self, flags: "tuple[str, ...]", env: "tuple[tuple[str, str], ...]") -> tuple:
        files = self.files
        file_key = tuple(
            getattr(files, name, None)
            for name in ("diffusion_model", "llm", "vae", "audio_vae", "llm_vision")
        )
        return (self.server_binary, file_key, tuple(flags), tuple(sorted(env)))

    def alive_signature(self) -> Optional[tuple]:
        with self._lock:
            return self._signature if self.is_alive() else None

    def get(
        self,
        flags: "Optional[tuple[str, ...] | list[str]]" = None,
        env: "Optional[dict[str, str] | tuple[tuple[str, str], ...]]" = None,
        *,
        cancel_event: Any = None,
        pre_spawn: "Optional[Callable[[], Any]]" = None,
        launch_transform: "Optional[Callable[[tuple[str, ...]], Any]]" = None,
    ) -> Any:
        """pre_spawn runs only before a start; it returns the flags or raises to refuse."""
        from .sd_cpp_backend import register_tree_holder, unregister_tree_holder
        from .sd_cpp_engine import SdCppCancelled, is_managed_binary
        from .sd_cpp_server import SdCppServer

        flag_tuple = tuple(self.offload_flags if flags is None else flags)
        env_pairs = tuple((env or {}).items()) if isinstance(env, dict) else tuple(env or ())
        wanted = self._signature_for(flag_tuple, env_pairs)
        with self._lock:
            self._cancel_timer_locked()
            if self._server is not None and self._server.is_alive() and self._signature == wanted:
                return self._server
            if self._server is not None:
                self._stop_locked(
                    "signature changed" if self._server.is_alive() else "server exited"
                )
            if cancel_event is not None and cancel_event.is_set():
                raise SdCppCancelled("sd-server start was cancelled before launch.")
            if pre_spawn is not None:
                flag_tuple = tuple(pre_spawn())
                wanted = self._signature_for(flag_tuple, env_pairs)
            launch_tuple = (
                tuple(launch_transform(flag_tuple)) if launch_transform is not None else flag_tuple
            )
            self.attempted_flags = launch_tuple
            server = SdCppServer(self.server_binary)
            server.limit_to_room = self.limit_to_room
            managed = is_managed_binary(self.server_binary)
            self._server = server
            self._signature = wanted
            if managed:
                register_tree_holder(self)
            started = threading.Event()
            if cancel_event is not None:

                def abort_on_cancel() -> None:
                    # stop() sets the abort before taking the lifecycle lock, so start() leaves its readiness wait.
                    while not started.is_set():
                        if cancel_event.wait(0.2):
                            if not started.is_set():
                                server.stop()
                            return

                threading.Thread(
                    target = abort_on_cancel, daemon = True, name = "h3-sd-server-start-cancel"
                ).start()
            try:
                from .sd_cpp_backend import _explicit_threads
                server.start(
                    self.files,
                    offload = list(launch_tuple),
                    threads = _explicit_threads(),
                    env = dict(env_pairs) or None,
                    # sd-cli uses this RNG too, so seeds match.
                    extra_args = ["--rng", "cpu", *self.extra_args],
                )
            except BaseException:
                started.set()
                self._server = None
                self._signature = None
                self._stopping = server
                try:
                    server.stop()
                finally:
                    self._stopping = None
                    unregister_tree_holder(self)
                raise
            started.set()
            self.launched_flags = launch_tuple
            if cancel_event is not None and cancel_event.is_set() and not server.is_alive():
                self._stop_locked("cancelled")
                raise SdCppCancelled("sd-server start was cancelled.")
            return server

    def begin_render(self) -> None:
        with self._lock:
            self._busy += 1
            self._cancel_timer_locked()

    def end_render(self) -> Optional[str]:
        with self._lock:
            self._busy = max(0, self._busy - 1)
            if self._busy:
                return None
            if self._server is None:
                self._release_pending = None  # A stale release would refuse the next retry.
                return None
            reason = self._release_pending
        if reason is None and self.pressure_probe is not None:
            _torchless_cards.forget()
            try:
                reason = self.pressure_probe()
            except Exception:  # noqa: BLE001 -- an unreadable probe keeps the idle timeout as the bound
                reason = None
            if reason:
                reason = f"memory pressure: {reason}"
        idle_s = h3_native_server_idle_s()
        if reason is None and idle_s <= 0:
            reason = "idle timeout 0"
        with self._lock:
            if self._busy or self._server is None:
                return None
            if reason is not None:
                self._stop_locked(reason)
                return reason
            self._arm_timer_locked(idle_s)
        return None

    def release(self, reason: str) -> bool:
        """Never waits on a server start: the caller may hold the GPU arbiter."""
        if not self._lock.acquire(timeout = 0.5):
            self._release_pending = reason
            return True
        try:
            # Busy first: between restart_for_retry's stop and the respawn the render still owns the slot.
            if self._busy:
                self._release_pending = reason
                return True
            if self._server is None:
                return False
            self._stop_locked(reason)
            return True
        finally:
            self._lock.release()

    @property
    def release_pending(self) -> Optional[str]:
        return self._release_pending

    def restart_for_retry(self, reason: str) -> bool:
        """One lock hold, so a racing release is not cleared."""
        with self._lock:
            if self._release_pending is not None:
                return False
            self._stop_locked(reason)
            return True

    def lift_room_limit(self, error: str) -> bool:
        from .sd_cpp_args import is_vram_refusal_text

        if not getattr(self._server, "room_cap", None) or not is_vram_refusal_text(error):
            return False
        self.limit_to_room = False
        return self.restart_for_retry("the clip does not fit beside other programs")

    def stop(self, reason: str = "stopped") -> None:
        with self._lock:
            self._stop_locked(reason)

    def disable(self, reason: str) -> None:
        self.disabled_reason = reason
        self.stop(reason)

    def _stop_locked(self, reason: str) -> None:
        from .sd_cpp_backend import unregister_tree_holder

        self._cancel_timer_locked()
        server, self._server = self._server, None
        self._signature = None
        self._release_pending = None
        if server is None:
            return
        self._stopping = server
        self.last_release_reason = reason
        try:
            import logging
            logging.getLogger(__name__).info("native video sd-server stopped: %s", reason)
        except Exception:  # noqa: BLE001
            pass
        try:
            server.stop()
        finally:
            self._stopping = None
            _torchless_cards.forget()
            unregister_tree_holder(self)

    def _cancel_timer_locked(self) -> None:
        self._timer_token += 1
        timer, self._timer = self._timer, None
        if timer is not None:
            timer.cancel()

    def _arm_timer_locked(self, idle_s: float) -> None:
        self._cancel_timer_locked()
        token = self._timer_token
        ref = weakref.ref(self)

        def fire() -> None:
            slot = ref()
            if slot is not None:
                slot._on_idle(token)

        timer = threading.Timer(idle_s, fire)
        timer.daemon = True
        timer.name = "h3-sd-server-idle"
        self._timer = timer
        timer.start()

    def _on_idle(self, token: int) -> None:
        with self._lock:
            if token != self._timer_token or self._busy:
                return
            self._timer = None
            self._stop_locked("idle timeout")


def transcode_video_to_mp4(
    source: Path,
    *,
    fps: int,
    h3: bool = False,
    bt709: bool = False,
) -> bytes:
    import av

    tmp = tempfile.NamedTemporaryFile(suffix = ".mp4", delete = False)
    tmp.close()
    target = Path(tmp.name)
    try:
        with (
            av.open(str(source)) as src,
            freed_encoders(av.open(str(target), mode = "w", format = "mp4")) as dst,
        ):
            source_video = src.streams.video[0]
            from .video_encode import add_x264_stream, reference_x264_frame, x264_reformatter

            reference = bt709 or (
                h3
                and source_video.codec_context.name == "rawvideo"
                and source_video.codec_context.pix_fmt == "bgr24"
                and os.environ.get("UNSLOTH_H3_NATIVE_REFERENCE_COLOR", "1") != "0"
            )
            reformatter = x264_reformatter(av, reference = reference)
            rgb = x264_reformatter(av, reference = reference)

            output_video = add_x264_stream(
                dst,
                fps,
                int(source_video.codec_context.width),
                int(source_video.codec_context.height),
                reference_color = reference,
            )

            source_audio = src.streams.audio[0] if src.streams.audio else None
            output_audio = None
            audio_resampler = None
            if source_audio is not None:
                sample_rate = int(source_audio.codec_context.sample_rate or 32000)
                output_audio = dst.add_stream("aac", rate = sample_rate)
                output_audio.layout = "stereo"
                audio_resampler = AudioResampler(
                    av, format = "fltp", layout = "stereo", rate = sample_rate
                )

            selected = (source_video,) if source_audio is None else (source_video, source_audio)
            for packet in src.demux(*selected):
                for frame in packet.decode():
                    if packet.stream.type == "video":
                        if reference:
                            # Direct BGR to YUV uses different swscale rounding than the RGB save path.
                            frame = reference_x264_frame(
                                rgb.reformat(frame, format = "rgb24"), reformatter
                            )
                        elif frame.format.name.startswith("yuvj"):
                            # MJPG yuvj is full range; RGB avoids a limited-range stretch.
                            pts, time_base = frame.pts, frame.time_base
                            frame = av.VideoFrame.from_ndarray(
                                frame.to_ndarray(format = "rgb24"), format = "rgb24"
                            )
                            frame.pts, frame.time_base = pts, time_base
                        for encoded in output_video.encode(_unforced_picture_type(frame)):
                            dst.mux(encoded)
                    elif output_audio is not None and audio_resampler is not None:
                        if frame.format.name in ("flt", "fltp", "dbl", "dblp"):
                            frame = _finite_audio_frame(frame)
                        for resampled in audio_resampler.resample(frame):
                            for encoded in output_audio.encode(resampled):
                                dst.mux(encoded)

            if output_audio is not None and audio_resampler is not None:
                for resampled in audio_resampler.resample(None):
                    for encoded in output_audio.encode(resampled):
                        dst.mux(encoded)
            for encoded in output_video.encode():
                dst.mux(encoded)
            if output_audio is not None:
                for encoded in output_audio.encode():
                    dst.mux(encoded)
        return target.read_bytes()
    finally:
        target.unlink(missing_ok = True)


def _unforced_picture_type(frame: Any) -> Any:
    """MJPG and raw frames are marked I, which would force libx264 to all I-frames."""
    try:
        from av.video.frame import PictureType
        frame.pict_type = PictureType.NONE
    except Exception:  # noqa: BLE001 - older PyAV takes the name
        try:
            frame.pict_type = "NONE"
        except Exception:  # noqa: BLE001 - leave the frame as decoded
            pass
    return frame


def _finite_audio_frame(frame: Any) -> Any:
    import av
    import numpy as np

    samples = frame.to_ndarray()
    if np.isfinite(samples).all() and np.abs(samples).max(initial = 0.0) <= 1.0:
        return frame
    fixed = av.AudioFrame.from_ndarray(
        np.clip(np.nan_to_num(samples, nan = 0.0), -1.0, 1.0).astype(samples.dtype),
        format = frame.format.name,
        layout = frame.layout.name,
    )
    fixed.sample_rate, fixed.pts, fixed.time_base = frame.sample_rate, frame.pts, frame.time_base
    return fixed


def _shown_vp8_key_frames(container: Any, stream: Any) -> Optional[int]:
    if getattr(stream.codec_context, "name", None) != "vp8":
        return None
    count = 0
    try:
        for packet in container.demux(stream):
            size = int(packet.size)
            if size == 0:
                continue
            head = bytes(memoryview(packet)[:10])
            if len(head) < 10:
                return None
            tag = head[0] | (head[1] << 8) | (head[2] << 16)
            # RFC 6386 9.1: bit 0 = 0 key frame, bit 4 show_frame, bits 5-23 first partition size
            if (
                tag & 0x1
                or not tag & 0x10
                or head[3:6] != b"\x9d\x01\x2a"
                or (tag >> 5) > size - 10
            ):
                return None
            count += 1
    except Exception:  # noqa: BLE001
        return None
    return count or None


def inspect_video(path: Path) -> tuple[int, int, int, bool]:
    """Return width, height, decoded frame count, and audio presence."""
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        width = int(stream.codec_context.width)
        height = int(stream.codec_context.height)
        frames = int(stream.frames or 0)
        has_audio = bool(container.streams.audio)
        counted = _shown_vp8_key_frames(container, stream) if frames <= 0 else frames
    if counted is None:
        with av.open(str(path)) as container:
            counted = sum(1 for _ in container.decode(video = 0))
    return width, height, counted, has_audio


def _full_scale_constant(samples: Any) -> Optional[float]:
    import numpy as np

    if samples.size == 0:
        return None
    if np.issubdtype(samples.dtype, np.floating) and not np.isfinite(samples).any():
        return float("inf")
    lo, hi = samples.min(), samples.max()
    if lo != hi:
        return None
    level = float(lo)
    if np.issubdtype(samples.dtype, np.integer):
        level /= float(np.iinfo(samples.dtype).max)
    return level if abs(level) >= 0.999 else None


def h3_native_clip_is_nan_render(path: Path) -> bool:
    """Checks audio too: frames alone would false-flag lossy near-black clips."""
    import av

    with av.open(str(path)) as container:
        if not container.streams.audio:
            return False
        level = None
        for frame in container.decode(audio = 0):
            value = _full_scale_constant(frame.to_ndarray())
            if value is None or (level is not None and value != level):
                return False
            level = value
        if level is None:
            return False
    seen = False
    with av.open(str(path)) as container:
        if not container.streams.video:
            return False
        for frame in container.decode(video = 0):
            pixels = frame.to_ndarray(format = "rgb24")
            if pixels.size == 0:
                return False
            lo, hi = int(pixels.min()), int(pixels.max())
            # Near-black decodes to 1-2; a white JPEG can decode to 253-255.
            if not (hi == 0 or lo >= 250):
                return False
            seen = True
    return seen
