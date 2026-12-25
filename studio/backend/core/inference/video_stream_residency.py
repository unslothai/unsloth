# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Keeps top group and block prefix of a Wan, HunyuanVideo-1.5, LTX-2 or LTX-2.5 denoiser resident, re-fitted per
request; need estimate stays the lower bound; kill switches UNSLOTH_VIDEO_DIT_RESIDENT=0,
UNSLOTH_VIDEO_DIT_RESIDENT_BLOCKS=0 (top group only), UNSLOTH_VIDEO_DIT_RESIDENT_MEASURED=0
(estimate only), UNSLOTH_VIDEO_DIT_RESIDENT_WARM_ONLY=0 (stored peaks widen a process's first render too),
UNSLOTH_VIDEO_DIT_RESIDENT_OOM_RETRY=0 (an out-of-memory render with groups resident fails as is),
UNSLOTH_VIDEO_DIT_DECODE_LEND=0 (the denoise keeps only what also fits beside the VAE decode),
UNSLOTH_VIDEO_DIT_RESIDENT_CARD_CAP=0 (Windows / WSL2: no allocator cap at the card). Low VRAM stays
streamed unless UNSLOTH_DIFFUSION_LOW_VRAM_PROMOTE=1."""

from __future__ import annotations

import os
import sys
from typing import Any, Optional

VIDEO_DIT_RESIDENT_ENV = "UNSLOTH_VIDEO_DIT_RESIDENT"
VIDEO_DIT_RESIDENT_BLOCKS_ENV = "UNSLOTH_VIDEO_DIT_RESIDENT_BLOCKS"
VIDEO_DIT_RESIDENT_MEASURED_ENV = "UNSLOTH_VIDEO_DIT_RESIDENT_MEASURED"
VIDEO_DIT_RESIDENT_WARM_ONLY_ENV = "UNSLOTH_VIDEO_DIT_RESIDENT_WARM_ONLY"
VIDEO_DIT_RESIDENT_OOM_RETRY_ENV = "UNSLOTH_VIDEO_DIT_RESIDENT_OOM_RETRY"
VIDEO_DIT_DECODE_LEND_ENV = "UNSLOTH_VIDEO_DIT_DECODE_LEND"
VIDEO_DIT_RESIDENT_CARD_CAP_ENV = "UNSLOTH_VIDEO_DIT_RESIDENT_CARD_CAP"
# Left free of this process's cap: CUDA context growth and the encoder worker's allocator slack.
CARD_CAP_HEADROOM_MIB = 1024
VIDEO_OOM_LEAN_RETRY_ENV = "UNSLOTH_VIDEO_OOM_LEAN_RETRY"
_DENOISER_ATTRS = ("transformer", "transformer_2", "unconditional_transformer")
# "1": keep denoiser groups resident beside a live CFG-parallel replica too (measured slower: 2x RTX 4060 Ti 16 GB,
# Wan2.2-TI2V-5B 1280x704x41, 2.69 s/step all streamed vs 2.90 with 9 groups and 3.95 with all 31 resident)
VIDEO_DIT_RESIDENT_BESIDE_REPLICA_ENV = "UNSLOTH_VIDEO_DIT_RESIDENT_BESIDE_REPLICA"
RESIDENT_POLICIES = ("group", "streaming")
# Single-DiT families measured under the fit (MiniMax-H3 has its own controller, video_minimax_h3_residency).
RESIDENT_FAMILY_PREFIXES = ("wan", "hunyuanvideo-1.5")
# Exact names: "ltx-2" covers LTX-2.0 to 2.3; LTX-2.5 lends blocks to its encoder worker (video_ltx25).
RESIDENT_FAMILIES = ("ltx-2", "ltx-2.5")
# A measured peak is scaled by this and a fixed slack is kept on top (allocator fragmentation, cuDNN workspaces).
MEASURED_PEAK_MARGIN = 1.15
MEASURED_SLACK_MIB = 1024

_COUNTS: dict[str, int] = {
    "fits": 0,
    "measured_fits": 0,
    "recorded": 0,
    "promoted_mib": 0,
    "released_mib": 0,
    "resident_mib": 0,
    "groups": 0,
    "cold_skips": 0,
    "oom_retries": 0,
    "lean_retries": 0,
    "lends": 0,
    "lent_mib": 0,
    "decode_returns": 0,
    "returned_mib": 0,
}


def counts() -> dict[str, int]:
    return dict(_COUNTS)


def _off(name: str) -> bool:
    return (os.environ.get(name) or "").strip().lower() in ("0", "off", "false", "no")


def residency_enabled() -> bool:
    return not _off(VIDEO_DIT_RESIDENT_ENV)


def blocks_enabled() -> bool:
    return not _off(VIDEO_DIT_RESIDENT_BLOCKS_ENV)


def measured_enabled() -> bool:
    return not _off(VIDEO_DIT_RESIDENT_MEASURED_ENV)


def warm_only_enabled() -> bool:
    return not _off(VIDEO_DIT_RESIDENT_WARM_ONLY_ENV)


def oom_retry_enabled() -> bool:
    return not _off(VIDEO_DIT_RESIDENT_OOM_RETRY_ENV)


def lean_retry_enabled() -> bool:
    return not _off(VIDEO_OOM_LEAN_RETRY_ENV)


# Wan family only (measured on Wan2.2-TI2V-5B); other streamed families keep their own out-of-memory handling.
LEAN_RETRY_FAMILY_PREFIXES = ("wan",)


def lean_retry_applies(family_name: Optional[str]) -> bool:
    return lean_retry_enabled() and str(family_name or "").startswith(LEAN_RETRY_FAMILY_PREFIXES)


def decode_lend_enabled() -> bool:
    # the lend is sized from a measured denoise peak, so estimate-only operation (measured off) never lends
    return not _off(VIDEO_DIT_DECODE_LEND_ENV) and measured_enabled()


def applies(
    family_name: Optional[str],
    *,
    is_moe: bool,
    offload_policy: Optional[str],
    device: Any,
    modular: bool = False,
    memory_mode: Optional[str] = None,
) -> bool:
    from .diffusion_memory import keeps_denoiser_streamed
    from .host_pinning import rocm_is_integrated
    return (
        residency_enabled()
        and not keeps_denoiser_streamed(memory_mode)
        and not modular
        and not is_moe
        and (
            str(family_name or "").startswith(RESIDENT_FAMILY_PREFIXES)
            or str(family_name or "") in RESIDENT_FAMILIES
        )
        and offload_policy in RESIDENT_POLICIES
        and str(device or "").startswith("cuda")
        # its GPU copy and the one kept in RAM would be the same memory twice
        and not rocm_is_integrated(device)
    )


def resident_bytes(module: Any) -> int:
    from .diffusion_memory import _offload_groups

    total = 0
    for group in _offload_groups(module) or ():
        if getattr(group, "_unsloth_resident", False):
            total += int(getattr(group, "_unsloth_resident_bytes", 0) or 0)
    return total


def resident_mib(module: Any) -> int:
    return resident_bytes(module) >> 20


def _top_group_mib(module: Any) -> int:
    from .diffusion_memory import _offload_groups, _storage_nbytes
    for group in _offload_groups(module) or ():
        if getattr(group, "offload_leader", None) is module:
            seen: set = set()
            total = 0
            for t in (
                [p for m in group.modules for p in m.parameters()]
                + [b for m in group.modules for b in m.buffers()]
                + list(group.parameters or [])
                + list(group.buffers or [])
            ):
                if id(t) not in seen:
                    seen.add(id(t))
                    total += sum(_storage_nbytes(t))
            return -(-total // (1 << 20))
    return 0


def room_mib(
    *,
    free_mib: int,
    unused_cache_mib: int,
    resident_mib_now: int,
    floor_mib: int,
    width: int,
    height: int,
    frames: int,
) -> int:
    from .diffusion_memory import DEFAULT_BASE_OVERHEAD_MIB, estimate_video_runtime_mib

    available = int(free_mib) + max(0, int(unused_cache_mib)) + max(0, int(resident_mib_now))
    need = (
        int(floor_mib)
        + DEFAULT_BASE_OVERHEAD_MIB
        + estimate_video_runtime_mib(width = width, height = height, num_frames = frames)
    )
    return max(0, available - need)


def oversubscribing_host() -> bool:
    """Windows and WSL2: the driver backs an over-full card with shared system memory instead of failing an
    allocation, so the caching allocator never flushes its cache and a render spills (minutes per clip)."""
    if sys.platform == "win32":
        return True
    if not sys.platform.startswith("linux"):
        return False
    if os.environ.get("WSL_DISTRO_NAME") or os.environ.get("WSL_INTEROP"):
        return True
    try:
        return "microsoft" in os.uname().release.lower()
    except Exception:  # noqa: BLE001
        return False


# device index -> the cap (MiB) this module set; release_card_cap lifts them
_CAPS: dict = {}


def card_cap_mib(*, free_mib: int, reserved_mib: int, total_mib: int) -> int:
    """This process's share of the card: what it holds plus what is free, less a headroom; never below what it
    already holds (a cap under the reservation would fail allocations the render already made room for)."""
    share = min(int(total_mib), int(free_mib) + int(reserved_mib))
    return max(int(reserved_mib), share - CARD_CAP_HEADROOM_MIB)


def _cap_to_card(
    torch: Any,
    dev: Any,
    free: int,
    total: int,
    logger: Any = None,
) -> Optional[int]:
    """Cap the caching allocator at this process's share of the card on an oversubscribing host, so a full cache is
    flushed and the allocation retried (native Linux out-of-memory handling) instead of spilling to system memory.
    Returns the cap in MiB, or None when not applied."""
    if _off(VIDEO_DIT_RESIDENT_CARD_CAP_ENV) or not oversubscribing_host():
        return None
    try:
        from .rocm_bf16 import is_rocm_torch

        if is_rocm_torch(torch):
            return None
        index = dev.index if dev.index is not None else torch.cuda.current_device()
        cap = card_cap_mib(
            free_mib = int(free) >> 20,
            reserved_mib = int(torch.cuda.memory_reserved(dev)) >> 20,
            total_mib = int(total) >> 20,
        )
        torch.cuda.set_per_process_memory_fraction(min(1.0, (cap << 20) / int(total)), index)
        if logger is not None and _CAPS.get(index) is None:
            logger.info(
                "video.dit_resident: allocator capped at %d MiB of the %d MiB card (shared-memory spill host)",
                cap,
                int(total) >> 20,
            )
        _CAPS[index] = cap
        return cap
    except Exception:  # noqa: BLE001 -- uncapped, as before
        return None


def release_card_cap() -> None:
    """Lift the caps ``_cap_to_card`` set (unload / rollback). Never raises. torch < 2.10 cannot unset a fraction:
    1.0 leaves the allocator capped at the card's total."""
    if not _CAPS:
        return
    try:
        import torch
        for index in list(_CAPS):
            torch.cuda.set_per_process_memory_fraction(1.0, index)
            _CAPS.pop(index, None)
    except Exception:  # noqa: BLE001
        _CAPS.clear()


def physical_unused_mib(
    *, free_mib: int, total_mib: int, reserved_mib: int, unused_mib: int
) -> int:
    """The part of this process's unused allocator cache that is on the card. A driver that backs an over-full card
    with shared system memory (Windows, WSL2) lets the reservation pass the card: the excess is not room."""
    spilled = max(0, int(reserved_mib) - max(0, int(total_mib) - int(free_mib)))
    return max(0, int(unused_mib) - spilled)


def _physical_reading(torch: Any, dev: Any, cuda_reusable_cache_bytes: Any) -> tuple[int, int, int]:
    """``(free, total, unused)`` bytes, the unused cache counted only on the card; a spilled cache is emptied first."""
    free, total = torch.cuda.mem_get_info(dev)
    unused = cuda_reusable_cache_bytes(dev)
    reserved = int(torch.cuda.memory_reserved(dev))
    if reserved > int(total) - int(free) and unused > 0:
        # the cache past the card lives in system memory: hand it back before fitting against the card
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info(dev)
        unused = cuda_reusable_cache_bytes(dev)
        reserved = int(torch.cuda.memory_reserved(dev))
    phys = physical_unused_mib(
        free_mib = int(free) >> 20,
        total_mib = int(total) >> 20,
        reserved_mib = reserved >> 20,
        unused_mib = int(unused) >> 20,
    )
    return int(free), int(total), phys << 20


def measured_room_mib(
    *, free_mib: int, unused_cache_mib: int, resident_mib_now: int, peak_extra_mib: int
) -> int:
    available = int(free_mib) + max(0, int(unused_cache_mib)) + max(0, int(resident_mib_now))
    need = int(max(0, int(peak_extra_mib)) * MEASURED_PEAK_MARGIN) + MEASURED_SLACK_MIB
    return max(0, available - need)


# calibration key -> {work (pixels x frames): peak MiB above the request's start}; survives a reload of the same model
_PEAKS: dict = {}
# keys rendered in this process; a stored warm peak omits first-render compile/allocator cost, so only widens later renders
_WARM: set = set()
# calibration key -> {work: denoise-phase peak MiB}; this process only, so it includes first-render compile cost
_PRE_DECODE: dict = {}


def _pre_decode_table(module: Any) -> dict:
    key = getattr(module, "_unsloth_video_calibration_key", None)
    if key is None:
        table = getattr(module, "_unsloth_video_pre_decode", None)
        if not isinstance(table, dict):
            table = {}
            try:
                module._unsloth_video_pre_decode = table
            except AttributeError:
                pass
        return table
    return _PRE_DECODE.setdefault(key, {})


def pre_decode_extra_mib(module: Any, work: int) -> Optional[int]:
    """The largest denoise-phase peak recorded in this process at a request at least as large as ``work``."""
    return _covering(_pre_decode_table(module), int(work))


def lend_room_mib(
    *, free_mib: int, unused_cache_mib: int, resident_mib_now: int, pre_decode_extra_mib: int
) -> int:
    return measured_room_mib(
        free_mib = free_mib,
        unused_cache_mib = unused_cache_mib,
        resident_mib_now = resident_mib_now,
        peak_extra_mib = pre_decode_extra_mib,
    )


def _cold(module: Any) -> bool:
    key = getattr(module, "_unsloth_video_calibration_key", None)
    return warm_only_enabled() and key is not None and key not in _WARM


def calibration_key(
    family: Any,
    repo: Any = None,
    offload_policy: Any = None,
    device: Any = None,
    **extra: Any,
) -> tuple:
    return (
        str(family or ""),
        str(repo or ""),
        str(offload_policy or ""),
        str(
            device or ""
        ),  # the card too: a different GPU model can pick different kernels and workspaces
        tuple(sorted((k, str(v)) for k, v in extra.items())),
    )


def with_extra(key: Any, name: str, value: Any) -> Any:
    """``key`` with one keyword entry replaced (e.g. the step-cache mode a request actually ran with)."""
    if not isinstance(key, tuple) or len(key) != 5:
        return key
    extras = dict(key[4])
    extras[name] = str(value)
    return (*key[:4], tuple(sorted(extras.items())))


def retag(pipe: Any, name: str, value: Any) -> Any:
    """Rewrite one entry of the denoiser's calibration key in place (the peak recorded later lands there)."""
    module = getattr(pipe, "transformer", None)
    key = getattr(module, "_unsloth_video_calibration_key", None)
    if key is None:
        return None
    new = with_extra(key, name, value)
    try:
        module._unsloth_video_calibration_key = new
    except Exception:  # noqa: BLE001
        return key
    return new


def _covering(peaks: dict, work: int) -> Optional[int]:
    covering = [extra for w, extra in (peaks or {}).items() if w >= work]
    return max(covering) if covering else None


def _store_key(key: Any) -> Any:
    """``key`` as persisted: the device in it is a process-local ordinal (``cuda:0``), so the GPU's name rides along
    and workers with different ``CUDA_VISIBLE_DEVICES`` never share one card's peaks with another."""
    if not isinstance(key, tuple) or len(key) != 5:
        return key
    if dict(key[4]).get("revision", "?") in ("", "None", "unknown"):
        return None  # the exact weights are unknown (an unreadable local build): nothing persists for them
    try:
        from .diffusion_measured_peaks import device_name
        name = device_name(key[3]) if key[3] else None
    except Exception:  # noqa: BLE001
        name = None
    return (key, name)


def _key_peaks(key: Any) -> dict:
    """Process peaks for key, merged with the store's (other processes) on read; mtime-cached."""
    peaks = _PEAKS.setdefault(key, {})
    try:
        from .diffusion_measured_peaks import work_peaks
        for work, extra in work_peaks(_store_key(key)).items():
            if extra > peaks.get(work, 0):
                peaks[work] = extra
    except Exception:  # noqa: BLE001 - no store: this process's peaks only
        pass
    return peaks


def batch_denoise_mib(key: Any, work: int, rows: int, base_mib: int) -> int:
    """The denoise-phase headroom of ``rows`` clips of one shape denoised together: each row's share is the largest
    one-clip denoise peak this process or the store recorded for ``key`` (a covering request), else ``base_mib``.
    Linear in rows, so the shared weight window is counted once per row: conservative, never under the one-clip
    price. The decode is per clip, so it is not priced here."""
    rows = max(1, int(rows))
    per_row = None
    if key is not None:
        per_row = _covering(_PRE_DECODE.get(key, {}), int(work))
        if per_row is None and measured_enabled():
            per_row = _covering(_key_peaks(key), int(work))
    per_row = max(int(base_mib), int(per_row or 0))
    return per_row * rows


def measured_extra_mib(key: Any, work: int) -> Optional[int]:
    if key is None or not measured_enabled():
        return None
    return _covering(_key_peaks(key), int(work))


def _measured_extra_mib(module: Any, work: int) -> Optional[int]:
    """Largest peak among completed requests at least as large as work, or None; a tagged module
    reads only its calibration key (same load and request mode), else its mode-blind table."""
    key = getattr(module, "_unsloth_video_calibration_key", None)
    if key is not None:
        return _covering(_key_peaks(key), work)
    return _covering(getattr(module, "_unsloth_video_peaks", None) or {}, work)


def arm_request(
    pipe: Any,
    *,
    key: Any,
    width: int,
    height: int,
    frames: int,
    device: Any,
    rearm: bool = True,
) -> bool:
    """Tag the denoiser with ``key`` and arm the peak measurement ``record_request_peak`` closes. ``rearm=False``
    after ``fit_for_request`` only tags. CUDA only; never raises."""
    module = getattr(pipe, "transformer", None)
    if module is None:
        return False
    try:
        import torch

        dev = torch.device(device)
        if dev.type != "cuda":
            return False
        module._unsloth_video_calibration_key = key
        if not rearm:
            return True
        dev = _open_window(module, dev)
        torch.cuda.reset_peak_memory_stats(dev)
        work = int(width) * int(height) * int(frames)
        module._unsloth_video_pending = (work, int(torch.cuda.memory_allocated(dev)), dev)
        module._unsloth_video_failed_captures = _failed_captures()
        module._unsloth_video_vocoder_fallbacks = _vocoder_fallbacks()
        return True
    except Exception:  # noqa: BLE001 -- an unarmed request keeps the estimate
        return False


def _open_window(module: Any, dev: Any) -> Any:
    """Register this request's peak measurement on its card (``diffusion_measured_peaks.open_window``), replacing a
    stale one; returns the indexed device."""
    import torch

    from .diffusion_measured_peaks import close_window, open_window

    if dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    stale = getattr(module, "_unsloth_video_window", None)
    if stale is not None:
        close_window(stale[0], stale[1])
    module._unsloth_video_skipped_peak = None
    module._unsloth_video_window = (dev, open_window(dev))
    before = _capture_generation(dev)
    graphs = _live_graphs(dev)
    generation = _capture_generation(dev)
    accounted = getattr(module, "_unsloth_video_graphs", None)
    # a capture counts its graph before its generation, so an unchanged generation around the count makes 0 consistent
    if graphs == 0 and generation == before:
        module._unsloth_video_graphs = accounted = 0
        module._unsloth_video_graph_gen = generation
    elif accounted is None or graphs < accounted:
        # the load's own graphs (every request starts above them), or fewer after a reset freed some
        first = accounted is None
        module._unsloth_video_graphs = accounted = graphs
        if first or graphs <= 0:
            # nothing alive on the card; a drop to a non-zero count may be another pipeline's reset, so a capture
            # this one made unrecorded keeps the generation dirty
            module._unsloth_video_graph_gen = generation
    if getattr(module, "_unsloth_video_graph_gen", None) is None:
        module._unsloth_video_graph_gen = generation
    # Graphs of a discarded request stay allocated; a peak must count them, replacements too.
    module._unsloth_video_graphs_clean = (
        graphs == accounted and generation <= module._unsloth_video_graph_gen
    )
    return dev


def _capture_generation(dev: Any) -> int:
    try:
        from .diffusion_cuda_graph import capture_generation
        return capture_generation(getattr(dev, "index", None))
    except Exception:  # noqa: BLE001
        return -1


def _live_graphs(dev: Any) -> int:
    try:
        from .diffusion_cuda_graph import live_graph_count
        return live_graph_count(getattr(dev, "index", None))
    except Exception:  # noqa: BLE001
        return -1


def discard_request(pipe: Any) -> None:
    """Drop a request's armed measurement without recording it (cancel, failure, refusal): its window would otherwise
    mark every later measurement on the card as overlapped. A no-op after ``record_request_peak``."""
    module = getattr(pipe, "transformer", None)
    if module is None:
        return
    try:
        module._unsloth_video_pending = None
        module._unsloth_video_skipped_peak = None
        module._unsloth_video_pre_extra = None
        module._unsloth_video_pre_pad = None
        module._unsloth_video_decode_room = None
        module._unsloth_video_lend = None
        window = getattr(module, "_unsloth_video_window", None)
        module._unsloth_video_window = None
        if window is not None:
            from .diffusion_measured_peaks import close_window
            close_window(window[0], window[1])
    except Exception:  # noqa: BLE001
        pass


def _vocoder_fallbacks() -> int:
    try:
        from .video_ltx2 import vocoder_fallback_count
        return vocoder_fallback_count()
    except Exception:  # noqa: BLE001
        return 0


def _failed_captures() -> int:
    try:
        from .diffusion_cuda_graph import failed_capture_count
        return failed_capture_count()
    except Exception:  # noqa: BLE001
        return 0


def _graphs_off_for_load(handles: tuple) -> bool:
    """True when every whole-step graph is off for good (declined or poisoned, no per-block fallback); per-call refusals keep the key."""
    if not handles:
        return False
    for h in handles:
        if (
            getattr(h, "fallback", None) is not None
            or getattr(h, "fallback_handle", None) is not None
        ):
            return False
        # load-wide only: a per-key drop (probe OOM, unpaid replay) leaves other shapes free to capture
        placement = getattr(h, "placement", None)
        declined = placement is not None and getattr(placement, "_declined", None) is not None
        dropped = declined and not getattr(h, "cache", None)
        if not (dropped or getattr(h, "poisoned", False) is True):
            return False
    return True


def live_speed_optims(pipe: Any, speed_optims: Any) -> tuple:
    """``speed_optims`` minus ``cuda_graph`` once this load's graphs are off for good, so the key matches what runs."""
    optims = tuple(speed_optims or ())
    if "cuda_graph" not in optims:
        return optims
    try:
        if _graphs_off_for_load(tuple(getattr(pipe, "_unsloth_cuda_graphs", ()) or ())):
            return tuple(o for o in optims if o != "cuda_graph")
        return optims
    except Exception:  # noqa: BLE001 - unreadable: keep the load's record
        return optims


def _keyed_graphs_live(pipe: Any, key: Any) -> bool:
    """False when ``key`` names CUDA graphs that ``live_status`` reports dropped or never engaged for this load."""
    try:
        optims = dict(key[4]).get("speed_optims", "")
        if "cuda_graph" not in str(optims):
            return True
        from .diffusion_cuda_graph import live_status

        _, live = live_status(
            None, ("cuda_graph",), tuple(getattr(pipe, "_unsloth_cuda_graphs", ()) or ())
        )
        return "cuda_graph" in live
    except Exception:  # noqa: BLE001 - unreadable: no key names this render
        return False


def begin_denoise(pipe: Any, *, logger: Any = None) -> int:
    """After the prompt encode, promote the groups lent to the denoise (capped by free memory). Never raises."""
    module = getattr(pipe, "transformer", None)
    lend = getattr(module, "_unsloth_video_lend", None) if module is not None else None
    pending = getattr(module, "_unsloth_video_pending", None) if module is not None else None
    if lend is None or pending is None:
        return 0
    try:
        import torch

        from .diffusion_memory import (
            _keep_groups_resident,
            _user_budget_reserve_mib,
            cuda_reusable_cache_bytes,
        )

        module._unsloth_video_lend = None
        window = getattr(module, "_unsloth_video_window", None)
        if window is not None and getattr(window[1], "overlapped", False):
            # another render on this card planned around what the fit kept: growing now could starve it
            module._unsloth_video_decode_room = None
            return 0
        room_at_fit, pre = lend
        work, start, dev = pending
        free, total, unused = _physical_reading(torch, dev, cuda_reusable_cache_bytes)
        if (
            _CAPS.get(dev.index if dev.index is not None else torch.cuda.current_device())
            is not None
        ):
            free = max(0, int(free) - (CARD_CAP_HEADROOM_MIB << 20))
        held = resident_mib(module)
        room = min(
            int(room_at_fit),
            max(
                0,
                lend_room_mib(
                    free_mib = int(free) >> 20,
                    unused_cache_mib = int(unused) >> 20,
                    resident_mib_now = held,
                    pre_decode_extra_mib = int(pre),
                )
                - _user_budget_reserve_mib(int(total) >> 20),
            ),
        )
        decode_room = getattr(module, "_unsloth_video_decode_room", None)
        if decode_room is None or room <= held:
            module._unsloth_video_decode_room = None
            return 0
        before = resident_bytes(module)
        # inside inference_mode: compiled blocks would guard-fail on non-inference weights
        with torch.inference_mode(False), torch.no_grad():
            _keep_groups_resident(module, room, dev, logger)
        promoted = max(0, resident_bytes(module) - before)
        if promoted <= 0:
            module._unsloth_video_decode_room = None
            return 0
        module._unsloth_resident_room = int(room)
        module._unsloth_video_pending = (work, int(start) + promoted, dev)
        _COUNTS["lends"] += 1
        _COUNTS["lent_mib"] += promoted >> 20
        if logger is not None:
            logger.info(
                "video.dit_resident: %d MiB more of the denoiser resident for the denoise (denoise peak %d MiB); "
                "%d MiB stay resident through the decode",
                promoted >> 20,
                int(pre),
                int(decode_room),
            )
        return promoted >> 20
    except Exception as exc:  # noqa: BLE001 -- the denoise runs on the whole-request residency
        if logger is not None:
            logger.warning("video.dit_resident: no groups lent to the denoise (%s)", exc)
        try:
            module._unsloth_video_decode_room = None
        except AttributeError:
            pass
        return 0


def _stream_window_pad(pipe: Any) -> Optional[int]:
    try:
        from .diffusion_memory import stream_window_pad_mib
        return stream_window_pad_mib(pipe)
    except Exception:  # noqa: BLE001 - unsized: the denoise peak is not recorded
        return None


# Set by a request that skipped LTX's text connectors (``diffusion_prompt_cache``): MiB its peak would have reached.
_SKIPPED_PEAK_ATTR = "_unsloth_video_skipped_peak"


def peak_so_far_mib(pipe: Any) -> Optional[int]:
    """The armed request's peak above its start until now; None when nothing is measured."""
    pending = getattr(getattr(pipe, "transformer", None), "_unsloth_video_pending", None)
    if pending is None:
        return None
    try:
        import torch
        _work, start, dev = pending
        return max(0, (int(torch.cuda.max_memory_allocated(dev)) - int(start)) >> 20)
    except Exception:  # noqa: BLE001
        return None


def carry_skipped_peak(pipe: Any, mib: Optional[int]) -> None:
    """This request skips a phase that peaked at ``mib`` when it ran: its recorded peak must still cover a request that
    runs it. Unknown: nothing is recorded."""
    module = getattr(pipe, "transformer", None)
    if getattr(module, "_unsloth_video_pending", None) is None:
        return
    if mib is None:
        discard_request(pipe)
        return
    module._unsloth_video_skipped_peak = max(
        int(mib), int(getattr(module, _SKIPPED_PEAK_ATTR, None) or 0)
    )


def prepare_decode(pipe: Any, *, logger: Any = None) -> int:
    """Record the denoise peak, then stream lent groups again so the decode sees the whole-request fit. Never raises."""
    module = getattr(pipe, "transformer", None)
    pending = getattr(module, "_unsloth_video_pending", None) if module is not None else None
    if pending is None:
        return 0
    try:
        import torch

        work, start, dev = pending
        if getattr(module, "_unsloth_video_pre_extra", None) is not None:
            return 0  # this request's decode already started (a second decoder)
        pre = (int(torch.cuda.max_memory_allocated(dev)) - int(start)) >> 20
        pre = max(pre, int(getattr(module, _SKIPPED_PEAK_ATTR, None) or 0))
        # published by record_request_peak once the window is known not to overlap another render
        module._unsloth_video_pre_extra = max(0, pre)
        # on the streamed baseline, as the whole-request peak: sized at the denoise's placement, before the return
        module._unsloth_video_pre_pad = _stream_window_pad(pipe)
        room = getattr(module, "_unsloth_video_decode_room", None)
        module._unsloth_video_decode_room = None
        if room is None:
            return 0
        held = resident_bytes(module)
        over = held - (int(room) << 20)
        if over <= 0:
            return 0
        from .diffusion_memory import release_resident_groups

        release_resident_groups(
            pipe,
            -(-over // (1 << 20)),
            logger,
            denoisers_only = True,
            reason = "the VAE decode (lent to the denoise)",
        )
        returned = max(0, held - resident_bytes(module))
        module._unsloth_resident_room = int(room) if int(room) > 0 else None
        # restart the peak from the whole-request fit's start; record_request_peak takes the max of both phases
        torch.cuda.reset_peak_memory_stats(dev)
        module._unsloth_video_pending = (work, int(start) - returned, dev)
        _COUNTS["decode_returns"] += 1
        _COUNTS["returned_mib"] += returned >> 20
        return returned >> 20
    except Exception as exc:  # noqa: BLE001 -- the decode's own OOM recovery still frees the card
        if logger is not None:
            logger.warning(
                "video.dit_resident: lent groups not returned before the decode (%s)", exc
            )
        return 0


def record_request_peak(pipe: Any, *, logger: Any = None) -> Optional[int]:
    """Record the request's peak allocation above its start; call only after decode and export."""
    module = getattr(pipe, "transformer", None)
    pending = getattr(module, "_unsloth_video_pending", None)
    if module is None or pending is None:
        return None
    try:
        import torch

        module._unsloth_video_pending = None
        work, start, dev = pending
        extra = (int(torch.cuda.max_memory_allocated(dev)) - int(start)) >> 20
        extra = max(extra, int(getattr(module, _SKIPPED_PEAK_ATTR, None) or 0))
        module._unsloth_video_skipped_peak = None
        pre = getattr(module, "_unsloth_video_pre_extra", None)
        pre_pad = getattr(module, "_unsloth_video_pre_pad", None)
        module._unsloth_video_pre_extra = None
        module._unsloth_video_pre_pad = None
        module._unsloth_video_decode_room = None
        module._unsloth_video_lend = None
        if pre is not None:
            extra = max(extra, int(pre))
        completed = getattr(module, "_unsloth_video_calibration_key", None)
        if completed is not None:
            _WARM.add(completed)
        window = getattr(module, "_unsloth_video_window", None)
        module._unsloth_video_window = None
        if window is not None:
            from .diffusion_measured_peaks import close_window

            # closed after the read: a render arming in between would otherwise reset the peak unseen
            if not close_window(window[0], window[1]):
                return None  # another render on the card reset the peak meanwhile
        if not getattr(module, "_unsloth_video_graphs_clean", True):
            return None
        if pre is not None and int(pre) > 0 and pre_pad is not None:
            table = _pre_decode_table(module)
            table[work] = max(int(pre) + int(pre_pad), table.get(work, 0))
        if extra <= 0:
            return None
        peaks = getattr(module, "_unsloth_video_peaks", None)
        if not isinstance(peaks, dict):
            peaks = {}
            module._unsloth_video_peaks = peaks
        peaks[work] = max(extra, peaks.get(work, 0))
        key = getattr(module, "_unsloth_video_calibration_key", None)
        # A failed capture absorbed an OOM: keep its peak out of keyed and persisted peaks; poisoned
        # graphs make a keyed load record an eager peak that capturing loads undershoot.
        if (
            key is not None
            and _failed_captures() == getattr(module, "_unsloth_video_failed_captures", 0)
            # Vocoder fell back to stored dtype (OOM, no room); not the float32 decode's peak.
            and getattr(module, "_unsloth_video_vocoder_fallbacks", None)
            in (None, _vocoder_fallbacks())
            and _keyed_graphs_live(pipe, key)
        ):
            graphs, generation = _live_graphs(dev), _capture_generation(dev)
            stored_key = _store_key(key)
            try:
                from .diffusion_memory import stream_window_pad_mib

                # on the streamed baseline, as image peaks: a later request of the key may stream groups this request
                # kept resident; an unknown placement enters neither the keyed table nor the store
                pad = stream_window_pad_mib(pipe)
            except Exception:  # noqa: BLE001
                pad = None
            held: list = []
            if pad is not None:
                shared = _key_peaks(key)
                shared[work] = max(extra + pad, shared.get(work, 0))
                # An unpersistable key keeps only this process's table, where max wins.
                if stored_key is None:
                    held.append(True)
                else:
                    try:
                        from .diffusion_measured_peaks import record_work
                        record_work(stored_key, work, extra + pad, held = held)
                    except Exception:  # noqa: BLE001 - persistence is best-effort
                        pass
            if held:
                # the store holds this sample: it covers the graphs the request recorded; unpersisted, they stay dirty
                module._unsloth_video_graphs = graphs
                module._unsloth_video_graph_gen = generation
        _COUNTS["recorded"] += 1
        if logger is not None:
            logger.info("video.dit_resident: request peak %d MiB above its start recorded", extra)
        return extra
    except Exception:  # noqa: BLE001 -- unrecorded keeps the estimate
        return None


def _live_cfg_replica(pipe: Any, module: Any) -> bool:
    """A CFG-parallel router that still runs the second guidance branch on its replica card."""
    if (os.environ.get(VIDEO_DIT_RESIDENT_BESIDE_REPLICA_ENV) or "").strip().lower() in (
        "1",
        "on",
        "true",
        "yes",
    ):
        return False
    router = getattr(module, "__dict__", {}).get("_unsloth_cfg_router")
    if router is None:
        try:
            from .diffusion_multigpu import _CFG_ROUTERS
            router = _CFG_ROUTERS.get(pipe)
        except Exception:  # noqa: BLE001 - unweakrefable pipe or no multi-GPU module: no router
            router = None
    return router is not None and getattr(router, "disabled_reason", None) is None


def fit_for_request(
    pipe: Any,
    *,
    device: Any,
    floor_mib: Optional[int],
    width: int,
    height: int,
    frames: int,
    logger: Any = None,
    paired: bool = True,
) -> Optional[int]:
    """Re-fit ``pipe.transformer``'s resident set for one request; returns resident MiB or None. Never raises: a
    failure streams every group again (plain group offload). ``paired`` = the request can run work on a CFG replica
    (two guidance branches or a batch split); False keeps the measured fit beside an idle replica."""
    module = getattr(pipe, "transformer", None)
    if module is None or floor_mib is None:
        return None
    try:
        import torch

        from .diffusion_memory import (
            _keep_groups_resident,
            _user_budget_reserve_mib,
            cuda_reusable_cache_bytes,
            release_resident_groups,
        )

        dev = torch.device(device)
        if dev.type != "cuda":
            return None
        free, total, unused = _physical_reading(torch, dev, cuda_reusable_cache_bytes)
        if _cap_to_card(torch, dev, free, total, logger) is not None:
            # the cap keeps its headroom free of this process
            free = max(0, int(free) - (CARD_CAP_HEADROOM_MIB << 20))
        current = resident_mib(module)
        # an earlier request that never reached record_request_peak (cancelled, failed) leaves nothing measured
        module._unsloth_video_pending = None
        work = int(width) * int(height) * int(frames)
        room = room_mib(
            free_mib = int(free) >> 20,
            unused_cache_mib = unused >> 20,
            resident_mib_now = current,
            floor_mib = int(floor_mib),
            width = width,
            height = height,
            frames = frames,
        )
        measured = _measured_extra_mib(module, work) if measured_enabled() else None
        if measured is not None and _cold(module):
            _COUNTS["cold_skips"] += 1
            if logger is not None:
                logger.info(
                    "video.dit_resident: stored peak %d MiB waits for this process's first render of the setup "
                    "(compile, kernel loads and a fresh allocator are not in it)",
                    measured,
                )
            measured = None
        if measured is not None:
            wider = measured_room_mib(
                free_mib = int(free) >> 20,
                unused_cache_mib = unused >> 20,
                resident_mib_now = current,
                peak_extra_mib = measured,
            )
            if wider > room:
                room = wider
                _COUNTS["measured_fits"] += 1
        reserve = _user_budget_reserve_mib(int(total) >> 20)
        room = max(0, room - reserve)
        beside_replica = bool(paired) and _live_cfg_replica(pipe, module)
        if beside_replica:
            # resident groups beside a live CFG replica leave both cards idle part of every step: stream them all
            room = 0
            if logger is not None and not getattr(module, "_unsloth_video_replica_logged", False):
                try:
                    module._unsloth_video_replica_logged = True
                except AttributeError:
                    pass
                logger.info(
                    "video.dit_resident: a CFG-parallel replica runs the second guidance branch; the denoiser streams "
                    "every group (%s=1 keeps groups resident beside it)",
                    VIDEO_DIT_RESIDENT_BESIDE_REPLICA_ENV,
                )
        top = None
        if not blocks_enabled():
            top = _top_group_mib(module)
            room = min(room, top) if top else 0
        # lend the decode's room to the denoise once the denoise alone is measured; prepare_decode takes it back
        decode_room = None
        module._unsloth_video_decode_room = None
        pre = pre_decode_extra_mib(module, work) if decode_lend_enabled() else None
        if (
            pre is not None
            and not beside_replica
            and not tuple(getattr(pipe, "_unsloth_cuda_graphs", ()) or ())
        ):
            lend = max(
                0,
                lend_room_mib(
                    free_mib = int(free) >> 20,
                    unused_cache_mib = unused >> 20,
                    resident_mib_now = current,
                    pre_decode_extra_mib = pre,
                )
                - reserve,
            )
            if top is not None:
                lend = min(lend, top) if top else 0
            if lend > room:
                decode_room = room
        released = promoted = 0
        over = resident_bytes(module) - (room << 20)
        if over > 0:
            restore = release_resident_groups(
                pipe,
                -(-over // (1 << 20)),
                logger,
                denoisers_only = True,
                reason = "a live CFG-parallel replica" if beside_replica else "a larger request",
            )
            if restore is not None:
                released = max(0, current - resident_mib(module))
        after_release = resident_mib(module)
        if room > after_release:
            torch.cuda.empty_cache()
            _keep_groups_resident(module, room, dev, logger)
            promoted = max(0, resident_mib(module) - after_release)
        kept = resident_mib(module)
        dev = _open_window(module, dev)
        torch.cuda.reset_peak_memory_stats(dev)
        module._unsloth_video_pending = (work, int(torch.cuda.memory_allocated(dev)), dev)
        module._unsloth_video_failed_captures = _failed_captures()
        module._unsloth_video_vocoder_fallbacks = _vocoder_fallbacks()
        try:
            # release_resident_groups' restore reads it back; keep it at this request's room
            module._unsloth_resident_room = room if room > 0 else None
            module._unsloth_video_decode_room = decode_room
            # promoted by begin_denoise, after the prompt encode (which would only stream them again)
            module._unsloth_video_lend = (lend, pre) if decode_room is not None else None
            module._unsloth_video_pre_extra = None
            module._unsloth_video_pre_pad = None
        except AttributeError:
            pass
        _COUNTS["fits"] += 1
        _COUNTS["promoted_mib"] += promoted
        _COUNTS["released_mib"] += released
        _COUNTS["resident_mib"] = kept
        from .diffusion_memory import _offload_groups

        _COUNTS["groups"] = sum(
            1 for g in _offload_groups(module) or () if getattr(g, "_unsloth_resident", False)
        )
        if logger is not None and (promoted or released):
            logger.info(
                "video.dit_resident: %d MiB of the streamed denoiser resident (%d groups) for %dx%d at %d frames; "
                "room %d MiB (%s), +%d / -%d MiB; free %d, unused cache %d, floor %d MiB",
                kept,
                _COUNTS["groups"],
                width,
                height,
                frames,
                room,
                (f"measured peak {measured} MiB" if measured is not None else "estimate")
                + (
                    f"; the denoise borrows up to {lend} MiB (denoise peak {pre} MiB)"
                    if decode_room is not None
                    else ""
                ),
                promoted,
                released,
                int(free) >> 20,
                unused >> 20,
                int(floor_mib),
            )
        return kept
    except Exception as exc:  # noqa: BLE001 -- residency is a speed-up; stream everything again
        if logger is not None:
            logger.warning("video.dit_resident: streaming every group again (%s)", exc)
        try:
            from .diffusion_memory import release_resident_groups
            release_resident_groups(
                pipe, 1 << 30, logger, denoisers_only = True, reason = "a residency failure"
            )
        except Exception:  # noqa: BLE001
            pass
        return None


def may_stream_after_oom(pipe: Any) -> bool:
    try:
        return oom_retry_enabled() and resident_mib(getattr(pipe, "transformer", None)) > 0
    except Exception:  # noqa: BLE001
        return False


def stream_after_oom(pipe: Any, *, logger: Any = None) -> bool:
    """Stream all resident groups for the rest of the request after an OOM; True = caller may retry. Never raises."""
    module = getattr(pipe, "transformer", None)
    if module is None or not oom_retry_enabled():
        return False
    try:
        import gc

        import torch

        from .diffusion_memory import release_resident_groups

        held = resident_mib(module)
        if held <= 0:
            return False
        release_resident_groups(
            pipe, 1 << 30, logger, denoisers_only = True, reason = "a render that ran out of memory"
        )
        left = resident_mib(module)
        if left >= held:
            return False
        # no re-pin (encode lend restore, decode restore) until the next request's fit
        module._unsloth_resident_room = None
        module._unsloth_video_decode_room = None
        module._unsloth_video_lend = None
        gc.collect()
        torch.cuda.empty_cache()
        pending = getattr(module, "_unsloth_video_pending", None)
        if pending is not None:
            work, _start, dev = pending
            torch.cuda.reset_peak_memory_stats(dev)
            module._unsloth_video_pending = (work, int(torch.cuda.memory_allocated(dev)), dev)
        _COUNTS["oom_retries"] += 1
        _COUNTS["resident_mib"] = left
        if logger is not None:
            logger.warning(
                "video.dit_resident: out of memory with %d MiB of the denoiser resident; streaming it and "
                "rendering once more",
                held,
            )
        return True
    except Exception as exc:  # noqa: BLE001 -- the original error is reported instead
        if logger is not None:
            logger.warning(
                "video.dit_resident: could not stream the denoiser after the OOM (%s)", exc
            )
        return False


def restart_pending_peak(pipe: Any) -> None:
    """Re-baseline pending peaks for a retry, after the failed traceback is dropped and collected. Never raises."""
    try:
        import torch
        for name in _DENOISER_ATTRS:
            module = getattr(pipe, name, None)
            pending = (
                getattr(module, "_unsloth_video_pending", None) if module is not None else None
            )
            if pending is not None:
                work, _start, dev = pending
                torch.cuda.reset_peak_memory_stats(dev)
                module._unsloth_video_pending = (work, int(torch.cuda.memory_allocated(dev)), dev)
    except Exception:  # noqa: BLE001
        pass


def lean_retry_after_oom(
    pipe: Any,
    *,
    steps_started: int,
    logger: Any = None,
) -> bool:
    """Retry once after an OOM before the first step; the CFG hold alone never justifies it: step 1 runs plain."""
    if not lean_retry_enabled() or int(steps_started or 0) > 0 or pipe is None:
        return False
    try:
        import gc

        import torch

        from .diffusion_cfg_batch import hold_plain_for_render
        from .diffusion_offload_prefetch import module_prefetchers, set_request_prefetch_depth

        prefetchers: list = []
        for name in _DENOISER_ATTRS:
            prefetchers.extend(module_prefetchers(getattr(pipe, name, None)))
        deeper = [pf for pf in prefetchers if int(getattr(pf, "depth", 1) or 1) > 1]
        if not deeper or not set_request_prefetch_depth(deeper, 1):
            return False
        levers = ["one group prefetched ahead"]
        if hold_plain_for_render(pipe, "out of memory before the first step finished", logger):
            levers.append("CFG branches one call each")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _COUNTS["lean_retries"] += 1
        if logger is not None:
            logger.warning(
                "video.memory: out of memory before the first denoise step finished; rendering once more with %s",
                " and ".join(levers),
            )
        return True
    except Exception as exc:  # noqa: BLE001 -- the original error is reported instead
        if logger is not None:
            logger.warning("video.memory: could not prepare the out-of-memory retry (%s)", exc)
        return False
