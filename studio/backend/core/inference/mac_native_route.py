# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import logging
import math
import os
import sys
from pathlib import Path
from typing import Any, NamedTuple, Optional

from core.inference.diffusion_device import (
    diffusion_device_scope,
    resolve_diffusion_device_target,
)
from core.inference.diffusion_families import (
    _MIRROR_UPSTREAM,
    DiffusionFamily,
    canonical_base,
    family_sd_cpp_supported,
    named_variant_base,
    resolve_base_repo,
    sd_cpp_text_encoder_quant,
    sd_cpp_text_encoders_for,
)

logger = logging.getLogger(__name__)

MAC_NATIVE_WHEN_SHORT_ENV = "UNSLOTH_DIFFUSION_MAC_NATIVE_WHEN_SHORT"
APU_NATIVE_WHEN_SHORT_ENV = "UNSLOTH_DIFFUSION_APU_NATIVE_WHEN_SHORT"
WINDOWS_NATIVE_WHEN_SHORT_ENV = "UNSLOTH_DIFFUSION_WINDOWS_NATIVE_WHEN_SHORT"

# Mirrors sd.cpp's auto-fit (src/core/backend_fit.cpp).
_ENGINE_COMPUTE_MIB = 2048
_ENGINE_GPU_MARGIN_MIB = 512

# Hosted INT8 or FP8 encoder plus bf16 VAE; the rounded-up family table would move picks that fit.
_HOSTED_COMPANIONS_MIB = {
    "flux.1-kontext": 6273,
    "flux.2-dev": 23491,
    "flux.3-klein": 5164,
    "flux.3-klein-base": 5164,
    "krea-2": 5246,
    "qwen-image": 8801,
    "qwen-image-2.1": 9560,
    "qwen-image-edit": 8801,
    "qwen-image-layered": 8672,
}
_TABLE_ROUNDING_MIB = 64

# (Q4_K_M, default, BF16 if larger) where the quant can be chosen, else one size.
_ENGINE_ENCODER_MIB = {
    "chroma": (9083,),
    "flux.1": (9318,),
    "flux.1-kontext": (9318,),
    "flux.2-dev": (13670, 23894, 44969),
    "flux.2-klein": (2382, 7678),
    "flux.2-klein-9b": (4795, 15629),
    "flux.3-klein": (4082,),
    "flux.3-klein-base": (4082,),
    "krea-2": (4082,),
    "minimax-h3-image": (17374,),
    "moss-image": (9086,),
    "qwen-image": (4466,),
    "qwen-image-2.1": (6015, 9411, 16733),
    "qwen-image-edit": (5757,),
    "qwen-image-layered": (4466,),
    "z-image": (2382, 7678),
}

_LISTED_UP_TO_RAM_MIB = 20480

_GGUF_BYTES: dict[tuple[str, str], int] = {}


def _hub_bytes(repo_id: str, name: str, hf_token: Optional[str]) -> int:
    from huggingface_hub import HfApi
    from core.inference.hub_reachability import model_info

    # Bounded: a stalled Hub must not hold the load.
    info = model_info(HfApi(), repo_id, files_metadata = True, token = hf_token)
    return next((int(f.size or 0) for f in info.siblings or () if f.rfilename == name), 0)


def _gguf_bytes(repo_id: str, name: str, hf_token: Optional[str], allow_network: bool) -> int:
    from core.inference.gpu_residency import _cached_pick

    # A local file or Hub snapshot can be replaced between loads. Cache only remote lookups.
    path = _cached_pick(repo_id, name)
    size = Path(path).stat().st_size if path is not None else 0
    if size:
        return int(size)
    key = (str(repo_id), str(name))
    if key in _GGUF_BYTES:
        return _GGUF_BYTES[key]
    if not allow_network or Path(repo_id).expanduser().exists():
        return 0
    size = _hub_bytes(repo_id, name, hf_token)
    if size:
        _GGUF_BYTES[key] = int(size)
    return int(size)


def _outgrows(
    fam: DiffusionFamily,
    base: str,
    gguf_bytes: int,
    target: Any,
    best: Any = None,
) -> bool:
    from core.inference.diffusion_auto_policy import family_bf16_components_gb
    from core.inference.diffusion_memory import (
        apu_pool_offload_fits,
        estimate_gguf_resident_mib,
        estimate_image_runtime_mib,
        mac_memory_at_best,
        plan_diffusion_memory,
        unified_memory_shortfall,
    )
    from core.inference.diffusion_precision import resolve_te_quant_request
    from core.inference.diffusion_te_prequant import te_prequant_sources_for_base

    table = family_bf16_components_gb(fam, base)
    ram = headroom = None
    if target.backend == "mps":
        memory = mac_memory_at_best(target)
    else:
        memory, ram = best or (None, None)
        headroom = estimate_image_runtime_mib(width = None, height = None, family = fam.name)
    if table is None or memory is None:
        return False
    mode, _auto = resolve_te_quant_request(None, getattr(fam, "te_quant_auto", None))
    if te_prequant_sources_for_base(fam, base, te_quant_mode = mode, target = target):
        companions = _HOSTED_COMPANIONS_MIB.get(fam.name)
        if companions is None:
            return False
    else:
        companions = int(sum(table[1:]) * 1000**3 / 1024**2) - _TABLE_ROUNDING_MIB
    plan = plan_diffusion_memory(
        target = target,
        device_memory = memory,
        model_dense_mib = estimate_gguf_resident_mib(gguf_bytes // 1024**2) + companions,
        companion_dense_mib = companions,
        runtime_headroom_mib = headroom,
    )
    if not unified_memory_shortfall(plan):
        return False
    return ram is None or not apu_pool_offload_fits(plan, fam.name, ram_mib = ram)


def _windows_encoder_mib(
    fam: DiffusionFamily,
    base: str,
    gguf_filename: Optional[str] = None,
    *,
    local_only: bool = False,
) -> Optional[int]:
    name = "flux.2-klein-9b" if fam.name == "flux.2-klein" and "9b" in base.lower() else fam.name
    sizes = _ENGINE_ENCODER_MIB.get(name)
    if sizes is None:
        return None
    if fam.name == "qwen-image-2.1":
        repo, llm, kind = next(
            entry
            for entry in sd_cpp_text_encoders_for(fam, gguf_filename = gguf_filename)
            if entry[2] == "llm"
        )
        from utils.utils import hf_env_offline

        if local_only or hf_env_offline():
            from core.inference.sd_cpp_backend import _cached_text_encoder_alternative
            llm = _cached_text_encoder_alternative(repo, llm, kind) or llm
        return next(size for mark, size in zip(("Q4_K", "Q8_0", "BF16"), sizes) if mark in llm)
    tag = sd_cpp_text_encoder_quant()
    if tag in ("Q4_K_M", "BF16"):
        return sizes[0 if tag == "Q4_K_M" else -1]
    return sizes[:2][-1]


def _native_holds(
    fam: DiffusionFamily,
    base: str,
    gguf_bytes: int,
    target: Any,
    best: Any = None,
    gguf_filename: Optional[str] = None,
    local_only: bool = False,
) -> bool:
    from core.inference import diffusion_memory as dm

    if target.backend != "mps":
        if best is None:
            return False
        need = gguf_bytes // 1024**2 + _ENGINE_COMPUTE_MIB
        if sys.platform == "win32":
            encoder = _windows_encoder_mib(
                fam, base, gguf_filename = gguf_filename, local_only = local_only
            )
            room = best[1] + dm.apu_dedicated_mib() - dm.SHARED_GPU_KEEP_FREE_MIB
            if encoder is None or need + encoder > room:
                return False
        return need <= min(int(best[0].free_mib), best[1]) - _ENGINE_GPU_MARGIN_MIB
    total, _free = dm._system_memory_mib()
    if total is None:
        return False
    working_set, _in_use = dm._metal_working_set_mib()
    room = int(total) - dm.OTHER_USE_MIB
    if working_set is not None:
        room = min(room, int(working_set) - _ENGINE_GPU_MARGIN_MIB)
    return gguf_bytes // 1024**2 + _ENGINE_COMPUTE_MIB <= room


def _published_base(fam: DiffusionFamily, base_repo: str) -> bool:
    """The native engine loads the family's own encoder and VAE, so a custom base stays on PyTorch."""
    base = canonical_base(base_repo).lower()
    known = (fam.base_repo, *(fam.named_variant_bases or ()), *_MIRROR_UPSTREAM.values())
    return base in {k.lower() for k in known}


def memory_is_picked(request: Any) -> bool:
    from core.inference.diffusion_memory import MEMORY_MODE_AUTO, normalize_memory_mode
    mode = normalize_memory_mode(getattr(request, "memory_mode", None))
    return mode not in (None, MEMORY_MODE_AUTO) or bool(getattr(request, "cpu_offload", False))


def windows_engine_allowed() -> bool:
    return _engine_allowed(WINDOWS_NATIVE_WHEN_SHORT_ENV)


def radeon_engine_allowed() -> bool:
    return _engine_allowed(APU_NATIVE_WHEN_SHORT_ENV)


def _engine_allowed(switch: str) -> bool:
    from core.inference import diffusion_engine_router as router
    if os.environ.get(switch, "").strip().lower() in ("0", "false", "no", "off"):
        return False
    return _native_engine_allowed() and (
        router._install_allowed() or router.native_binary_installed()
    )


def _windows_engine_instead(repo_id: str, gguf_filename: str, gpu_ordinal: Optional[int]) -> bool:
    from core.inference.diffusion_memory import _cuda_memory_reading
    from core.inference.diffusion_windows_room import engine_instead

    def card_mib() -> Optional[int]:
        _free, total, kind, _basis = _cuda_memory_reading("cuda", ordinal = gpu_ordinal)
        return total if kind == "discrete_vram" else None

    return engine_instead(repo_id, gguf_filename, card_mib)


def gguf_outgrows_torch(
    fam: Optional[DiffusionFamily],
    repo_id: str,
    gguf_filename: Optional[str],
    *,
    model_kind: Optional[str],
    base_repo: Optional[str] = None,
    hf_token: Optional[str] = None,
    with_loras: bool = False,
    load_blocker: Optional[str] = None,
    allow_oversized: bool = False,
    allow_network: bool = True,
    local_only: bool = False,
    gpu_ordinal: Optional[int] = None,
    memory_picked: bool = False,
) -> bool:
    """load_blocker names an option only PyTorch honours; allow_oversized is the user's Load anyway."""
    from core.inference.diffusion_memory import _unified_oversize_env, apu_memory_at_best
    from core.inference.diffusion_rocm_host_ram import converts_in_ram, engine_draws

    if fam is None or model_kind != "gguf" or not gguf_filename or load_blocker:
        return False
    if allow_oversized or _unified_oversize_env():
        return False
    try:
        target = resolve_diffusion_device_target()
        switch = {
            "mps": MAC_NATIVE_WHEN_SHORT_ENV,
            "rocm": APU_NATIVE_WHEN_SHORT_ENV,
            "cuda": WINDOWS_NATIVE_WHEN_SHORT_ENV if sys.platform == "win32" else None,
        }.get(target.backend)
        if switch is None or not family_sd_cpp_supported(fam):
            return False
        if os.environ.get(switch, "").strip().lower() in ("0", "false", "no", "off"):
            return False
        if getattr(fam, "single_file_is_pipeline", False):
            return False
        if (base_repo or "").strip() and not _published_base(fam, base_repo):
            return False
        if with_loras:
            from core.inference.diffusion_lora import supports_lora
            if not supports_lora(
                engine = "sd_cpp", family = fam.name, model_kind = "gguf", transformer_quant = None
            ):
                return False
        if target.backend == "cuda":
            return not memory_picked and _windows_engine_instead(
                repo_id, gguf_filename, gpu_ordinal
            )
        size = _gguf_bytes(repo_id, gguf_filename, hf_token, allow_network)
        base = resolve_base_repo(fam, base_repo or named_variant_base(fam, repo_id, gguf_filename))
        if not (base_repo or "").strip():
            from core.inference.diffusion_compat import klein_base_for_pick
            base = klein_base_for_pick(
                fam, base, repo_id, gguf_filename, hf_token, allow_network = allow_network
            )
        if target.backend == "rocm":
            with diffusion_device_scope(gpu_ordinal):
                card = resolve_diffusion_device_target(ordinal = gpu_ordinal)
                if converts_in_ram(card):
                    return bool(size) and engine_draws(fam, base, card, size // 1024**2)
        best = None if target.backend == "mps" else apu_memory_at_best(target, gpu_ordinal)
        if target.backend != "mps" and best is None:
            return False
        return (
            bool(size)
            and _native_holds(
                fam,
                base,
                size,
                target,
                best,
                gguf_filename = gguf_filename,
                local_only = local_only,
            )
            and _outgrows(fam, base, size, target, best)
        )
    except Exception as exc:  # noqa: BLE001 -- unread: PyTorch stays the engine
        logger.debug("native route: could not size %s: %s", repo_id, exc)
        return False


_LARGEST: dict[tuple, Optional[float]] = {}


def _mlx_draws(fam: DiffusionFamily) -> bool:
    from core.inference.diffusion_engine_router import mlx_selection
    return mlx_selection(fam, model_kind = "gguf", gguf_filename = "model-Q4_K_M.gguf")[0]


def _native_engine_allowed() -> bool:
    from core.inference import diffusion_engine_router as router

    forced, sd_cpp, _mps = router._engine_config()
    if forced in (router.ENGINE_DIFFUSERS, router.ENGINE_SD_CPP):
        return forced == router.ENGINE_SD_CPP
    return sd_cpp not in router._DISABLE_TOKENS


def _largest_that_loads(loads: Any, total_mib: int) -> float:
    low, high = 0, total_mib
    while high - low > 16:
        middle = (low + high) // 2
        low, high = (middle, high) if loads(middle) else (low, middle)
    return math.floor(low / 1024 * 100) / 100


class _Host(NamedTuple):
    target: Any
    total: int
    working_set: Optional[int]
    best: Any
    engine: bool
    engine_when_short: bool


def _host(for_the_page: bool) -> Optional[_Host]:
    from core.inference import diffusion_memory as dm

    target = resolve_diffusion_device_target()
    mac = target.backend == "mps"
    total, _free = dm._system_memory_mib()
    if total is None:
        return None
    best = working_set = None
    if mac:
        working_set, _in_use = dm._metal_working_set_mib()
    else:
        # Above it the page has its own rule, and on Windows the RAM that is free at the moment decides.
        up_to = _LISTED_UP_TO_RAM_MIB if for_the_page or sys.platform == "win32" else math.inf
        if target.backend != "rocm" or total > up_to:
            return None
        best = dm.apu_memory_at_best(target)
        if best is None or total + dm.apu_dedicated_mib() > up_to:
            return None
        total += dm.apu_dedicated_mib()
    switch = MAC_NATIVE_WHEN_SHORT_ENV if mac else APU_NATIVE_WHEN_SHORT_ENV
    engine = _native_engine_allowed()
    when_short = os.environ.get(switch, "").strip().lower() not in ("0", "false", "no", "off")
    return _Host(target, total, working_set, best, engine, engine and when_short)


def largest_gguf_gib_of(
    fam: Optional[DiffusionFamily],
    base: str,
    host: Optional[_Host] = None,
) -> Optional[float]:
    """The largest GGUF file of this image model that a load with the default options takes here; None where unread."""
    from core.inference.diffusion_engine_router import native_gguf_only

    host = host or _host(for_the_page = False)
    if fam is None or host is None or not _published_base(fam, base):
        return None
    if host.target.backend == "mps" and _mlx_draws(fam):
        return None
    native_only = native_gguf_only(fam, "gguf")
    engine = host.engine if native_only else host.engine_when_short
    engine = engine and family_sd_cpp_supported(fam)
    memory = host.best and (host.best[0].free_mib, host.best[0].total_mib, host.best[1])
    key = (fam.name, base, host.total, host.working_set, memory, engine)
    if key not in _LARGEST:

        def loads(mib: int) -> bool:
            if engine and _native_holds(fam, base, mib << 20, host.target, host.best):
                return True
            return not native_only and not _outgrows(fam, base, mib << 20, host.target, host.best)

        # A file as large as the whole memory "loads" only where the companion sizes are unknown.
        unknown = loads(host.total)
        _LARGEST[key] = None if unknown else _largest_that_loads(loads, host.total)
    return _LARGEST[key]


def largest_gguf_gib() -> dict[str, float]:
    from core.inference.diffusion_families import detect_family
    from core.inference.media_offers import offered_ggufs

    host = _host(for_the_page = True)
    found = {}
    for repo in offered_ggufs(video = False) if host else ():
        fam = detect_family(repo)
        base = resolve_base_repo(fam, named_variant_base(fam, repo, None)) if fam else ""
        largest = largest_gguf_gib_of(fam, base, host)
        if largest is not None:
            found[repo.lower()] = largest
    return found


def largest_video_gguf_gib_of(fam: Any) -> Optional[float]:
    from core.inference import diffusion_memory as dm
    from core.inference.diffusion_prequant import _LOCAL_FILES_ONLY
    from core.inference.video import _video_seed_plan

    target = resolve_diffusion_device_target()
    memory = dm.mac_memory_at_best(target) if target.backend == "mps" else None
    # MiniMax-H3 reads a file of any size from the disk; its own check asks for free RAM alone.
    if memory is None or fam is None or fam.name == "minimax-h3":
        return None
    total, _free = dm._system_memory_mib()
    key = ("video", fam.name, total, dm._metal_working_set_mib()[0])
    if key in _LARGEST:
        return _LARGEST[key]

    def loads(mib: int) -> bool:
        plan = _video_seed_plan(
            fam,
            target = target,
            scheme = None,
            memory_mode = None,
            text_encoder_quant = None,
            base_repo = fam.base_repo,
            device_memory_reader = lambda: memory,
            denoiser_bytes = dm.estimate_gguf_resident_mib(mib) << 20,
            encoder_from_file = True,
        )
        if plan is None:
            raise RuntimeError(f"no component sizes for {fam.name}")
        return not dm.unified_memory_shortfall(plan)

    local_only = _LOCAL_FILES_ONLY.set(True)
    try:
        _LARGEST[key] = _largest_that_loads(loads, total)
    finally:
        _LOCAL_FILES_ONLY.reset(local_only)
    return _LARGEST[key]


def largest_video_gguf_gib() -> dict[str, float]:
    from core.inference.media_offers import offered_ggufs
    from core.inference.video_families import detect_video_family

    found = {
        repo.lower(): largest_video_gguf_gib_of(detect_video_family(repo))
        for repo in offered_ggufs(video = True)
    }
    return {repo: largest for repo, largest in found.items() if largest is not None}
