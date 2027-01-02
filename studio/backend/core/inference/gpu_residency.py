# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Prices image/video residents against live free VRAM; anything unpriceable counts as not fitting"""

from __future__ import annotations

import copy
import functools
import os
import sys
import threading
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from contextvars import ContextVar
from types import SimpleNamespace
from typing import Any, Iterable, Iterator, Optional

from core.inference import gpu_arbiter as arb
from loggers import get_logger

logger = get_logger(__name__)

# Live free VRAM already excludes resident weights; the margin covers estimate error and allocator slack.
FIT_MARGIN_MIB = 1024
K3_RETRY_AFTER_S = 15

MEDIA_OWNERS = (arb.DIFFUSION, arb.VIDEO)
_MEDIA_KIND = {arb.DIFFUSION: "image", arb.VIDEO: "video"}
image_swap_owns_chat_load_gate: ContextVar[bool] = ContextVar(
    "image_swap_owns_chat_load_gate", default = False
)
# Set by a chat load: kept chat models it evicts are claimed into it, to save off the arbiter lock.
kept_to_save: ContextVar[Optional[list]] = ContextVar("kept_to_save", default = None)


class MediaNeed(dict):
    """{physical GPU id: weights + generation headroom MiB}, plus the split the planner rule needs."""

    def __init__(
        self,
        per_gpu: dict,
        *,
        weights_mib: int,
        headroom_mib: int,
        kind: str,
        companion_mib: Optional[int] = None,
        text_encoder_mib: Optional[int] = None,
        planner: Optional[dict] = None,
        streams: bool = False,
    ):
        super().__init__({int(gpu): int(mib) for gpu, mib in per_gpu.items()})
        self.weights_mib = int(weights_mib)
        self.headroom_mib = int(headroom_mib)
        self.kind = kind
        self.companion_mib = companion_mib
        self.text_encoder_mib = text_encoder_mib
        self.planner = planner
        # sd.cpp keeps the weights in RAM with or without another model on the card.
        self.streams = streams


class ChatNeed(dict):
    """Chat load {GPU: MiB}; credit_mib is what the model it replaces releases."""

    def __init__(
        self,
        per_gpu: dict,
        *,
        credit_mib: int = 0,
    ):
        super().__init__({int(gpu): int(mib) for gpu, mib in per_gpu.items()})
        self.credit_mib = int(credit_mib)


def current_policy() -> str:
    """Keep multiple models loaded, read as the owner. Never call this under the arbiter lock (it reads a database)."""
    try:
        from utils.multi_model_settings import get_multi_model_mode
        return get_multi_model_mode()
    except Exception as exc:  # noqa: BLE001 - an unreadable setting keeps today's behaviour
        logger.warning("gpu_residency: could not read Keep multiple models loaded: %s", exc)
        return "off"


def _media_records() -> dict[str, dict]:
    """Lock free: acquire_for calls this holding the lock."""
    records = dict(getattr(arb, "_media_needs", {}) or {})
    if not records:
        return {}
    resident = set(arb._view()) if hasattr(arb, "_view") else {arb._owner}
    return {
        owner: need
        for owner, need in records.items()
        if owner in resident and _loaded_or_loading(owner)
    }


def _loaded_or_loading(owner: str) -> bool:
    try:
        engine = _media_engine(owner)
        if engine is None:
            return True
        return getattr(engine, "_state", None) is not None or bool(engine.loading_repo_ids())
    except Exception:  # noqa: BLE001
        return True


def media_held_mib() -> dict[int, int]:
    """{physical GPU id: MiB} held by resident image and video models (weights + headroom)."""
    try:
        held: dict[int, int] = {}
        for need in _media_records().values():
            for gpu, mib in need.items():
                held[gpu] = held.get(gpu, 0) + int(mib)
        return held
    except Exception as exc:  # noqa: BLE001
        logger.warning("gpu_residency: could not price the resident media models: %s", exc)
        return {}


def _weights_place(owner: str) -> str:
    """Only sd.cpp says "ram" or "pending" (not read yet: no process, or no render since it started)."""
    state = getattr(_media_engine(owner), "_state", None)
    if hasattr(getattr(state, "pipe", None), "server_slot"):
        slot = state.pipe.server_slot
        server, flags = getattr(slot, "_server", None), getattr(slot, "launched_flags", None)
    elif getattr(state, "mode", None) in ("server", "oneshot"):
        server, flags = getattr(state, "server", None), getattr(state, "offload_flags", None)
    else:
        return "card"
    if server is None or not server.is_alive():
        return "pending"
    flags = tuple(flags or ())
    # Weights parked in RAM pass through the card inside the headroom.
    if "--offload-to-cpu" in flags:
        return "ram"
    if not getattr(server, "weights_read", True):
        return "pending"
    return "ram" if getattr(server, "weights_on_device", None) is False else "card"


def _unallocated_when_loaded_mib(owner: str, need: dict, gpu: int) -> int:
    if _weights_place(owner) == "pending":
        return int(need[gpu])
    headroom = int(getattr(need, "headroom_mib", 0))
    if getattr(need, "streams", False) and _weights_place(owner) == "card":
        # A Vulkan card with room keeps the denoiser, which this headroom counts as passing through.
        from core.inference.sd_cpp_backend import _CARD_RESIDENT_ROOM_MIB
        return min(headroom, _CARD_RESIDENT_ROOM_MIB)
    return headroom


def _weights_on_card_mib(owner: str, need: dict, gpu: int) -> int:
    if getattr(need, "text_encoder_mib", None):
        with _sizing_lock:
            return _read_card_weights_mib(owner, need, gpu)
    return _read_card_weights_mib(owner, need, gpu)


def _read_card_weights_mib(owner: str, need: dict, gpu: int) -> int:
    if _weights_place(owner) != "card":
        return 0
    weights = max(0, int(need[gpu]) - int(getattr(need, "headroom_mib", 0)))
    state = getattr(_media_engine(owner), "_state", None)
    if getattr(need, "streams", False):
        weights = int(need[gpu])
    elif "te=cpu" not in tuple(getattr(state, "offload_flags", None) or ()):
        return max(0, weights - _streamed_encoder_mib(state, need))
    from core.inference.diffusion_memory import file_size_mib

    held = (state.files.diffusion_model, state.files.vae)
    return min(weights, sum(file_size_mib(path) or 0 for path in held if path))


def _streamed_encoder_mib(state: Any, need: dict) -> int:
    """MiB of the priced text encoders that the diffusers loader keeps in RAM."""
    priced = getattr(need, "text_encoder_mib", None)
    if not priced:
        return 0
    from core.inference.diffusion_memory import _module_host_mib_on_cpu

    components = getattr(getattr(state, "pipe", None), "components", None) or {}
    in_ram = sum(
        _module_host_mib_on_cpu(module)
        for name, module in components.items()
        if str(name).startswith("text_encoder")
    )
    return min(int(priced), in_ram)


def media_owner_held_mib(owner: str) -> Optional[int]:
    """Admitted need less unused generation headroom while idle; None when unpriced or loading."""
    try:
        need = _media_records().get(owner)
        if not need:
            return None
        loading, generating = _media_busy(owner)
        if loading:
            return None
        if generating:
            return sum(map(int, need.values())) or None
        return sum(_weights_on_card_mib(owner, need, gpu) for gpu in need) or None
    except Exception:  # noqa: BLE001
        return None


def media_unallocated_mib() -> dict[int, int]:
    """{GPU: MiB} of media not yet allocated: idle headroom or a loading model."""
    try:
        held: dict[int, int] = {}
        idle: dict[int, int] = {}
        for owner, need in _media_records().items():
            loading = _media_busy(owner)[0]
            for gpu, mib in need.items():
                if loading:
                    held[gpu] = held.get(gpu, 0) + int(mib)
                else:
                    idle[gpu] = idle.get(gpu, 0) + _unallocated_when_loaded_mib(owner, need, gpu)
        for gpu, mib in idle.items():
            held[gpu] = held.get(gpu, 0) + mib - idle_cache_credit_mib(gpu, mib)
        return held
    except Exception as exc:  # noqa: BLE001
        logger.warning("gpu_residency: could not price the resident media models: %s", exc)
        return {}


def idle_cache_credit_mib(gpu: int, idle_headroom_mib: int) -> int:
    """CUDA graph pools are not credited: only their graphs reuse them."""
    if idle_headroom_mib <= 0:
        return 0
    torch = sys.modules.get("torch")
    try:
        if torch is None or not torch.cuda.is_initialized():
            return 0
        from core.inference.diffusion_memory import cuda_reusable_cache_bytes
        cached_mib = cuda_reusable_cache_bytes(_ordinal_for_physical(gpu)) // (1024 * 1024)
    except Exception:  # noqa: BLE001
        return 0
    return max(0, min(int(idle_headroom_mib), int(cached_mib)))


def outgoing_host_mib(own_pipe: Any = None, *, owner: str = arb.DIFFUSION) -> int:
    """Host RAM a media load unloads first (0 unless one model at a time); caller counts own_pipe, staging pool."""
    if current_policy() != "off":
        return 0
    try:
        held = arb.residents()
        total = 0
        other = arb.VIDEO if owner == arb.DIFFUSION else arb.DIFFUSION
        if other in held:
            from core.inference.diffusion_memory import _idle_pinned_pool_mib, pipeline_host_mib
            total += pipeline_host_mib(_media_pipe(other))
            if own_pipe is not None:
                total = max(0, total - _idle_pinned_pool_mib())
        if owner == arb.DIFFUSION:
            # An image model load also ends an idle H3 server.
            return total + server_host_mib({*held, owner}, idle_h3 = True)
        return total + server_host_mib({*held} - {owner})
    except Exception as exc:  # noqa: BLE001 - unsized: plan with what is free now, as before
        logger.debug("gpu_residency: could not size the outgoing models' RAM: %s", exc)
        return 0


# Held while a poll walks a pipeline: its references would keep weights through the unload's empty_cache().
_sizing_lock = threading.Lock()


def wait_for_sizing() -> None:
    """For an unload that already dropped its state: returns once no poll holds the model's weights."""
    with _sizing_lock:
        pass


def media_load_frees_host_mib() -> int:
    with _sizing_lock:
        return _media_load_frees_host_mib()


def _media_load_frees_host_mib() -> int:
    try:
        own = _media_pipe(arb.DIFFUSION) if arb.DIFFUSION in arb.residents() else None
        others = outgoing_host_mib(own)
        if own is None or current_policy() != "off":
            return others
        from core.inference.diffusion_memory import pipeline_host_mib

        return others + pipeline_host_mib(own)
    except Exception as exc:  # noqa: BLE001 - unsized: the list judges by what is free now, as before
        logger.debug("gpu_residency: could not size what a media load frees: %s", exc)
        return 0


# Rough CUDA context cost on the card that loads; uncounted, two identical cards would take turns.
_CUDA_CONTEXT_MIB = 400


def media_load_frees_vram_mib() -> dict[int, int]:
    """{physical GPU id: MiB} an image/video load frees first; must not import an engine or open a CUDA context."""
    freed: dict[int, int] = {}

    def add(report: Any, scale: int = 1) -> None:
        for gpu, amount in (report or {}).items():
            if amount > 0:
                freed[int(gpu)] = freed.get(int(gpu), 0) + int(float(amount) * scale)

    try:
        held = arb.residents()
        if not held or current_policy() != "off":
            return {}
        routes = sys.modules.get("routes.inference")
        if arb.CHAT in held and routes is not None:
            slots = sys.modules.get("core.inference.model_slots")
            kept = slots.resident() if slots else ()
            llamas = [routes.get_llama_cpp_backend(), *(slot.llama for slot in kept)]
            for llama in {id(llama): llama for llama in llamas}.values():
                if llama.is_loaded:
                    add(llama.gpu_footprint_gb(), 1024)
        if any(owner in held for owner in MEDIA_OWNERS):
            add(_own_cuda_mib())
        for owner in MEDIA_OWNERS:
            state = getattr(_media_engine(owner), "_state", None) if owner in held else None
            server = getattr(state, "server", None)
            if server is not None:
                card = getattr(state, "physical_gpu_id", None)
                if card is None:
                    card = getattr(state, "split_physical_gpu_id", None)
                add(server.reclaimable_params_vram_gb(card), 1024)
        return {gpu: mib + _CUDA_CONTEXT_MIB for gpu, mib in freed.items()}
    except Exception as exc:  # noqa: BLE001 - unsized: rank by what is free now, as before
        logger.debug("gpu_residency: could not size the VRAM a media load frees: %s", exc)
        return {}


def _own_cuda_mib() -> dict[int, int]:
    """MiB this process reserves for image/video models, excluding the always-loaded document embedder."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_initialized():
        return {}
    from utils.hardware import hardware as hw

    cards = hw.get_parent_visible_gpu_ids()[: int(torch.cuda.device_count())]
    kept: dict[int, int] = {}
    embedder = getattr(sys.modules.get("core.rag.embeddings"), "_model", None)
    for weight in embedder.parameters() if embedder is not None else ():
        if weight.device.type == "cuda":
            kept[weight.device.index] = kept.get(weight.device.index, 0) + weight.nbytes
    return {
        int(card): max(0, int(torch.cuda.memory_reserved(o)) - kept.get(o, 0)) >> 20
        for o, card in enumerate(cards)
    }


def outgoing_server_host_bytes() -> int:
    """Server processes only: an image model's page-locked RAM is already in this process's RSS (RssShmem)."""
    alone = current_policy() == "off"
    try:
        return server_host_mib({arb.VIDEO, *(arb.residents() if alone else ())}) << 20
    except Exception as exc:  # noqa: BLE001 - unsized: judge with what is free now, as before
        logger.debug("gpu_residency: could not size the outgoing models' RAM: %s", exc)
        return 0


def _media_pipe(owner: str) -> Any:
    return getattr(getattr(_media_engine(owner), "_state", None), "pipe", None)


def server_host_mib(owners: Iterable[str], *, idle_h3: bool = False) -> int:
    servers = []
    if arb.DIFFUSION in owners:
        servers.append(
            getattr(getattr(_media_engine(arb.DIFFUSION), "_state", None), "server", None)
        )
    if arb.VIDEO in owners:
        servers.append(getattr(_media_pipe(arb.VIDEO), "_unsloth_ltx25_encoder", None))
    if arb.VIDEO in owners or idle_h3:
        h3 = sys.modules.get("core.inference.video_minimax_h3")
        servers += [slot._server for slot in list(getattr(h3, "_LIVE_SLOTS", ()))]
    routes = sys.modules.get("routes.inference")
    if arb.CHAT in owners and routes is not None:
        servers += [routes.get_llama_cpp_backend(), routes._peek_inference_backend()]
        slots = sys.modules.get("core.inference.model_slots")
        for slot in slots.resident() if slots else ():
            servers += [slot.llama, slot.orchestrator]
    return sum(map(_private_host_mib, {_server_pid(s) or 0: s for s in servers}.values()))


def _server_pid(server: Any) -> Optional[int]:
    return getattr(getattr(server, "_process", None) or getattr(server, "_proc", None), "pid", None)


def _private_host_mib(server: Any) -> int:
    """Excludes the server's file pages: those already count as available."""
    pid = _server_pid(server)
    if not pid:
        return 0
    try:
        if sys.platform.startswith("linux"):
            # RssShmem has the weights the driver page-locked.
            with open(f"/proc/{pid}/status", encoding = "utf-8") as status:
                rss = {
                    ln.split(":")[0]: int(ln.split()[1]) for ln in status if ln.startswith("Rss")
                }
            shared = rss.get("RssShmem", 0)
            try:
                shared -= _ram_disk_kib(pid) if shared else 0
            except Exception:  # noqa: BLE001 - the maps are unreadable: count only what is surely its own
                shared = 0
            return (rss["RssAnon"] + max(0, shared)) >> 10
        import psutil

        info = psutil.Process(pid).memory_info()
        # Windows: the minimum of committed and in RAM. macOS rss includes file pages, so it counts nothing.
        return min(int(info.rss), int(getattr(info, "private", 0))) >> 20
    except Exception:  # noqa: BLE001 - gone or unreadable
        return 0


def _ram_disk_kib(pid: int) -> int:
    """KiB of RAM disk files pid maps: counted as its shared memory, but they outlive it."""
    from core.inference.diffusion_small_host import _RAM_FILESYSTEMS, _fs_type

    sizes: dict[str, int] = {}
    with open(f"/proc/{pid}/maps", encoding = "utf-8", errors = "replace") as maps:
        for line in maps:
            parts = line.split(None, 5)
            path = parts[5].rstrip("\n") if len(parts) == 6 else ""
            # "/dev/zero (deleted)" is page-locked memory, no file.
            if not path.startswith("/") or path.endswith(" (deleted)"):
                continue
            if not path.startswith("/dev/") or path.startswith("/dev/shm/"):
                start, end = parts[0].split("-")
                sizes[path] = sizes.get(path, 0) + (int(end, 16) - int(start, 16) >> 10)
    big = {path: kib for path, kib in sizes.items() if kib >= 16 << 10}
    return sum(kib for path, kib in big.items() if _fs_type(path) in _RAM_FILESYSTEMS)


def _media_engine(owner: str) -> Any:
    from core.inference.media_keepwarm import engine_if_imported
    return engine_if_imported(owner)


def _media_busy(owner: str) -> tuple[bool, bool]:
    """(loading, generating); unknown reads as busy, so it is never freed as idle."""
    try:
        engine = _media_engine(owner)
        if engine is None:
            return False, False
        loading = bool(engine.loading_repo_ids())
        progress = engine.generate_progress() or {}
        from core.inference.media_keepwarm import _TRACKERS

        tracker = _TRACKERS.get(owner)
        outstanding = bool(tracker is not None and tracker.outstanding())
        return loading, bool(progress.get("active")) or outstanding
    except Exception:  # noqa: BLE001
        return True, True


def media_load_need_mib(kind: str, request: Any, gpu_ordinal: Optional[int]) -> Optional[MediaNeed]:
    """MiB a media load holds, from disk files; None if unknown or automatic on several GPUs."""
    try:
        parent = _media_gpu_ids()
        alike = None
        if gpu_ordinal is None:
            alike = _alike_cards_without_torch() if len(parent) > 1 else None
            physical = parent[0] if len(parent) == 1 or alike else None
        else:
            physical = parent[gpu_ordinal] if 0 <= gpu_ordinal < len(parent) else None
        if physical is None:  # several GPUs and no pick, or a UUID/MIG mask with no numeric ids
            return None
        priced = {arb.DIFFUSION: _image_need, arb.VIDEO: _video_need}.get(kind, lambda *_: None)(
            request, gpu_ordinal
        )
        if priced is None or not priced[0] or priced[0] <= 0:
            return None
        weights, headroom = int(priced[0]), int(priced[1])
        if alike and alike[physical]["free_mib"] < weights + headroom:
            physical = max(alike, key = lambda gpu: alike[gpu]["free_mib"])
        return MediaNeed(
            {physical: weights + headroom},
            weights_mib = weights,
            headroom_mib = headroom,
            kind = _MEDIA_KIND[kind],
            **(priced[2] if len(priced) > 2 else {}),
        )
    except Exception as exc:  # noqa: BLE001 - an unpriced load is treated as not fitting
        logger.warning("gpu_residency: could not price the %s load: %s", kind, exc)
        return None


def _cached_pick(repo: str, filename: Optional[str]) -> Optional[str]:
    from pathlib import Path
    from utils.paths.path_utils import names_own_place

    local = Path(repo).expanduser()
    if local.is_file():
        return str(local)
    if not filename or names_own_place(filename) or ".." in Path(filename).parts:
        return None
    if local.is_dir():
        return str(local / filename) if (local / filename).is_file() else None
    from core.inference.diffusion import hub_cache_dir
    from core.inference.diffusion_prequant_cache import _local_file, _unreferenced_revisions

    for root in (hub_cache_dir(), None):
        # A load that fetches for itself pins the commit and writes no refs/main.
        for revision in (None, *_unreferenced_revisions(repo, root)):
            hit = _local_file(repo, filename, root, revision)
            if hit is not None:
                return hit
    return None


def _may_ask_hub(request: Any, repo: str) -> bool:
    from pathlib import Path
    from core.inference.diffusion_component_sizes import hub_disabled

    if getattr(request, "local_files_only", False) or hub_disabled():
        return False
    return not Path(repo).expanduser().exists()


def _pick_mib(request: Any, repo: str, filename: Optional[str]) -> Optional[int]:
    """Size on disk, else the size the load is about to download."""
    from core.inference.diffusion_memory import file_size_mib
    from utils.paths.path_utils import names_own_place

    path = _cached_pick(repo, filename)
    if path is not None:
        return file_size_mib(path)
    if not filename or names_own_place(filename) or not _may_ask_hub(request, repo):
        return None
    from core.inference.diffusion import _hub_file_size

    size = _hub_file_size(repo, filename, getattr(request, "hf_token", None))
    return max(1, size // (1024 * 1024)) if size else None


def _listed_weights(request: Any, fam: Any, kind: str, repo: str, base: str) -> dict[str, int]:
    """Weight files of ``base`` a load would download, dense ones included; {} when unknown."""
    from core.inference.diffusion import (
        DiffusionBackend as DB,
        _base_manifest_name,
        _explicit_pipeline_components,
        _modular_companions,
    )
    from core.inference.diffusion_families import MINIMAX_H3_IMAGE_FAMILY_NAME

    # Its text encoder comes from another repo, so this listing would be too small.
    if getattr(fam, "name", None) == MINIMAX_H3_IMAGE_FAMILY_NAME:
        return {}
    if not _may_ask_hub(request, base):
        return {}
    sizes: dict[str, dict[str, int]] = {}
    failures: list = []
    DB._estimate_download_bytes(
        base if kind == "pipeline" else repo,
        None,
        base,
        getattr(request, "hf_token", None),
        kind = kind,
        pipeline_components = _explicit_pipeline_components(fam),
        companion_components = _modular_companions(fam),
        base_manifest = _base_manifest_name(fam),
        file_sizes_out = sizes,
        failures_out = failures,
    )
    if failures:
        return {}
    suffixes = (".safetensors", ".bin", ".pt", ".ckpt")
    return {
        name: size
        for name, size in sizes.get(base, {}).items()
        if "/" in name and name.lower().endswith(suffixes)
    }


def _pipeline_complete(
    fam: Any,
    root: Any,
    *,
    without_transformer: bool = False,
    root_text_encoder_files: Any = (),
) -> bool:
    from core.inference.diffusion import _base_manifest_name, _fixed_component_folders
    from core.inference.diffusion_families import local_pipeline_components_are_complete

    excluded = ("transformer",) if without_transformer else ()
    # Pricing only: a cached pre-cast encoder this request loads stands in for the text_encoder/ shards.
    fixed = _fixed_component_folders(fam)
    if root_text_encoder_files and _root_text_encoder_bytes(fam, root, root_text_encoder_files):
        if fixed is None:
            # The check below skips an excluded component entirely, but its config is still read.
            import json
            from pathlib import Path

            try:
                payload = json.loads(
                    (Path(root) / "text_encoder" / "config.json").read_text(encoding = "utf-8")
                )
            except (OSError, ValueError):
                return False
            if not isinstance(payload, dict):
                return False
        excluded += ("text_encoder",)
    return local_pipeline_components_are_complete(
        root,
        _base_manifest_name(fam),
        excluded_components = excluded,
        fixed_component_folders = fixed,
    )


def _te_quant_request(request: Any) -> Optional[str]:
    return getattr(request, "require_cached_text_encoder", None) or getattr(
        request, "text_encoder_quant", None
    )


def _planned_root_text_encoder_files(
    fam: Any,
    request: Any,
    gpu_ordinal: Any = None,
    base: Any = None,
) -> dict:
    """{lowercased filename: cached copy or None} of the pre-cast root encoder; empty when it loads dense."""
    from core.inference.diffusion_device import resolve_diffusion_device_target
    from core.inference.diffusion_precision import resolve_te_quant_request
    from core.inference.diffusion_te_prequant import (
        TE_PREQUANT_SCHEMES,
        _cache_only_scope,
        te_candidate_filenames,
        te_prequant_sources_for_base,
    )

    try:
        planned, _auto = resolve_te_quant_request(
            _te_quant_request(request),
            getattr(fam, "te_quant_auto", None),
        )
        if planned not in TE_PREQUANT_SCHEMES:
            return {}
        target = (
            resolve_diffusion_device_target(ordinal = gpu_ordinal)
            if gpu_ordinal is not None
            else resolve_diffusion_device_target()
        )
        with _cache_only_scope(True):
            sources = te_prequant_sources_for_base(fam, base, te_quant_mode = planned, target = target)
        source = sources.get("text_encoder") if isinstance(sources, dict) else None
        if source is None:
            return {}
        names = te_candidate_filenames(source)
        if not names and getattr(source, "kind", None) == "path":
            names = (str(getattr(source, "location", "")).rsplit("/", 1)[-1],)
        kind = getattr(source, "kind", None)
        location = getattr(source, "location", None)
        if kind == "path":
            from pathlib import Path

            path = Path(os.path.expanduser(str(location or "")))
            if not location or not path.is_file():
                return {}
            return {str(name).lower(): str(path) for name in names if name}
        if kind == "repo":
            from core.inference.diffusion_prequant import _first_mirrored
            from core.inference.diffusion_te_prequant import (
                _cached_pick_path,
                _cached_qwen_encoder,
                te_candidate_is_readable,
                te_prequant_mirror_path,
            )

            if getattr(request, "require_cached_text_encoder", None):
                source = _cached_qwen_encoder(source, base, planned) or source
            if getattr(source, "cached_snapshot_path", None):
                # The loader pins this copy even after refs/main moved to a snapshot without it.
                pinned = _cached_pick_path(source)
                return {str(source.filename).lower(): pinned} if pinned else {}
            found = {}
            for name in names:
                if not name or not te_candidate_is_readable(name):
                    continue
                hit = (
                    te_prequant_mirror_path(location, name)
                    or _first_mirrored(location, [name], te_candidate_is_readable)
                    or _cached_pick(str(location), name)
                )
                if hit is not None:
                    found[str(name).lower()] = str(hit)
            return found
        return {str(name).lower(): None for name in names if name}
    except Exception as exc:  # noqa: BLE001 - an unresolvable request stays unpriced on dense side
        logger.warning("gpu_residency: could not resolve root text encoder files: %s", exc)
        return {}


def _root_text_encoder_bytes(
    fam: Any,
    root: Any,
    candidates: Any = None,
) -> int:
    from pathlib import Path

    if isinstance(candidates, dict):
        resolved = [path for path in candidates.values() if path]
        if resolved:
            try:
                return max(Path(path).stat().st_size for path in resolved)
            except OSError:
                return 0
    if candidates is not None:
        names = {str(name).lower() for name in candidates if name}
    else:
        from core.inference.diffusion_te_prequant import (
            TE_INT8_CONVROT_FILES,
            te_prequant_repo_stem,
        )

        names = {
            (te_prequant_repo_stem(str(row[2]), "text_encoder", scheme) + ext).lower()
            for row in getattr(fam, "te_prequant_repos", ()) or ()
            if len(row) >= 3 and row[1] == "text_encoder"
            for scheme in ("fp8", "int8")
            for ext in (".safetensors", ".pt")
        }
        convrot = TE_INT8_CONVROT_FILES.get(getattr(fam, "name", None), {}).get("text_encoder")
        if convrot:
            names.add(str(convrot[1]).lower())
    try:
        return max(
            (
                f.stat().st_size
                for f in Path(root).iterdir()
                if f.name.lower() in names and f.is_file()
            ),
            default = 0,
        )
    except OSError:
        return 0


def _auto_te_may_keep_bf16(
    fam: Any,
    request: Any,
    gpu_ordinal: Any = None,
) -> bool:
    """The loader keeps dense bf16 only on discrete VRAM; an unanswerable probe reads as True."""
    from core.inference.diffusion_precision import te_bf16_auto_wanted

    if not te_bf16_auto_wanted(
        _te_quant_request(request),
        getattr(fam, "name", None),
        getattr(fam, "te_quant_auto", None),
        "pipeline",
    ):
        return False
    try:
        from core.inference.diffusion_device import (
            diffusion_device_scope,
            resolve_diffusion_device_target,
        )
        from core.inference.diffusion_memory import snapshot_device_memory

        # The memory read follows the current CUDA device.
        with diffusion_device_scope(gpu_ordinal):
            target = (
                resolve_diffusion_device_target(ordinal = gpu_ordinal)
                if gpu_ordinal is not None
                else resolve_diffusion_device_target()
            )
            return snapshot_device_memory(target).memory_kind == "discrete_vram"
    except Exception:  # noqa: BLE001
        return True


def _prequant_transformer_bytes(
    fam: Any, request: Any, dirs: list, gpu_ordinal: Optional[int]
) -> Optional[int]:
    quant = str(getattr(request, "transformer_quant", None) or "auto").strip().lower()
    path = (getattr(request, "transformer_prequant_path", None) or "").strip()
    if quant not in ("auto", "int8", "fp8") or getattr(request, "loras", None):
        return None
    if not (path or getattr(fam, "prequant_repos", ())):
        return None
    if not any(_pipeline_complete(fam, d, without_transformer = True) for d in dirs):
        return None
    scheme = _planned_seed_scheme(fam, request, gpu_ordinal)
    if scheme and path:
        return os.path.getsize(os.path.expanduser(path))
    seed = _cached_seed_bytes(fam, request, scheme) if scheme else None
    if seed or (quant != "auto" and not path):
        return seed
    seed = _cached_seed_bytes(fam, request, "int8") or _cached_seed_bytes(fam, request, "fp8")
    bf16 = _bf16_component_bytes(fam, request.model_path, 0)
    return max(seed, bf16) if seed and bf16 else None


def _cached_seed_bytes(fam: Any, request: Any, scheme: str) -> Optional[int]:
    from core.inference.diffusion import DiffusionBackend as DB, _transformer_folder_complete
    from core.inference.diffusion_prequant import candidate_filenames_of, resolve_prequant_source

    try:
        source = resolve_prequant_source(
            fam, scheme, base_repo = getattr(request, "model_path", None)
        )
    except Exception:  # noqa: BLE001 - unresolved: unpriced, as before
        source = None
    location = (
        getattr(source, "location", None) if getattr(source, "kind", None) == "repo" else None
    )
    location = location or dict(getattr(fam, "prequant_repos", ()) or ()).get(scheme)
    # A root file the loader reads (int8 ConvRot or fp8), or anything under transformer/.
    names = set(candidate_filenames_of(source)) if source is not None else set()
    sizes: dict[str, int] = {}
    complete: list[bool] = []

    def grab(d):
        complete.append(_transformer_folder_complete(d / "transformer"))
        found = {
            rel: size
            for rel, size in DB._local_dir_weight_sizes(d, exclude_transformer = False).items()
            if rel.split("/", 1)[0] == "transformer" or rel in names
        }
        for rel, size in found.items():
            sizes[rel] = max(sizes.get(rel, 0), size)
        return found

    if location:
        DB._union_over_cached_revs(location, grab)
    # An interrupted download's shard is not a denoiser.
    folder = (
        sum(size for rel, size in sizes.items() if rel.startswith("transformer/"))
        if any(complete)
        else 0
    )
    # A .pt and its .safetensors successor may both be cached; the loader reads one.
    return folder or max((size for rel, size in sizes.items() if rel in names), default = 0) or None


def _bf16_component_bytes(fam: Any, repo: str, index: int) -> Optional[int]:
    """index: 0 denoiser, 1 text encoders."""
    from core.inference.diffusion_auto_policy import family_bf16_components_gb

    sizes = family_bf16_components_gb(fam, repo)
    return int(sizes[index] * 1e9) if sizes else None


def _mac_computes_in_fp32(gpu_ordinal: Optional[int]) -> bool:
    """On a Mac without bf16, a pre-cast file's dense tensors double."""
    try:
        import torch
        from core.inference.diffusion_device import resolve_diffusion_device_target
        target = (
            resolve_diffusion_device_target(ordinal = gpu_ordinal)
            if gpu_ordinal is not None
            else resolve_diffusion_device_target()
        )
    except Exception:  # noqa: BLE001 - unresolved: the engine choice already priced or refused it
        return False
    return (
        getattr(target, "device", None) == "mps" and getattr(target, "dtype", None) is torch.float32
    )


def _planned_seed_scheme(fam: Any, request: Any, gpu_ordinal: Optional[int]) -> Optional[str]:
    raw = getattr(request, "transformer_quant", None)
    path = getattr(request, "transformer_prequant_path", None)
    explicit = str(raw or "auto").strip().lower()
    if explicit != "auto" and not path:
        return explicit
    from core.inference.diffusion import get_diffusion_backend
    from core.inference.diffusion_precision import resolve_te_quant_request
    from core.inference.diffusion_te_prequant import _cache_only_scope

    local_files_only = bool(getattr(request, "local_files_only", False))
    with _cache_only_scope(local_files_only):
        te_quant, _auto = resolve_te_quant_request(
            _te_quant_request(request), getattr(fam, "te_quant_auto", None)
        )
        scheme = get_diffusion_backend()._pipeline_planned_denoiser_scheme(
            fam,
            base = request.model_path,
            kind = "pipeline",
            transformer_quant = raw,
            speed_mode = getattr(request, "speed_mode", None),
            memory_mode = getattr(request, "memory_mode", None),
            cpu_offload = bool(getattr(request, "cpu_offload", False)),
            transformer_prequant_path = path,
            gpu_ordinal = gpu_ordinal,
            repo_id = request.model_path,
            fast_accum = getattr(request, "transformer_quant_fast_accum", None),
            text_encoder_quant = te_quant,
            local_files_only = local_files_only,
        )
    return scheme if scheme in ("int8", "fp8") else None


def _image_need(request: Any, gpu_ordinal: Optional[int]) -> Optional[tuple]:
    """(weights MiB, headroom MiB[, planner inputs]), priced the way DiffusionBackend._plan_memory does."""
    from core.inference.diffusion import (
        DiffusionBackend as DB,
        _image_variant_hint,
        _references_unpriced,
        _single_file_fp8_upcast,
        resolve_model_kind,
    )
    from core.inference.diffusion_auto_policy import resident_bytes_from_declared
    from core.inference.diffusion_engine_router import (
        has_active_loras,
        mlx_load_blocker,
        predict_engine,
    )
    from core.inference.diffusion_families import (
        detect_family_for_pick,
        named_variant_base,
        prefer_ungated_mirror,
        resolve_base_repo,
    )
    from core.inference.diffusion_gguf_pipeline import whole_pipeline_gguf_resident_mib
    from core.inference.diffusion_hidream import HIDREAM_FAMILY_NAME, HIDREAM_LLAMA_BF16_BYTES
    from core.inference.diffusion_memory import (
        estimate_gguf_resident_mib,
        estimate_image_runtime_mib,
        estimate_safetensors_dense_mib,
    )
    from core.inference.diffusion_own_files import own_file_for, own_file_load
    from core.inference.mac_native_route import gguf_outgrows_torch, memory_is_picked
    from core.inference.sd_cpp_engine import ENGINE_DIFFUSERS, ENGINE_MLX, ENGINE_SD_CPP
    from core.inference.torch_free import torch_absent

    repo, name = request.model_path, request.gguf_filename
    if getattr(request, "text_encoder_file", None) or getattr(request, "vae_file", None):
        return None  # supplied companions are priced only at load, from their headers
    kind = resolve_model_kind(name, request.model_kind)
    fam = detect_family_for_pick(repo, name, request.family_override)
    if fam is None:
        return None
    own = own_file_for(fam, repo, name) if kind == "single_file" else None
    if own is not None:
        try:
            load = own_file_load(own, fam, request.base_repo)
        except ValueError:
            return None
        request, repo, name, kind = copy.copy(request), load["repo_id"], None, "pipeline"
        request.model_path, request.gguf_filename, request.base_repo = repo, None, None
        request.transformer_quant, request.transformer_prequant_path = own.scheme, own
    blocker = mlx_load_blocker(
        transformer_quant = getattr(request, "transformer_quant", None),
        text_encoder_quant = getattr(request, "text_encoder_quant", None),
    )
    outgrows_torch = gguf_outgrows_torch(
        fam,
        repo,
        name,
        model_kind = kind,
        base_repo = request.base_repo,
        with_loras = has_active_loras(getattr(request, "loras", None)),
        load_blocker = blocker,
        allow_oversized = bool(getattr(request, "allow_oversized_load", False)),
        allow_network = False,
        local_only = bool(getattr(request, "local_files_only", False)),
        gpu_ordinal = gpu_ordinal,
        memory_picked = memory_is_picked(request),
    )
    engine = predict_engine(
        fam,
        model_kind = kind,
        gpu_ordinal = gpu_ordinal,
        gguf_filename = name,
        engine = getattr(request, "engine", None),
        with_loras = has_active_loras(getattr(request, "loras", None)),
        mlx_blocker = blocker,
        **({"outgrows_torch": True} if outgrows_torch else {}),
    )
    if engine == ENGINE_MLX:
        return _mlx_image_need(request, fam)
    if engine == ENGINE_SD_CPP and torch_absent():
        return _native_image_need(request, fam, gpu_ordinal)
    if engine != ENGINE_DIFFUSERS:
        return None
    mib = 1024 * 1024
    extra: dict[str, Any] = {}
    if kind == "pipeline":
        base = repo
        files: dict[str, int] = {}
        dirs: list = []

        def grab(d):
            dirs.append(d)
            sizes = DB._local_dir_weight_sizes(d, exclude_transformer = False)
            for rel, size in sizes.items():
                files[rel] = max(files.get(rel, 0), size)
            return sizes

        DB._union_over_cached_revs(prefer_ungated_mirror(repo), grab)
        # A partial download would be priced as the whole pipeline.
        prequant = 0
        root_te_files = _planned_root_text_encoder_files(fam, request, gpu_ordinal, base)
        if not any(_pipeline_complete(fam, d, root_text_encoder_files = root_te_files) for d in dirs):
            prequant = _prequant_transformer_bytes(fam, request, dirs, gpu_ordinal)
            if prequant is None:
                # Every dense file it may fetch: never less than the quantized ones a load picks.
                files = _listed_weights(request, fam, kind, repo, repo)
                if not files:
                    logger.info(
                        "gpu_residency: %s is not a complete cached pipeline; unpriced", repo
                    )
                    return None
                prequant, root_te_files, dirs = 0, {}, []
            else:
                # Already at load width: never widened by the base's float32 factor.
                files = {
                    rel: size for rel, size in files.items() if not rel.startswith("transformer/")
                }
        te_root = max(
            (_root_text_encoder_bytes(fam, d, root_te_files or None) for d in dirs),
            default = 0,
        )
        if (prequant or (root_te_files and te_root)) and _mac_computes_in_fp32(gpu_ordinal):
            logger.info("gpu_residency: %s widens a pre-cast file to fp32 here; unpriced", repo)
            return None
        if root_te_files:
            if te_root:
                # At loaded width: Lumina's files are fp32.
                dense_te = (
                    resident_bytes_from_declared(
                        repo,
                        [item for item in files.items() if item[0].startswith("text_encoder/")],
                    )
                    or 0
                )
                files = {
                    rel: size
                    for rel, size in files.items()
                    if "/" in rel and not rel.startswith("text_encoder/")
                }
                encoder_bytes = te_root
                try:
                    from core.inference.diffusion_precision import (
                        resolve_te_quant_request,
                        te_bf16_auto_can_fetch,
                    )
                    from core.inference.diffusion_te_prequant import te_dense_sibling_gb

                    _planned, _auto = resolve_te_quant_request(
                        _te_quant_request(request),
                        getattr(fam, "te_quant_auto", None),
                    )
                    # The loader can fall back to a cached dense encoder for any request.
                    dense_cached = any(
                        _pipeline_complete(fam, d, without_transformer = True) for d in dirs
                    )
                    keep_bf16 = (
                        _auto
                        and not dense_cached
                        and te_bf16_auto_can_fetch(getattr(request, "local_files_only", False))
                        and _auto_te_may_keep_bf16(fam, request, gpu_ordinal)
                    )
                except Exception as exc:  # noqa: BLE001 - conservative fallback on resolver error
                    logger.warning(
                        "gpu_residency: could not resolve text encoder quant for %s: %s", repo, exc
                    )
                    dense_cached, keep_bf16 = True, False
                if dense_cached:
                    encoder_bytes = max(te_root, dense_te)
                elif keep_bf16:
                    bf16 = _bf16_component_bytes(fam, repo, 1)
                    if bf16 is None:
                        logger.info(
                            "gpu_residency: %s may load an unsized dense text encoder; unpriced",
                            repo,
                        )
                        return None
                    # The table counts every encoder; the dense siblings are still in files.
                    bf16 -= int(te_dense_sibling_gb(fam, "int8") * 1e9)
                    encoder_bytes = max(te_root, bf16)
                prequant += encoder_bytes
        elif te_root and not any(rel.startswith("text_encoder/") for rel in files):
            logger.info("gpu_residency: %s has no cached dense text encoder; unpriced", repo)
            return None
        files = {rel: size for rel, size in files.items() if "/" in rel}
        weights = (
            resident_bytes_from_declared(repo, files.items(), prequant_bytes = prequant) or 0
        ) // mib
    else:
        path = _cached_pick(repo, name)
        size = _pick_mib(request, repo, name)
        if size is None:
            return None
        whole = getattr(fam, "single_file_is_pipeline", False)
        if kind == "single_file":
            if path is None:
                return None  # only its header tells how wide it loads
            weights = estimate_safetensors_dense_mib(
                size, fp8_upcast = _single_file_fp8_upcast(path, fam)
            )
        elif whole:
            weights = (
                whole_pipeline_gguf_resident_mib(path) if path else None
            ) or estimate_gguf_resident_mib(size)
        else:
            weights = estimate_gguf_resident_mib(size)
        base = (request.base_repo or "").strip()
        if not base:
            from core.inference.diffusion_compat import klein_base_for_pick
            from hub.utils.companion_assets import read_companion_links

            linked = read_companion_links().get(str(repo).strip().lower()) or []
            base = linked[0] if linked else (named_variant_base(fam, repo, name) or "")
            base = klein_base_for_pick(fam, base, repo, name, allow_network = False)
        base = resolve_base_repo(fam, base)
        if not whole:
            sources = dict.fromkeys((prefer_ungated_mirror(base), base))
            companions = max(DB._companion_cache_bytes(source) for source in sources)
            encoders = max(DB._text_encoder_cache_bytes(source) for source in sources)
            if not companions:
                listed = _listed_weights(request, fam, kind, repo, base)
                companions = sum(listed.values())
                encoders = sum(n for f, n in listed.items() if f.startswith("text_encoder"))
            if not companions:
                return None
            weights = (weights or 0) + companions // mib
            if encoders:
                extra = {
                    "companion_mib": companions // mib,
                    "text_encoder_mib": min(encoders, companions) // mib,
                }
    if fam.name == HIDREAM_FAMILY_NAME:
        # Its Llama encoder lies in a repo of its own. Full size: a quantized one is smaller.
        llama = HIDREAM_LLAMA_BF16_BYTES // mib
        weights = (weights or 0) + llama
        if extra:
            extra["companion_mib"] += llama
            extra["text_encoder_mib"] += llama
    hint = _image_variant_hint(fam.name, name, repo, base)
    flat = estimate_image_runtime_mib(width = None, height = None, family = hint)
    activation = _measured_image_activation(fam, gpu_ordinal)
    extra["planner"] = {
        "runtime_headroom_mib": flat,
        "unpriced_reference_activation"
        if _references_unpriced(fam)
        else "calibrated_activation": activation,
    }
    if activation is None or has_active_loras(getattr(request, "loras", None)):
        return weights, flat, extra
    # 1 GiB more: a browser or a game takes graphics memory after the load.
    measured = max(activation.headroom(tiled = False), activation.max_canvas_mib) + 1024
    return weights, min(flat, measured), extra


def _measured_image_activation(fam: Any, gpu_ordinal: Optional[int]) -> Any:
    from core.inference.diffusion import _calibrated_activation
    from core.inference.diffusion_attention import read_only_sdpa_probe
    from core.inference.diffusion_device import (
        diffusion_device_scope,
        resolve_diffusion_device_target,
    )

    try:
        with diffusion_device_scope(gpu_ordinal), read_only_sdpa_probe():
            target = (
                resolve_diffusion_device_target(ordinal = gpu_ordinal)
                if gpu_ordinal is not None
                else resolve_diffusion_device_target()
            )
            return _calibrated_activation(
                fam, target, unpriced_references_ok = True, fp32_scaled = True
            )
    except Exception:  # noqa: BLE001
        return None


def _cached_native_file(repo: str, filename: str) -> Optional[str]:
    from core.inference.diffusion_families import prefer_ungated_mirror
    return _cached_pick(repo, filename) or _cached_pick(prefer_ungated_mirror(repo), filename)


def _native_files_mib(request: Any, files: Iterable[tuple[str, str]]) -> Optional[int]:
    from core.inference.diffusion_families import prefer_ungated_mirror
    sizes = [
        _pick_mib(request, r if _cached_pick(r, f) else prefer_ungated_mirror(r), f)
        for r, f in files
    ]
    return None if not sizes or None in sizes else sum(sizes)


def _native_image_need(request: Any, fam: Any, gpu_ordinal: Optional[int]) -> Optional[tuple]:
    from core.inference.diffusion_memory import estimate_image_runtime_mib, file_size_mib
    from core.inference.sd_cpp_backend import (
        SdCppDiffusionBackend,
        get_sd_cpp_backend,
        streamed_card_peak_mib,
    )

    repo, name = request.model_path, request.gguf_filename
    inner_dim = SdCppDiffusionBackend._flux2_inner_dim(repo, name, fam, None, allow_network = False)
    offline = bool(getattr(request, "local_files_only", False))
    specs = get_sd_cpp_backend()._asset_specs(repo, name, fam, inner_dim, local_only = offline)
    weights = _native_files_mib(request, ((r, f) for r, f, _kind in specs))
    headroom = estimate_image_runtime_mib(width = None, height = None, family = fam.name)
    if weights is None:
        return None
    files = SimpleNamespace(**{kind: _cached_native_file(r, f) for r, f, kind in specs})
    if None in vars(files).values():
        return weights, headroom
    peak = streamed_card_peak_mib(
        files, getattr(request, "memory_mode", None), gpu_ordinal, fam.name
    )
    if peak is not None and peak < weights + headroom:
        # Nothing but the VAE stays between two pictures: the rest is room for the next one.
        vae = file_size_mib(files.vae) or 1
        return vae, peak - vae, {"streams": True}
    return weights, headroom


def _mlx_image_need(request: Any, fam: Any) -> Optional[tuple[int, int]]:
    from core.inference.diffusion_families import resolve_base_repo
    from core.inference.mlx_diffusion_backend import (
        decode_headroom_bytes,
        dense_bit_options,
        fetch_base_snapshot,
        get_mlx_diffusion_backend,
        mlx_config_for_base,
        plan_for_load,
        resolve_variant_base,
    )

    gguf = _cached_pick(request.model_path, request.gguf_filename)
    if gguf is None:
        return None
    base = resolve_base_repo(fam, request.base_repo)
    if not request.base_repo:
        base = resolve_variant_base(
            request.model_path,
            fam,
            None,
            request.gguf_filename,
            fallback = base,
            local_files_only = True,
        )
    base_dir = fetch_base_snapshot(base, None, local_files_only = True)
    headroom = decode_headroom_bytes(get_mlx_diffusion_backend()._rt())
    plan = plan_for_load(
        gguf,
        base_dir,
        headroom_bytes = headroom,
        dense_options = dense_bit_options(fam, mlx_config_for_base(fam, base)),
    )
    if plan.source != "plan":
        return None
    mib = 1024 * 1024
    # Tiled peak suffices: the renderer tiles once the pool cannot take an untiled decode.
    return (plan.planned_bytes - headroom) // mib, -(-headroom // mib)


def _video_need(request: Any, gpu_ordinal: Optional[int]) -> Optional[tuple[int, int]]:
    from core.inference.diffusion_component_sizes import video_components_gb
    from core.inference.diffusion_memory import (
        estimate_gguf_resident_mib,
        estimate_safetensors_dense_mib,
        estimate_video_runtime_mib,
        file_size_mib,
    )
    from core.inference import video_sd_cpp
    from core.inference.video import _detect_load_family, resolve_video_model_kind
    from core.inference.video_families import resolve_video_base_repo
    from core.inference.video_minimax_h3 import is_h3_native
    from core.inference.video_moe_pair import moe_partner_filename
    from core.inference.video_release_files import local_partner

    repo, name = request.model_path, request.gguf_filename
    kind = resolve_video_model_kind(name, request.model_kind)
    fam = _detect_load_family(
        repo, name, request.family_override, request.display_repo_id, request.model_kind
    )
    if fam is None or is_h3_native(fam, kind):
        return None  # H3 native runs its own server processes, priced elsewhere
    native = video_sd_cpp.runs_natively(fam, kind)
    gb = 1000.0**3 / (1024 * 1024)  # MiB per GB of the family tables
    if native:
        fam = video_sd_cpp.native_family(fam, kind)
        weights = _native_files_mib(
            request,
            ((item.repo, item.filename) for item in video_sd_cpp.native_files(fam, repo, name)),
        )
        if weights is None:
            return None
    elif kind == "pipeline":
        components = video_components_gb(fam, repo, allow_hub = False)
        if components is None:
            return None
        weights = int(sum(components) * gb)
    else:
        sizes = [_pick_mib(request, repo, name)]
        if getattr(fam, "is_moe", False):
            beside = local_partner(repo, name)
            sizes.append(
                file_size_mib(beside)
                if beside
                else _pick_mib(request, repo, moe_partner_filename(name))
            )
        components = video_components_gb(
            fam, resolve_video_base_repo(fam, request.base_repo, repo), allow_hub = False
        )
        if None in sizes or components is None:
            return None
        price = estimate_gguf_resident_mib if kind == "gguf" else estimate_safetensors_dense_mib
        weights = sum(price(s) for s in sizes) + int((components[1] + components[2]) * gb)
    width, height, frames = _largest_offered_clip(fam)
    return weights, estimate_video_runtime_mib(width = width, height = height, num_frames = frames)


def _largest_offered_clip(fam: Any) -> tuple[int, int, int]:
    """The largest size and longest duration the Video page lists, at the family's own frame rate."""
    width, height = max(fam.resolution_presets, key = lambda size: size[0] * size[1])
    frames = int(fam.default_num_frames)
    seconds = max(getattr(fam, "duration_presets", None) or (0,))
    if seconds:
        # As the page rounds it (videoDurationOptions).
        step, offset = max(1, fam.frame_step), max(1, fam.frame_offset)
        listed = max(1, int((seconds * fam.default_fps - offset) / step + 0.5)) * step + offset
        frames = max(frames, min(listed, fam.max_num_frames or listed))
    return width, height, frames


def _on_metal() -> bool:
    try:
        from utils.hardware import DeviceType, get_device
        return get_device() == DeviceType.MLX
    except Exception:  # noqa: BLE001
        return False


def shared_metal_headroom_bytes() -> Optional[int]:
    """Apple GPU headroom less resident MLX chat growth; None unless priced media is on Metal."""
    if not metal_media_priced():
        return None
    import psutil
    from core.inference.llama_cpp import _apple_wired_headroom_bytes

    wired = _apple_wired_headroom_bytes()
    if wired is None:
        return None
    pool = min(wired, int(psutil.virtual_memory().available))
    return max(0, pool - (_mlx_chat_unallocated_mib() or 0) * 1024 * 1024)


def metal_media_priced() -> bool:
    """Priced media on Metal reserved only the tiled decode, so it must tile."""
    return _on_metal() and bool(media_held_mib())


def _metal_pool() -> tuple[Optional[dict[int, dict]], Optional[str]]:
    """Unified memory as GPU 0: wired headroom capped at available RAM (both exclude loaded models)."""
    try:
        import psutil
        from core.inference.llama_cpp import _apple_wired_headroom_bytes

        wired = _apple_wired_headroom_bytes()
        available = int(psutil.virtual_memory().available)
    except Exception as exc:  # noqa: BLE001
        logger.warning("gpu_residency: Metal memory probe failed: %s", exc)
        return None, "probe_error"
    if wired is None or available <= 0:
        return None, "probe_error"
    return {0: {"free_mib": min(wired, available) // (1024 * 1024), "metal": True}}, None


_SYSFS_ROOT = "/sys"


def _linux_rocm_apu_ids() -> set[int]:
    if not sys.platform.startswith("linux"):
        return set()
    try:
        from core.inference.llama_cpp import LlamaCppBackend
        from utils.hardware.hardware import (
            _rocm_device_ordinal_active,
            _rocm_visibility_masks_are_stacked,
        )

        if _rocm_device_ordinal_active() or _rocm_visibility_masks_are_stacked():
            return set()
        physical_ids = LlamaCppBackend._resolve_visible_physical_ids()
        # HIP skips repeated IDs, but llama.cpp's resolver retains them.
        if physical_ids and len(set(physical_ids)) != len(physical_ids):
            return set()
        return set(LlamaCppBackend._rocm_unified_memory_gpu_ids())
    except Exception:  # noqa: BLE001
        return set()


def _amd_apu_pool(gpu: int) -> Optional[dict]:
    try:
        from core.inference.llama_cpp import LlamaCppBackend
        from core.inference.video_minimax_h3 import amdgpu_gtt_reading, amdgpu_vram_free_bytes
        from utils.hardware.hardware import _rocm_kfd_gpu_pci_ids

        pci_ids = _rocm_kfd_gpu_pci_ids()
        if not 0 <= gpu < len(pci_ids):
            return None
        slot = pci_ids[gpu].lower()
        gtt_free, gtt_known = amdgpu_gtt_reading(slot, _SYSFS_ROOT)
        vram_free = amdgpu_vram_free_bytes(slot, _SYSFS_ROOT)
        available = LlamaCppBackend._available_system_memory_mib()
    except Exception as exc:  # noqa: BLE001
        logger.warning("gpu_residency: AMD APU memory probe failed: %s", exc)
        return None
    if gtt_free is None or not gtt_known or vram_free is None or available is None:
        return None
    mib = 1024 * 1024
    return {
        "free_mib": vram_free // mib + min(gtt_free // mib, max(int(available), 0)),
        "apu_pool": True,
    }


def _pool_without_torch() -> Optional[dict[int, dict]]:
    from core.inference.llama_cpp import LlamaCppBackend
    from core.inference.sd_cpp_args import metal_without_torch

    if metal_without_torch():
        return _metal_pool()[0]
    cards = [card for card in LlamaCppBackend._get_gpu_memory() if card[2] > 0]
    if len(cards) != 1:
        from core.inference.diffusion_device import torchless_cuda_cards

        # In the order of a picked card's number; other makers' cards have no shared numbering.
        by_id = {int(card[0]): card for card in cards}
        cards = [by_id.get(card["index"]) for card in torchless_cuda_cards() or ()]
        if len(cards) < 2 or None in cards:
            return None
    return {
        int(gpu): {"free_mib": int(free), "total_mib": int(total)} for gpu, free, total in cards
    }


def _alike_cards_without_torch() -> Optional[dict[int, dict]]:
    """Free memory of each card when Studio left the choice to the engine: it takes the first, or if that lacks
    room the emptiest."""
    from core.inference.diffusion_device import auto_cuda_ranking_possible
    from core.inference.torch_free import torch_absent

    return _pool_without_torch() if torch_absent() and auto_cuda_ranking_possible() else None


def _media_gpu_ids() -> list[int]:
    from core.inference.torch_free import torch_absent
    from utils.hardware.hardware import get_parent_visible_gpu_ids

    if not torch_absent() and (intel := _intel_pool()):
        return list(intel)
    parent = list(get_parent_visible_gpu_ids() or ())
    return parent or (list(_pool_without_torch() or ()) if torch_absent() else [])


def _intel_pool() -> Optional[dict[int, dict]]:
    """The one Intel GPU PyTorch sees, under the chat engine's number; None when it is not certain."""
    from utils.hardware import DeviceType, get_device

    torch = sys.modules.get("torch")
    if get_device() != DeviceType.XPU or torch is None:
        return None
    from core.inference.diffusion_memory import _is_wsl2, _xpu_memory
    from core.inference.host_pinning import xpu_is_integrated
    from core.inference.llama_cpp import _INTEL_GPU_NAME_RE, LlamaCppBackend
    from utils.hardware.hardware import get_parent_visible_gpu_ids

    if torch.xpu.device_count() != 1:
        return None
    integrated = xpu_is_integrated()
    # Only native Linux says how much of the shared RAM is free.
    if integrated and (not sys.platform.startswith("linux") or _is_wsl2()):
        return None
    free, total = _xpu_memory()
    if free is None or not total:
        return None
    if LlamaCppBackend._is_vulkan_backend():
        seen = LlamaCppBackend._run_vulkan_probe()
        ours = [
            card["index"]
            for card in seen
            if card["is_igpu"] == integrated and _INTEL_GPU_NAME_RE.search(card["name"])
        ]
    else:
        seen, ours = LlamaCppBackend._get_gpu_memory(for_llama_server = True), []
    if len(ours) != 1 and seen:
        return None
    gpu = ours[0] if ours else next(iter(get_parent_visible_gpu_ids() or ()), 0)
    row: dict[str, Any] = {"free_mib": free, "total_mib": total}
    if integrated:
        row["apu_pool"] = True
    return {gpu: row}


def _free_mib_by_gpu() -> tuple[Optional[dict[int, dict]], Optional[str]]:
    from core.inference.torch_free import torch_absent

    try:
        from utils.hardware import (
            DeviceType,
            device_free_vram_gb,
            get_device,
            get_visible_gpu_utilization,
        )

        if get_device() == DeviceType.MLX:
            return _metal_pool()
        if get_device() != DeviceType.CUDA:
            rows = _pool_without_torch() if torch_absent() else _intel_pool()
            return rows, None if rows else "non_accelerator"
        util = get_visible_gpu_utilization() or {}
    except Exception as exc:  # noqa: BLE001
        logger.warning("gpu_residency: GPU probe failed: %s", exc)
        return None, "probe_error"
    if util.get("index_kind") != "physical":
        return None, "unmapped_gpus"
    rows: dict[int, dict] = {}
    apus = _linux_rocm_apu_ids() if util.get("backend") == "rocm" else set()
    for device in util.get("devices") or ():
        total_gb, free_gb = device.get("vram_total_gb"), device_free_vram_gb(device)
        if device["index"] in apus:
            pool = _amd_apu_pool(device["index"])
            if pool is not None:
                rows[device["index"]] = pool
                continue
        if device.get("unified_memory") or device.get("shared_memory") or not total_gb:
            rows[device["index"]] = {"unified": True}
            continue
        if free_gb is None:
            continue
        total = int(total_gb * 1024)
        rows[device["index"]] = {
            "free_mib": int(free_gb * 1024),
            "total_mib": total,
        }
    return rows, None


def _apu_media_memory(gpu: int):
    from core.inference.diffusion_memory import DeviceMemory, _cuda_memory_reading

    intel = (_intel_pool() or {}).get(gpu)
    if intel is not None:
        return DeviceMemory("xpu", "xpu", "unified_memory", intel["free_mib"], intel["total_mib"])
    ordinal = _ordinal_for_physical(gpu)
    free, total, kind, _ = _cuda_memory_reading("rocm", ordinal = ordinal)
    if free is None or total is None:
        return None
    return DeviceMemory("rocm", f"cuda:{ordinal}", kind, free, total)


def _keeps_transformer_resident(need: MediaNeed, gpu: int, free_mib: int, total_mib: int) -> bool:
    """The diffusion planner's verdict: "fits" never means streaming weights."""
    if getattr(need, "streams", False):
        return True
    from core.inference.diffusion_memory import (
        DeviceMemory,
        plan_diffusion_memory,
        plan_keeps_transformer_resident,
    )

    ordinal = _ordinal_for_physical(gpu)
    plan = plan_diffusion_memory(
        target = SimpleNamespace(supports_model_cpu_offload = True),
        device_memory = DeviceMemory("cuda", f"cuda:{ordinal}", "discrete_vram", free_mib, total_mib),
        model_dense_mib = need.weights_mib,
        companion_dense_mib = need.companion_mib,
        text_encoder_dense_mib = need.text_encoder_mib,
        **(need.planner or {"runtime_headroom_mib": need.headroom_mib}),
        # Planned as auto: Balanced and Low VRAM hold less than a resident auto plan.
        requested_mode = None,
    )
    return plan_keeps_transformer_resident(plan)


def _ordinal_for_physical(gpu: int) -> int:
    try:
        from utils.hardware.hardware import get_parent_visible_gpu_ids
        parent = list(get_parent_visible_gpu_ids() or ())
        return parent.index(gpu) if gpu in parent else gpu
    except Exception:  # noqa: BLE001
        return gpu


def _fit_margin_mib(need_mib: dict, row: dict) -> int:
    """For a picture or video model on a card of its own: what its loader keeps free when it is alone there."""
    total, kind = row.get("total_mib"), getattr(need_mib, "kind", None)
    if not total or row.get("metal") or row.get("apu_pool"):
        return FIT_MARGIN_MIB
    # A full card on Windows spills into shared memory without an error.
    if kind == "video" or (
        kind == "image" and sys.platform == "win32" and not getattr(need_mib, "streams", False)
    ):
        from core.inference.diffusion_memory import discrete_reserve_mib
        return max(FIT_MARGIN_MIB, discrete_reserve_mib(total))
    return FIT_MARGIN_MIB


def can_load_alongside(owner: str, need_mib: Optional[dict]) -> tuple[bool, dict]:
    if not need_mib:
        return False, {"reason": "estimate_unavailable"}
    rows, reason = _free_mib_by_gpu()
    if rows is None:
        return False, {"reason": reason}
    records = _media_records()
    own = records.get(owner)
    # Live free VRAM misses weights a loading resident has not allocated yet.
    loading = {name for name in records if name != owner and _media_busy(name)[0]}
    info: dict[str, Any] = {"need_mib": {}, "free_mib": {}, "short_mib": {}, "reason": "fits"}
    kind = getattr(need_mib, "kind", None)
    for gpu, mib in need_mib.items():
        row = rows.get(gpu)
        if row is None:
            return False, {"reason": "gpu_unknown", "gpu": gpu}
        if row.get("unified"):
            return False, {"reason": "unified_memory", "gpu": gpu}
        free = row["free_mib"]
        others = [(name, need) for name, need in records.items() if name != owner and gpu in need]
        free -= sum(int(need[gpu]) for name, need in others if name in loading)
        # Idle headroom is unallocated, minus what the allocator caches (counted used in free_mib).
        idle = sum(
            _unallocated_when_loaded_mib(name, need, gpu)
            for name, need in others
            if name not in loading
        )
        free -= idle - (0 if row.get("metal") else idle_cache_credit_mib(gpu, idle))
        if row.get("metal"):
            free -= _mlx_chat_unallocated_mib() or 0
        free += getattr(need_mib, "credit_mib", 0)
        if own is not None and gpu in own:
            free += _weights_on_card_mib(owner, own, gpu)
        info["need_mib"][gpu], info["free_mib"][gpu] = int(mib), max(free, 0)
        short = mib + _fit_margin_mib(need_mib, row) - free
        if kind in ("image", "video") and row.get("apu_pool"):
            from core.inference.diffusion_memory import (
                DEFAULT_BASE_OVERHEAD_MIB,
                _safe_device_budget_mib,
            )

            memory = _apu_media_memory(gpu)
            if memory is None:
                return False, {"reason": "probe_error", "gpu": gpu}
            adjustment = free - row["free_mib"]
            if memory.is_unified:
                budget = _safe_device_budget_mib(memory, free_adjustment_mib = adjustment)
                weight_need = need_mib.weights_mib + DEFAULT_BASE_OVERHEAD_MIB
                if weight_need - budget > max(short, 0):
                    info["need_mib"][gpu], info["free_mib"][gpu] = weight_need, budget
                    short = weight_need - budget
            elif (
                short <= 0
                and kind == "image"
                and not _keeps_transformer_resident(
                    need_mib, gpu, max(0, memory.free_mib + adjustment), memory.total_mib
                )
            ):
                info["reason"] = "would_stream"
                return False, info
        if short > 0:
            info["short_mib"][gpu] = int(short)
            info["reason"] = "short"
    if info["short_mib"]:
        return False, info
    if kind == "image":
        for gpu in [g for g in need_mib if not (rows[g].get("metal") or rows[g].get("apu_pool"))]:
            if not _keeps_transformer_resident(
                need_mib, gpu, info["free_mib"][gpu], rows[gpu]["total_mib"]
            ):
                info["reason"] = "would_stream"
                return False, info
    return True, info


def chat_load_in_flight() -> bool:
    """A chat load's GPUs are unknown before launch, so it overlaps all."""
    try:
        return _chat_loading()
    except Exception:  # noqa: BLE001
        return False


def _chat_loading() -> bool:
    from core.inference import llama_keepwarm, model_slots
    from core.inference.llama_cpp import chat_load_active
    return bool(
        (llama_keepwarm._load_lock.locked() and not image_swap_owns_chat_load_gate.get())
        or chat_load_active()
        or model_slots.loading is not None
    )


def chat_growth_unpriced() -> bool:
    return _on_metal() and _mlx_chat_unallocated_mib() is None


def _mlx_chat_unallocated_mib() -> Optional[int]:
    """MiB priced but not allocated yet by resident MLX chat models; None if any is unpriced."""
    total = 0
    try:
        from core.inference import model_slots, orchestrator
        for orch in [
            orchestrator._inference_backend,
            *(s.orchestrator for s in model_slots.resident()),
        ]:
            mib = _orch_unallocated_mib(orch)
            if mib is None:
                return None
            total += mib
        return total
    except Exception:  # noqa: BLE001
        return None


def _orch_unallocated_mib(orch) -> Optional[int]:
    total = 0
    for entry in list((getattr(orch, "models", None) or {}).values()):
        if isinstance(entry, dict) and entry.get("is_mlx"):
            growth = entry.get("mlx_growth")
            if growth is None:
                return None
            rows = max(1, int(orch.effective_parallel_slots), int(growth.get("slots", 1)))
            priced = growth["mib"] + (rows - 1) * growth["row_mib"]
            at_load, now = growth.get("footprint_mib"), mlx_worker_footprint_mib(orch)
            grown = now - at_load if at_load is not None and now is not None else 0
            total += max(0, priced - max(0, grown))
    return total


def mlx_replaced_credit_mib(orch) -> int:
    """Each load spawns a new worker, so the replaced MLX model's memory returns."""
    try:
        if not any(
            isinstance(e, dict) and e.get("is_mlx")
            for e in list((getattr(orch, "models", None) or {}).values())
        ):
            return 0
        return (mlx_worker_footprint_mib(orch) or 0) + (_orch_unallocated_mib(orch) or 0)
    except Exception:  # noqa: BLE001
        return 0


def mlx_cache_bounded(entry: dict, slots: int = 1) -> bool:
    """Batched vision rows drop the window that bounds the MLX cache."""
    if slots > 1 and entry.get("context_unbounded_when_batched"):
        return False
    return entry.get("context_length_enforced") is True or bool(entry.get("mlx_context_budget"))


def mlx_slots_outgrow_price(orch, n_parallel) -> bool:
    try:
        from core.inference.llama_server_args import clamp_parallel_slots
        entry = (getattr(orch, "models", None) or {}).get(orch.active_model_name or "") or {}
        return bool(
            _on_metal()
            and entry.get("is_mlx")
            and media_held_mib()
            and clamp_parallel_slots(n_parallel) > int(orch.effective_parallel_slots)
        )
    except Exception:  # noqa: BLE001
        return False


def mlx_worker_footprint_mib(orch) -> Optional[int]:
    proc = getattr(orch, "_proc", None)
    if proc is None or proc.pid is None:
        return None
    from core.inference.llama_cpp import LlamaCppBackend

    usage = LlamaCppBackend._darwin_rusage(proc.pid)
    return None if usage is None else usage[1] // (1024 * 1024)


_CHAT_LOADING_MESSAGE = (
    "Unsloth Studio is loading a chat model on this GPU. Retry once it has finished loading."
)


class ChatLoadInFlightRefusal(Exception):
    """Retryable, unlike the Always refusal: the chat load's size isn't known yet."""

    def __init__(self) -> None:
        super().__init__(_CHAT_LOADING_MESSAGE)

    def as_http_exception(
        self,
        path: Optional[str] = None,
        *,
        openai_errors: bool = False,
    ):
        return chat_loading_http_exception(path, openai_errors = openai_errors)


def chat_loading_http_exception(path: Optional[str] = None, *, openai_errors: bool = False):
    from fastapi import HTTPException
    from utils.api_errors import error_body_for_path

    retry_after = K3_RETRY_AFTER_S
    if openai_errors and not (path and path.startswith("/v1/")):
        path = "/v1/"
    detail = (
        error_body_for_path(path, _CHAT_LOADING_MESSAGE, status = 409, code = "gpu_busy", param = "model")
        if path and path.startswith("/v1/")
        else {"error": "gpu_busy", "message": _CHAT_LOADING_MESSAGE, "retry_after": retry_after}
    )
    return HTTPException(status_code = 409, detail = detail, headers = {"Retry-After": str(retry_after)})


def _gb(mib: int) -> str:
    return f"{mib / 1024:.1f}"


def need_free_refusal(info: dict, slots: list[dict]) -> Exception:
    from utils.account_context import is_owner_context

    short = info.get("short_mib") or {}
    gpu = max(short, key = short.get) if short else None
    if gpu is None or not is_owner_context():
        # No numbers (masked host, unified memory, probe error) or a managed account: plain refusal.
        return arb.refusal_for(slots)
    message = (
        f"This model needs about {_gb(info['need_mib'][gpu])} GB of GPU memory, and {_gb(info['free_mib'][gpu])} GB "
        "is free next to the models already loaded. Keep multiple models loaded is set to Always, so nothing is "
        "unloaded to make room. Unload one of them, or choose When they fit."
    )
    first = slots[0] if slots else {}
    return arb.MultiModelAlwaysRefusal(
        message, kind = first.get("kind"), model = first.get("model") or None
    )


def foreign_on(owner: str, account_id: Optional[str]) -> int:
    """Generations another account runs on owner's model; only these block evicting it."""
    try:
        if owner == arb.CHAT:
            from state import active_generations
            return active_generations.foreign_count(account_id)
        if owner == arb.DIFFUSION:
            from hub.services.models import account_access
            if account_access.generation_is_foreign("diffusion", riders = True):
                return 1
            return 0
        if owner == arb.VIDEO:
            import sys

            video = sys.modules.get("core.inference.video")
            from hub.services.models.account_access import _video_holders

            return int(any(holder != account_id for holder in _video_holders(video)))
    except Exception as exc:  # noqa: BLE001 - unknown reads as busy, so nothing is torn down under a stream
        logger.warning("gpu_residency: could not count generations on %s: %s", owner, exc)
        return 1
    return 0


def _overlap_view(owner: str) -> dict[str, Optional[frozenset[int]]]:
    """Refine an unknown CHAT claim for this media decision only, never across reloads."""
    view = arb._view()
    if owner not in MEDIA_OWNERS or view.get(arb.CHAT, ...) is not None:
        return view
    try:
        from core.inference import model_slots

        routes = sys.modules.get("routes.inference")
        if routes is None or _chat_loading() or model_slots.stuck or model_slots.holds_vram():
            return view
        worker = model_slots.in_slot(None, routes._peek_inference_backend)
        if worker is not None and (
            worker.active_model_name or worker.loading_models or worker.is_worker_alive()
        ):
            return view
        llama = model_slots.in_slot(None, routes.get_llama_cpp_backend)
        ids = llama.confirmed_gpu_ids()
        if ids:
            view[arb.CHAT] = ids
    except Exception:  # noqa: BLE001 -- unknown placement overlaps every GPU
        pass
    return view


def _overlaps(gpus: Optional[Iterable[int]], target: Optional[Iterable[int]]) -> bool:
    return gpus is None or target is None or bool(set(gpus) & set(target))


def _record_evicted(slots: list[dict], evicted: Optional[list], freed: list[str]) -> None:
    try:
        from core.inference.api_monitor import api_monitor
    except Exception:  # noqa: BLE001
        api_monitor = None
    arb.note_evictions(slots, evicted)
    for slot, shown in zip(slots, arb.public_slots(slots)):
        freed.append(slot.get("model") or slot.get("kind") or "")
        if api_monitor is not None and (shown["model"] or not slot.get("model")):
            model = shown["model"] or shown["kind"]
            try:
                api_monitor.record_lifecycle(event = "unload", model = model, reason = "evicted")
            except Exception:  # noqa: BLE001
                pass


def _evict_resident(
    name: str, acting: Optional[str], evicted: Optional[list], freed: list[str]
) -> None:
    """Caller holds the arbiter lock."""
    busy = foreign_on(name, acting)
    if busy:
        raise arb.GpuBusyForAnotherAccountError(name, busy)
    slots = arb.resident_slots(name) or [{"kind": _MEDIA_KIND.get(name, "chat"), "model": ""}]
    logger.info("gpu_arbiter: evicting %s to make room", name)
    arb._EVICTORS[name]()
    arb._drop_resident(name)
    _record_evicted(slots, evicted, freed)


def _free_steps(
    owner: str,
    gpu_ids: Optional[Iterable[int]],
    reason: str,
    evicted: Optional[list],
    *,
    need_mib: Optional[dict] = None,
    short_mib: int = 0,
    acting: Optional[str] = None,
    media_only: bool = False,
) -> list[str]:
    """Caller holds the lock. Frees gpu_ids cheapest first, active chat last, until it fits (unpriced: one step)."""
    target = set(gpu_ids) if gpu_ids is not None else None
    freed: list[str] = []

    def done() -> bool:
        if need_mib:
            return can_load_alongside(owner, need_mib)[0]
        return bool(freed)

    def overlapping() -> list[str]:
        return [
            n for n, gpus in _overlap_view(owner).items() if n != owner and _overlaps(gpus, target)
        ]

    # Residents still loading can't be sized.
    for name in overlapping():
        if media_only and name not in MEDIA_OWNERS:
            continue
        loading = (
            chat_load_in_flight()
            if name == arb.CHAT
            else name in MEDIA_OWNERS and _media_busy(name)[0]
        )
        if loading:
            _evict_resident(name, acting, evicted, freed)
    if freed and done():
        return freed
    # Idle H3 video servers sit outside every owner's teardown.
    video_gpus = arb._view().get(arb.VIDEO, ...)
    if owner != arb.VIDEO and (video_gpus is ... or _overlaps(video_gpus, target)):
        try:
            from core.inference.video_minimax_h3 import release_h3_native_servers
            if release_h3_native_servers(reason):
                freed.append("video-server")
        except Exception as exc:  # noqa: BLE001
            logger.warning("gpu_residency: could not release the idle video server: %s", exc)
        if freed and done():
            return freed
    # Known sizes only: an unsized load stops after one step, which must stay the whole model.
    if (
        (need_mib or short_mib)
        and arb.DIFFUSION in overlapping()
        and not any(_media_busy(arb.DIFFUSION))
    ):
        try:
            from core.inference.diffusion_te_residency import lend_from_loaded_engine
            if lend_from_loaded_engine(reason, at_least_mib = int(short_mib or 0)) > 0:
                freed.append("image-text-encoders")
        except Exception as exc:  # noqa: BLE001
            logger.warning("gpu_residency: could not stream the image text encoders: %s", exc)
        if freed and done():
            return freed
    for name in overlapping():
        if name in MEDIA_OWNERS and not any(_media_busy(name)) and not foreign_on(name, acting):
            _evict_resident(name, acting, evicted, freed)
            if done():
                return freed
    if media_only:
        return freed
    # 5. Idle chat models kept alongside, least recently used first.
    if arb.CHAT in overlapping() or owner == arb.CHAT:
        from core.inference import model_slots

        short = short_mib or (
            max((can_load_alongside(owner, need_mib)[1].get("short_mib") or {0: 0}).values())
            if need_mib
            else 0
        )
        victims = model_slots.eviction_victims(None, short, gpu_ids)
        if victims:
            reports = {id(victim): _kept_slot_report(victim) for victim in victims}
            # A slot a request reached since it was picked stays loaded, so it isn't reported.
            to_save = kept_to_save.get()
            if to_save is None:
                dropped = model_slots.evict_these(victims) or []
            else:
                dropped = model_slots.claim_to_save(victims)
                to_save += dropped
            _record_evicted([reports[id(victim)] for victim in dropped], evicted, freed)
            if dropped and done():
                return freed
    if owner != arb.CHAT and arb.CHAT in overlapping():
        _evict_resident(arb.CHAT, acting, evicted, freed)
    return freed


def _kept_slot_report(slot: Any) -> dict:
    try:
        from routes.inference import _kept_slot_reports
        reports = _kept_slot_reports(slot)
        if reports:
            return reports[0]
    except Exception:  # noqa: BLE001
        pass
    from core.inference.model_ids import public_model_id

    request = getattr(slot, "request", None)
    raw = str(getattr(request, "model_path", "") or "")
    model = public_model_id(raw) or raw
    return {"kind": "chat", "model": model, "account": getattr(slot, "account", None)}


def media_fit_kwargs(
    owner: str,
    request: Any,
    gpu_ordinal: Optional[int],
    policy: Optional[str] = None,
) -> dict:
    policy = policy or current_policy()
    if policy == "off":
        return {}
    need = media_load_need_mib(owner, request, gpu_ordinal)
    kwargs: dict = {"policy": policy}
    if gpu_ordinal is not None:
        kwargs["gpu_ids"] = [gpu_ordinal]
    if need:
        kwargs["need_mib"] = need
    return kwargs


def _evict_or_refuse_locked(
    names,
    policy,
    allow_evict,
    acting,
    evicted,
    *,
    spare_chat: bool = False,
) -> None:
    if not names:
        return
    if policy == "always":
        raise arb.refusal_for(
            [slot for name in names for slot in arb.resident_slots(name)], arb.KIND_LABELS[names[0]]
        )
    if not allow_evict:
        raise arb.GpuOwnerBusyError(names[-1])
    if spare_chat and arb.CHAT in names:
        raise arb.GpuOwnerBusyError(arb.CHAT)
    for name in names:
        _evict_resident(name, acting, evicted, [])


def settle_unpriced_chat_beside_media(policy: str, *, allow_evict: bool = True) -> None:
    if policy not in ("fit", "always") or not _on_metal():
        return
    from utils.account_context import current_account_id
    with arb._lock:
        arb._sync_from_view()
        media = [name for name in MEDIA_OWNERS if name in arb._residents]
        _evict_or_refuse_locked(media, policy, allow_evict, current_account_id(), None)


def _lock_unless_cancelled(cancel: Any) -> None:
    """Gives up on cancel: a lock-holding evictor awaits our drain."""
    while not arb._lock.acquire(timeout = 0.05):
        if cancel is not None and cancel.is_set():
            from core.inference.diffusion_families import DIFFUSION_CANCELLED_MSG
            raise RuntimeError(DIFFUSION_CANCELLED_MSG)


def forget_media_price(owner: str, cancel: Any = None) -> None:
    _lock_unless_cancelled(cancel)
    try:
        arb._media_needs.pop(owner, None)
    finally:
        arb._lock.release()


def note_picture_card(ordinal: Optional[int], cancel: Any = None) -> None:
    """The engine draws on another card than the planned one; None: it chooses, so any card."""
    try:
        _lock_unless_cancelled(cancel)
    except RuntimeError:
        return
    try:
        arb._sync_from_view()
        # None already counts on every card.
        if arb._residents.get(arb.DIFFUSION) is None or (cancel is not None and cancel.is_set()):
            return
        cards = arb.physical_gpu_ids(None if ordinal is None else [ordinal])
        arb._residents[arb.DIFFUSION] = cards
        need = arb._media_needs.get(arb.DIFFUSION)
        if cards and need and len(need) == 1:
            moved = copy.copy(need)
            moved.clear()
            moved.update(zip(cards, need.values()))
            arb._media_needs[arb.DIFFUSION] = moved
    finally:
        arb._lock.release()


def unload_chat_for_picture(cancel: Any = None) -> bool:
    """Without PyTorch; the PyTorch engines go through chat_makes_room."""
    from core.inference.torch_free import torch_absent
    return torch_absent() and unload_chat_for_media(arb.DIFFUSION, cancel)


# A reply that runs beside a clip (the chat may have asked for it) gets this long to end.
_CHAT_REPLY_WAIT_S = 60.0


def _wait_for_chat_reply(cancel: Any) -> None:
    import time
    from state import active_generations

    deadline = time.monotonic() + _CHAT_REPLY_WAIT_S
    while active_generations.count() and time.monotonic() < deadline:
        if cancel is not None and cancel.is_set():
            return
        time.sleep(0.25)


def unload_chat_for_media(owner: str, cancel: Any = None) -> bool:
    """When they fit: a picture or clip ran out of memory beside an idle chat model, which makes room."""
    from core.inference.load_policy import LoadPolicy, current_load_policy
    from state import active_generations
    from utils.account_context import current_account_id

    if current_policy() != "fit" or current_load_policy() is not LoadPolicy.ANY:
        return False
    if owner == arb.VIDEO and arb.CHAT in arb._view():
        # Never for a picture: the reply may be waiting for it.
        _wait_for_chat_reply(cancel)
    _lock_unless_cancelled(cancel)
    try:
        arb._sync_from_view()
        view = _overlap_view(owner)
        if arb.CHAT not in view or not _overlaps(view[arb.CHAT], view.get(owner)):
            return False
        if active_generations.count() or chat_load_in_flight():
            return False
        _evict_resident(arb.CHAT, current_account_id(), None, [])
        return True
    except Exception as exc:  # noqa: BLE001 - the picture's own error is the one to show
        logger.warning("gpu_residency: could not unload the chat model for %s: %s", owner, exc)
        return False
    finally:
        arb._lock.release()


def _short_of_card_memory(exc: BaseException) -> bool:
    from core.inference.diffusion_batched import is_host_memory_error, is_oom_error
    from core.inference.diffusion_memory import ImageActivationShortfallError
    from core.inference.video_batch import ClipDoesNotFit

    if isinstance(exc, (ImageActivationShortfallError, ClipDoesNotFit)):
        return True
    return is_oom_error(exc) and not is_host_memory_error(exc)


def _retried_smaller_elsewhere(kwargs: dict) -> bool:
    """A batch its caller splits, a speed comparison, or one pass inside a larger render."""
    from core.inference.diffusion_batch_idle_race import racing
    from core.inference.diffusion_batched import oom_split_blocked
    from core.inference.diffusion_bg_compile import auxiliary

    # A clip open to others but joined by none has no caller that splits it.
    if getattr(kwargs.get("_batch"), "riders", None) or kwargs.get("_hires_pass") is not None:
        return True
    return racing() or oom_split_blocked() or auxiliary() or _comparing_speed.get()


_comparing_speed: ContextVar[bool] = ContextVar("gpu_residency_comparing_speed", default = False)


@contextmanager
def _stop_still_heard(engine: Any, owner: str, kwargs: dict) -> Iterator[Any]:
    """Between two tries no render is registered, so a Stop would find nothing to stop."""
    if owner == arb.VIDEO:
        if kwargs.get("cancel_event") is None:
            kwargs["cancel_event"] = threading.Event()
        stop, ticket = kwargs["cancel_event"], nullcontext()
    else:
        from core.inference import generation_ticket as tickets

        running = tickets.current() or tickets.GenerationTicket()

        class Stop(tickets.TicketStopEvent):
            def is_set(self) -> bool:
                return super().is_set() or running.cancelled()

        stop, ticket = Stop(running), tickets.generation_ticket(running)
    release = engine.hear_stop_between_tries(stop)
    try:
        with ticket:
            yield stop
    finally:
        release()


def _cancelled_message(owner: str) -> str:
    from core.inference.diffusion_families import DIFFUSION_CANCELLED_MSG
    from core.inference.video_families import VIDEO_CANCELLED_MSG
    return VIDEO_CANCELLED_MSG if owner == arb.VIDEO else DIFFUSION_CANCELLED_MSG


def _same_seed_again(kwargs: dict, exc: BaseException) -> None:
    """Pictures already saved keep their seeds, so the rest must follow from the same one."""
    seeds = (getattr(exc, "_unsloth_finished_images", None) or {}).get("seeds")
    if seeds and kwargs.get("seed") is None and kwargs.get("seeds") is None:
        kwargs["seed"] = seeds[0]


def chat_makes_room(owner: str):
    """A render too large for the room beside an idle chat model starts once more without that model."""

    def decorate(render):
        @functools.wraps(render)
        def wrapper(self, *args, **kwargs):
            try:
                return render(self, *args, **kwargs)
            except Exception as exc:  # noqa: BLE001 - raised again unless the chat model made room
                if not _short_of_card_memory(exc) or _retried_smaller_elsewhere(kwargs):
                    raise
                heard = ExitStack()
                stop = heard.enter_context(_stop_still_heard(self, owner, kwargs))
                try:
                    made_room = False
                    with suppress(RuntimeError):  # a Stop while it waits for the lock
                        made_room = not stop.is_set() and unload_chat_for_media(owner, stop)
                    if stop.is_set():
                        raise RuntimeError(_cancelled_message(owner)) from None
                    if not made_room:
                        raise
                    _same_seed_again(kwargs, exc)
                    reason = str(exc)[:300]
                except BaseException:
                    heard.close()
                    raise
            # Outside the handler, so the first try's tensors are freed.
            with heard:
                logger.warning(
                    "The %s ran out of graphics memory beside a chat model; the chat model was unloaded and "
                    "the %s starts again. Details: %s",
                    _MEDIA_KIND[owner],
                    _MEDIA_KIND[owner],
                    reason,
                )
                from utils.hardware import clear_gpu_cache

                clear_gpu_cache()
                return render(self, *args, **kwargs)

        return wrapper

    return decorate


def refuse_unless_fits(
    owner: str,
    *,
    policy: str = "off",
    gpu_ids: Optional[Iterable[int]] = None,
    need_mib: Optional[dict] = None,
    cancel: Any = None,
) -> None:
    """Unloads no model; gives up on cancel: a lock-holding evictor awaits our drain."""
    from utils.account_context import current_account_id

    _lock_unless_cancelled(cancel)
    try:
        arb._sync_from_view()
        others = [name for name in arb._residents if name != owner]
        if not others:
            return
        if policy != "off" and owner in arb._KEPT_UNDER_ALWAYS:
            coreside_locked(
                owner,
                policy = policy,
                need_mib = need_mib,
                gpu_ids = gpu_ids,
                allow_evict = False,
                evict_first = False,
                acting = current_account_id(),
                evicted = None,
            )
            return
        raise arb.GpuOwnerBusyError(others[-1])
    finally:
        arb._lock.release()


def free_for(
    owner: str,
    gpu_ids: Optional[Iterable[int]],
    reason: str,
    evicted: Optional[list] = None,
    *,
    need_mib: Optional[dict] = None,
    short_mib: int = 0,
    media_only: bool = False,
) -> list[str]:
    from utils.account_context import current_account_id
    acting = current_account_id()
    with arb._lock:
        arb._sync_from_view()
        return _free_steps(
            owner,
            gpu_ids,
            reason,
            evicted,
            need_mib = need_mib,
            short_mib = short_mib,
            acting = acting,
            media_only = media_only,
        )


def _claim_holds_anything(name: str) -> bool:
    """Unreadable counts as yes. Caller holds the lock."""
    if arb.resident_slots(name):
        return True
    return arb._chat_occupied() if name == arb.CHAT else arb._media_occupied(name)


def _release_video_dense_weights(owner: str) -> None:
    """Apple MPS: a video GGUF's kept dequantised weights are in no admitted price."""
    dense = sys.modules.get("core.inference.diffusion_gguf_dense_cache")
    if dense is None:
        return
    try:
        dense.release_kept(f"{owner} is loading", refill = not _media_busy(arb.VIDEO)[1])
    except Exception as exc:  # noqa: BLE001 - the fit check then prices what is left
        logger.warning("gpu_residency: could not release the video dense weights: %s", exc)


def _release_image_copy(owner: str, target: Optional[Iterable[int]]) -> None:
    if owner == arb.DIFFUSION:
        return
    engine = getattr(sys.modules.get("core.inference.diffusion"), "_diffusion_backend", None)
    release = getattr(engine, "release_card_copy", None)
    if not callable(release):
        return
    try:
        release(
            f"a {_MEDIA_KIND.get(owner, owner)} model",
            lambda ordinal: _overlaps(arb.physical_gpu_ids([ordinal]), target),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("gpu_residency: could not release the image model's copy: %s", exc)


def coreside_locked(
    owner: str,
    *,
    policy: str,
    need_mib: Optional[dict],
    gpu_ids: Optional[Iterable[int]],
    allow_evict: bool,
    evict_first: bool,
    acting: Optional[str],
    evicted: Optional[list],
    spare_chat: bool = False,
) -> None:
    """spare_chat refuses with GpuOwnerBusyError(CHAT) where a chat model would go."""
    target = (
        arb.physical_gpu_ids(gpu_ids)
        if gpu_ids is not None
        else (frozenset(need_mib) if need_mib else None)
    )
    _release_image_copy(owner, target)
    overlap = [
        name
        for name, gpus in _overlap_view(owner).items()
        if name != owner and _overlaps(gpus, target)
    ]
    for name in [n for n in overlap if n not in arb._KEPT_UNDER_ALWAYS]:
        if not allow_evict:
            raise arb.GpuOwnerBusyError(name)
        _evict_resident(name, acting, evicted, [])
    kept = [n for n in overlap if n in arb._KEPT_UNDER_ALWAYS]
    if policy == "always":
        # A claim whose load failed holds nothing, so Always may evict it.
        for name in [n for n in kept if not _claim_holds_anything(n)]:
            if not allow_evict:
                raise arb.GpuOwnerBusyError(name)
            _evict_resident(name, acting, evicted, [])
            kept.remove(name)

    def evict_or_refuse(names: list[str]) -> None:
        _evict_or_refuse_locked(names, policy, allow_evict, acting, evicted, spare_chat = spare_chat)
        for name in names:
            kept.remove(name)

    if not kept:
        return
    _release_video_dense_weights(owner)
    if owner in MEDIA_OWNERS and arb.CHAT in kept and chat_load_in_flight():
        if policy == "always":
            raise ChatLoadInFlightRefusal()
        evict_or_refuse([arb.CHAT])
    if owner in MEDIA_OWNERS and arb.CHAT in kept and chat_growth_unpriced():
        evict_or_refuse([arb.CHAT])
    if owner == arb.CHAT and not need_mib:
        if evict_first:
            # No estimate before launch (a non-GGUF load, or one with no retry to make room).
            return evict_or_refuse(list(kept))
        records = _media_records()
        evict_or_refuse([n for n in kept if n not in records or _media_busy(n)[0]])
        if kept and _free_mib_by_gpu()[0] is None:
            evict_or_refuse(list(kept))
        return
    if need_mib is None or evict_first:
        return evict_or_refuse(list(kept))
    if isinstance(need_mib, ChatNeed):
        evict_or_refuse([n for n in kept if n in MEDIA_OWNERS and n not in _media_records()])
        if not kept:
            return
    fits, info = can_load_alongside(owner, need_mib)
    if fits:
        return
    if policy == "always":
        raise need_free_refusal(info, [slot for n in kept for slot in arb.resident_slots(n)])
    if not allow_evict:
        raise arb.GpuOwnerBusyError(kept[-1])
    _free_steps(
        owner,
        target,
        f"GPU memory for {owner}",
        evicted,
        need_mib = need_mib,
        acting = acting,
        media_only = spare_chat or (owner == arb.CHAT and _on_metal()),
    )
    if not can_load_alongside(owner, need_mib)[0]:
        rest = [
            n for n, gpus in _overlap_view(owner).items() if n != owner and _overlaps(gpus, target)
        ]
        if spare_chat and arb.CHAT in rest:
            raise arb.GpuOwnerBusyError(arb.CHAT)
        for name in rest:
            _evict_resident(name, acting, evicted, [])
