# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import base64
import os
import random
import re
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, NamedTuple, Optional

from loggers import get_logger

from .torch_free import (
    FULL_INSTALL_ADVICE,
    TorchRequiredError,
    torch_absent,
    torch_required,
    torch_required_for,
)
from .video_families import VIDEO_CANCELLED_MSG, ltx25_is_dev, ltx_pick_version

logger = get_logger(__name__)


class NativeFile(NamedTuple):
    role: str
    repo: str
    filename: str


_WAN22_VAE = NativeFile("vae", "unsloth/Wan2.2-TI2V-5B-GGUF", "VAE/Wan2.2_VAE.safetensors")
_WAN21_VAE = NativeFile("vae", "Comfy-Org/Wan-2.1", "split_files/vae/wan_2.1_vae.safetensors")
_UMT5_REPO = "city96/umt5-xxl-encoder-gguf"
_LTX23_REPO = "unsloth/LTX-2.3-GGUF"
_LTX23_TE = NativeFile(
    "llm", "unsloth/gemma-3-12b-it-qat-GGUF", "gemma-3-12b-it-qat-UD-Q4_K_XL.gguf"
)
_LTX25_REPO = "unsloth/LTX-2.5-GGUF"
_LTX25_COMPANIONS = (
    # Not stock Gemma 4: it carries its own text projection.
    NativeFile("llm", _LTX25_REPO, "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"),
    # The conv decoder: sd.cpp does not implement the release's default diffusion decoder.
    NativeFile("vae", _LTX25_REPO, "vae/ltx-2.5-video-vae-conv-bf16.safetensors"),
    NativeFile("audio_vae", _LTX25_REPO, "vae/ltx-2.5-audio-vae-bf16.safetensors"),
)
_LTX25_UPSCALER = NativeFile(
    "hires_upscaler",
    _LTX25_REPO,
    "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
)

_SMALL_DIT = re.compile(r"(?<![a-z0-9])q[23](?![0-9])")


@dataclass(frozen = True)
class _NativeSpec:
    frames: Optional[tuple[str, ...]] = None
    num_frames: Optional[int] = None
    resolution: Optional[tuple[int, int]] = None
    needs: tuple[str, ...] = ()


_SPECS: dict[str, _NativeSpec] = {
    "wan2.2-ti2v-5b": _NativeSpec(frames = ("first",), num_frames = 49),
    "wan2.2-t2v-a14b": _NativeSpec(
        num_frames = 33,
        resolution = (832, 480),
        needs = ("--high-noise-diffusion-model", "--moe-boundary"),
    ),
    "wan2.1-t2v-1.3b": _NativeSpec(),
    "wan2.1-t2v-14b": _NativeSpec(),
    "ltx-2": _NativeSpec(
        frames = ("first", "last"), needs = ("--embeddings-connectors", "--audio-vae")
    ),
    "ltx-2.5": _NativeSpec(needs = ("--audio-vae", "--hires-sigmas")),
}

WAN22_T2V_MOE_BOUNDARY = 0.875
_LTX23_IMAGE_STRENGTH = 1.0


def runs_natively(fam: Any, kind: Optional[str]) -> bool:
    return kind == "gguf" and getattr(fam, "name", None) in _SPECS and torch_absent()


def native_family(fam: Any, kind: Optional[str]) -> Any:
    if not runs_natively(fam, kind):
        return fam
    spec = _SPECS[fam.name]
    changes: dict[str, Any] = {}
    if spec.frames is not None:
        changes.update(native_frames = spec.frames, i2v_pipeline_class = None)
    if spec.num_frames is not None:
        changes["default_num_frames"] = spec.num_frames
    if spec.resolution is not None:
        changes["ui_default_resolution"] = spec.resolution
    if fam.comfy_flow_shift is not None:
        changes["default_flow_shift"] = fam.comfy_flow_shift
    return replace(fam, **changes) if changes else fam


def native_family_names() -> tuple[str, ...]:
    return tuple(_SPECS)


def refuse_without_torch(fam: Any, kind: Optional[str], *names: Optional[str]) -> None:
    if not torch_absent():
        return
    from .video_minimax_h3 import is_h3_native

    if is_h3_native(fam, kind or ""):
        return
    if not runs_natively(fam, kind):
        raise torch_required(getattr(fam, "name", None) in (*_SPECS, "minimax-h3"))
    if fam.name == "ltx-2":
        declared = ltx_pick_version(*names)
        if declared is not None and declared[0] != "2.3":
            raise TorchRequiredError(
                f"LTX-{declared[0]} needs PyTorch, which this install does not have. Pick the LTX-2.3 or LTX-2.5 GGUF, "
                f"or {FULL_INSTALL_ADVICE}."
            )


def _native_accelerator() -> str:
    from .diffusion_engine_router import image_build_accelerator
    return image_build_accelerator("cpu")


def _accelerator_for(card: Optional[str]) -> str:
    from .diffusion_engine_router import image_build_accelerator
    return image_build_accelerator("cpu", card) if card else _native_accelerator()


def host_device(card: Optional[str] = None) -> str:
    if sys.platform == "darwin":
        from .sd_cpp_args import apple_silicon_machine, metal_is_paravirtual
        return "mps" if apple_silicon_machine() and not metal_is_paravirtual() else "cpu"
    accelerator = _accelerator_for(card)
    return accelerator if accelerator in ("cuda", "vulkan", "rocm") else "cpu"


def processor_notice(binary: str, card: Optional[str] = None) -> Optional[str]:
    from .diffusion_engine_router import image_install_accelerator
    from .sd_cpp_backend import processor_notice as notice
    return notice(image_install_accelerator("cpu"), binary, card, what = "clips")


def engine_build(binary: str, card: Optional[str] = None) -> Optional[dict]:
    from .diffusion_engine_router import image_install_accelerator
    from .sd_cpp_backend import engine_build_info
    return engine_build_info(image_install_accelerator("cpu"), binary, card)


def failed_card_notice(binary: str, card: Optional[str] = None) -> Optional[str]:
    """MiniMax-H3 leaves some working cards on purpose: only a recorded failure is worth a word."""
    return processor_notice(binary, card) if _accelerator_for(card) == "cpu" else None


def h3_target(target: Any) -> Any:
    device = host_device() if torch_absent() else "cpu"
    return replace(target, device = device, backend = device) if device in ("cuda", "mps") else target


def nvidia_card_bytes() -> list[int]:
    from .diffusion_engine_router import _physical_inventory
    found = [d for d in _physical_inventory().get("devices") or [] if d.get("vendor") == "nvidia"]
    return [int(float(d.get("memory_total_gb") or 0) * 1024**3) for d in found]


def takes_gpu_pick() -> bool:
    if not torch_absent():
        return False
    device = host_device()
    # Of the Vulkan devices only NVIDIA cards have a number on the page.
    from .diffusion_device import torchless_cuda_cards

    return device in ("cuda", "rocm") or (device == "vulkan" and bool(torchless_cuda_cards()))


def _pinned_device(binary: str, ordinal: Optional[int]) -> Optional[str]:
    if ordinal is None:
        return None
    from .sd_cpp_backend import (
        physical_card_name,
        sd_cpp_device_name_for_ordinal,
        sd_cpp_device_named,
        vulkan_twin_on_bus,
    )

    name, position = physical_card_name(ordinal)
    return (
        sd_cpp_device_name_for_ordinal(binary, ordinal)
        or vulkan_twin_on_bus(binary, ordinal)
        or sd_cpp_device_named(binary, name, position = position)
    )


def host_renders_video() -> bool:
    return torch_absent() and host_device() != "cpu"


def _local_or_hub(repo_id: str, item: NativeFile) -> NativeFile:
    from .video_release_files import companion_folder
    folder = companion_folder(repo_id, item.filename)
    return item if folder is None else item._replace(repo = str(folder))


def native_files(fam: Any, repo_id: str, gguf_filename: Optional[str]) -> tuple[NativeFile, ...]:
    local = Path(repo_id).expanduser()
    picked = local.name if local.is_file() else str(gguf_filename or "")
    checkpoint = [NativeFile("diffusion_model", repo_id, picked)]
    if getattr(fam, "is_moe", False):
        from .video_moe_pair import moe_expert_pair
        from .video_release_files import local_partner

        pair = moe_expert_pair(picked)
        if pair is None:
            raise ValueError(
                f"'{fam.name}' is a dual-expert model: pick one of a high_noise / low_noise pair of GGUF files."
            )
        high, low = pair

        partner = local_partner(repo_id, gguf_filename)

        def expert(role: str, name: str) -> NativeFile:
            if name == picked or not (partner or local.is_file()):
                return NativeFile(role, repo_id, name)
            return NativeFile(role, str(partner or local.with_name(name)), name)

        checkpoint = [
            expert("diffusion_model", low),
            expert("high_noise_diffusion_model", high),
        ]
        checkpoint.sort(key = lambda item: item.filename != picked)
    if fam.name.startswith("wan"):
        quant = "Q4_K_M" if _SMALL_DIT.search(picked.lower()) else "Q8_0"
        companions = (
            NativeFile("t5xxl", _UMT5_REPO, f"umt5-xxl-encoder-{quant}.gguf"),
            _WAN22_VAE if fam.name == "wan2.2-ti2v-5b" else _WAN21_VAE,
        )
    elif fam.name == "ltx-2":
        # The distilled-1.1 refresh only retrained the DiT, so it takes the distilled companions.
        variant = "distilled" if _is_distilled(fam, picked, repo_id) else "dev"
        stem = f"ltx-2.3-22b-{variant}"
        companions = (
            _LTX23_TE,
            NativeFile(
                "embeddings_connectors",
                _LTX23_REPO,
                f"text_encoders/{stem}_embeddings_connectors.safetensors",
            ),
            NativeFile("vae", _LTX23_REPO, f"vae/{stem}_video_vae.safetensors"),
            NativeFile("audio_vae", _LTX23_REPO, f"vae/{stem}_audio_vae.safetensors"),
        )
    else:
        companions = _LTX25_COMPANIONS
        if _is_distilled(fam, picked, repo_id):
            companions += (_LTX25_UPSCALER,)
    return (*checkpoint, *(_local_or_hub(repo_id, item) for item in companions))


def _is_distilled(fam: Any, filename: Optional[str], repo_id: Optional[str]) -> bool:
    if fam.name == "ltx-2.5":
        return not ltx25_is_dev(filename, repo_id)
    from .video_families import video_generation_variant
    return video_generation_variant(filename, repo_id, family = fam.name) == "distilled"


def companion_repos(fam: Any, repo_id: str, gguf_filename: Optional[str]) -> tuple[str, ...]:
    try:
        files = native_files(fam, repo_id, gguf_filename)
    except ValueError:
        return ()
    return tuple(
        dict.fromkeys(f.repo for f in files if f.repo != repo_id and not _is_local(f.repo))
    )


def _is_local(repo: str) -> bool:
    return Path(repo).expanduser().exists()


def _listing(api: Any, files: tuple[NativeFile, ...]) -> dict[str, tuple[Optional[str], dict]]:
    out: dict[str, tuple[Optional[str], dict]] = {}
    for item in files:
        if item.repo in out or _is_local(item.repo):
            continue
        info = api.model_info(item.repo, files_metadata = True)
        out[item.repo] = (
            getattr(info, "sha", None),
            {s.rfilename: s for s in (info.siblings or [])},
        )
    return out


def download_plan(
    fam: Any, repo_id: str, gguf_filename: Optional[str], *, hf_token: Optional[str]
) -> dict[str, Any]:
    from huggingface_hub import HfApi

    from core.inference.diffusion import DiffusionBackend

    from . import hub_reachability

    files = native_files(fam, repo_id, gguf_filename)
    entries: dict[str, dict[str, Any]] = {}
    total = required = checkpoint = 0
    try:
        api = hub_reachability.guarded(HfApi(token = hf_token or None))
        listing = _listing(api, files)
        for item in files:
            if item.repo not in listing:
                continue
            revision, siblings = listing[item.repo]
            sibling = siblings.get(item.filename)
            if sibling is None:
                raise ValueError(f"{item.repo} has no file {item.filename}")
            size = int(sibling.size or 0)
            required += size
            is_checkpoint = item.role in ("diffusion_model", "high_noise_diffusion_model")
            if is_checkpoint:
                checkpoint += size
            if DiffusionBackend._hub_file_is_loadable(item.repo, item.filename, revision, size):
                continue
            entry = entries.setdefault(
                item.repo,
                {
                    "repo_id": item.repo,
                    "files": [],
                    "bytes": 0,
                    "gguf_filename": None,
                    "checkpoint": False,
                },
            )
            entry["files"].append(item.filename)
            entry["bytes"] += size
            total += size
            if is_checkpoint:
                entry["checkpoint"] = True
                if item.filename == gguf_filename:
                    entry["gguf_filename"] = item.filename
    except Exception as exc:  # noqa: BLE001 -- the load then downloads inline
        logger.warning("video.native_download_plan_failed: %s", exc)
        return {
            "entries": [],
            "total_bytes": 0,
            "required_bytes": 0,
            "checkpoint_bytes": 0,
            "plan_failed": True,
        }
    plan = {
        "entries": list(entries.values()),
        "total_bytes": total,
        "required_bytes": required,
        "checkpoint_bytes": checkpoint,
    }
    notice = _memory_notice(required)
    return {**plan, "memory_notice": notice} if notice else plan


def _chip_memory_mib() -> int:
    try:
        from .llama_cpp import LlamaCppBackend
        own = LlamaCppBackend._igpu_dedicated_memory_bytes(rocm_fallback = False)
    except Exception:  # noqa: BLE001
        return 0
    return int(own or 0) >> 20


def _memory_notice(weights: int) -> Optional[str]:
    from .diffusion_small_host import host_ram_mib

    try:
        total, _available = host_ram_mib()
    except Exception:  # noqa: BLE001
        return None
    if not weights or not total:
        return None
    total += _chip_memory_mib()
    if weights >> 20 <= total * 0.8:
        return None
    return (
        f"The model's files total {weights / 1e9:.0f} GB and this computer has {total / 1024:.0f} GB of memory, so parts "
        "are read from disk while it runs and clips take much longer. A smaller quant or clip size helps."
    )


@dataclass(frozen = True)
class NativeVideoRuntime:
    engine: Any
    files: Any
    offload_flags: tuple[str, ...]
    binary_identity: Optional[tuple[int, int]] = None
    selected_card: Optional[str] = None
    distilled: bool = False
    hires_upscaler: Optional[str] = None
    device_name: Optional[str] = None
    server_slot: Any = None
    decode_seconds: dict[tuple[int, int, int], float] = field(default_factory = dict, compare = False)


def _memory_flags(memory_mode: str, device: str) -> tuple[str, ...]:
    if device == "cpu" or memory_mode not in ("balanced", "low_vram"):
        return ()
    from .diffusion_memory import OFFLOAD_GROUP, OFFLOAD_MODEL
    from .sd_cpp_args import offload_flags

    policy = OFFLOAD_MODEL if memory_mode == "low_vram" else OFFLOAD_GROUP
    # Not --vae-on-cpu: the audio VAE's conv aborts there and a video decode takes far longer.
    return (*offload_flags(policy, vae_tiling = True, vae_on_cpu = False), "--temporal-tiling")


def _mapped_when_ram_short(
    runtime: NativeVideoRuntime, flags: tuple[str, ...], device: str, cancel: threading.Event
) -> tuple[str, ...]:
    """Offload flags read each file into RAM and turn the engine's own placement off, so they need this check."""
    from .sd_cpp_backend import _with_mmap_when_ram_short

    if not flags:
        return flags
    binary = getattr(runtime.engine, "binary", None)
    return _with_mmap_when_ram_short(flags, runtime.files, binary, device, cancel)


def _find_binary(fam: Any, *, allow_install: bool, card: Optional[str]) -> str:
    from .sd_cpp_args import sd_cpp_supports_flag
    from .sd_cpp_backend import (
        ensure_sd_cpp_binary,
        last_native_start_failure,
        usable_or_recorded_failure,
    )
    from .sd_cpp_engine import SdCppEngine

    accelerator = _accelerator_for(card)
    binary = usable_or_recorded_failure(
        ensure_sd_cpp_binary(allow_install = allow_install, accelerator = accelerator),
        accelerator,
        card,
    )
    if not binary or SdCppEngine(binary).version() is None:
        failure = last_native_start_failure()
        detail = f": {failure[1]}" if failure else ""
        raise RuntimeError(
            f"The stable-diffusion.cpp engine that renders video could not be installed or started{detail}. Check that "
            "this computer can reach github.com, then load the model again."
        )
    missing = [flag for flag in _SPECS[fam.name].needs if not sd_cpp_supports_flag(binary, flag)]
    if missing:
        raise RuntimeError(
            f"The stable-diffusion.cpp build at {binary} is too old for {fam.name} (it has no {', '.join(missing)}). "
            "Delete Studio's stable-diffusion.cpp folder so the current build installs, or point SD_CLI_PATH at a "
            "newer one."
        )
    return binary


def _server_slot(
    binary: str, files: Any, upscaler: Optional[str], device: str, gpu_ordinal: Optional[int]
) -> Any:
    from . import video as host
    from .sd_cpp_args import hires_upscaler_ref
    from .video_minimax_h3 import H3NativeServerSlot, h3_sibling_server_binary

    server_binary = h3_sibling_server_binary(binary)
    if server_binary is None:
        return None
    return H3NativeServerSlot(
        server_binary,
        files,
        # RAM only: these engines keep their weights on the card, which would read as pressure after every clip.
        pressure_probe = lambda: host._h3_native_server_pressure(None, None),
        extra_args = ("--hires-upscalers-dir", hires_upscaler_ref(upscaler)[0]) if upscaler else (),
    )


def run_load(
    backend: Any,
    *,
    fam: Any,
    token: Optional[int],
    cancel_event: threading.Event,
    repo_id: str,
    display_repo_id: Optional[str] = None,
    gguf_filename: Optional[str] = None,
    hf_token: Optional[str] = None,
    memory_mode: Optional[str] = None,
    family_override: Optional[str] = None,
    gpu_ordinal: Optional[int] = None,
    local_files_only: bool = False,
    **requested: Any,
) -> None:
    from . import video as host
    from .diffusion_auto_policy import build_resolved_record
    from .diffusion_families import _family_override_resolved, resolve_local_gguf_child
    from .diffusion_memory import normalize_memory_mode
    from .native_unused_settings import VIDEO_SPEEDS, unused_record
    from .sd_cpp_args import SdCppModelFiles
    from .sd_cpp_backend import (
        _install_allowed,
        _tree_reader,
        install_stops_when,
        selected_card_identity,
    )
    from .sd_cpp_engine import SdCppEngine
    from utils.hf_xet_fallback import hf_hub_download_with_xet_fallback

    def stop_if_cancelled() -> None:
        if cancel_event.is_set():
            raise RuntimeError(VIDEO_CANCELLED_MSG)

    files = native_files(fam, repo_id, gguf_filename)
    with backend._lock:
        if backend._load_token == token and backend._loading is not None:
            backend._loading.asset_repos = companion_repos(fam, repo_id, gguf_filename)
    stop_if_cancelled()
    card = selected_card_identity(gpu_ordinal)
    device = host_device(card) if card else host_device()
    with install_stops_when(cancel_event.is_set):
        binary = _find_binary(
            fam, allow_install = _install_allowed() and not local_files_only, card = card
        )
    stop_if_cancelled()
    if not local_files_only:
        _publish_expected_bytes(backend, token, files, hf_token)
    paths: dict[str, str] = {}
    for item in files:
        stop_if_cancelled()
        root = Path(item.repo).expanduser()
        if root.is_file():
            paths[item.role] = str(root)
        elif root.is_dir():
            paths[item.role] = str(resolve_local_gguf_child(root, item.filename))
        else:
            try:
                paths[item.role] = str(
                    hf_hub_download_with_xet_fallback(
                        item.repo,
                        item.filename,
                        hf_token,
                        cancel_event = cancel_event,
                        reuse_other_cache_root = True,
                        local_files_only = local_files_only,
                        gguf_header_delta = True,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                if local_files_only and host.VideoBackend._te_fetch_miss(
                    exc, local_files_only = True
                ):
                    raise RuntimeError(
                        f"This model also needs {item.filename} from {item.repo}, which is not downloaded yet, and this "
                        "load may only use downloaded files. Load it once from the Video page while online."
                    ) from exc
                raise _download_error(item, exc) from exc
    stop_if_cancelled()
    with _tree_reader(binary, cancel_event, VIDEO_CANCELLED_MSG):
        identity = host._sd_cli_identity(binary)
    if identity is None:
        raise RuntimeError(
            "The stable-diffusion.cpp engine was replaced while this model was loading. Load it again."
        )
    mode = normalize_memory_mode(memory_mode) or "auto"
    flags = _memory_flags(mode, device)
    upscaler = paths.pop("hires_upscaler", None)
    model_files = SdCppModelFiles(**paths)
    runtime = NativeVideoRuntime(
        engine = SdCppEngine(binary),
        files = model_files,
        offload_flags = flags,
        binary_identity = identity,
        device_name = None if device == "cpu" else _pinned_device(binary, gpu_ordinal),
        selected_card = card,
        distilled = fam.name in ("ltx-2", "ltx-2.5") and _is_distilled(fam, gguf_filename, repo_id),
        hires_upscaler = upscaler,
        server_slot = _server_slot(binary, model_files, upscaler, device, gpu_ordinal),
    )
    policy = "model" if mode == "low_vram" and flags else "group" if flags else "none"
    variant_id = None
    if fam.name == "wan2.2-ti2v-5b":
        from .video_dmd import gguf_student_identifier
        variant_id = gguf_student_identifier(paths["diffusion_model"])

    backend._enter_load_assembly(token, cancel_event)
    with backend._lock:
        if token is not None and token != backend._load_token:
            raise RuntimeError("Video load was cancelled or superseded.")
        if backend._active_generate_cancel is not None:
            backend._active_generate_cancel.set()
        backend._teardown_waiters += 1
    with backend._generate_lock:
        with backend._lock:
            try:
                if token is not None and token != backend._load_token:
                    raise RuntimeError("Video load was cancelled or superseded.")
                backend._teardown_state_locked()
                backend._state = host._VideoLoadState(
                    pipe = runtime,
                    family = fam,
                    repo_id = repo_id,
                    display_repo_id = display_repo_id,
                    base_repo = fam.base_repo,
                    device = device,
                    dtype = Path(gguf_filename or repo_id).stem.split("-")[-1],
                    kind = "gguf",
                    engine = "sd_cpp",
                    gguf_filename = gguf_filename or Path(repo_id).name,
                    variant_id = variant_id,
                    offload_policy = policy,
                    vae_tiling = "--vae-tiling" in flags,
                    memory_mode = mode,
                    attention_backend = "flash",
                    resolved = build_resolved_record(
                        {
                            "family_override": _family_override_resolved(family_override, fam),
                            "memory_mode": (memory_mode, policy, "stable-diffusion.cpp placement"),
                            **unused_record(requested, VIDEO_SPEEDS),
                        }
                    ),
                    processor_notice = processor_notice(binary, card),
                    engine_build = engine_build(binary, card),
                )
                host.commit_load_budget_fraction("video")
            finally:
                backend._teardown_waiters -= 1
    host.page_read_ahead.note([Path(p) for p in (*paths.values(), upscaler) if p])
    host.page_read_ahead.loaded("video")


def _download_error(item: NativeFile, exc: Exception) -> Exception:
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
    if not isinstance(exc, (RepositoryNotFoundError, GatedRepoError)):
        return exc
    return RuntimeError(
        f"This model needs {item.filename} from {item.repo}, and Hugging Face did not give access to it. Check the "
        "repository and your Hugging Face token, then load the model again."
    )


def _publish_expected_bytes(
    backend: Any, token: Optional[int], files: tuple[NativeFile, ...], hf_token: Optional[str]
) -> None:
    from huggingface_hub import HfApi

    from . import hub_reachability, video as host

    try:
        listing = _listing(hub_reachability.guarded(HfApi(token = hf_token or None)), files)
        plan = {}
        for repo, (revision, siblings) in listing.items():
            wanted = [
                siblings[f.filename] for f in files if f.repo == repo and f.filename in siblings
            ]
            plan[f"native:{repo}"] = host._PlannedFetch(
                repo,
                revision,
                tuple((s.rfilename, host._sibling_etag(s), int(s.size or 0)) for s in wanted),
            )
        expected = sum(size for entry in plan.values() for _n, _k, size in entry.files)
    except Exception as exc:  # noqa: BLE001
        logger.debug("video.native_size_estimate_failed: %s", exc)
        return
    with backend._lock:
        if backend._load_token == token and backend._loading is not None:
            backend._loading.fetch_plan = plan
            backend._loading.expected_bytes = expected or None


_CLIP_START = re.compile(r"generate_video\s+\d+x\d+x\d+")
_PASS_DONE = re.compile(r"sampling(?:\((high noise|latent upscale)\))? completed", re.IGNORECASE)
# sd.cpp prints the same bar for loading (MB/s) and denoising (it/s, s/it).
_STEP_BAR = re.compile(r"\|\s*(\d+)\s*/\s*(\d+)\s*-\s*[\d.]+\s*(?:it/s|s/it)")
_TILED_DECODE = re.compile(r"processing \d+ tiles")
_DECODE_PIECE = re.compile(r"temporal tile (\d+)/(\d+):")
_DECODE_DONE = re.compile(r"decode_first_stage completed, taking ([\d.]+)s")


_NO_DECODE = {"phase_started": None, "phase_expected_s": None, "phase_fraction": None}


class ClipProgress:
    def __init__(
        self,
        total: int,
        publish: Callable[..., None],
        *,
        refine: bool = False,
        measured_decode_s: Optional[float] = None,
    ) -> None:
        self.total = max(1, int(total))
        self.decode_s: Optional[float] = None
        self._measured_decode_s = measured_decode_s
        self._decode_started: Optional[float] = None
        self._tiled = False
        self._publish = publish
        self._refine = refine
        self._started: Optional[float] = None
        self._before = 0
        self._in_pass = 0

    def feed(self, line: str) -> bool:
        if _CLIP_START.search(line):
            self._started = time.monotonic()
            self._publish(phase = "denoise")
            return False
        if self._decode_started is not None:
            self._feed_decode(line, self._decode_started)
        if self._started is None:
            return False
        done = _PASS_DONE.search(line)
        if done is not None:
            self._before, self._in_pass = self._before + self._in_pass, 0
            kind = (done.group(1) or "").lower()
            if kind == "latent upscale" or (not kind and not self._refine):
                self._started = None
                self._decode_started = time.monotonic()
                self._publish(
                    phase = "decode",
                    step = self.total,
                    eta_seconds = None,
                    phase_started = self._decode_started,
                    phase_expected_s = self._measured_decode_s,
                )
            return False
        bar = _STEP_BAR.search(line)
        if bar is None:
            return False
        self._in_pass = int(bar.group(1))
        step = min(self.total, self._before + self._in_pass)
        elapsed = time.monotonic() - self._started
        eta = elapsed / max(1, step) * (self.total - step) + (self._measured_decode_s or 0)
        self._publish(
            phase = "denoise",
            step = step,
            eta_seconds = eta,
            eta_without_decode = self._measured_decode_s is None,
        )
        return True

    def _feed_decode(self, line: str, started: float) -> None:
        """Only tiled or multi-piece decodes report progress; a single piece prints nothing until it ends."""
        if (done := _DECODE_DONE.search(line)) is not None:
            self.decode_s = float(done.group(1))
        self._tiled = self._tiled or _TILED_DECODE.search(line) is not None
        if (bar := _STEP_BAR.search(line)) is not None:
            part = int(bar.group(1)) / max(1, int(bar.group(2)))
        elif not self._tiled and (piece := _DECODE_PIECE.search(line)) and int(piece.group(2)) > 1:
            part = (int(piece.group(1)) - 1) / int(piece.group(2))
        else:
            return
        given = {"phase_fraction": min(1.0, part)}
        if part > 0:
            given["phase_expected_s"] = (time.monotonic() - started) / part
        self._publish(**given)


class _PreviewFile:
    def __init__(self, path: Path, publish: Callable[..., None]) -> None:
        self._path, self._publish = path, publish
        self._stamp, self._seq = 0, 0

    def poll(self) -> None:
        try:
            stamp = self._path.stat().st_mtime_ns
            if stamp == self._stamp:
                return
            data = self._path.read_bytes()
        except OSError:
            return
        if data[:4] != b"RIFF" or int.from_bytes(data[4:8], "little") + 8 > len(data):
            return
        self._stamp, self._seq = stamp, self._seq + 1
        self._publish(
            preview = "data:image/webp;base64," + base64.b64encode(data).decode("ascii"),
            preview_seq = self._seq,
        )


class NativeClipError(RuntimeError):
    """Says to the user what stopped the clip; the engine's own words are its cause."""


# Linux resets a Radeon busy on one layer too long. An 8060S decodes 1280x704x33 in one piece but loses 1280x704x41;
# the limit is one latent frame lower. Pieces of 4 latent frames overlapping by one give the same picture (LPIPS 0.001).
_LTX_ONE_PIECE = 1280 * 704 * 32
# Wan 2.2 5B: 480x288x25 works, 832x480x25 does not. Windows does not reset the card, and one piece keeps more detail.
_WAN_5B_ONE_PIECE = 480 * 288 * 28


def _decode_pieces(fam: Any, device: str, width: int, height: int, frames: int) -> dict[str, Any]:
    if device == "vulkan" and fam.name == "wan2.2-ti2v-5b" and sys.platform == "linux":
        one_piece = width * height * ((frames - 1) // 4 + 1) * 4 <= _WAN_5B_ONE_PIECE
        return {} if one_piece else {"decode_frames": 4, "decode_picture_tiles": True}
    if device != "vulkan" or fam.name not in ("ltx-2", "ltx-2.5"):
        return {}
    fits = _LTX_ONE_PIECE // (width * height * 8)
    return {} if (frames - 1) // 8 + 1 <= fits else {"decode_frames": min(4, max(2, fits))}


def _with_smaller_decode(params: Any, runtime: NativeVideoRuntime) -> Any:
    # Wan needs picture tiles: it loses the card even with one latent frame at a time.
    tiles = bool(params.decode_frames) or not runtime.files.audio_vae
    return replace(params, decode_frames = params.decode_frames or 4, decode_picture_tiles = tiles)


def _clip_error(error: str) -> Optional[NativeClipError]:
    from .sd_cpp_backend import output_shows_capacity_failure, output_shows_vulkan_device_lost

    advice = "Pick a smaller size or a shorter clip, or load a smaller quant."
    if output_shows_capacity_failure(error):
        return NativeClipError(f"The engine ran out of graphics or system memory. {advice}")
    if output_shows_vulkan_device_lost(error):
        return NativeClipError(
            "The graphics driver stopped the engine twice while it made this clip. It does that when one piece of "
            f"work takes too long, or when memory runs out. {advice}"
        )
    return None


def _clip_sampler(state: Any, wanted: Optional[str], guided: bool) -> Optional[str]:
    """None: the family's own steps, nothing to choose."""
    from .sd_cpp_args import sd_cpp_supports_flag
    from .video_dmd import state_dmd_timesteps

    if not state.family.name.startswith("wan") or state_dmd_timesteps(state):
        return None
    # The engine lists its samplers in the help text.
    if not sd_cpp_supports_flag(getattr(state.pipe.engine, "binary", None), "unipc"):
        return "euler"
    # The makers ship Wan with UniPC. Versions for few steps run without guidance and keep Euler.
    return wanted or ("unipc" if guided else "euler")


def clip_params(
    state: Any,
    *,
    prompt: str,
    negative_prompt: Optional[str],
    width: int,
    height: int,
    frames: int,
    fps: int,
    steps: int,
    guidance: float,
    guidance_2: Optional[float],
    seed: int,
    flow_shift: Optional[float],
    init_img: Optional[str] = None,
    end_img: Optional[str] = None,
    preview_path: Optional[str] = None,
    lossless: bool = False,
    dmd_timesteps: Optional[tuple[int, ...]] = None,
    sampler: Optional[str] = None,
) -> tuple[Any, int]:
    from .sd_cpp_args import SdCppClipParams, family_scheduler_enabled

    fam, runtime = state.family, state.pipe
    extra: dict[str, Any] = {}
    total = steps
    if fam.name == "ltx-2":
        from .video_ltx2 import LTX23_DISTILLED_SIGMAS
        extra["strength"] = _LTX23_IMAGE_STRENGTH
        if runtime.distilled and steps == len(LTX23_DISTILLED_SIGMAS):
            extra["sigmas"] = LTX23_DISTILLED_SIGMAS
    elif fam.name == "ltx-2.5":
        from .video_ltx25 import (
            LTX25_STAGE1_IMAGE_STRENGTH,
            LTX25_STAGE1_SIGMAS,
            LTX25_STAGE2_SIGMAS,
        )
        extra["strength"] = 1.0
        if runtime.distilled:
            if steps == len(LTX25_STAGE1_SIGMAS):
                extra["sigmas"] = LTX25_STAGE1_SIGMAS
            if runtime.hires_upscaler:
                extra.update(
                    strength = LTX25_STAGE1_IMAGE_STRENGTH,
                    hires_upscaler = runtime.hires_upscaler,
                    hires_sigmas = LTX25_STAGE2_SIGMAS,
                )
                width, height = width // 2, height // 2
                total += len(LTX25_STAGE2_SIGMAS)
    elif fam.name.startswith("wan") and family_scheduler_enabled():
        # The engine's default grid spends its last step at noise 0.008, where nothing is left to remove.
        extra["scheduler"] = "simple"
    if sampler:
        extra["sample_method"] = sampler
    if getattr(fam, "is_moe", False):
        extra.update(high_noise_cfg_scale = guidance, moe_boundary = WAN22_T2V_MOE_BOUNDARY)
        guidance = guidance if guidance_2 is None else float(guidance_2)
    if dmd_timesteps:
        from .video_dmd import dmd_sigmas

        # The engine's lcm sampler is the student's own: predict the clean clip, then add fresh noise for the next level.
        extra.pop("scheduler", None)
        extra.update(sigmas = tuple(dmd_sigmas(dmd_timesteps)), sample_method = "lcm")
    params = SdCppClipParams(
        prompt = prompt,
        negative_prompt = negative_prompt,
        width = width,
        height = height,
        num_frames = frames,
        fps = fps,
        steps = steps,
        cfg_scale = guidance,
        seed = seed,
        flow_shift = flow_shift,
        init_img = init_img,
        end_img = end_img,
        lossless_output = lossless,
        preview_path = preview_path,
        **extra,
    )
    return params, total


def _tight_memory_flags(runtime: NativeVideoRuntime, device: str, error: str) -> Optional[tuple]:
    from .sd_cpp_args import is_device_oom_text, is_vram_refusal_text
    if runtime.offload_flags or device == "cpu":
        return None
    return (
        _memory_flags("low_vram", device)
        if is_device_oom_text(error) or is_vram_refusal_text(error)
        else None
    )


# sd-server clamps a request to this many steps; sd-cli does not.
_SERVER_MAX_STEPS = 100


def _server_lacks(server: Any, request: dict[str, Any]) -> Optional[str]:
    if request["output_format"] not in server.vid_gen_output_formats():
        return "uncompressed video"
    for name in ("init_image", "end_image", "high_noise_sample_params"):
        if name in request and not server.vid_gen_accepts((name,)):
            return name
    known = server.vid_gen_defaults()
    for name in ("hires", "moe_boundary", "strength"):
        if name in request and name not in known:
            return name
    sampling = known.get("sample_params")
    if "custom_sigmas" in request["sample_params"] and "custom_sigmas" not in (sampling or ()):
        return "custom_sigmas"
    # A server that does not know the name would draw with Euler without a word.
    if request["sample_params"].get("sample_method") == "unipc" and (
        "unipc" not in server.samplers()
    ):
        return "unipc"
    return None


def _run_server(
    runtime: NativeVideoRuntime,
    params: Any,
    output: Path,
    *,
    device: str,
    on_log: Callable[[str], None],
    on_preview: Optional[Callable[[dict[str, Any]], None]],
    restart: Callable[[], None],
    cancel: threading.Event,
) -> Optional[tuple[Path, tuple[str, ...]]]:
    """None: use sd-cli, with the server stopped so the two never hold the model at once."""
    from .sd_cpp_args import build_clip_request, device_backend_flags, metal_te_cpu_rung
    from .sd_cpp_backend import output_shows_vulkan_device_lost
    from .sd_cpp_engine import SdCppCancelled
    from .sd_cpp_server import SdCppServerUnsupported
    from .video_minimax_h3 import h3_native_server_enabled

    slot = runtime.server_slot
    if slot is None or slot.disabled_reason is not None:
        return None
    if not h3_native_server_enabled() or (params.steps or 0) > _SERVER_MAX_STEPS:
        slot.stop("this clip runs on sd-cli")
        return None

    def b64(path: Optional[str]) -> Optional[str]:
        return base64.b64encode(Path(path).read_bytes()).decode("ascii") if path else None

    def request_of(wanted: Any) -> dict[str, Any]:
        return build_clip_request(
            runtime.files,
            wanted,
            init_image_b64 = b64(params.init_img),
            end_image_b64 = b64(params.end_img),
            preview = on_preview is not None,
        )

    request, lost, resent = request_of(params), False, False
    slot.begin_render()
    try:
        flags = slot.render_flags if slot.is_alive() else None
        flags = tuple(runtime.offload_flags) if flags is None else flags
        for _attempt in range(4):
            if not slot.is_alive():
                flags = _mapped_when_ram_short(runtime, flags, device, cancel)
            server = None
            try:
                server = slot.get(
                    [*flags, *device_backend_flags(runtime.device_name, list(flags))],
                    cancel_event = cancel,
                )
                slot.render_flags = flags
                if (missing := _server_lacks(server, request)) is not None:
                    raise SdCppServerUnsupported(f"no {missing}")
                output = output.with_suffix(".avi")
                output.write_bytes(
                    server.vid_gen(
                        request, on_step = on_log, on_preview = on_preview, cancel_event = cancel
                    )
                )
                return output, flags
            except SdCppCancelled:
                raise
            except SdCppServerUnsupported as exc:
                logger.warning("video.native_server_unsupported (using sd-cli): %s", exc)
                slot.disable(str(exc))
                return None
            except Exception as exc:  # noqa: BLE001
                if cancel.is_set():
                    raise SdCppCancelled("sd-server generation was cancelled.") from exc
                error = str(exc)
                alive = server is not None and server.is_alive()
                if output_shows_vulkan_device_lost(error):
                    if lost or not slot.restart_for_retry("the graphics device was lost"):
                        slot.stop("render failed")
                        raise
                    logger.warning("video.native_device_lost: smaller decode: %s", error[:300])
                    request, lost = request_of(_with_smaller_decode(params, runtime)), True
                    restart()
                    continue
                # On Windows a killed engine still counts as running but takes no clip.
                if "connection lost during vid_gen submit" in error and not resent:
                    if slot.restart_for_retry("the engine did not take the clip"):
                        logger.warning(
                            "video.native_server_gone: starting it again: %s", error[:300]
                        )
                        resent = True
                        restart()
                        continue
                if slot.lift_room_limit(error):
                    logger.warning("video.native_room_limit: without it: %s", error[:300])
                    restart()
                    continue
                retry = None
                if metal_te_cpu_rung(flags, error):
                    retry = flags
                elif flags == ():
                    retry = _tight_memory_flags(runtime, device, error)
                if retry is not None and slot.restart_for_retry("retrying with other memory flags"):
                    logger.warning("video.native_server_retry with %s: %s", retry, error[:300])
                    flags = tuple(retry)
                    restart()
                    continue
                if alive:
                    slot.stop("render failed")
                    raise
                logger.warning("video.native_server_failed (using sd-cli): %s", error[:600])
                slot.disable(f"failed: {error[:300]}")
                restart()
                return None
        raise RuntimeError("stable-diffusion.cpp could not render this clip.")
    finally:
        slot.end_render()


def _run_cli(
    runtime: NativeVideoRuntime,
    params: Any,
    output: Path,
    *,
    device: str,
    on_log: Callable[[str], None],
    restart: Callable[[], None],
    cancel: threading.Event,
) -> tuple[Path, tuple[str, ...]]:
    from .sd_cpp_args import build_sd_cpp_clip_command, device_backend_flags, metal_te_cpu_rung
    from .sd_cpp_backend import _explicit_threads, output_shows_vulkan_device_lost

    flags, lost = tuple(runtime.offload_flags), False
    for _attempt in range(3):
        flags = _mapped_when_ram_short(runtime, flags, device, cancel)
        try:
            return (
                runtime.engine.generate_video(
                    runtime.files,
                    params,
                    output_path = str(output),
                    offload = [*flags, *device_backend_flags(runtime.device_name, list(flags))],
                    threads = _explicit_threads(),
                    on_log = on_log,
                    cancel_event = cancel,
                    build_command = build_sd_cpp_clip_command,
                ),
                flags,
            )
        except RuntimeError as exc:
            if cancel.is_set():
                raise
            error = str(exc)
            if output_shows_vulkan_device_lost(error):
                if lost:
                    raise
                logger.warning("video.native_device_lost: smaller decode: %s", error[:300])
                params, lost = _with_smaller_decode(params, runtime), True
            elif metal_te_cpu_rung(flags, error):
                logger.warning(
                    "video.native_metal_te_cpu: retrying with the text encoder on the CPU: %s",
                    error[:300],
                )
            else:
                tight = _tight_memory_flags(runtime, device, error) if flags == () else None
                if not tight:
                    raise
                flags = tight
                logger.warning(
                    "video.native_oom_retry: out of memory; retrying with weights in RAM and a tiled decode: %s",
                    error[:300],
                )
            restart()
    raise RuntimeError("stable-diffusion.cpp could not render this clip.")


def generate(
    backend: Any,
    *,
    state: Any,
    prompt: str,
    negative_prompt: Optional[str],
    width: int,
    height: int,
    frames: int,
    fps: int,
    steps: int,
    guidance: float,
    guidance_2: Optional[float],
    seed: Optional[int],
    first_frame: Any,
    last_frame: Any,
    conditioning: str,
    flow_shift: Optional[float],
    live_preview: Optional[bool],
    cancel: threading.Event,
    dmd_timesteps: Optional[tuple[int, ...]] = None,
    sampler: Optional[str] = None,
) -> dict[str, Any]:
    from . import video as host
    from .diffusion_preview import preview_wanted
    from .sd_cpp_args import sd_cpp_supports_lossless_video
    from .sd_cpp_backend import _tree_reader
    from .sd_cpp_engine import SdCppCancelled
    from .video_encode import bt709_export_enabled
    from .video_minimax_h3 import (
        H3_ANCHOR_LAST,
        fit_h3_keyframe,
        inspect_video,
        transcode_video_to_mp4,
    )

    runtime: NativeVideoRuntime = state.pipe
    if seed is None:
        seed = random.SystemRandom().randrange(0, 2**53)
    binary = getattr(runtime.engine, "binary", None)
    lossless = sd_cpp_supports_lossless_video(binary)
    guided = guidance > 1 or (guidance_2 or 0) > 1
    sampler = _clip_sampler(state, sampler, guided)
    with tempfile.TemporaryDirectory(prefix = "unsloth-video-native-") as scratch:

        def stage(image: Any, name: str) -> Optional[str]:
            if image is None:
                return None
            path = Path(scratch) / f"{name}.png"
            fit_h3_keyframe(image, width, height, anchor = H3_ANCHOR_LAST).save(
                path, format = "PNG", compress_level = 1
            )
            return str(path)

        preview = Path(scratch) / "preview.webp" if preview_wanted(live_preview) else None
        params, total = clip_params(
            state,
            prompt = prompt,
            negative_prompt = negative_prompt if guided else None,
            width = width,
            height = height,
            frames = frames,
            fps = fps,
            steps = steps,
            guidance = guidance,
            guidance_2 = guidance_2,
            seed = int(seed),
            flow_shift = flow_shift,
            init_img = stage(first_frame, "first"),
            end_img = stage(last_frame, "last"),
            preview_path = str(preview) if preview else None,
            lossless = lossless,
            dmd_timesteps = dmd_timesteps,
            sampler = sampler,
        )
        if "--temporal-tiling" not in runtime.offload_flags:
            pieces = _decode_pieces(state.family, state.device, width, height, frames)
            params = replace(params, **pieces)
        record = backend._gen = {
            "active": True,
            "phase": "encode",
            "step": 0,
            "total": total,
            "started": time.monotonic(),
            "eta_seconds": None,
            "error": None,
        }
        previews = _PreviewFile(preview, record.update) if preview else None
        progress: Any = None

        def restart() -> None:
            nonlocal progress
            record.update(phase = "encode", step = 0, eta_seconds = None, **_NO_DECODE)
            progress = ClipProgress(
                total,
                record.update,
                refine = bool(params.hires_upscaler),
                measured_decode_s = runtime.decode_seconds.get((width, height, frames)),
            )

        def on_log(line: str) -> None:
            if progress.feed(line) and previews is not None:
                previews.poll()

        def on_preview(frame: dict[str, Any]) -> None:
            record.update(
                preview = "data:image/png;base64," + str(frame["b64_json"]),
                preview_seq = record.get("preview_seq", 0) + 1,
            )

        restart()
        try:
            with _tree_reader(binary, cancel, VIDEO_CANCELLED_MSG):
                if host._sd_cli_identity(binary) != runtime.binary_identity:
                    raise RuntimeError(
                        "The stable-diffusion.cpp engine this model was loaded with was replaced by an update. Load "
                        "the model again."
                    )
                run = {
                    "device": state.device,
                    "on_log": on_log,
                    "restart": restart,
                    "cancel": cancel,
                }
                out = Path(scratch) / ("clip.avi" if lossless else "clip.webm")
                clip, flags = _run_server(
                    runtime, params, out, on_preview = on_preview if preview else None, **run
                ) or _run_cli(runtime, params, out, **run)
        except SdCppCancelled:
            raise RuntimeError(VIDEO_CANCELLED_MSG) from None
        except RuntimeError as exc:
            if not cancel.is_set() and VIDEO_CANCELLED_MSG not in str(exc):
                host._note_sd_cpp_accelerator_failure(binary, str(exc), card = runtime.selected_card)
                if (said := _clip_error(str(exc))) is not None:
                    raise said from exc
            raise
        if cancel.is_set():
            raise RuntimeError(VIDEO_CANCELLED_MSG)
        record.update(phase = "export", eta_seconds = None, **_NO_DECODE)
        if progress.decode_s:
            runtime.decode_seconds[(width, height, frames)] = progress.decode_s
        out_width, out_height, out_frames, has_audio = inspect_video(clip)
        mp4_bytes = transcode_video_to_mp4(clip, fps = fps, bt709 = bt709_export_enabled())
    if cancel.is_set():
        raise RuntimeError(VIDEO_CANCELLED_MSG)
    backend._gen = {"active": False}
    return {
        "mp4_bytes": mp4_bytes,
        "seed": int(seed),
        "repo_id": state.display_repo_id or state.repo_id,
        "width": out_width,
        "height": out_height,
        "num_frames": out_frames,
        "fps": fps,
        "duration_s": out_frames / float(fps),
        "has_audio": has_audio,
        "conditioning": conditioning,
        "steps": steps,
        "guidance": guidance,
        "negative_prompt": params.negative_prompt,
        "flow_shift": flow_shift,
        # The student's noise levels are fixed.
        "applied_flow_shift": None if dmd_timesteps else flow_shift,
        "audio_flow_shift": None,
        "sampler": sampler,
        "model_kind": state.kind,
        "gguf_filename": state.gguf_filename,
        "transformer_quant": None,
        "text_encoder_quant": None,
        "memory_mode": state.memory_mode,
        "offload_policy": "model" if flags and not runtime.offload_flags else state.offload_policy,
        "baked_loras": [],
    }
