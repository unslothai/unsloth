# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import threading
import time
from typing import Any, Callable, Optional
from .rocm_bf16 import is_rocm_torch

_ENV = "UNSLOTH_DIFFUSION_VAE_PREBUILD"
_FALSE = ("0", "false", "no", "off")
# Multiple of 16 at every decoder stage.
_LATENT_SIDE = 64
# 64 misses the one-pass upsample here. Not for every class: Qwen-Image-2.1 would take 5.0 GB instead of 3.5.
_LATENT_SIDES = {"AutoencoderKLFlux2": 80}
# Latent (frames, height, width); small, but it still reaches every fused kernel.
_VIDEO_LATENT = (2, 8, 8)
# Video loads have no compile bundle, so a marker under the Triton cache dir records a finished build.
_VIDEO_CLASSES = frozenset({"AutoencoderKLLTX2Video"})
_MARKER_DIR = "unsloth_vae_prebuild"
# Free VRAM needed after the load before a second CUDA context opens.
_MIN_FREE_BYTES = 6 * 1024**3
_CHILD_TIMEOUT_S = 180.0
# Card-wide VRAM a video prebuild child holds, with margin.
_CHILD_BYTES = 3 * 1024**3
# RAM plus page file on Windows: the largest child held 5 GB, and 1 GB to spare.
_CHILD_COMMIT_BYTES = 6 * 1024**3
# Live children -> (owner, device): an image unload must not cancel a video load's child, nor the reverse.
_LIVE: dict = {}
_LIVE_LOCK = threading.Lock()
_DOWNLOAD_ENV = "UNSLOTH_DIFFUSION_DECODER_BESIDE_DOWNLOAD"
_DOWNLOAD_CLASSES = frozenset(
    {
        "AutoencoderKL",
        "AutoencoderKLFlux2",
        "AutoencoderKLQwenImage",
        "AutoencoderKLQwenImage21",
    }
)
_DOWNLOAD_START_S = 120.0
_WAITING: list = []
_STARTING = threading.Lock()  # held from the stop check until the child is in _LIVE
_BUILT: list = []


def enabled() -> bool:
    return (os.environ.get(_ENV) or "").strip().lower() not in _FALSE


def _commit_is_short(needs: int) -> bool:
    from .diffusion_memory import _windows_commit_room_for_blocks_mib
    room = _windows_commit_room_for_blocks_mib()
    return room is not None and room << 20 < needs


def _jsonable(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def _latent_shape(name: str, cfg: dict) -> Optional[list]:
    side = _LATENT_SIDES.get(name, _LATENT_SIDE)
    z_dim = cfg.get("z_dim")
    if isinstance(z_dim, int):
        return [1, z_dim, 1, side, side]
    if isinstance(cfg.get("latent_channels"), int) and "temporal_compression_ratio" in cfg:
        return [1, cfg["latent_channels"], *_VIDEO_LATENT]
    if isinstance(cfg.get("latent_channels"), int):
        return [1, cfg["latent_channels"], side, side]
    return None


def plan(pipe: Any) -> Optional[dict]:
    import torch

    vae = getattr(pipe, "vae", None)
    if vae is None or not getattr(vae, "_unsloth_vae_fused_installed", 0):
        return None
    config = getattr(vae, "config", None)
    if config is None:
        return None
    try:
        decoder = getattr(vae, "decoder", None) or vae
        weight = next(p for p in decoder.parameters() if p.is_floating_point())
    except StopIteration:
        return None
    if weight.device.type != "cuda":
        return None
    cfg = _jsonable(dict(config))
    shape = _latent_shape(type(vae).__name__, cfg)
    if shape is None:
        return None
    return {
        "module": type(vae).__module__,
        "name": type(vae).__name__,
        "config": cfg,
        "dtype": str(weight.dtype).replace("torch.", ""),
        "device": int(
            weight.device.index if weight.device.index is not None else torch.cuda.current_device()
        ),
        "shape": shape,
    }


def maybe_kick(
    pipe: Any,
    compile_ctx: Any,
    logger: Any = None,
) -> bool:
    """Never blocks, never raises."""
    if not enabled():
        return False
    try:
        import torch

        if is_rocm_torch(torch) or not torch.cuda.is_available():
            return False
        if compile_ctx is None or getattr(compile_ctx, "hit", False):
            return False  # a restart's Triton cache already holds the kernels
        job = plan(pipe)
        if job is None or _built(job):
            return False
        from .diffusion_memory import cuda_mem_get_info, user_budget_reserve_bytes

        free, total = cuda_mem_get_info(job["device"])
        pending = _pending_runtime_bytes(pipe)
        if free - user_budget_reserve_bytes(job["device"], total) - pending < _MIN_FREE_BYTES:
            if pending and logger is not None:
                logger.info(
                    "diffusion.vae_prebuild: skipped (the streamed placement still allocates %d MiB)",
                    pending >> 20,
                )
            return False
        job["owner"] = "image"
        return _spawn(job, logger)
    except Exception as exc:  # noqa: BLE001 - a prebuild, never a failed load
        if logger is not None:
            logger.info("diffusion.vae_prebuild: skipped (%s: %s)", type(exc).__name__, exc)
        return False


def _triton_cache_dir() -> Optional[str]:
    path = os.environ.get("TRITON_CACHE_DIR")
    if not path:
        try:
            import triton
            path = triton.knobs.cache.dir
        except Exception:  # noqa: BLE001 - an older Triton: its documented default, rooted at TRITON_HOME
            home = os.environ.get("TRITON_HOME") or os.path.expanduser("~")
            path = os.path.join(home, ".triton", "cache")
    return str(path) if path else None


def _fused_source_digest() -> Optional[str]:
    """An edited kernel is a new Triton cache entry, so it must be a new marker too."""
    import hashlib
    try:
        from . import diffusion_vae_fused
        with open(diffusion_vae_fused.__file__, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:16]
    except Exception:  # noqa: BLE001
        return None


def _marker_path(job: dict) -> Optional[str]:
    """The marker lives inside the Triton cache dir, so wiping the cache drops it."""
    import hashlib
    import json

    import torch

    from .diffusion_probe_cache import _triton_version

    root = _triton_cache_dir()
    if not root:
        return None
    triton_version = _triton_version()
    toolkit = None
    if job.get("owner") == "download":
        from torch.utils.cpp_extension import CUDA_HOME

        # Its libdevice is part of every kernel's key.
        toolkit = os.path.realpath(CUDA_HOME) if CUDA_HOME else "none"
    key = json.dumps(
        [
            job.get("name"),
            job.get("config"),
            job.get("dtype"),
            job.get("shape"),
            str(torch.__version__),
            triton_version,
            list(torch.cuda.get_device_capability(job["device"])),
            _fused_source_digest(),
            # Triton keys its cache on these too.
            sorted((k, v) for k, v in os.environ.items() if k.startswith("TRITON_")),
            *([toolkit] if toolkit else []),
        ],
        sort_keys = True,
    )
    return os.path.join(root, _MARKER_DIR, hashlib.sha256(key.encode()).hexdigest()[:32] + ".done")


def maybe_kick_video(pipe: Any, logger: Any = None) -> bool:
    """Skipped once this Triton cache holds the build. Never blocks, never raises."""
    if not enabled():
        return False
    try:
        import torch

        if is_rocm_torch(torch) and torch.cuda.is_available():
            return _maybe_kick_rocm_conv3d(pipe, logger)
        if is_rocm_torch(torch) or not torch.cuda.is_available():
            return False
        job = plan(pipe)
        if job is None or job["name"] not in _VIDEO_CLASSES:
            return False
        marker = _marker_path(job)
        if marker is None or os.path.exists(marker):
            return False
        from .diffusion_memory import cuda_mem_get_info, user_budget_reserve_bytes

        free, total = cuda_mem_get_info(job["device"])
        pending = _pending_runtime_bytes(pipe)
        if free - user_budget_reserve_bytes(job["device"], total) - pending < _MIN_FREE_BYTES:
            return False
        job["marker"] = marker
        job["owner"] = "video"
        return _spawn(job, logger)
    except Exception as exc:  # noqa: BLE001 - a prebuild, never a failed load
        if logger is not None:
            logger.info("diffusion.vae_prebuild: skipped (%s: %s)", type(exc).__name__, exc)
        return False


def _maybe_kick_rocm_conv3d(pipe: Any, logger: Any) -> bool:
    import sys

    router = sys.modules.get(f"{__package__}.diffusion_rocm_triton_conv3d")
    if router is None:
        return False
    return router.prebuild(getattr(pipe, "vae", None), logger) > 0


def _built(job: dict) -> bool:
    return any(
        all(done[k] == job[k] for k in ("name", "dtype", "device"))
        and all(job["config"].get(k, v) == v for k, v in done["config"].items())
        for done in list(_BUILT)
    )


def _downloaded_plan(hub: str, repos: Any, dtype: Any, device: int) -> Optional[dict]:
    import json
    from pathlib import Path

    for repo in repos:
        root = Path(hub) / ("models--" + str(repo).replace("/", "--")) / "snapshots"
        for path in root.glob("*/vae/config.json"):
            try:
                cfg = json.loads(path.read_text(encoding = "utf-8"))
            except (OSError, ValueError):
                continue
            name = cfg.get("_class_name") if isinstance(cfg, dict) else None
            if name not in _DOWNLOAD_CLASSES:
                continue
            cfg = _jsonable({k: v for k, v in cfg.items() if not k.startswith("_")})
            shape = _latent_shape(name, cfg)
            if shape is None:
                continue
            return {
                "name": name,
                "config": cfg,
                "dtype": str(dtype).replace("torch.", ""),
                "device": int(device),
                "shape": shape,
                "owner": "download",
            }
    return None


def build_beside_download(
    repos: tuple,
    dtype: Any,
    device: int,
    downloading: Callable[[], Optional[bool]],
    others_build: Callable[[], bool],
    logger: Any = None,
) -> bool:
    """The caller ends the children of an earlier download first."""
    if not enabled() or (os.environ.get(_DOWNLOAD_ENV) or "").strip().lower() in _FALSE:
        return False
    import torch

    if is_rocm_torch(torch) or not torch.cuda.is_available():
        return False
    from .diffusion import hub_cache_dir

    hub = hub_cache_dir()  # the chosen model folder is known to this thread only
    stop = threading.Event()

    def run() -> None:
        try:
            job, began = None, time.monotonic()
            while True:
                now = downloading()
                if now is False or (now is None and time.monotonic() - began > _DOWNLOAD_START_S):
                    return
                if now and not others_build():
                    job = _downloaded_plan(hub, repos, dtype, device)
                    if job is not None:
                        break
                if stop.wait(0.5):
                    return
            marker = _marker_path(job)
            if marker is None:
                return
            if os.path.exists(marker):
                _BUILT.append(job)
                return
            from .diffusion_memory import cuda_mem_get_info, user_budget_reserve_bytes

            free, total = cuda_mem_get_info(device)
            if free - user_budget_reserve_bytes(device, total) < _MIN_FREE_BYTES:
                return
            job["marker"] = marker
            t0 = time.perf_counter()
            with _STARTING:
                if stop.is_set() or not _spawn(job, None):
                    return
            while _running("download"):
                if stop.wait(0.25) or downloading() is False:
                    cancel_all("download")
                    return
            if not os.path.exists(marker):
                return
            _BUILT.append(job)
            if logger is not None:
                logger.info(
                    "diffusion.vae_prebuild: %s's kernels ready in %.1f s beside the download",
                    job["name"],
                    time.perf_counter() - t0,
                )
        except Exception as exc:  # noqa: BLE001
            if logger is not None:
                logger.debug("diffusion.vae_prebuild: nothing built beside the download: %r", exc)
        finally:
            with _LIVE_LOCK:
                if stop in _WAITING:
                    _WAITING.remove(stop)

    with _LIVE_LOCK:
        _WAITING.append(stop)
    threading.Thread(target = run, name = "unsloth-vae-beside-download", daemon = True).start()
    return True


def _running(owner: str) -> bool:
    with _LIVE_LOCK:
        procs = [p for p, (o, _d) in _LIVE.items() if o == owner]
    return any(p.is_alive() for p in procs)


def end_beside_download() -> None:
    """The child's card memory is free again when this returns: a load measures the card next."""
    with _LIVE_LOCK:
        for stop in _WAITING:
            stop.set()
    with _STARTING:
        pass
    cancel_all("download")


def _pending_runtime_bytes(pipe: Any) -> int:
    """Streamed-tier seed + prefetch window: budgeted but not yet allocated when the gate reads free memory."""
    reserve = getattr(pipe, "_unsloth_measured_reserve", None)
    if not reserve or len(reserve) <= 12 or not reserve[12]:
        return 0
    from .diffusion_memory import _stream_window_mib

    return (int(reserve[0] or 0) + max(0, int(_stream_window_mib(pipe)))) << 20


def _spawn(
    job: dict,
    logger: Any,
    target: tuple = (__name__, "_child_entry"),
    timeout: float = _CHILD_TIMEOUT_S,
    on_exit: Any = None,
) -> bool:
    import multiprocessing as mp

    from utils.native_path_leases import (
        native_path_secret_removed_for_child_start,
        run_without_native_path_secret,
    )
    from utils.process_lifetime import adopt_pid, is_process_shutting_down, spawn_on_lifetime_thread

    # The shutdown sweep may already have run, so a child started now would outlive the server.
    if is_process_shutting_down():
        return False
    picture = 0 if job.get("owner") == "download" else _MIN_FREE_BYTES
    if _commit_is_short(_CHILD_COMMIT_BYTES + picture):
        if logger is not None:
            logger.info("diffusion.vae_prebuild: skipped (RAM plus page file are short)")
        return False
    ctx = mp.get_context("spawn")
    with native_path_secret_removed_for_child_start():
        proc = ctx.Process(
            target = run_without_native_path_secret,
            args = (target[0], target[1], {}, job),
            daemon = True,
        )
        # PR_SET_PDEATHSIG follows the spawning thread: a child of the load thread dies when the load returns.
        spawn_on_lifetime_thread(proc.start)
    with _LIVE_LOCK:
        _LIVE[proc] = (job.get("owner", "image"), int(job["device"]))
    try:
        adopt_pid(proc.pid)
    except Exception:  # noqa: BLE001
        pass
    # Recheck once the pid is recorded: shutdown can begin between the gate above and the adoption.
    if is_process_shutting_down():
        _stop(proc)
        return False

    def reap() -> None:
        proc.join(timeout)
        _stop(proc)
        if logger is not None:
            logger.info("diffusion.vae_prebuild: child exited (%s)", proc.exitcode)
        if on_exit is not None:
            try:
                on_exit(proc.exitcode)
            except Exception:  # noqa: BLE001
                pass

    threading.Thread(target = reap, name = "unsloth-vae-prebuild-reaper", daemon = True).start()
    if logger is not None:
        logger.info(
            "diffusion.vae_prebuild: building %s's fused kernels in a child (pid %s)",
            job["name"],
            proc.pid,
        )
    return True


def _stop(proc: Any) -> None:
    try:
        if proc.is_alive():
            proc.kill()
            proc.join(5.0)
    finally:  # listed until it is gone: a second caller waits for it too
        with _LIVE_LOCK:
            _LIVE.pop(proc, None)
    try:
        from utils.process_lifetime import forget_pid
        if not proc.is_alive():
            forget_pid(proc.pid)
    except Exception:  # noqa: BLE001
        pass


def cancel_all(owner: Optional[str] = None) -> int:
    """Kill the live prebuild children of owner ("image" / "video"; None = all). Never raises."""
    if owner in (None, "video"):
        import sys
        router = sys.modules.get(f"{__package__}.diffusion_rocm_triton_conv3d")
        if router is not None:
            try:
                router.cancel_pending()
            except Exception:  # noqa: BLE001
                pass
    with _LIVE_LOCK:
        procs = [p for p, (o, _d) in _LIVE.items() if owner is None or o == owner]
    for proc in procs:
        try:
            _stop(proc)
        except Exception:  # noqa: BLE001
            pass
    return len(procs)


def yield_to_render(owner: str, logger: Any = None) -> int:
    """Stops owner's children when VRAM is too tight for child + render."""
    stopped = 0
    try:
        import torch

        from .diffusion_memory import cuda_mem_get_info, user_budget_reserve_bytes

        with _LIVE_LOCK:
            live = [(p, d) for p, (o, d) in _LIVE.items() if o == owner]
        for proc, device in live:
            if not proc.is_alive():
                continue
            free, total = cuda_mem_get_info(device)
            if free - user_budget_reserve_bytes(device, total) >= _MIN_FREE_BYTES + _CHILD_BYTES:
                continue
            _stop(proc)
            stopped += 1
            if logger is not None:
                logger.info(
                    "diffusion.vae_prebuild: stopped the %s child (pid %s): the render needs the VRAM",
                    owner,
                    proc.pid,
                )
    except Exception:  # noqa: BLE001 - a prebuild, never a failed render
        pass
    return stopped


def _untrained(cls: Any, config: dict, device: str, dtype: Any) -> Any:
    """Built on the card in its own dtype: a float32 build in RAM took 2.5 GB beside the first prompt encode (LTX-2.5)."""
    import torch

    default = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device(device):
            vae = cls.from_config(config)
    finally:
        torch.set_default_dtype(default)
    return vae.to(device = device, dtype = dtype).eval()


def _take_the_loads_libdevice() -> None:
    """Libdevice's bytes are in every kernel's cache key, so a child started before the load must switch too."""
    from torch._inductor import config

    from .diffusion_aot_cache import pin_triton_libdevice

    if hasattr(config, "emulate_precision_casts"):
        config.emulate_precision_casts = True
        pin_triton_libdevice()


def _child_entry(job: dict) -> None:
    import diffusers
    import torch

    from core.inference import diffusion_vae_fused

    # Only diffusers' own exported VAE classes: the job must never pick a module to import.
    cls = getattr(diffusers, job["name"], None)
    if cls is None or job.get("module", cls.__module__) != cls.__module__:
        return
    if job.get("owner") == "download":
        _take_the_loads_libdevice()
    torch.cuda.set_device(job["device"])
    dtype = getattr(torch, job["dtype"])
    vae = _untrained(cls, job["config"], f"cuda:{job['device']}", dtype)
    if not diffusion_vae_fused.install(vae, None):
        return
    with torch.inference_mode():
        z = torch.zeros(job["shape"], device = f"cuda:{job['device']}", dtype = dtype)
        vae.decode(z)
    torch.cuda.synchronize()
    # A fused pass that fell back to stock compiled nothing: no marker, so the next load tries again.
    if any(getattr(m, "_unsloth_vae_fused_failed", False) for m in vae.modules()):
        return
    marker = job.get("marker")
    if marker:
        os.makedirs(os.path.dirname(marker), exist_ok = True)
        with open(marker, "w", encoding = "utf-8") as f:
            f.write(job["name"] + "\n")
