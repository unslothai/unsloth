# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Native stable-diffusion.cpp diffusion backend (the no-GPU tier).

``SdCppDiffusionBackend`` presents the SAME public surface the image routes use on the diffusers
``DiffusionBackend``, but is backed by the ``sd-cli`` subprocess (``SdCppEngine``) instead of an
in-process diffusers pipeline. The engine router selects it only when no usable CUDA/ROCm/XPU GPU is
present, where it is measurably faster and far lighter on RAM than diffusers.

It reuses the transformer GGUF the diffusers path already downloads and additionally fetches the
per-family single-file VAE + text encoders declared in ``diffusion_families`` (sd-cli cannot read
the sharded diffusers components). The binary is installed lazily on first use; if it is unavailable
or the family has no native mapping, the router falls back to diffusers, so this backend is only
ever asked to run requests it can serve. Import-light on purpose: no torch / diffusers here, so
selecting it on a CPU box does not drag the heavy GPU stack into the process.
"""

from __future__ import annotations

import base64
import contextlib
import json
import logging
import functools
import os
import re
import shutil
import sys
import threading
import time
import weakref
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Optional

from core.inference.inference_gate import holds_inference, pauses_background_embedding
from core.inference.diffusion_auto_policy import build_resolved_record, format_generation_for_log
from core.inference.diffusion_compat import flux2_inner_dim_for_pick
from core.inference.diffusion_device import (
    auto_cuda_ordinal_for_load,
    resolve_diffusion_device_target,
    resolve_selected_cuda_ordinal,
    resolve_selected_cuda_ordinals,
)
from core.inference.diffusion_multigpu import (
    AUTOMATIC_ORDINALS,
    multigpu_all_enabled,
    with_load_selection,
)
from core.inference.sd_cpp_multigpu import split_for_load
from core.inference import finished_images, hub_replay, page_read_ahead, sd_cpp_replicas
from core.inference.diffusion_families import (
    krea2_raw_checkpoint,
    krea2_sd_cpp_flow_shift,
    sd_cpp_flow_shift_for,
    MOSS_IMAGE_FAMILY_NAME,
    DIFFUSION_CANCELLED_MSG,
    DIFFUSION_NOT_LOADED_MSG,
    DiffusionFamily,
    DiffusionModelReplacedError,
    require_pinned_checkpoint,
    family_for_checkpoint,
    family_pipeline_class,
    LoadIdentity,
    detect_family_for_pick,
    format_load_lora_specs,
    load_identity,
    load_lora_signature,
    family_sd_cpp_supported,
    mirror_repo,
    legacy_source_repo,
    prefer_cached_legacy_source,
    prefer_ungated_mirror,
    canonical_base,
    named_variant_base,
    normalize_load_lora_specs,
    resolve_base_repo,
    resolve_local_gguf_child,
    sd_cpp_text_encoder_cached_alternatives,
    sd_cpp_text_encoders_for,
    supported_family_names,
    _family_override_resolved,
)
from core.inference.diffusion_flow_shift import (
    SAMPLE_SIGMAS_KEY,
    sd_cpp_sample_sigmas,
    valid_sample_sigmas,
)
from core.inference.diffusion_memory import (
    OFFLOAD_GROUP,
    OFFLOAD_MODEL,
    OFFLOAD_NONE,
    OFFLOAD_SEQUENTIAL,
)
from core.inference import sd_cpp_args as sd_cpp_args_mod
from core.inference.sd_cpp_args import (
    CPU_BACKEND_FLAGS,
    SdCppGenParams,
    SdCppModelFiles,
    build_img_gen_request,
    device_backend_flags,
    is_ggml_unsupported_op_abort,
    offload_flags,
    sd_cli_output_paths,
    without_device_backend_flags,
)
from core.inference.sd_cpp_engine import (
    NATIVE_GENERATION_TIMEOUT_S,
    SdCppCancelled,
    SdCppEngine,
    binary_accelerator,
    find_sd_cpp_binary,
    find_sd_server_binary,
    help_text_identifies_sd_cpp,
    is_managed_binary,
    legacy_sibling_install_root,
    managed_install_root,
    owning_managed_root,
    runtime_env,
)
from core.inference.sd_cpp_lora_copies import KeptLoraCopies
from core.inference.sd_cpp_server import SdCppLatentFormatError, SdCppServer
from loggers import get_logger
from utils import binary_scan
from utils.gpu_memory_events import invalidates_gpu_memory as _invalidates_gpu_memory
from utils.account_context import account_thread, current_account_id
from utils.card_names import (
    normalized_card_name as _normalized_card_name,
    without_driver_tag as _without_driver_tag,
)
from utils.subprocess_compat import (
    windows_hidden_subprocess_kwargs,
    windows_loader_error_boxes_suppressed,
)

logger = get_logger(__name__)

# Only a denominator equal to the requested steps is trusted.
_STEP_RE = re.compile(r"(\d+)\s*/\s*(\d+)")

# Serialises the one-time binary install so concurrent first-loads don't race.
# Reentrant: _usable_or_discard_managed also runs inside an install.
_install_lock = threading.RLock()

# Installs are writers, one-shot sd-cli runs readers: admission must be one decision.
# Held only across the state change; readers never take _install_lock, so no lock cycle.
_tree_state = threading.Condition()
_tree_readers = 0
_tree_installing = False
# A download can legitimately take minutes; wait rather than run a binary that is being replaced
_TREE_WAIT_TIMEOUT_S = 900.0
# Nothing notifies on cancel, so poll rather than one long wait.
_TREE_WAIT_TICK_S = 0.5


@contextlib.contextmanager
def _tree_claimed_for_install():
    """Yields False when the tree is busy; caller keeps what is on disk and retries later."""
    global _tree_installing
    with _tree_state:
        if _tree_readers or _tree_installing or _managed_tree_in_use():
            yield False
            return
        _tree_installing = True
    try:
        yield True
    finally:
        with _tree_state:
            _tree_installing = False
            _tree_state.notify_all()


@contextlib.contextmanager
def _tree_reader(
    binary: Optional[str],
    cancel_event: Optional[threading.Event] = None,
    cancelled_message: str = DIFFUSION_CANCELLED_MSG,
):
    """Claims only managed binaries (else unrelated bundle downloads would block them); a timeout is not admission and the wait is cancellable."""
    global _tree_readers
    if not is_managed_binary(binary):
        yield
        return
    with _tree_state:
        if _tree_installing:
            logger.info("waiting for the sd.cpp install to finish before starting a generation")
            deadline = time.monotonic() + _TREE_WAIT_TIMEOUT_S
            while _tree_installing:
                if cancel_event is not None and cancel_event.is_set():
                    # The video path recognises only its own sentinel, and an image message reaching it reads as Video generation failed for a plain cancel.
                    raise RuntimeError(cancelled_message)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError(
                        f"the stable-diffusion.cpp install is still replacing its binaries after "
                        f"{int(_TREE_WAIT_TIMEOUT_S)}s. Try again once it has finished."
                    )
                _tree_state.wait_for(
                    lambda: not _tree_installing, timeout = min(remaining, _TREE_WAIT_TICK_S)
                )
        _tree_readers += 1
    try:
        yield
    finally:
        with _tree_state:
            _tree_readers -= 1
            _tree_state.notify_all()


# Max images per img_gen job; larger Unsloth batches (up to 32) are split into these chunks
_MAX_SERVER_BATCH = 8


# Families whose bases ship a model_index.json ``sample_sigmas`` grid; every other load skips the card and index reads.
_SAMPLE_SIGMAS_FAMILIES = frozenset({"qwen-image-2.1"})


def _base_sample_sigmas(
    repo_id: str,
    base: str,
    hf_token: Optional[str],
    *,
    family: str,
    explicit_base: bool,
    local_files_only: bool,
    named_base: Optional[str] = None,
) -> tuple[Optional[tuple[float, ...]], str]:
    """(the base's model_index.json grid or None, that base). Without an explicit base the card's ``base_model``
    names it, as on the diffusers route, so a community Turbo GGUF does not read 2.1's index."""
    if family not in _SAMPLE_SIGMAS_FAMILIES:
        return None, base
    try:
        from core.inference.diffusion import (
            _hf_base_model,
            _is_trusted_diffusion_repo,
            hub_cache_dir,
        )
        from core.inference.diffusion_comfy_components import read_model_index

        if not explicit_base and not local_files_only:
            tag = _hf_base_model(repo_id, hf_token)
            # Same trust bar as the diffusers resolver: the tag is repo-author metadata.
            if tag and _is_trusted_diffusion_repo(tag):
                base = canonical_base(tag)
            elif tag is None and named_base:
                base = named_base
        elif not explicit_base and named_base:
            # Cache-only (e.g. the OpenAI route's auto-switch) reads no card: the pick's own name decides.
            base = named_base
        # Read the repo the plan staged it under (_grid_fetch_repo: unsloth mirror unless upstream
        # has it), never the vendor id; cache-only reads try both roots and the upstream id.
        fetch = _grid_fetch_repo(base, hf_token)
        repos = tuple(dict.fromkeys((fetch, base))) if local_files_only else (fetch,)
        roots = (hub_cache_dir(), None) if local_files_only else (hub_cache_dir(),)
        attempts = [(repo, root) for repo in repos for root in roots]
        for i, (repo, root) in enumerate(attempts):
            try:
                index = read_model_index(
                    repo, hf_token = hf_token, local_files_only = local_files_only, cache_dir = root
                )
                break
            except Exception:  # noqa: BLE001
                if i == len(attempts) - 1:
                    raise
    except Exception as exc:  # noqa: BLE001 - no grid is the pre-grid behaviour
        logger.debug("sd_cpp.sample_sigmas_unavailable: %s", exc)
        return None, base
    grid = valid_sample_sigmas(index.get(SAMPLE_SIGMAS_KEY) if isinstance(index, dict) else None)
    if grid is not None:
        logger.info(
            "sd_cpp: %s ships a %d-step sampling grid; passing it as custom sigmas", base, len(grid)
        )
    return grid, base


def _grid_fetch_repo(base: str, hf_token: Optional[str]) -> str:
    """The repo a base's ``model_index.json`` sampling grid is fetched from: the same per-repo swap the assets take, so
    the plan stages it where the load reads it (a routed base's unsloth mirror, e.g. unsloth/Qwen-Image-2.1-Turbo-FP8
    for Qwen/Qwen-Image-2.1-Turbo, unless the upstream already holds the file)."""
    files = ["model_index.json"]
    return prefer_cached_legacy_source(prefer_ungated_mirror(base, hf_token, files = files), files)


from core.inference.cpu_quota import _cgroup_cpu_limit  # noqa: E402,F401  (tests patch it here)


@functools.lru_cache(maxsize = 1)
def _libc() -> Any:
    """Cached: ``find_library`` walks the filesystem."""
    import ctypes
    import ctypes.util

    libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.dylib")
    libc.sysctlbyname.argtypes = [
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    libc.sysctlbyname.restype = ctypes.c_int
    return libc


def _sysctl(name: str, as_str: bool = False) -> Any:
    try:
        import ctypes

        libc = _libc()
        if as_str:
            buf = ctypes.create_string_buffer(64)
            size = ctypes.c_size_t(len(buf))
            ok = libc.sysctlbyname(name.encode(), buf, ctypes.byref(size), None, 0) == 0
            return buf.value.decode(errors = "replace") if ok else None
        value = ctypes.c_int(0)
        size = ctypes.c_size_t(ctypes.sizeof(value))
        ok = libc.sysctlbyname(name.encode(), ctypes.byref(value), ctypes.byref(size), None, 0) == 0
        return int(value.value) if ok and value.value > 0 else None
    except Exception:  # noqa: BLE001
        return None


# M5 Pro / Max: perflevel0 "Super", perflevel1 "Performance".
_FAST_PERF_LEVELS = ("super", "performance")


def _apple_performance_cores() -> Optional[int]:
    """macOS fast cores: perflevel0 plus lower tiers named Super/Performance (sd.cpp reads perflevel0 only).
    No SMT, so ``cpu_count() // 2`` undercounts."""
    if sys.platform != "darwin":
        return None
    levels = _sysctl("hw.nperflevels") or 0
    total = 0
    for level in range(levels):
        if level > 0:
            name = _sysctl(f"hw.perflevel{level}.name", as_str = True)
            if name is None or name.strip().lower() not in _FAST_PERF_LEVELS:
                continue
        total += _sysctl(f"hw.perflevel{level}.physicalcpu") or 0
    return total or _sysctl("hw.perflevel0.physicalcpu") or _sysctl("hw.physicalcpu")


from utils.cpu_threads import _linux_physical_cores  # noqa: E402  (tests patch it here)


# 0 keeps one sd.cpp thread per physical core on a small SMT host (the default runs one per logical CPU there).
SD_CPP_CPU_SMT_ENV = "UNSLOTH_DIFFUSION_CPU_SMT"
SD_CPP_CPU_SMT_MAX_CORES = 4


def _linux_hybrid_cpu(sysfs: str = "/sys/devices") -> bool:
    """Intel hybrid (P + E) hosts register a ``cpu_atom`` PMU."""
    try:
        with open(f"{sysfs}/cpu_atom/cpus", encoding = "utf-8") as f:
            return bool(f.read().strip())
    except OSError:
        return False


def _smt_threads_enabled() -> bool:
    return os.environ.get(SD_CPP_CPU_SMT_ENV, "").strip().lower() not in ("0", "false", "no", "off")


# GetLogicalProcessorInformationEx: RelationProcessorCore records (one per physical core).
_RELATION_PROCESSOR_CORE = 0


def _parse_windows_cores(buf: bytes) -> Optional[tuple[int, bool]]:
    """(cores, hybrid); byte 9 of each record is EfficiencyClass, more than one class = P + E cores."""
    import struct

    offset, cores, classes = 0, 0, set()
    while offset + 10 <= len(buf):
        relationship, size = struct.unpack_from("<II", buf, offset)
        if size <= 0:
            return None
        if relationship == _RELATION_PROCESSOR_CORE:
            cores += 1
            classes.add(buf[offset + 9])
        offset += size
    return (cores, len(classes) > 1) if cores else None


def _windows_cores() -> Optional[tuple[int, bool]]:
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
        size = wintypes.DWORD(0)
        kernel32.GetLogicalProcessorInformationEx(
            _RELATION_PROCESSOR_CORE, None, ctypes.byref(size)
        )
        if not size.value:
            return None
        buf = ctypes.create_string_buffer(size.value)
        if not kernel32.GetLogicalProcessorInformationEx(
            _RELATION_PROCESSOR_CORE, buf, ctypes.byref(size)
        ):
            return None
        return _parse_windows_cores(buf.raw[: size.value])
    except Exception:  # noqa: BLE001
        return None


def _smt_threads(physical: int, allowed: Optional[int], hybrid: bool, smt: bool) -> int:
    if (
        smt
        and allowed
        and physical < allowed
        and physical <= SD_CPP_CPU_SMT_MAX_CORES
        and _smt_threads_enabled()
        and not hybrid
    ):
        return allowed
    return physical


def _default_threads(smt: bool = True) -> int:
    """Hybrid hosts keep one thread per core: ggml's even split would wait on E cores. SMT only pays up to
    ``SD_CPP_CPU_SMT_MAX_CORES`` physical cores (measured 1.06-1.26x there, slower on 16 cores)."""
    try:
        configured = int(os.environ.get("UNSLOTH_CPU_THREADS") or 0)
    except ValueError:
        configured = 0
    if configured > 0:
        return configured
    performance_cores = _apple_performance_cores()
    if performance_cores:
        return performance_cores
    linux = sys.platform.startswith("linux")
    physical = _linux_physical_cores() if linux else None
    windows = None if linux else _windows_cores()
    if physical:
        threads = _smt_threads(physical, _allowed_cpus(), _linux_hybrid_cpu(), smt)
    elif windows is not None:
        cores, hybrid = windows
        threads = _smt_threads(cores, os.cpu_count(), hybrid, smt)
    else:
        cpu = os.cpu_count()
        threads = cpu // 2 if cpu else 8
    limit = _cgroup_cpu_limit() if linux else None
    return max(1, min(threads, limit) if limit else threads)


def _sd_cpp_default_threads(cpu: Optional[int]) -> Optional[int]:
    """What an sd.cpp build without its own topology read runs (``hardware_concurrency`` halved above 4 CPUs)."""
    if not cpu:
        return None
    return cpu if cpu <= 4 else cpu // 2


def _allowed_cpus() -> Optional[int]:
    """CPUs in this process's affinity mask, or None when unreadable."""
    try:
        return len(os.sched_getaffinity(0)) or None
    except (AttributeError, OSError):
        return None


def _cpus_restricted(cpu: Optional[int]) -> bool:
    """True when a cpuset / taskset or a cgroup quota leaves this process fewer CPUs than the host has."""
    if not cpu:
        return False
    allowed = _allowed_cpus()
    limit = _cgroup_cpu_limit()
    return (allowed is not None and allowed < cpu) or (limit is not None and limit < cpu)


def _explicit_threads() -> Optional[int]:
    """``UNSLOTH_CPU_THREADS``, the macOS fast cores, or (Linux, Windows) the thread count above whenever it differs
    from what sd.cpp would pick by itself; None keeps sd.cpp's default. sd.cpp halves the logical CPUs on Windows (and
    on Linux before the fork's topology fix) and ignores the affinity mask: hosts without SMT need the count passed."""
    try:
        configured = int(os.environ.get("UNSLOTH_CPU_THREADS") or 0)
    except ValueError:
        configured = 0
    if configured > 0:
        return configured
    performance_cores = _apple_performance_cores()
    if performance_cores:
        return performance_cores
    if sys.platform.startswith("linux") or sys.platform == "win32":
        cpu = os.cpu_count()
        threads = _default_threads(smt = False)
        sd_default = _sd_cpp_default_threads(cpu)
        # sd.cpp never reads cpu.max: pass a quota-set count even when it equals sd_default (8 cores, no SMT, quota 4).
        limit = _cgroup_cpu_limit() if sys.platform.startswith("linux") else None
        if limit is not None and threads == limit:
            return threads
        if threads == sd_default:
            return None
        # Fewer threads than sd.cpp's all-CPU default at 4 CPUs or fewer, only because of SMT: the extra siblings
        # measured faster (2 vCPU / 1 core, 4 vCPU / 2 cores), so keep sd.cpp's count unless something restricts us.
        if sd_default is not None and threads < sd_default and not _cpus_restricted(cpu):
            return None
        return threads
    return None


# Last sd.cpp start / install failure, so a refusal can name the fix. win-cpu-x64 needs the MSVC runtime but ships none.
NATIVE_FAILURE_DLL = "dll"
NATIVE_FAILURE_EXEC = "exec"
NATIVE_FAILURE_INSTALL = "install"
_native_start_failure: Optional[tuple[str, str]] = None

_WINDOWS_LOADER_STATUS_NAMES = {
    0xC0000135: "STATUS_DLL_NOT_FOUND",
    0xC0000139: "STATUS_ENTRYPOINT_NOT_FOUND",
    0xC0000142: "STATUS_DLL_INIT_FAILED",
}


def note_native_start_failure(kind: str, detail: str) -> None:
    global _native_start_failure
    _native_start_failure = (kind, str(detail))


def last_native_start_failure() -> Optional[tuple[str, str]]:
    return _native_start_failure


def clear_native_start_failure() -> None:
    global _native_start_failure
    _native_start_failure = None


def classify_start_status(binary: str, returncode: int) -> Optional[tuple[str, str]]:
    """``(kind, detail)`` when ``returncode`` from a ``--help`` probe means the executable never started, else None."""
    name = os.path.basename(str(binary))
    code = returncode + (1 << 32) if returncode < 0 and returncode < -(1 << 16) else returncode
    if code in _WINDOWS_IMAGE_LOAD_FAILURE_STATUSES:
        return (
            NATIVE_FAILURE_DLL,
            f"{name} exited 0x{code:08X} ({_WINDOWS_LOADER_STATUS_NAMES.get(code, 'loader failure')})",
        )
    if code in (126, 127):
        return (
            NATIVE_FAILURE_EXEC,
            f"{name} exited {code} (a shared library or the loader is missing)",
        )
    if code < 0:
        return NATIVE_FAILURE_EXEC, f"{name} was killed by signal {-code}"
    return None


# A runnable verdict holds per binary version, bin-dir listing and env; the TTL bounds a host library
# removed outside the bin dir. Unrunnable or flaky answers are never cached, so a repair is seen at once.
_RUNNABLE_TTL_S = 300.0


def _server_binary_runnable(binary: str) -> bool:
    """Probes runnability with the server's env before a multi-GB asset download; only OSError or exit 126/127/0xC0000135 means unrunnable."""
    try:
        bindir = os.stat(os.path.dirname(os.path.abspath(str(binary))) or ".")
        extra = (
            binary_scan.env_key(runtime_env(binary)),
            (bindir.st_ino, bindir.st_mtime_ns, getattr(bindir, "st_ctime_ns", 0)),
        )
    except Exception:  # noqa: BLE001 - no cache key: probe live, as before
        return _probe_server_binary_runnable(binary)[0]
    return binary_scan.probe(
        binary,
        "sd_server_runnable",
        lambda: _probe_server_binary_runnable(binary),
        extra = extra,
        ttl = _RUNNABLE_TTL_S,
        keep = lambda verdict: verdict == (True, True),
    )[0]


def _probe_server_binary_runnable(binary: str) -> tuple[bool, bool]:
    """(runnable, decisive): a flaky probe passes but is not evidence worth keeping."""
    import subprocess

    try:
        with windows_loader_error_boxes_suppressed():
            proc = subprocess.run(
                [binary, "--help"],
                capture_output = True,
                timeout = 20,
                env = runtime_env(binary),
                **windows_hidden_subprocess_kwargs(),
            )
    except OSError as exc:
        # cannot exec at all (wrong arch / no execute bit / missing loader)
        note_native_start_failure(NATIVE_FAILURE_EXEC, f"{os.path.basename(str(binary))}: {exc}")
        return False, True
    except Exception:  # noqa: BLE001 -- don't block on a flaky probe
        return True, False
    # Negative = signal death (e.g. SIGILL); Windows loader failures are large positive codes.
    failure = classify_start_status(binary, proc.returncode)
    if failure is not None:
        note_native_start_failure(*failure)
    return (
        proc.returncode >= 0
        and proc.returncode not in (126, 127)
        and proc.returncode not in _WINDOWS_IMAGE_LOAD_FAILURE_STATUSES
    ), True


def _usable_or_discard_managed(binary: str) -> bool:
    """Removes an unrunnable binary only if the installer owns it; a user's own build is reported as-is."""
    if _server_binary_runnable(binary):
        _forget_refused_build(binary)
        return True
    if not is_managed_binary(binary):
        logger.warning(
            "sd.cpp binary %s is not runnable; leaving it alone (not an Unsloth-owned install we may "
            "replace). Delete its directory to have Unsloth reinstall the prebuilt.",
            binary,
        )
        return True  # not ours to replace; the router's own probe still refuses it
    if not _install_lock.acquire(blocking = False):
        return False  # another load is installing: it may just have written this file and not recorded it yet
    try:
        if refused_build_reason(_installed_accelerator_of(binary)):
            # The same build again would not start either. Kept on disk, so a repaired PC runs it without a download.
            logger.warning(
                "sd.cpp binary %s still cannot start on this PC; not downloading it again", binary
            )
            return True
        if _server_binary_runnable(binary):
            return True  # an install replaced it since the check above
        logger.warning(
            "managed sd.cpp binary %s is not runnable; removing it so it reinstalls", binary
        )
        Path(binary).unlink()
    except OSError as exc:
        logger.warning("could not remove the unusable managed binary %s: %s", binary, exc)
        return True  # cannot repair it; don't spin on a reinstall that will find it again
    finally:
        _install_lock.release()
    return False


# Successful ``--help`` text per (path, size, mtime_ns); a rewritten binary changes the key.
_HELP_TEXT_CACHE: dict[tuple[str, int, int], str] = {}
_HELP_TEXT_CACHE_MAX = 8
_help_text_cache_lock = threading.Lock()


def _help_cache_key(binary: str) -> Optional[tuple]:
    # A bare name is resolved by the spawn through PATH, not by stat; only explicit paths are cached.
    if not os.path.dirname(binary):
        return None
    # (realpath, dev, ino, size, mtime_ns, ctime_ns): a same-size, same-mtime replace re-probes.
    return binary_scan.file_identity(binary)


def _sd_cpp_probe_output(binary: str, *args: str) -> Optional[str]:
    """Identifying output settles it whatever the exit code (old builds exit 1); else only a clean exit is evidence, and rc 127 from the loader is not."""
    import subprocess

    cache_key = _help_cache_key(str(binary)) if args == ("--help",) else None
    if cache_key is not None:
        with _help_text_cache_lock:
            cached = _HELP_TEXT_CACHE.get(cache_key)
        if cached is not None:
            return cached
    try:
        with windows_loader_error_boxes_suppressed():
            proc = subprocess.run(
                [binary, *args],
                capture_output = True,
                text = True,
                encoding = "utf-8",
                errors = "replace",
                timeout = 20,
                env = runtime_env(binary),
                **windows_hidden_subprocess_kwargs(),
            )
    except Exception:  # noqa: BLE001 -- cannot exec / timeout: "cannot tell"
        return None
    if proc.returncode != 0:
        return None
    text = (proc.stdout or "") + (proc.stderr or "")
    # Re-stat: a binary replaced while it ran must not leave this text under the old build's key.
    if cache_key is not None and _help_cache_key(str(binary)) == cache_key:
        with _help_text_cache_lock:
            for stale in [k for k in _HELP_TEXT_CACHE if k[0] == cache_key[0]]:
                del _HELP_TEXT_CACHE[stale]
            while len(_HELP_TEXT_CACHE) >= _HELP_TEXT_CACHE_MAX:
                del _HELP_TEXT_CACHE[next(iter(_HELP_TEXT_CACHE))]
            _HELP_TEXT_CACHE[cache_key] = text
    return text


# --ref-video arrived with H3 upstream; --version is "unknown" on release prebuilts.
_H3_HELP_MARKER = "--ref-video"


def sd_cpp_supports_minimax_h3(binary: str) -> bool:
    """Unreadable help counts as supported: the version() gate already refuses unrunnable builds."""
    text = _sd_cpp_probe_output(binary, "--help")
    if text is None:
        return True
    return help_text_supports_minimax_h3(text)


def help_text_supports_minimax_h3(help_text: str) -> bool:
    """``sd_cpp_supports_minimax_h3``'s verdict on ``--help`` output that is already in hand."""
    return _H3_HELP_MARKER in help_text


def sd_cpp_binary_vets_for_h3(binary: str) -> bool:
    """rejects unrelated --ref-video tools; version() rejects binaries an unreadable probe keeps."""
    text = _sd_cpp_probe_output(binary, "--help")
    if text is None:
        return True
    return help_text_identifies_sd_cpp(text) and help_text_supports_minimax_h3(text)


def sd_cpp_graph_cut_options(binary: Optional[str]) -> frozenset[str]:
    """returns advertised graph-cut flags; missing help emits none because sd-cli rejects them."""
    if not binary:
        return frozenset()
    text = _sd_cpp_probe_output(binary, "--help")
    if text is None or "--max-vram" not in text:
        return frozenset()
    return frozenset(flag for flag in ("--max-vram", "--stream-layers") if flag in text)


# Older builds register --auto-fit as a bare boolean, so "--auto-fit off" fails as "unknown argument: off".
_AUTO_FIT_ON_OFF = re.compile(r"--auto-fit\s+on\|off")


def _layer_split_supported(binary: Optional[str]) -> bool:
    """Whether ``binary`` takes a per-device ``--max-vram`` and ``--auto-fit off`` (a two-card block split)."""
    if not binary:
        return False
    text = _sd_cpp_probe_output(binary, "--help")
    return text is not None and "--max-vram" in text and _AUTO_FIT_ON_OFF.search(text) is not None


# How --help names the device classes that have SageAttention kernels ("use native CUDA SageAttention ...", later builds
# "CUDA, HIP or Vulkan SageAttention ..."). A class it does not name refuses the model at start.
_SAGE_HELP_NAMES = {"cuda": "CUDA", "rocm": "HIP", "vulkan": "Vulkan", "metal": "Metal"}
_SAGE_HELP_ENTRY = re.compile(r"^\s*--sage-attn\b(.*(?:\n\s{8,}(?!-).*)*)", re.MULTILINE)
SAGE_CUDA_MIN_CC = (8, 0)


def sage_cuda_card_ok(accelerator: Optional[str], cuda_cc: "Optional[tuple[int, int]]") -> bool:
    """False only for a CUDA card known to be older than RTX 30 (sm80)."""
    return (
        _accelerator_class_of(accelerator) != "cuda"
        or cuda_cc is None
        or tuple(cuda_cc) >= SAGE_CUDA_MIN_CC
    )


def sd_cpp_supports_sage_attn(binary: Optional[str], accelerator: Optional[str]) -> bool:
    """Whether ``binary`` has ``--sage-attn`` kernels for this device class, which its own help names. Without the
    option sd-cli rejects the whole command."""
    if not binary:
        return False
    entry = _SAGE_HELP_ENTRY.search(_sd_cpp_probe_output(binary, "--help") or "")
    name = _SAGE_HELP_NAMES.get(_accelerator_class_of(accelerator))
    return bool(entry and name and re.search(rf"\b{name}\b", entry.group(1)))


_LITERAL_LLM_PROMPT_HELP = "LLM text encoders read it as typed"
LLM_PROMPT_WEIGHTS_ENV = "SD_LLM_PROMPT_WEIGHTS"
_NEVER_WEIGHTED_FAMILIES = frozenset({"moss-image", "minimax-h3-image"})


def sd_cpp_weights_prompt(family: Any, binary: Optional[str]) -> bool:
    if getattr(family, "name", None) in _NEVER_WEIGHTED_FAMILIES:
        return False
    slots = {entry[2] for entry in getattr(family, "sd_cpp_text_encoders", ())}
    if not slots & {"llm", "qwen2vl"} or os.environ.get(LLM_PROMPT_WEIGHTS_ENV) == "1":
        return True
    text = _sd_cpp_probe_output(binary, "--help") if binary else None
    return text is None or _LITERAL_LLM_PROMPT_HELP not in text


def sd_cpp_lists_accelerator_device(binary: Optional[str]) -> bool:
    """Unreadable output does not mean no GPU; only a CPU-only listing or no binary returns False."""
    if not binary:
        return False
    return accelerator_verdict_keeps_gpu(sd_cpp_accelerator_device_verdict(binary))


def h3_gpu_build_expected(binary: Optional[str], accelerator: str) -> bool:
    """Whether a MiniMax-H3 load can be expected to render on the GPU, before anything is installed: the installed
    build lists one, or the pinned release ships ``accelerator`` for this host. Unknown is False."""
    if binary is None:
        import platform
        return bool(
            _installer_module().pinned_release_ships(
                system = platform.system(), machine = platform.machine(), accelerator = accelerator
            )
        )
    if _tree_installing:
        return False
    with _tree_reader(binary):
        return sd_cpp_accelerator_device_verdict(binary) is True


def accelerator_verdict_keeps_gpu(verdict: Optional[bool]) -> bool:
    """ "Could not tell" keeps the GPU: an unreadable probe is not evidence of no accelerator."""
    return True if verdict is None else verdict


def sd_cpp_accelerator_device_verdict(binary: str) -> Optional[bool]:
    """Keeps None apart from True, so an unreadable re-probe is not taken for a changed build."""
    text = _sd_cpp_probe_output(binary, "--list-devices")
    _remember_device_listing(binary, text)
    if text is None:
        return None
    names = [line.split("\t", 1)[0].strip() for line in text.splitlines() if "\t" in line]
    if not names:
        return None
    return any(name.upper() != "CPU" for name in names)


# Vulkan excluded: its ordinals are another namespace.
_PHYSICAL_INDEX_DEVICE_PREFIXES: tuple[str, ...] = ("CUDA", "ROCM")


def sd_cpp_device_name_for_ordinal(binary: Optional[str], ordinal: Optional[int]) -> Optional[str]:
    """Returns None whenever the name is uncertain, since that falls back to sd.cpp's own device choice."""
    if not binary or ordinal is None:
        return None
    text = sd_cpp_device_listing(binary)
    if text is not None:
        for line in text.splitlines():
            name = line.split("\t", 1)[0].strip()
            head = name.rstrip("0123456789")
            if head.upper() not in _PHYSICAL_INDEX_DEVICE_PREFIXES:
                continue
            if name[len(head) :] == str(ordinal):
                return name
    # Warn rather than refuse: sd.cpp treats an unknown argument (old builds) as fatal.
    logger.warning(
        "sd_cpp.device_pin_unresolved: this build does not report a CUDA/ROCm device %s "
        "(--list-devices %s), so the graph runs on its own default device",
        ordinal,
        "was unreadable" if text is None else "does not list it",
    )
    return None


# ggml-cuda's init log on stderr; a HIP build says "ROCm devices", so only CUDA builds match.
_CUDA_INIT_RE = re.compile(r"ggml_cuda_init: found \d+ CUDA devices")
_CUDA_DEVICE_CC_RE = re.compile(
    r"^\s*Device (\d+): .*?, compute capability (\d+)\.(\d+)", re.MULTILINE
)


# Last --list-devices answer per binary. The accelerator verdict always re-probes (a load re-vets the listing on purpose).
_LAST_DEVICE_LISTING: dict = {}
# What ggml reads to pick or hide devices.
_DEVICE_LISTING_ENV_VARS: tuple[str, ...] = (
    "GGML_VK_VISIBLE_DEVICES",
    "VK_ICD_FILENAMES",
    "VK_DRIVER_FILES",
    "VK_ADD_DRIVER_FILES",
    "VK_LOADER_DRIVERS_SELECT",
    "VK_LOADER_DRIVERS_DISABLE",
    "CUDA_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
)


def _binary_stat_identity(binary: str) -> Optional[tuple[int, int]]:
    try:
        st = os.stat(binary)
    except OSError:
        return None
    return (st.st_size, st.st_mtime_ns)


def _hardware_inventory_generation() -> Optional[int]:
    try:
        from utils.hardware.hardware import physical_gpu_inventory_generation
        return physical_gpu_inventory_generation()
    except Exception:  # noqa: BLE001 -- an identity read must never fail the probe
        return None


def _device_listing_identity(binary: str) -> tuple:
    return (
        _binary_stat_identity(binary),
        tuple(os.environ.get(name) for name in _DEVICE_LISTING_ENV_VARS),
        _hardware_inventory_generation(),
    )


def _remember_device_listing(binary: Optional[str], text: Optional[str]) -> None:
    if not binary:
        return
    if text is None:
        # An unreadable probe or a timeout is never cached.
        return
    _LAST_DEVICE_LISTING[binary] = (_device_listing_identity(binary), text)


def _cached_device_listing(binary: str, *, require_file: bool = False) -> Optional[str]:
    seen = _LAST_DEVICE_LISTING.get(binary)
    if seen is None:
        return None
    identity = _device_listing_identity(binary)
    if require_file and identity[0] is None:
        return None
    return seen[1] if seen[0] == identity else None


def sd_cpp_device_listing(binary: str) -> Optional[str]:
    """``binary --list-devices``, reusing the listing already taken of this file under this environment."""
    text = _cached_device_listing(binary, require_file = True)
    if text is None:
        text = _sd_cpp_probe_output(binary, "--list-devices")
        if _binary_stat_identity(binary) is not None:
            _remember_device_listing(binary, text)
    return text


def sd_cpp_cuda_compute_capability(
    binary: Optional[str],
    device_name: Optional[str],
    *,
    probe: bool = True,
) -> Optional[tuple[int, int]]:
    """Compute capability of CUDA card device_name (CUDA<i>), or the lowest card when unpinned; None
    if unreadable, non-CUDA or unlisted; probe = False reads only the cached listing."""
    if not binary:
        return None
    text = _cached_device_listing(binary)
    if text is None and probe:
        text = sd_cpp_device_listing(binary)
    if text is None or not _CUDA_INIT_RE.search(text):
        return None
    caps = {
        int(m.group(1)): (int(m.group(2)), int(m.group(3)))
        for m in _CUDA_DEVICE_CC_RE.finditer(text)
    }
    if not caps:
        return None
    if device_name is None:
        return min(caps.values())
    head = device_name.rstrip("0123456789")
    if head.upper() != "CUDA" or not device_name[len(head) :]:
        return None
    return caps.get(int(device_name[len(head) :]))


def sd_cpp_device_listing_known(binary: Optional[str]) -> bool:
    if not binary:
        return False
    return _cached_device_listing(binary) is not None


# Runs when --list-devices timed out (possibly a stalled driver); CUDA calls have no deadline, so bound the wait.
TORCH_CC_TIMEOUT_S = 10.0


def torch_cuda_compute_capability(
    ordinal: Optional[int], *, timeout_s: Optional[float] = None
) -> Optional[tuple[int, int]]:
    """torch's compute capability for ``ordinal`` (lowest visible when None), or None on ROCm (not sm numbers),
    error or timeout (the daemon thread is left behind). Same runtime and mask as CUDA sd.cpp, so indices agree."""
    import threading

    result: list = []

    def read() -> None:
        result.append(_torch_cuda_compute_capability(ordinal))

    worker = threading.Thread(target = read, daemon = True, name = "sd-cpp-torch-cc")
    worker.start()
    worker.join(TORCH_CC_TIMEOUT_S if timeout_s is None else timeout_s)
    return result[0] if result else None


def _torch_cuda_capabilities(
    ordinal: Optional[int], *, timeout_s: Optional[float] = None
) -> list[tuple[int, int]]:
    """Capability of ``ordinal`` (None = every visible card); a stalled driver call reads as unknown, not a hang."""
    import threading

    result: list = []
    worker = threading.Thread(
        target = lambda: result.append(_read_torch_cuda_capabilities(ordinal)),
        daemon = True,
        name = "sd-cpp-torch-ccs",
    )
    worker.start()
    worker.join(TORCH_CC_TIMEOUT_S if timeout_s is None else timeout_s)
    return result[0] if result else []


def _read_torch_cuda_capabilities(ordinal: Optional[int]) -> list[tuple[int, int]]:
    try:
        import torch

        if getattr(torch.version, "hip", None) or not torch.cuda.is_available():
            return []
        cards = [int(ordinal)] if ordinal is not None else list(range(torch.cuda.device_count()))
        return [tuple(int(v) for v in torch.cuda.get_device_capability(i)) for i in cards]
    except Exception:  # noqa: BLE001 -- unknown keeps the build's default
        return []


def _sd_cpp_quant_cublas_env(
    ordinal: Optional[int], weight_types: Optional[frozenset[str]]
) -> dict[str, str]:
    if not weight_types or not weight_types <= sd_cpp_args_mod.QUANT_CUBLAS_WEIGHT_TYPES:
        return {}
    return sd_cpp_args_mod.quant_cublas_env(
        _torch_cuda_capabilities(ordinal), weight_types = weight_types
    )


def _sd_cpp_spawn_env(
    off_torch: Any,
    device: str,
    ordinal: Optional[int],
    offload: "tuple[str, ...] | list[str]",
    pinned: "tuple[str, ...] | list[str]",
    weight_types: Any,
) -> Optional[dict[str, str]]:
    """Child env; ordinal counts only if argv pins it, else every visible card must qualify."""
    if off_torch is not None:
        return off_torch.child_env()
    if device != "cuda":
        return None
    pin_applied = len(pinned) > len(offload)
    return _sd_cpp_quant_cublas_env(ordinal if pin_applied else None, weight_types()) or None


def _torch_cuda_compute_capability(ordinal: Optional[int]) -> Optional[tuple[int, int]]:
    try:
        import torch

        if getattr(torch.version, "hip", None) or not getattr(torch.version, "cuda", None):
            return None
        if not torch.cuda.is_available():
            return None
        if ordinal is None:
            caps = [
                tuple(torch.cuda.get_device_capability(i)) for i in range(torch.cuda.device_count())
            ]
            return min(caps) if caps else None  # type: ignore[return-value]
        if not 0 <= int(ordinal) < torch.cuda.device_count():
            return None
        major, minor = torch.cuda.get_device_capability(int(ordinal))
        return (int(major), int(minor))
    except Exception:  # noqa: BLE001 -- unknown stays unknown
        return None


_VULKAN_DEVICE_UMA_RE = re.compile(r"^ggml_vulkan: (\d+) = .*?\| uma: ([01]) \|", re.MULTILINE)


def sd_cpp_vulkan_device_is_uma(
    binary: Optional[str],
    device_name: Optional[str],
    *,
    probe: bool = True,
) -> Optional[bool]:
    """Whether ggml-vulkan reports ``device_name`` (``Vulkan<i>``; Vulkan0 when unpinned) as unified memory. Its free
    memory for such a device sums every heap, the GTT the pinned weights come from included. None when unsure."""
    if not binary:
        return None
    text = _cached_device_listing(binary)
    if text is None and probe:
        text = sd_cpp_device_listing(binary)
    if text is None:
        return None
    uma = {int(m.group(1)): m.group(2) == "1" for m in _VULKAN_DEVICE_UMA_RE.finditer(text)}
    if device_name is None:
        return uma.get(0)
    head = device_name.rstrip("0123456789")
    if head.upper() != "VULKAN" or not device_name[len(head) :]:
        return None
    return uma.get(int(device_name[len(head) :]))


# Every namespace ggml names a device in; the narrower list above is physical-index schemes only.
_GGML_DEVICE_PREFIXES: tuple[str, ...] = ("CUDA", "ROCM", "VULKAN", "SYCL", "METAL", "OPENCL")


# ROCR filters agents, then HIP (CUDA_VISIBLE_DEVICES) indexes the rest; GPU_DEVICE_ORDINAL is declined.
_ROCR_MASK_VAR = "ROCR_VISIBLE_DEVICES"
_HIP_MASK_VARS = ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
_OPAQUE_MASK_VAR = "GPU_DEVICE_ORDINAL"


def _mask_entries(value: Optional[str]) -> "Optional[list[int]]":
    """A visibility mask as physical indices, or ``None`` when written another way (a UUID mask, `GPU-...`, says nothing about enumeration order)."""
    if value is None:
        return None
    entries = [part.strip() for part in str(value).split(",")]
    entries = [part for part in entries if part]
    if not entries:
        return []
    out: "list[int]" = []
    for part in entries:
        try:
            index = int(part)
        except ValueError:
            return None
        if index < 0:
            # CUDA stops at the first invalid entry; a negative one hides everything after it.
            break
        out.append(index)
    return out


def _physical_index_of(ordinal: int, env: Optional[dict] = None) -> "tuple[Optional[int], bool]":
    """``(HIP device id, a mask was set)``; ``None`` where the masks cannot be composed, so the caller declines the tie-break rather than guessing."""
    source = os.environ if env is None else env
    # Windows HIP has no ROCr layer, so a leftover ROCR_VISIBLE_DEVICES masks nothing there.
    rocr = None if sys.platform == "win32" else source.get(_ROCR_MASK_VAR)
    # ROCm reads a non-empty HIP_VISIBLE_DEVICES over CUDA_VISIBLE_DEVICES; an empty one does not shadow it.
    present = [source.get(var) for var in _HIP_MASK_VARS if source.get(var) is not None]
    hip = next((raw for raw in present if raw.strip()), present[0] if present else None)
    opaque = source.get(_OPAQUE_MASK_VAR)
    if rocr is None and hip is None and opaque is None:
        return ordinal, False
    if opaque is not None:
        return None, True
    visible: "Optional[list[int]]" = None
    for is_hip, raw in ((False, rocr), (True, hip)):
        if raw is None:
            continue
        entries = _mask_entries(raw)
        if entries is None:
            return None, True
        # clr keeps the first of a repeated HIP entry; ROCr stops at one (utils/hardware/amd.py).
        if is_hip:
            entries = list(dict.fromkeys(entries))
        elif len(set(entries)) < len(entries):
            entries = entries[: next(i for i, e in enumerate(entries) if e in entries[:i])]
        if visible is None:
            visible = entries
        else:
            # The inner mask indexes into what the outer one left, not into the physical list.
            try:
                visible = [visible[index] for index in entries]
            except IndexError:
                return None, True
    if visible is None or ordinal >= len(visible):
        return None, True
    return visible[ordinal], True


def _card_lookup_inventory() -> dict:
    """Physical GPU inventory for naming a card; off the event loop a cold read blocks, since a
    non-blocking read says unknown and the first load's failure is recorded against every card."""
    from utils.hardware.hardware import get_physical_gpu_inventory

    inventory = get_physical_gpu_inventory(block = False)
    if not (inventory or {}).get("unknown"):
        return inventory
    try:
        import asyncio
        asyncio.get_running_loop()
        return inventory
    except RuntimeError:
        return get_physical_gpu_inventory(block = True)


def _amd_inventory_rows(inventory: Optional[dict]) -> list:
    """AMD rows; index is vendor-local, so other vendors' cards at that index must not match."""
    return [
        device
        for device in ((inventory or {}).get("devices") or [])
        if isinstance(device, dict)
        and device.get("index") is not None
        and device.get("vendor") == "amd"
    ]


def _physical_position_of(hip_index: int) -> "tuple[Optional[str], Optional[int]]":
    """``(name, position)`` for a HIP device id; a HIP id is NOT the inventory's `index`."""
    try:
        from utils.hardware.amd import get_hip_id_by_gpu_index

        inventory = _card_lookup_inventory()
        if (inventory or {}).get("unknown"):
            return None, None
        devices = _amd_inventory_rows(inventory)
        hip_by_row = get_hip_id_by_gpu_index()
    except Exception:  # noqa: BLE001
        return None, None
    if not hip_by_row:
        return None, None
    physical_index = next(
        (row for row, hip in hip_by_row.items() if hip == hip_index),
        None,
    )
    if physical_index is None:
        return None, None
    devices.sort(key = lambda device: device.get("index"))
    selected = next((d for d in devices if d.get("index") == physical_index), None)
    if selected is None:
        return None, None
    # Counted on the NAME, what `sd_cpp_device_named` indexes by; `_card_identity` carries the gfx target too and would split one name into two groups.
    name = (selected.get("name") or "").strip() or None
    if name is None:
        return None, None
    wanted = _normalized_card_name(name)
    position = 0
    for device in devices:
        if device.get("index") >= physical_index:
            continue
        other = (device.get("name") or "").strip()
        if not other:
            # An unnamed row could be another card of this same name; nothing here can say.
            return name, None
        if _normalized_card_name(other) == wanted:
            position += 1
    return name, position


def physical_card_name(ordinal: Optional[int]) -> "tuple[Optional[str], Optional[int]]":
    """The card at torch-visible *ordinal*, and its place among the PHYSICAL cards of that name
    (see `sd_cpp_device_named`): Vulkan reads no HIP mask, so counting inside the masked list pinned
    card 0 while Studio reserved card 1."""
    if ordinal is None:
        return None, None
    try:
        import torch
        if not torch.cuda.is_available() or ordinal >= torch.cuda.device_count():
            return None, None
        names = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
    except Exception:  # noqa: BLE001
        return None, None
    name = (names[ordinal] or "").strip()
    physical_index, masked = _physical_index_of(ordinal)
    if not masked:
        if not name:
            return None, None
        # Still a HIP id, not an inventory row: map it, and count in torch order only without a mapping.
        physical_name, position = _physical_position_of(physical_index)
        if position is not None:
            return name or physical_name, position
        return name, sum(1 for index in range(ordinal) if (names[index] or "").strip() == name)
    physical_name, position = (None, None)
    if physical_index is not None:
        physical_name, position = _physical_position_of(physical_index)
    name = name or (physical_name or "")
    if not name:
        return None, None
    return name, position


def sd_cpp_device_named(
    binary: Optional[str],
    card_name: Optional[str],
    *,
    position: Optional[int] = None,
    listing: Optional[str] = None,
) -> Optional[str]:
    """The ggml device that IS *card_name*, when exactly one of them is. The Vulkan build names its
    devices in its own namespace, so a physical ordinal names nothing in it. ``position`` breaks a
    tie on the ASSUMPTION that RADV and HIP walk one vendor's GPUs in the same order -- unreadable
    here, so only among devices already agreed to be the right MODEL. ``listing``: tab-separated name and
    description lines read elsewhere, instead of running ``binary --list-devices``."""
    if not binary or not card_name:
        return None
    wanted = _normalized_card_name(card_name)
    if not wanted:
        return None
    text = listing if listing is not None else sd_cpp_device_listing(binary)
    if text is None:
        return None
    # Both readings: containment cannot tell `RX 7600` from `RX 7600 XT`, equality cannot see through a driver tag.
    exact: list[str] = []
    loose: "list[tuple[str, str]]" = []
    for line in text.splitlines():
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue
        name = parts[0].strip()
        head = name.rstrip("0123456789")
        if head.upper() not in _GGML_DEVICE_PREFIXES:
            continue
        described = _normalized_card_name(parts[1])
        if not described:
            continue
        if _normalized_card_name(_without_driver_tag(parts[1])) == wanted:
            exact.append(name)
        if wanted in described or described in wanted:
            loose.append((name, described))
    if exact:
        matches, same_model = exact, True
    else:
        matches = [name for name, _described in loose]
        same_model = len({described for _name, described in loose}) == 1
    if matches and position is not None and not (same_model and 0 <= position < len(matches)):
        # UNRESOLVED even for a single answer: nothing says that singleton is the card at that position.
        logger.warning(
            "sd_cpp.device_pin_ambiguous: the selection is card %s of the ones answering to "
            "%r, and this build enumerates %s of them%s, so none is pinned and the graph runs "
            "on this build's own default device",
            position,
            card_name,
            len(matches),
            "" if same_model else " across more than one model",
        )
        return None
    if len(matches) == 1:
        return matches[0]
    if matches and same_model and position is not None and 0 <= position < len(matches):
        return matches[position]
    if matches:
        logger.warning(
            "sd_cpp.device_pin_ambiguous: %s devices answer to %r and %s, so none is pinned "
            "and the graph runs on this build's own default device",
            len(matches),
            card_name,
            "they do not all describe the same model"
            if not same_model
            else "the selection's place among them is not known",
        )
    return None


def _h3_replacement_hint(binary: str) -> str:
    """Advises moving a user-owned build at the install path aside, never deleting it; else empty."""
    roots = [managed_install_root(), legacy_sibling_install_root()]
    for root in roots:
        if root is None:
            continue
        try:
            Path(binary).resolve().relative_to(root.resolve())
        except (OSError, ValueError):
            continue
        return f", or move {root} aside so Unsloth can install the pinned prebuilt there"
    return ""


def ensure_h3_sd_cpp_binary(
    *, allow_install: bool = True, accelerator: str = "cpu"
) -> Optional[str]:
    """Only this path requires the binary advertise H3 (image generation must keep working on user builds); a stale owned copy is deleted, a user build left alone."""
    binary = ensure_sd_cpp_binary(allow_install = allow_install, accelerator = accelerator)
    if not binary:
        return binary
    # One --help answers identity and H3 (a second spawn could read another build); None keeps the binary, unlike the engine identity probe, which rejects.
    help_text = _sd_cpp_probe_output(binary, "--help")
    if help_text is None:
        return binary
    # Identity before capability: unrelated tools also expose --ref-video (#8507).
    identified = help_text_identifies_sd_cpp(help_text)
    if identified and help_text_supports_minimax_h3(help_text):
        return binary
    # A managed copy that is not sd.cpp is reinstalled, but calling it an old build would be false.
    fault = "does not advertise MiniMax-H3 support" if identified else "is not stable-diffusion.cpp"
    if not is_managed_binary(binary):
        # Not sd.cpp at all (#8507): not ours to overwrite, so say so and stop.
        if not identified:
            raise RuntimeError(
                f"The executable at {binary} is not stable-diffusion.cpp: its --help output does "
                f"not identify the project. Point SD_CLI_PATH at a stable-diffusion.cpp build from "
                f"master-812-ea7f0c8 or newer, or UNSLOTH_SD_CPP_PATH at the directory holding one"
                f"{_h3_replacement_hint(binary)}."
            )
        raise RuntimeError(
            f"The stable-diffusion.cpp binary at {binary} does not advertise MiniMax-H3 support "
            f"(its --help does not list the H3 options), so generation would fail on it. "
            f"Point SD_CLI_PATH at a build from master-812-ea7f0c8 or "
            f"newer, or UNSLOTH_SD_CPP_PATH at the directory holding one"
            f"{_h3_replacement_hint(binary)}."
        )
    if not allow_install:
        # Ours, but replacing it is exactly what auto-install is switched off for.
        logger.warning("managed sd.cpp binary %s %s", binary, fault)
        return None
    # Deleting writes the managed tree, so take the install claim only around the unlink (not reentrant; ensure claims the tree itself).
    with _tree_claimed_for_install() as claimed:
        if not claimed:
            logger.warning(
                "managed sd.cpp binary %s %s, but something is still running out of the "
                "managed install; retrying on a later load",
                binary,
                fault,
            )
            return None
        logger.warning(
            "managed sd.cpp binary %s %s; removing it so it reinstalls",
            binary,
            fault,
        )
        try:
            Path(binary).unlink()
        except OSError as exc:
            logger.warning("could not remove the stale managed sd.cpp binary %s: %s", binary, exc)
            return None
    binary = ensure_sd_cpp_binary(allow_install = True, accelerator = accelerator)
    if binary and not sd_cpp_supports_minimax_h3(binary):
        return None
    return binary


def _installer_module():
    """The installer module, importable from the backend's sys.path. None if unavailable."""
    import sys

    studio_dir = Path(__file__).resolve().parents[3]  # .../studio
    if str(studio_dir) not in sys.path:
        sys.path.insert(0, str(studio_dir))
    import install_sd_cpp_prebuilt

    return install_sd_cpp_prebuilt


# Without this, a host with no asset for its GPU would re-download on every load.
_failed_accelerator_upgrades: set[str] = set()


# (pin, accelerator class) upgrades that failed this process: keep the old bundle instead of retrying every load.
_failed_pin_upgrades: set[tuple[str, str]] = set()
_PIN_UPGRADE_ENV = "UNSLOTH_SD_CPP_AUTO_UPGRADE"


def _pin_upgrade_disabled() -> bool:
    return os.environ.get(_PIN_UPGRADE_ENV, "").strip().lower() in ("0", "false", "no", "off")


def _pin_moved(binary: str, accelerator: str) -> bool:
    """True when ``binary`` is a managed install made for an older pin. Unknown answers False."""
    if _pin_upgrade_disabled():
        return False
    root = owning_managed_root(binary)
    if root is None:
        return False
    if _managed_tree_in_use():
        return False
    try:
        mod = _installer_module()
        want = mod._pinned_tag()
        if not want or (want, mod.accelerator_class(accelerator)) in _failed_pin_upgrades:
            return False
        return bool(mod.install_is_stale(root)) and not refused_build_reason(accelerator)
    except Exception:  # noqa: BLE001 -- cannot tell -> keep the existing binary
        return False


def _note_failed_pin_upgrade(accelerator: str) -> None:
    try:
        mod = _installer_module()
        want = mod._pinned_tag()
        if want:
            _failed_pin_upgrades.add((want, mod.accelerator_class(accelerator)))
    except Exception:  # noqa: BLE001
        pass


# Builds that did not start here, per accelerator class, so no request downloads one again. Stored beside the
# accelerator failures and cleared with them; those pick the next build, these also cover a class that has none.
_REFUSED_BUILDS_KEY = "sd_cpp_refused_builds"
# For a repair the fingerprint cannot see (an antivirus exclusion, a file replaced in place).
_REFUSED_BUILD_RETRY_S = 7 * 24 * 3600.0
_LIBRARY_FINGERPRINT_TTL_S = 5.0
_library_fingerprint_memo: Optional[tuple[float, str]] = None


def _library_fingerprint() -> str:
    """The shared libraries an sd.cpp build can load on this PC: a new driver, PyTorch, CUDA / ROCm runtime or VC++
    runtime changes it."""
    global _library_fingerprint_memo
    memo, now = _library_fingerprint_memo, time.monotonic()
    if memo is None or now - memo[0] > _LIBRARY_FINGERPRINT_TTL_S:
        memo = _library_fingerprint_memo = (now, _read_library_fingerprint())
    return memo[1]


def _read_library_fingerprint() -> str:
    import hashlib
    import platform

    from core.inference import sd_cpp_engine

    managed = managed_install_root()
    dirs = list(_windows_dll_search_dirs()) if _on_windows() else []
    if not dirs:
        dirs = os.environ.get(sd_cpp_engine._lib_path_var(), "").split(os.pathsep)
    dirs += sd_cpp_engine.host_cuda_runtime_dirs(
        sd_cpp_engine._llama_server_binary() or str(managed / "sd-cli")
    )
    seen: set[tuple] = {("macos", platform.mac_ver()[0])}
    for folder in {os.path.realpath(d) for d in dirs if d}:
        # Never the engine's own folder: installing another build there is no repair of this one.
        if Path(folder).is_relative_to(managed.resolve()):
            continue
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    name = entry.name.lower()
                    if name.endswith((".dll", ".dylib", ".so")) or ".so." in name:
                        stat = entry.stat(
                            follow_symlinks = False
                        )  # a dangling link must not end the scan
                        seen.add((name, stat.st_size, stat.st_mtime_ns))
        except OSError:
            continue
    try:
        # Linux: rewritten by ldconfig whenever a package or a driver installer adds or updates a library.
        seen.add(("ld.so.cache", os.stat("/etc/ld.so.cache").st_mtime_ns))
    except OSError:
        pass
    return hashlib.sha256(repr(sorted(seen, key = repr)).encode()).hexdigest()[:16]


def _requested_build_fingerprint(accelerator: str) -> dict:
    """The build an install of ``accelerator`` would fetch now, and the PC it would have to start on."""
    mod = _installer_module()
    return {
        "bundle": f"{mod._repo()}@{mod._pinned_tag() or 'latest'}",
        "cuda_major": _install_kwargs(accelerator).get("cuda_major"),
        "libraries": _library_fingerprint(),
        **_host_fingerprint(),
    }


def _stored_refused_builds() -> dict[str, dict]:
    try:
        from storage.studio_db import get_app_setting
        from utils.account_context import OWNER, run_as
        stored = run_as(OWNER, get_app_setting, _REFUSED_BUILDS_KEY, None)
    except Exception:  # noqa: BLE001 -- unreadable: install as if nothing was recorded
        return {}
    if not isinstance(stored, dict):
        return {}
    return {k: v for k, v in stored.items() if isinstance(v, dict)}


def _persist_refused_builds(records: dict[str, dict]) -> None:
    try:
        from storage.studio_db import upsert_app_settings
        from utils.account_context import OWNER, run_as
        run_as(OWNER, upsert_app_settings, {_REFUSED_BUILDS_KEY: records})
    except Exception as exc:  # noqa: BLE001
        logger.debug("could not persist the refused sd.cpp builds: %s", exc)


def _note_refused_build(
    accelerator: str,
    why: str,
    binary: Optional[str] = None,
) -> None:
    """``binary``: the executable that did not start, None when the bundle was refused before it was installed."""
    try:
        records = _stored_refused_builds()
        records[_accelerator_class_of(accelerator)] = {
            "why": str(why)[:400],
            "binary": os.path.basename(binary) if binary else None,
            "at": time.time(),
            "fingerprint": _requested_build_fingerprint(accelerator),
        }
        _persist_refused_builds(records)
    except Exception as exc:  # noqa: BLE001
        logger.debug("could not record the refused sd.cpp build: %s", exc)


def _note_if_installed_build_is_dead(binary: Optional[str], accelerator: str) -> None:
    """Right after an install: CUDA bundles are not started before it, and a crash without a loader message passes."""
    if not binary or not is_managed_binary(binary) or _server_binary_runnable(binary):
        return
    failure = last_native_start_failure()
    why = failure[1] if failure else f"{os.path.basename(binary)} did not start"
    logger.warning("sd_cpp.installed_build_cannot_start: %s build: %s", accelerator, why)
    _note_refused_build(accelerator, why, binary)


def refused_build_reason(accelerator: Optional[str]) -> Optional[str]:
    """Why an install of ``accelerator`` would only download a build that already did not start here, else None.
    None again after an engine, driver, PyTorch or library change, or once the engine's folder is deleted."""
    if not accelerator:
        return None
    try:
        klass = _accelerator_class_of(accelerator)
        record = _stored_refused_builds().get(klass)
        if record is None:
            return None
        if not 0 <= time.time() - float(record.get("at") or 0) < _REFUSED_BUILD_RETRY_S:
            return None
        if not (managed_install_root() / _installer_module().OWNERSHIP_MARKER).is_file():
            return None
        if not _fingerprint_still_applies(
            record.get("fingerprint"), _requested_build_fingerprint(klass)
        ):
            return None
    except Exception as exc:  # noqa: BLE001 -- cannot tell: install, as before
        logger.debug("could not check the refused sd.cpp builds: %s", exc)
        return None
    return (
        f"the {klass} stable-diffusion.cpp build cannot start on this PC ({record.get('why')}); it is downloaded "
        "again after an engine, driver, PyTorch or library update"
    )


def _forget_refused_build(binary: str) -> None:
    """``binary`` starts: drop its record, unless that is about a newer build this one was kept over."""
    if not _install_lock.acquire(blocking = False):
        return  # an install may be writing a record; the next load drops this one
    try:
        records = _stored_refused_builds()
        root = owning_managed_root(binary) if records else None
        record = records.get(_installed_accelerator_of(binary) or "") if root else None
        if record is None or record.get("binary") not in (None, os.path.basename(binary)):
            return
        if not _installer_module().install_is_stale(root):
            del records[_installed_accelerator_of(binary)]
            _persist_refused_builds(records)
    except Exception as exc:  # noqa: BLE001 -- cannot tell: keep the record
        logger.debug("could not check the refused sd.cpp builds: %s", exc)
    finally:
        _install_lock.release()


def _needs_reinstall(binary: str, accelerator: str) -> bool:
    return _accelerator_changed(binary, accelerator) or _pin_moved(binary, accelerator)


def _note_failed_upgrade(accelerator: str) -> None:
    """Stop retrying an accelerator upgrade that just failed while a usable binary is kept."""
    try:
        _failed_accelerator_upgrades.add(_installer_module().accelerator_class(accelerator))
    except Exception:  # noqa: BLE001
        pass


# The rung between "the ROCm build does not run here" and CPU. The upstream ROCm archive carries
# kernels for 27 gfx targets but bundles no HIP/BLAS runtime (NEEDED libhipblas.so.3,
# librocblas.so.5, libamdhip64.so.7 from the HOST), so any host without a matching ROCm userspace
# fails it. Linux: exits 0 listing CPU only (caught by the device probe). Windows: exits 0xC0000135
# with no output (caught by exit status). One-way and one-deep; CUDA needs no rung. Vulkan falls
# to CPU: a CPU-torch host is routed to it, and one that cannot start it must not lose sd.cpp.
# "cuda" -> "cpu" is the CPU-torch route's rung only (_cuda_cpu_rung_applies): a CUDA torch has diffusers.
_ACCELERATOR_FALLBACK: dict[str, str] = {"rocm": "vulkan", "vulkan": "cpu", "cuda": "cpu"}


def _vulkan_cpu_rung_applies() -> bool:
    """Whether ambiguous failures can move the Vulkan build to CPU: only on the CPU-torch host routed to Vulkan. An XPU
    host (always Vulkan) and a ROCm host on its Vulkan rung leave the GPU only on decisive evidence. Unknown: as before."""
    try:
        from utils.hardware.hardware import DeviceType, get_device
        return get_device() == DeviceType.CPU
    except Exception:  # noqa: BLE001
        return True


def _cuda_cpu_rung_applies() -> bool:
    """Only a CPU torch (routed to CUDA beside llama.cpp's) may step a CUDA build down to CPU."""
    try:
        from utils.hardware.hardware import DeviceType, get_device
        return get_device() == DeviceType.CPU
    except Exception:  # noqa: BLE001
        return False


# Not shipped by the upstream ROCm archive: the host supplies them, on 7.x and 10.x alike.
_ROCM_RUNTIME_SONAMES: tuple[str, ...] = (
    "libamdhip64.so.7",
    "libhipblas.so.3",
    "librocblas.so.5",
)


_ROCM_SONAME_PROBE = (
    "import ctypes, sys\n"
    "for name in sys.argv[1:]:\n"
    "    try:\n"
    "        ctypes.CDLL(name)\n"
    "    except OSError:\n"
    "        print(name)\n"
)
_rocm_missing_memo: Optional[tuple[Optional[list[str]]]] = None


def _rocm_missing_sonames_fresh() -> Optional[list[str]]:
    """Fresh process, not in-process ctypes: torch's ROCm wheel already loaded its own sonames here, which sd-cli never sees."""
    global _rocm_missing_memo
    if os.name != "posix" or sys.platform == "darwin":
        return None
    if _rocm_missing_memo is not None:
        return _rocm_missing_memo[0]
    import subprocess

    from utils.child_stdio import utf8_child_env

    try:
        # -X utf8 as well: -I ignores the PYTHONIOENCODING utf8_child_env sets.
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-I", "-c", _ROCM_SONAME_PROBE, *_ROCM_RUNTIME_SONAMES],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            env = utf8_child_env(),
            timeout = 20,
        )
        result = (
            [line for line in proc.stdout.split() if line in _ROCM_RUNTIME_SONAMES]
            if proc.returncode == 0
            else None
        )
    except Exception:  # noqa: BLE001 - a probe that cannot run establishes nothing
        result = None
    _rocm_missing_memo = (result,)
    return result


def rocm_runtime_resolvable() -> Optional[bool]:
    """Uses the real loader, not ``ldconfig -p``: its cache can omit ROCm libraries the loader still resolves."""
    missing = _rocm_missing_sonames_fresh()
    return None if missing is None else not missing


def rocm_runtime_missing_sonames() -> Optional[list[str]]:
    """Missing ROCm sonames: [] if all load; None if unaskable (Windows, macOS, probe failure)."""
    missing = _rocm_missing_sonames_fresh()
    return None if missing is None else list(missing)


ACCELERATOR_FALLBACK_CLEAR_HINT = (
    "to retry the failed GPU build after fixing that, clear the record with "
    "DELETE /api/settings/diffusion-accelerator-fallback (or restart with "
    "UNSLOTH_DIFFUSION_SD_CPP_VULKAN_FALLBACK=0 to never fall back)"
)


def accelerator_fallback_reason(accelerator: Optional[str]) -> str:
    """Why the ``accelerator`` build is being replaced, in words a user can act on."""
    if _accelerator_class_of(accelerator) != "rocm":
        return "its build did not list a GPU"
    if os.name == "nt":
        # The loader cannot be asked ahead of time on Windows; a missing DLL is exit 0xC0000135 with no output.
        return (
            "the ROCm build needs the AMD HIP SDK 7.x or 10.x runtime DLLs (amdhip64_7.dll, hipblas.dll, rocblas.dll) on "
            "PATH or under HIP_PATH; without them Windows stops it before it prints anything (exit 0xC0000135), or "
            "the card's gfx target is missing from the prebuilt"
        )
    missing = rocm_runtime_missing_sonames()
    if missing is None:
        return (
            "the ROCm build listed no GPU (whether the host ROCm 7.x or 10.x runtime loads could not be checked here, so "
            "either it is missing or the card's gfx target is not in the prebuilt)"
        )
    if missing:
        return (
            "the ROCm build needs the host ROCm 7.x or 10.x runtime and the loader cannot find "
            + ", ".join(missing)
            + " (install ROCm 7.x or 10.x userspace or add /opt/rocm/lib to the loader path)"
        )
    return (
        "the ROCm build listed no GPU (the ROCm runtime loads, so the card's gfx target may be missing from the "
        "prebuilt, or /dev/kfd is not accessible to this user)"
    )


# ggml device-name prefix -> accelerator class, for a build no install record describes.
_LISTED_DEVICE_CLASSES: dict[str, str] = {
    "VULKAN": "vulkan",
    "ROCM": "rocm",
    "CUDA": "cuda",
    "SYCL": "sycl",
    "METAL": "metal",
    "OPENCL": "opencl",
}


def sd_cpp_listed_device(
    binary: Optional[str],
    device_name: Optional[str] = None,
    *,
    probe: bool = True,
) -> "tuple[Optional[str], Optional[str]]":
    """``(accelerator class, description)`` of the device ``binary`` renders on, from its own ``--list-devices``:
    ``device_name`` when pinned, else the first non-CPU device (sd.cpp's own default). ``(None, None)`` when the
    listing is unreadable or names no GPU. What an unowned build (SD_CLI_PATH / UNSLOTH_SD_CPP_PATH) is, since
    no install record says. ``probe = False`` only reads the listing the last accelerator verdict took of this
    file (no subprocess)."""
    if not binary:
        return None, None
    text = _cached_device_listing(binary)
    if text is None and probe:
        text = sd_cpp_device_listing(binary)
    if text is None:
        return None, None
    for line in text.splitlines():
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue
        name = parts[0].strip()
        klass = _LISTED_DEVICE_CLASSES.get(name.rstrip("0123456789").upper())
        if klass is None:
            continue
        if device_name is not None and name != device_name:
            continue
        return klass, parts[1].strip() or None
    return None, None


def accelerator_probe_failure_is_decisive(accelerator: Optional[str]) -> bool:
    """A CPU-only probe is decisive only if the ROCm runtime is proven absent; else two strikes apply."""
    klass = _accelerator_class_of(accelerator)
    if klass == "cuda":
        # llama.cpp's CUDA build already proved the driver, so the sd.cpp build is at fault.
        return fallback_accelerator_for(klass) == "cpu"
    if klass != "rocm" or not fallback_accelerator_for(klass):
        return False
    return rocm_runtime_resolvable() is False


def sd_cpp_vulkan_fallback_enabled() -> bool:
    raw = (os.environ.get("UNSLOTH_DIFFUSION_SD_CPP_VULKAN_FALLBACK", "auto") or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def fallback_accelerator_for(accelerator: Optional[str]) -> Optional[str]:
    if not sd_cpp_vulkan_fallback_enabled():
        return None
    try:
        want = _installer_module().accelerator_class(accelerator)
    except Exception:  # noqa: BLE001
        want = (accelerator or "").strip().lower()
    if want == "cuda" and not _cuda_cpu_rung_applies():
        return None
    nxt = _ACCELERATOR_FALLBACK.get(want)
    return nxt if nxt and nxt != want else None


# Builds that could not RUN here; entries carry a build/cards/runtime fingerprint.
_ACCELERATOR_RUNTIME_FAILURES_KEY = "sd_cpp_accelerator_runtime_failures"
_accelerator_runtime_failures: dict[str, dict] = {}

# AMBIGUOUS failures needed to divert a host (a decisive one is enough alone).
_AMBIGUOUS_FAILURE_STRIKES = 2
# Rule 2 stopped counting Vulkan device-lost errors: an older Vulkan record keeps only its decisive evidence.
_FAILURE_RULE = 2


def _record_under_current_rule(klass: str, record: Optional[dict]) -> Optional[dict]:
    if not isinstance(record, dict) or klass != "vulkan":
        return record
    if int(record.get("rule", 1) or 1) >= _FAILURE_RULE:
        return record
    return _decisive_evidence_only(record)


def _decisive_evidence_only(record: Optional[dict]) -> Optional[dict]:
    """*record* with its ambiguous strikes dropped, or None when nothing decisive is left."""
    if not isinstance(record, dict):
        return record
    proven_cards = {
        name: {"strikes": 0, "proven": True}
        for name, entry in (record.get("per_card") or {}).items()
        if isinstance(entry, dict) and entry.get("proven")
    }
    unscoped = _unscoped_evidence(record)
    # Proof without per-card tallies stays as written: record-wide, and scoped to its ``cards`` when it names any.
    whole = bool(record.get("proven")) and not isinstance(record.get("per_card"), dict)
    if not (proven_cards or unscoped["proven"] or whole):
        return None
    kept = {
        "strikes": 0,
        "proven": True,
        "fingerprint": record.get("fingerprint") or {},
        "rule": _FAILURE_RULE,
    }
    if record.get("cards"):
        # A card left in ``cards`` without its own entry would divert on another card's record-wide proof.
        kept["cards"] = [
            c for c in record["cards"] if whole or unscoped["proven"] or c in proven_cards
        ]
    if proven_cards:
        kept["per_card"] = proven_cards
    kept["unscoped"] = {"strikes": 0, "proven": unscoped["proven"]}
    return kept


def _accelerator_class_of(accelerator: Optional[str]) -> str:
    try:
        return _installer_module().accelerator_class(accelerator)
    except Exception:  # noqa: BLE001
        return (accelerator or "").strip().lower()


def _discovered_managed_root() -> Optional[str]:
    try:
        found = find_sd_cpp_binary()
        return owning_managed_root(found) if found else None
    except Exception:  # noqa: BLE001
        return None


def _accelerator_fingerprint(binary: Optional[str] = None) -> dict:
    """What the note is a fact ABOUT: bundle, GPU runtime, cards. Best-effort; an unreadable component is None, which keeps the record applying."""
    fp: dict = {"bundle": None}
    try:
        # The binary's own root: the finder also serves a legacy tree.
        root = owning_managed_root(binary) if binary else _discovered_managed_root()
        record = _installer_module().read_install_record(root or managed_install_root())
        if isinstance(record, dict):
            tag = record.get("tag")
            fp["bundle"] = str(tag) if tag else None
    except Exception:  # noqa: BLE001
        pass
    fp.update(_host_fingerprint())
    return fp


# Safe to memoise: baked into the torch wheel. The CARDS are deliberately not; see _host_fingerprint.
_RUNTIME_FINGERPRINT_MEMO: Optional[dict] = None
# Kept under its old name, and still wins when set, for a caller that pinned the whole host half.
_HOST_FINGERPRINT_MEMO: Optional[dict] = None


def _runtime_fingerprint() -> dict:
    global _RUNTIME_FINGERPRINT_MEMO
    if _RUNTIME_FINGERPRINT_MEMO is not None:
        return dict(_RUNTIME_FINGERPRINT_MEMO)
    fp: dict = {"runtime": None}
    try:
        import torch  # noqa: PLC0415

        # The ROCm the WHEEL was built against, so a driver or /opt/rocm upgrade does NOT move it.
        runtime = getattr(torch.version, "hip", None) or getattr(torch.version, "cuda", None)
        fp["runtime"] = str(runtime) if runtime else None
    except Exception:  # noqa: BLE001
        pass
    _RUNTIME_FINGERPRINT_MEMO = dict(fp)
    return fp


def _card_identity(device: dict) -> Optional[str]:
    """How one enumerated card is named in the fingerprint. The marketing name is absent on exactly
    the hosts this feature is about (gfx1151 answers from `sysfs-drm` with ``name = None``), and the
    gfx target is carried ALONGSIDE it: `AMD Radeon(TM) Graphics` is a gfx1103 APU AND a gfx1151."""
    name = device.get("name")
    gfx = device.get("gfx_candidates") or device.get("gfx") or device.get("arch")
    if isinstance(gfx, (list, tuple)):
        # All of it is kept: the family string alone would make gfx1100 and gfx1151 one card.
        gfx = "/".join(str(g) for g in gfx if g)
    if name and gfx:
        return f"{name}@{gfx}"
    if name:
        return str(name)
    if gfx:
        return str(gfx)
    parts = [
        str(device.get(key))
        for key in ("vendor", "index", "memory_total_gb")
        if device.get(key) is not None
    ]
    return ":".join(parts) or None


def selected_card_identity(ordinal: "Optional[int]") -> "Optional[str]":
    """The card at torch-visible *ordinal*, named by the same ``_card_identity`` the fingerprint uses so the two compare. ``None``: every record applies."""
    if ordinal is None:
        return None
    try:
        from utils.hardware.amd import get_hip_id_by_gpu_index

        physical_index, masked = _physical_index_of(ordinal)
        if physical_index is None:
            return None
        inventory = _card_lookup_inventory()
        if (inventory or {}).get("unknown"):
            return None
        devices = _amd_inventory_rows(inventory)
        # A HIP id, masked or not; the inventory is in amd-smi's order, so translate it either way.
        hip_by_row = get_hip_id_by_gpu_index()
        if hip_by_row:
            physical_index = next(
                (row for row, hip in hip_by_row.items() if hip == physical_index), None
            )
            if physical_index is None:
                return None
        elif len(devices) != 1:
            # No mapping (amd-smi missing or pre-6.4): one card is unambiguous, several are a guess.
            return None
        selected = next((d for d in devices if d.get("index") == physical_index), None)
        if selected is None:
            return None
        return _card_identity(selected)
    except Exception:  # noqa: BLE001
        return None


def _host_fingerprint() -> dict:
    """``{"runtime": ..., "gpus": ...}``. Cards re-read every call, NOT memoised with the runtime:
    on a cold cache the non-blocking probe returns the unknown sentinel, and a memo froze it."""
    if _HOST_FINGERPRINT_MEMO is not None:
        return dict(_HOST_FINGERPRINT_MEMO)
    fp: dict = {"gpus": None}
    fp.update(_runtime_fingerprint())
    try:
        from utils.hardware.hardware import get_physical_gpu_inventory

        # Non-blocking: on a load path a wedged driver must never stall this.
        inventory = get_physical_gpu_inventory(block = False)
        if not (inventory or {}).get("unknown"):
            names = sorted(
                identity
                for identity in (
                    _card_identity(d)
                    for d in ((inventory or {}).get("devices") or [])
                    if isinstance(d, dict)
                )
                if identity
            )
            fp["gpus"] = names or None
    except Exception:  # noqa: BLE001
        pass
    return {"runtime": fp.get("runtime"), "gpus": fp.get("gpus")}


def _fingerprint_still_applies(stored: Optional[dict], current: Optional[dict]) -> bool:
    """Whether a record written under ``stored`` still speaks for a host fingerprinted ``current``. Both sides must be known and DIFFER, else a flaky probe flips the host."""
    if not isinstance(stored, dict) or not isinstance(current, dict):
        return True
    for key in ("bundle", "runtime", "gpus", "cuda_major", "libraries"):
        was, now = stored.get(key), current.get(key)
        if key == "libraries" and was and now is None:
            now = _library_fingerprint()
        if was in (None, "", []) or now in (None, "", []):
            continue
        if was != now:
            return False
    return True


def _normalise_failure_record(key: str, value: object) -> Optional[dict]:
    """One persisted entry in the readers' shape, or None. The bare-list shape an early build wrote becomes one decisive strike."""
    if value is True:
        return {"strikes": _AMBIGUOUS_FAILURE_STRIKES, "proven": True, "fingerprint": {}}
    if not isinstance(value, dict):
        return None
    try:
        strikes = int(value.get("strikes", 0) or 0)
    except (TypeError, ValueError):
        strikes = 0
    fingerprint = value.get("fingerprint")
    try:
        rule = int(value.get("rule", 1) or 1)
    except (TypeError, ValueError):
        rule = 1
    record = {
        "strikes": max(strikes, 0),
        "proven": bool(value.get("proven", False)),
        "fingerprint": fingerprint if isinstance(fingerprint, dict) else {},
        "rule": rule,
    }
    cards = [str(card).strip() for card in (value.get("cards") or []) if str(card).strip()]
    if cards:
        record["cards"] = sorted(set(cards))
    per_card: dict[str, dict] = {}
    stored_per_card = value.get("per_card")
    for name, entry in (stored_per_card if isinstance(stored_per_card, dict) else {}).items():
        name = str(name).strip()
        if not name or not isinstance(entry, dict):
            continue
        try:
            entry_strikes = int(entry.get("strikes", 0) or 0)
        except (TypeError, ValueError):
            entry_strikes = 0
        per_card[name] = {
            "strikes": max(entry_strikes, 0),
            "proven": bool(entry.get("proven", False)),
        }
    if per_card:
        record["per_card"] = per_card
    unscoped = value.get("unscoped")
    if isinstance(unscoped, dict):
        record["unscoped"] = _unscoped_evidence({"unscoped": unscoped})
    return record


def _unscoped_evidence(record: Optional[dict]) -> dict:
    """Evidence no card was named for: applies to every card, so per-card tallies add to it."""
    if not isinstance(record, dict):
        return {"strikes": 0, "proven": False}
    stored = record.get("unscoped")
    if isinstance(stored, dict):
        try:
            strikes = int(stored.get("strikes", 0) or 0)
        except (TypeError, ValueError):
            strikes = 0
        return {"strikes": max(strikes, 0), "proven": bool(stored.get("proven", False))}
    per_card = record.get("per_card") if isinstance(record.get("per_card"), dict) else {}
    if not record.get("cards") and not per_card:
        # Never named a card, so all of it is unscoped (the older shapes included).
        return {
            "strikes": int(record.get("strikes", 0) or 0),
            "proven": bool(record.get("proven", False)),
        }
    if not per_card:
        # Cards named without tallies: nothing here can be told apart as unscoped.
        return {"strikes": 0, "proven": False}
    scoped = sum(int((entry or {}).get("strikes", 0) or 0) for entry in per_card.values())
    return {"strikes": max(int(record.get("strikes", 0) or 0) - scoped, 0), "proven": False}


def _stored_accelerator_runtime_failures() -> dict[str, dict]:
    """The persisted map, or an empty one. Never raises: an unreadable store only costs the preference."""
    try:
        from storage.studio_db import get_app_setting
        from utils.account_context import OWNER, run_as

        # Owner-scoped: which sd.cpp build runs here is a fact about the machine, not the user.
        stored = run_as(OWNER, get_app_setting, _ACCELERATOR_RUNTIME_FAILURES_KEY, None)
    except Exception:  # noqa: BLE001
        return {}
    if isinstance(stored, str):
        # JSON column: a row saved pre-serialised reads back as the text of a mapping.
        try:
            import json
            stored = json.loads(stored)
        except ValueError:
            return {}
    if isinstance(stored, (list, tuple, set)):
        # The shape an early build wrote: a plain list of accelerator names.
        stored = {str(item).strip().lower(): True for item in stored if str(item).strip()}
    if not isinstance(stored, dict):
        return {}
    out: dict[str, dict] = {}
    for key, value in stored.items():
        name = str(key).strip().lower()
        try:
            record = _normalise_failure_record(name, value) if name else None
        except Exception:  # noqa: BLE001 - a malformed entry costs only its own preference
            record = None
        if record is not None:
            out[name] = record
    return out


def _persist_accelerator_runtime_failures(records: dict[str, dict]) -> None:
    try:
        from storage.studio_db import upsert_app_settings
        from utils.account_context import OWNER, run_as
        run_as(OWNER, upsert_app_settings, {_ACCELERATOR_RUNTIME_FAILURES_KEY: records})
    except Exception as exc:  # noqa: BLE001
        logger.debug("could not persist the sd.cpp accelerator failure notes: %s", exc)


def note_accelerator_runtime_failure(
    accelerator: Optional[str],
    *,
    proven: bool = True,
    fingerprint: Optional[dict] = None,
    card: Optional[str] = None,
) -> None:
    """Only for accelerators with a fallback rung (noting cpu would claim sd.cpp cannot run at all); pass fingerprint if the build was already replaced."""
    klass = _accelerator_class_of(accelerator)
    if not klass or klass not in _ACCELERATOR_FALLBACK:
        return
    if klass == "cuda" and not _cuda_cpu_rung_applies():
        return
    fingerprint = dict(fingerprint) if isinstance(fingerprint, dict) else _accelerator_fingerprint()
    records = _stored_accelerator_runtime_failures()
    records.update({k: v for k, v in _accelerator_runtime_failures.items() if k not in records})
    previous = _record_under_current_rule(klass, records.get(klass))
    if previous is not None and not _fingerprint_still_applies(
        previous.get("fingerprint"), fingerprint
    ):
        previous = None
    if previous is not None:
        # Keep known fields: an unreadable None must not erase what could invalidate this record.
        fingerprint = _fingerprint_with_known_fields_kept(previous.get("fingerprint"), fingerprint)
    strikes = (previous or {}).get("strikes", 0) + 1
    cards = [c for c in ((previous or {}).get("cards") or []) if c]
    if card and card not in cards:
        cards = sorted([*cards, card])
    # Per-card tallies: one card's proof or strikes must not convict another.
    previous_per_card = (previous or {}).get("per_card")
    per_card = {
        name: dict(entry)
        for name, entry in (
            previous_per_card if isinstance(previous_per_card, dict) else {}
        ).items()
        if isinstance(entry, dict)
    }
    unscoped = _unscoped_evidence(previous)
    if card:
        seen = per_card.get(card) or {}
        per_card[card] = {
            "strikes": int(seen.get("strikes", 0) or 0) + 1,
            "proven": bool(proven) or bool(seen.get("proven", False)),
        }
    else:
        unscoped = {
            "strikes": unscoped["strikes"] + 1,
            "proven": bool(proven) or unscoped["proven"],
        }
    record = {
        "strikes": strikes,
        # The union, for a caller that names no card and for the settings report.
        "proven": bool(proven) or bool((previous or {}).get("proven", False)),
        "fingerprint": fingerprint,
        "rule": _FAILURE_RULE,
    }
    if cards:
        record["cards"] = cards
    if per_card:
        record["per_card"] = per_card
    if unscoped["strikes"] or unscoped["proven"]:
        record["unscoped"] = unscoped
    if previous == record:
        return
    records[klass] = record
    _accelerator_runtime_failures[klass] = record
    _persist_accelerator_runtime_failures(records)


def _fingerprint_with_known_fields_kept(
    previous: Optional[dict], current: Optional[dict]
) -> Optional[dict]:
    """*current*, gaps filled from *previous*. Only valid once the two are known not to contradict."""
    if not isinstance(previous, dict) or not isinstance(current, dict):
        return current
    merged = dict(current)
    for key, value in previous.items():
        if value is not None and merged.get(key) is None:
            merged[key] = value
    return merged


def _record_diverts(
    record: Optional[dict],
    fingerprint: Optional[dict] = None,
    card: Optional[str] = None,
) -> bool:
    """Whether it diverts; a named card ignores other cards' evidence; unnamed evidence counts."""
    if not isinstance(record, dict):
        return False
    if not _fingerprint_still_applies(
        record.get("fingerprint"),
        _accelerator_fingerprint() if fingerprint is None else fingerprint,
    ):
        return False
    known_cards = [c for c in (record.get("cards") or []) if c]
    own = (record.get("per_card") or {}).get(card) if card else None
    if card and (isinstance(own, dict) or (known_cards and card not in known_cards)):
        own = own if isinstance(own, dict) else {}
        unscoped = _unscoped_evidence(record)
        if own.get("proven") or unscoped["proven"]:
            return True
        strikes = int(own.get("strikes", 0) or 0) + unscoped["strikes"]
        return strikes >= _AMBIGUOUS_FAILURE_STRIKES
    if record.get("proven"):
        return True
    return int(record.get("strikes", 0) or 0) >= _AMBIGUOUS_FAILURE_STRIKES


def accelerator_runtime_failed(accelerator: Optional[str], card: Optional[str] = None) -> bool:
    """Whether the ``accelerator`` build is already known not to run here, under a fingerprint that still describes this host, and on the *card* named."""
    klass = _accelerator_class_of(accelerator)
    if not klass:
        return False
    fingerprint = _accelerator_fingerprint()
    if _record_diverts(
        _applicable_record(klass, _accelerator_runtime_failures.get(klass)), fingerprint, card
    ):
        return True
    return _record_diverts(
        _applicable_record(klass, _stored_accelerator_runtime_failures().get(klass)),
        fingerprint,
        card,
    )


def _applicable_record(klass: str, record: Optional[dict]) -> Optional[dict]:
    """What counts: old-rule ambiguous Vulkan dropped; off CPU-torch, only decisive Vulkan."""
    record = _record_under_current_rule(klass, record)
    if klass == "vulkan" and not _vulkan_cpu_rung_applies():
        return _decisive_evidence_only(record)
    if klass == "cuda" and not _cuda_cpu_rung_applies():
        return None
    return record


def off_torch_build_mismatch(off_torch: Any, binary: Optional[str]) -> Optional[str]:
    """Why ``binary`` is not provably the off-torch card's build, else None. Any other build ignores
    CUDA_VISIBLE_DEVICES (Vulkan) or reads it as HIP's mask (ROCm), so it would run on torch's cards
    past the arbiter and the training guard; an unrecorded one (SD_CLI_PATH) could be either."""
    if off_torch is None or not binary:
        return None
    klass = _installed_accelerator_of(binary)
    if klass != _accelerator_class_of(off_torch.accelerator):
        return klass or "unrecorded"
    return None


def _refuse_off_torch_build_mismatch(off_torch: Any, binary: Optional[str]) -> None:
    klass = off_torch_build_mismatch(off_torch, binary)
    if klass:
        raise RuntimeError(
            f"UNSLOTH_DIFFUSION_SD_CPP_DEVICE={off_torch.label} needs the "
            f"{off_torch.accelerator} stable-diffusion.cpp build, but the installed one is "
            f"{klass}. Let the {off_torch.accelerator} build install, or unset the setting, "
            "then load again."
        )


def usable_or_recorded_failure(
    binary,
    requested,
    card = None,
):
    """Checked against the request: offline ensure may hand back another accelerator's build, which passes probes and dies mid-render."""
    if not binary:
        return binary
    try:
        klass = _installed_accelerator_of(binary)
        if not klass:
            return binary
        if requested is not None and _accelerator_class_of(requested) == klass:
            return binary
        if accelerator_runtime_failed(klass, card):
            logger.warning(
                "sd_cpp.recorded_failure_returned: the ensure handed back the %s build in "
                "place of %s, and this host has already recorded it as unrunnable; not "
                "using it",
                klass,
                requested,
            )
            return None
    except Exception as exc:  # noqa: BLE001
        logger.debug("could not check the sd.cpp accelerator record: %s", exc)
    return binary


def accelerator_runtime_failure_state() -> dict:
    """What the settings route reports: every record, whether it diverts, and its fingerprint."""
    fingerprint = _accelerator_fingerprint()
    records = _stored_accelerator_runtime_failures()
    records.update(_accelerator_runtime_failures)
    # Only the REPORT is gated on the knob, so it cannot say `enabled: false, diverting: true`.
    enabled = sd_cpp_vulkan_fallback_enabled()
    out = []
    for klass in sorted(records):
        record = records[klass]
        out.append(
            {
                "accelerator": klass,
                "fallback": _ACCELERATOR_FALLBACK.get(klass),
                "strikes": int(record.get("strikes", 0) or 0),
                "proven": bool(record.get("proven", False)),
                "diverting": enabled
                and _record_diverts(_applicable_record(klass, record), fingerprint),
                "stale": not _fingerprint_still_applies(record.get("fingerprint"), fingerprint),
            }
        )
    return {
        "records": out,
        "enabled": enabled,
        "diverting": any(r["diverting"] for r in out),
    }


def clear_accelerator_runtime_failures() -> None:
    """Forget every note (``DELETE /settings/diffusion-accelerator-fallback``). BOTH halves: the in-process mirror would otherwise keep diverting."""
    global _rocm_missing_memo
    # Clearing is the retry after fixing the runtime, so re-probe it.
    _rocm_missing_memo = None
    _accelerator_runtime_failures.clear()
    _persist_accelerator_runtime_failures({})
    _persist_refused_builds({})


# DECISIVE: the build has no code for this card. First two are #9278 verbatim.
_ACCELERATOR_DECISIVE_FAILURE_MARKERS: tuple[str, ...] = (
    "hipblassetstream",
    "cublas_status_invalid_value",
    "hiperrornobinaryforgpu",
    "no kernel image is available",
    "invalid device function",
    # vulkan-hpp's spellings and the C enum: this driver cannot run the Vulkan build.
    "errorincompatibledriver",
    "vk_error_incompatible_driver",
)

# AMBIGUOUS: GPU faults that do not prove the build is the cause.
_ACCELERATOR_AMBIGUOUS_FAILURE_MARKERS: tuple[str, ...] = (
    "unspecified launch failure",
    "hip error",
    "rocm error",
    "rocblas error",
    "memory access fault by gpu node",
    # Not VK_ERROR_DEVICE_LOST: the Vulkan spec makes it recoverable by recreating the device (TDR, scheduler reset).
    "errorinitializationfailed",
    "vk_error_initialization_failed",
)

# Windows loader deaths print nothing, so only the exit status shows them. DECISIVE.
_WINDOWS_IMAGE_LOAD_FAILURE_STATUSES: tuple[int, ...] = (
    0xC0000135,  # STATUS_DLL_NOT_FOUND: a DLL the image imports is missing
    0xC0000139,  # STATUS_ENTRYPOINT_NOT_FOUND: it is present but the wrong build
    0xC0000142,  # STATUS_DLL_INIT_FAILED: it loaded and its DllMain refused
)

_EXIT_STATUS_RE = re.compile(r"sd-cli exited (-?\d+)")


def output_shows_image_load_failure(text: Optional[str]) -> bool:
    """True when the exit status means the executable never started. The signed reading of the unsigned NTSTATUS is accepted too; both spellings reach python."""
    if not text:
        return False
    for raw in _EXIT_STATUS_RE.findall(str(text)):
        try:
            code = int(raw)
        except ValueError:  # pragma: no cover -- the pattern only matches digits
            continue
        if code < 0:
            code += 1 << 32
        if code in _WINDOWS_IMAGE_LOAD_FAILURE_STATUSES:
            return True
    return False


# Deliberately in neither list: sd.cpp's "Cannot set backend to CK" warning, which builds that render perfectly well also print.
_ACCELERATOR_RUNTIME_FAILURE_MARKERS: tuple[str, ...] = (
    _ACCELERATOR_DECISIVE_FAILURE_MARKERS + _ACCELERATOR_AMBIGUOUS_FAILURE_MARKERS
)

# Checked BEFORE either predicate: "ROCm error: out of memory" contains "rocm error".
_ACCELERATOR_CAPACITY_FAILURE_MARKERS: tuple[str, ...] = (
    "out of memory",
    "outofmemory",
    "out of device memory",
    "out_of_device_memory",
    "out_of_host_memory",
    "hiperroroutofmemory",
    "cudaerrormemoryallocation",
    "failed to allocate",
    "cannot allocate memory",
    "memory allocation failed",
    "alloc_failed",
    "allocation failure",
    "insufficient memory",
    "not enough memory",
    # sd.cpp's graph-cut executor when a segment's device memory cannot be made available (ggml_runner.cpp's
    # fail_segment). Not the model manager's "cannot make enough memory available" warning: it precedes recoveries
    # too, and renders that complete print it.
    "failed during workspace capacity check",
    "failed during workspace allocation",
    "failed during allocated capacity check",
)


def output_shows_capacity_failure(text: Optional[str]) -> bool:
    if not text:
        return False
    lowered = str(text).lower()
    return any(marker in lowered for marker in _ACCELERATOR_CAPACITY_FAILURE_MARKERS)


# A lost Vulkan device: recoverable by creating a new device, so neither a build strike nor a fatal error.
_VULKAN_DEVICE_LOST_MARKERS: tuple[str, ...] = ("errordevicelost", "vk_error_device_lost")


def output_shows_vulkan_device_lost(text: Optional[str]) -> bool:
    if not text:
        return False
    lowered = str(text).lower()
    return any(marker in lowered for marker in _VULKAN_DEVICE_LOST_MARKERS)


# Appended when a lost Vulkan device repeats and no CPU fallback applies. Must match no failure marker.
_REPEATED_DEVICE_LOSS_HINT = (
    "The GPU lost its Vulkan device twice in a row (usually a driver reset during the render). Try Low VRAM "
    "memory mode, a smaller resolution or a smaller quant, or load the model again to retry on the GPU."
)


def _device_loss_cpu_fallback_applies(state: Any) -> bool:
    """Repeated device loss: CPU-torch Vulkan route only, fallback enabled, no user-picked GPU."""
    if getattr(state, "device", None) != "vulkan" or getattr(state, "off_torch_device", None):
        return False
    if getattr(state, "gpu_explicit", False):
        return False
    return fallback_accelerator_for("vulkan") == "cpu" and _vulkan_cpu_rung_applies()


def output_shows_accelerator_failure(text: Optional[str]) -> bool:
    """True when sd-cli output names a failure of the GPU BUILD rather than of the request; an unrecognised failure persists nothing."""
    if not text:
        return False
    if output_shows_capacity_failure(text):
        return False
    if output_shows_image_load_failure(text):
        return True
    lowered = str(text).lower()
    return any(marker in lowered for marker in _ACCELERATOR_RUNTIME_FAILURE_MARKERS)


def output_shows_decisive_accelerator_failure(text: Optional[str]) -> bool:
    """True when the output names the BUILD having no code for this card. Only these divert a host on one occurrence."""
    if not text:
        return False
    if output_shows_capacity_failure(text):
        return False
    if output_shows_image_load_failure(text):
        return True
    lowered = str(text).lower()
    return any(marker in lowered for marker in _ACCELERATOR_DECISIVE_FAILURE_MARKERS)


# Imported by the Windows ROCm bundle but not shipped in it; only the AMD HIP SDK provides it.
_WINDOWS_ROCM_HOST_DLLS: tuple[str, ...] = ("hipblas.dll",)
_windows_rocm_skip_logged = False


def _on_windows() -> bool:
    return os.name == "nt"


def windows_rocm_build_mode() -> str:
    """``UNSLOTH_SD_CPP_WINDOWS_ROCM``: ``auto`` (ROCm only if the HIP SDK is found), ``1`` always, ``0`` never."""
    raw = (os.environ.get("UNSLOTH_SD_CPP_WINDOWS_ROCM", "auto") or "").strip().lower()
    if raw in ("1", "on", "true", "yes", "force"):
        return "force"
    if raw in ("0", "off", "false", "no", "never"):
        return "off"
    return "auto"


def _windows_dll_search_dirs() -> list[str]:
    dirs: list[str] = []
    system_root = os.environ.get("SystemRoot") or os.environ.get("windir") or r"C:\Windows"
    dirs.append(os.path.join(system_root, "System32"))
    dirs.append(system_root)
    dirs.extend(d.strip().strip('"') for d in os.environ.get("PATH", "").split(os.pathsep))
    try:
        dirs.extend(_installer_module().windows_hip_sdk_bin_dirs())
    except Exception as exc:  # noqa: BLE001 -- PATH alone still decides
        logger.debug("HIP SDK lookup failed: %s", exc)
    return [d for d in dirs if d]


def windows_hip_runtime_missing_dlls() -> Optional[list[str]]:
    """Missing HIP SDK DLLs, or None off Windows. File search only: loading hipblas.dll here would clash with torch's rocBLAS."""
    if not _on_windows():
        return None
    dirs = _windows_dll_search_dirs()
    missing = []
    for dll in _WINDOWS_ROCM_HOST_DLLS:
        if not any(os.path.isfile(os.path.join(d, dll)) for d in dirs):
            missing.append(dll)
    return missing


def _hip_sdk_url() -> str:
    try:
        return _installer_module().HIP_SDK_URL
    except Exception:  # noqa: BLE001 -- the log line still names the SDK
        return "AMD's HIP SDK page"


def windows_rocm_build_skipped() -> bool:
    """Whether a Windows ROCm request goes to Vulkan (HIP SDK missing would fail with 0xC0000135)."""
    if not _on_windows() or not sd_cpp_vulkan_fallback_enabled():
        return False
    mode = windows_rocm_build_mode()
    if mode == "force":
        return False
    if mode == "off":
        return True
    return bool(windows_hip_runtime_missing_dlls())


def preferred_accelerator(accelerator: Optional[str], card: Optional[str] = None) -> str:
    """``accelerator``, or its fallback once shown unrunnable here. Applied at the TOP of an ensure ladder, so a crashed build is not installed and probed again.

    On Windows a ROCm request starts at Vulkan when ``windows_rocm_build_skipped``."""
    global _windows_rocm_skip_logged
    chosen = accelerator or "auto"
    klass = _accelerator_class_of(accelerator) or chosen
    if klass == "rocm" and windows_rocm_build_skipped():
        if not _windows_rocm_skip_logged:
            _windows_rocm_skip_logged = True
            logger.info(
                "sd_cpp.windows_rocm_skipped: using the Vulkan stable-diffusion.cpp build; the ROCm "
                "build needs the AMD HIP SDK 7.x or 10.x runtime (%s), found on neither PATH nor HIP_PATH. "
                "Install it from %s to use the ROCm build (UNSLOTH_SD_CPP_WINDOWS_ROCM=1 to use it anyway)",
                ", ".join(windows_hip_runtime_missing_dlls() or _WINDOWS_ROCM_HOST_DLLS),
                _hip_sdk_url(),
            )
        chosen = klass = "vulkan"
    seen: set[str] = set()
    # Walk the ladder (rocm -> vulkan -> cpu) past every rung already shown unrunnable.
    while klass not in seen:
        seen.add(klass)
        nxt = fallback_accelerator_for(klass)
        if not (nxt and accelerator_runtime_failed(klass, card)):
            break
        chosen = klass = nxt
    return chosen


_h3_mirror_vulkan_logged = False
_image_mirror_vulkan_logged: set[str] = set()


def h3_mirror_vulkan_enabled() -> bool:
    raw = (os.environ.get("UNSLOTH_SD_CPP_H3_MIRROR_VULKAN", "auto") or "").strip().lower()
    return raw not in ("0", "off", "false", "no", "never")


def _sd_cpp_host_system() -> Optional[str]:
    if _on_windows():
        return "Windows"
    return "Linux" if sys.platform.startswith("linux") else None


def mirror_vulkan_preferred(
    accelerator: Optional[str],
    card: Optional[str] = None,
    *,
    systems: tuple[str, ...] = ("Windows",),
) -> bool:
    """Whether a ROCm request on ``systems`` takes the pinned mirror's Vulkan build (it ships no ROCm bundle)."""
    system = _sd_cpp_host_system()
    if system not in systems or _accelerator_class_of(accelerator) != "rocm":
        return False
    if not sd_cpp_vulkan_fallback_enabled() or not h3_mirror_vulkan_enabled():
        return False
    if system == "Windows" and windows_rocm_build_mode() == "force":
        return False
    try:
        import platform

        inst = _installer_module()
        if inst._repo() != inst.DEFAULT_REPO or inst._pinned_tag() != inst.DEFAULT_TAG:
            return False
        if not inst.is_mirror_only_tag(inst.DEFAULT_TAG):
            return False
        names = list(inst.PINNED_RELEASE_ASSETS.get(inst.DEFAULT_TAG) or ())
        machine = platform.machine()

        def _ships(accel: str) -> bool:
            return bool(
                inst.resolve_release_asset(names, system = system, machine = machine, accelerator = accel)
            )

        if _ships("rocm") or not _ships("vulkan"):
            return False
    except Exception as exc:  # noqa: BLE001 -- cannot tell -> keep the request
        logger.debug("mirror Vulkan check failed: %s", exc)
        return False
    return not accelerator_runtime_failed("vulkan", card)


def h3_mirror_vulkan_preferred(accelerator: Optional[str], card: Optional[str] = None) -> bool:
    """ROCm uses the mirror's Vulkan build: upstream's lacks H3 patches (leejet/stable-diffusion.cpp#1861-1863)."""
    return mirror_vulkan_preferred(accelerator, card, systems = ("Windows", "Linux"))


def h3_install_accelerator(accelerator: str, card: Optional[str] = None) -> str:
    """The sd.cpp build MiniMax-H3 asks for: ``accelerator``, or ``vulkan`` per ``h3_mirror_vulkan_preferred``."""
    global _h3_mirror_vulkan_logged
    if not h3_mirror_vulkan_preferred(accelerator, card):
        return accelerator
    if not _h3_mirror_vulkan_logged:
        _h3_mirror_vulkan_logged = True
        logger.info(
            "sd_cpp.h3_mirror_vulkan: using the Unsloth Vulkan stable-diffusion.cpp build for MiniMax-H3; the "
            "pinned release has no ROCm build for this host, and the upstream one lacks the MiniMax-H3 fixes "
            "(UNSLOTH_SD_CPP_H3_MIRROR_VULKAN=0 to use it anyway; on Windows also UNSLOTH_SD_CPP_WINDOWS_ROCM=1)"
        )
    return "vulkan"


def family_needs_mirror_build(fam: Any) -> bool:
    """Whether the pinned tag's upstream base predates ``fam``'s arch marker, so only the mirror builds run it."""
    marker = getattr(fam, "sd_cpp_arch_marker", None) if fam is not None else None
    if not marker:
        return False
    try:
        return bool(_installer_module().upstream_fallback_lacks_marker(marker))
    except Exception as exc:  # noqa: BLE001
        logger.debug("upstream marker check failed: %s", exc)
        return False


def image_family_install_accelerator(
    accelerator: str,
    fam: Any,
    card: Optional[str] = None,
) -> str:
    if not family_needs_mirror_build(fam):
        return accelerator
    if not mirror_vulkan_preferred(accelerator, card, systems = ("Windows", "Linux")):
        return accelerator
    name = str(getattr(fam, "name", "this model"))
    if name not in _image_mirror_vulkan_logged:
        _image_mirror_vulkan_logged.add(name)
        logger.info(
            "sd_cpp.image_mirror_vulkan: using the Unsloth Vulkan stable-diffusion.cpp build for %s; the pinned "
            "release has no ROCm build for this host, and the upstream ROCm build predates %s support "
            "(UNSLOTH_SD_CPP_H3_MIRROR_VULKAN=0 or UNSLOTH_DIFFUSION_SD_CPP_VULKAN_FALLBACK=0 to keep ROCm)",
            name,
            name,
        )
    return "vulkan"


def _incomplete_tree_replacement(exc: BaseException) -> bool:
    """A half-replaced tree must not be memoised as a failed upgrade, or the mixed tree gets served."""
    try:
        return isinstance(exc, _installer_module().SupersededBinaryError)
    except Exception:  # noqa: BLE001 -- cannot tell -> an ordinary failure
        return False


def _tree_in_use(backend: Any) -> bool:
    """Covers the resident server, a spawned-but-uncommitted _pending_server, and a cancelling
    generation."""
    if backend is None:
        return False
    state = getattr(backend, "_state", None)
    if state is not None and getattr(state, "server", None) is not None:
        return True  # the resident sd-server is executing its own file
    if getattr(backend, "_pending_server", None) is not None:
        return True  # a server is starting from that same file
    if getattr(backend, "_stopping_servers", 0):
        return True  # unpublished, but stop() has not returned: the process is still alive
    pool = getattr(backend, "_replicas", None)
    if pool is not None and pool.holds_server():
        return True  # a card replica runs (or starts) from that same file
    return getattr(backend, "_active_generate_cancel", None) is not None


def _managed_tree_in_use() -> bool:
    """Replacing a running binary fails (ETXTBSY), so upgrades wait; checked here as the router calls ensure before begin_load; unlocked read is deliberate."""
    return _tree_in_use(_sd_cpp_backend) or _external_tree_holder_alive()


# Other backends' processes in the managed tree (H3 sd-server); weak so they cannot pin it.
_external_tree_holders: "weakref.WeakSet[Any]" = weakref.WeakSet()


def register_tree_holder(holder: Any) -> None:
    with _tree_state:
        _external_tree_holders.add(holder)


def unregister_tree_holder(holder: Any) -> None:
    with _tree_state:
        _external_tree_holders.discard(holder)
        _tree_state.notify_all()


def _external_tree_holder_alive() -> bool:
    for holder in list(_external_tree_holders):
        try:
            if holder.is_alive():
                return True
        except Exception:  # noqa: BLE001 -- a broken holder must not wedge installs either way
            continue
    return False


def _accelerator_changed(binary: str, accelerator: str) -> bool:
    """Replaces only an owned copy of another accelerator; an unrecorded install is kept for CPU, since reinstalling legacy installs would redownload."""
    root = owning_managed_root(binary)
    if root is None:
        return False
    if _managed_tree_in_use():
        return False  # an install now would overwrite a running binary; the load retries after teardown
    try:
        mod = _installer_module()
        want = mod.accelerator_class(accelerator)
        if want in _failed_accelerator_upgrades:
            return False
        return _record_mismatch(mod, root, want) and not refused_build_reason(want)
    except Exception:  # noqa: BLE001 -- cannot tell -> keep the existing binary
        return False


def _record_mismatch(mod, root: Path, want: str) -> bool:
    """True when ``root``'s install record names an accelerator other than ``want``. Unrecorded is
    unknown, and on a CPU target unknown is left alone (see ``_accelerator_changed``)."""
    have = mod.installed_accelerator(root)
    if want == "cpu":
        return have is not None and have != "cpu"
    return have != want


def _superseded_legacy_server(binary: Optional[str], accelerator: str) -> bool:
    """Ignores only a mismatched legacy server, and only when the current install records ships_server false; a matching legacy server is still used."""
    root = owning_managed_root(binary)
    if root is None:
        return False
    current = managed_install_root()
    try:
        if root.resolve() == current.resolve():
            return False
    except OSError:
        return False
    try:
        mod = _installer_module()
        want = mod.accelerator_class(accelerator)
        # Superseded = built for another accelerator, or (with the pin upgrade on) for an older pin.
        legacy_stale = _record_mismatch(mod, root, want) or (
            not _pin_upgrade_disabled() and mod.install_is_stale(root)
        )
        if (
            not legacy_stale
            or _record_mismatch(mod, current, want)
            or mod.install_is_stale(current)
        ):
            return False
        return mod.installed_ships_server(current) is False
    except Exception:  # noqa: BLE001 -- cannot tell
        return False


_SD_CPP_LIBS = ("stable-diffusion.dll", "libstable-diffusion.so", "libstable-diffusion.dylib")


def _file_carries_marker(path: str, marker: str) -> Optional[bool]:
    """None when the file is missing or unreadable; one cached read answers every registered marker."""
    from core.inference.sd_cpp_cudnn import SD_CPP_FILE_GLOBS

    found = binary_scan.contains_each_or_none(path, [marker.encode()], family = SD_CPP_FILE_GLOBS)
    return None if found is None else found[0]


def binary_carries_marker(
    binary: Optional[str],
    marker: Optional[str],
    *,
    unreadable: bool = True,
) -> bool:
    """The binary or the libstable-diffusion beside it has the marker; no marker, or an unreadable
    binary, passes unless unreadable=False, so a failed stat cannot refuse a working host."""
    if not marker:
        return True
    if not binary:
        return False
    found = _file_carries_marker(binary, marker)
    if found is None:
        return unreadable
    return found or any(
        _file_carries_marker(os.path.join(os.path.dirname(binary), lib), marker)
        for lib in _SD_CPP_LIBS
    )


def _native_output_image(fam: Any, im: Any) -> Any:
    """A rendered image as the gallery keeps it: alpha for a family that generates transparency, as
    the diffusers engine returns it, else RGB."""
    if getattr(fam, "condition_image_mode", "RGB") == "RGBA" and im.mode in ("RGBA", "LA", "P"):
        return im.convert("RGBA")
    return im.convert("RGB")


def _layer_count(fam: Any) -> int:
    return int(getattr(fam, "layer_count", 0) or 0)


def _layered_canvas_size(fam: Any, size: tuple[int, int]) -> tuple[int, int]:
    """Copy of diffusion._layered_canvas (the pipeline's calculate_dimensions); this module never imports torch."""
    import math

    iw, ih = size
    area = float(getattr(fam, "layer_resolution", 640) or 640) ** 2
    ratio = float(iw) / float(max(1, ih))
    width = math.sqrt(area * ratio)
    height = width / ratio
    return max(32, int(round(width / 32)) * 32), max(32, int(round(height / 32)) * 32)


def _keep_layers(items: list, layers: int) -> list:
    """Drop sd.cpp's input reconstruction (first of each layers + 1 group), as the diffusers pipeline does."""
    if not layers:
        return list(items)
    per = layers + 1
    return [item for i, item in enumerate(items) if i % per]


def _family_reads_vision(fam: Any) -> bool:
    """Whether ``fam``'s native encoders include a vision projector (``llm_vision``)."""
    return any(kind == "llm_vision" for _r, _f, kind in getattr(fam, "sd_cpp_text_encoders", ()))


# Marker of builds keeping reference alpha (e112ab5) and no centre-crop (78557f8/e012065).
_REFERENCE_FIDELITY_MARKER = "error: allocate memory for channel promotion"


def _register_sd_cpp_markers() -> None:
    """Every family arch / edit marker joins the first read of an sd.cpp binary or its library."""
    from core.inference import diffusion_families
    from core.inference.sd_cpp_cudnn import SD_CPP_FILE_GLOBS

    markers = {_REFERENCE_FIDELITY_MARKER}
    for fam in getattr(diffusion_families, "_FAMILIES", ()):
        for attr in ("sd_cpp_arch_marker", "sd_cpp_edit_marker"):
            value = getattr(fam, attr, None)
            if isinstance(value, str) and value:
                markers.add(value)
    binary_scan.register(SD_CPP_FILE_GLOBS, *(m.encode() for m in sorted(markers)))


try:
    _register_sd_cpp_markers()
except Exception:  # noqa: BLE001 - registration only batches reads; each query still answers alone
    pass


def _native_condition_images(
    fam: Any,
    init_image: str,
    reference_images: Optional[list[str]],
    localized_edit: Any,
    width: Optional[int],
    height: Optional[int],
    *,
    full_fidelity: bool,
    pad_to_output: bool,
    source_sized: bool = False,
) -> tuple[int, int, list[bytes]]:
    """Older builds: flatten references over white (else transparent pixels become noise); with pad_to_output pad, do not crop (white, black for masks)."""
    import io
    import math

    from PIL import Image

    from core.inference.diffusion_conditioning import (
        MIN_OUTPUT_SIDE,
        check_output_size,
        decode_condition_images,
        match_source_size,
    )

    images = decode_condition_images(fam, init_image, reference_images, localized_edit)
    if source_sized and _layer_count(fam):
        # Canvas from the 16 px snapped source, as the diffusers engine picks it.
        sw, sh = images[0].size
        snapped = (max(16, int(round(sw / 16)) * 16), max(16, int(round(sh / 16)) * 16))
        width, height = _layered_canvas_size(fam, snapped)
        if images[0].size != (width, height):
            images[0] = images[0].resize((width, height), Image.LANCZOS)
    elif source_sized:
        multiple = int(getattr(fam, "dimension_multiple", 16) or 16)
        sw, sh = images[0].size
        max_side = int(getattr(fam, "max_output_side", 2048) or 2048)
        max_pixels = int(getattr(fam, "max_output_pixels", 2048 * 2048) or 2048 * 2048)
        # Fit the bounds instead of refusing: the caller has no width / height to change on an edit-only family.
        up = max(1.0, MIN_OUTPUT_SIDE / float(min(sw, sh)))
        fit = min(up, max_side / float(max(sw, sh)), math.sqrt(max_pixels / float(sw * sh)))
        # Same rounding as diffusion._snap_to_multiple.
        floor = -(-MIN_OUTPUT_SIDE // multiple) * multiple if up > 1.0 else multiple
        width = max(floor if sw <= sh else multiple, int(round(sw * fit / multiple)) * multiple)
        height = max(floor if sh <= sw else multiple, int(round(sh * fit / multiple)) * multiple)
        width = min(width, max_side // multiple * multiple)
        height = min(height, max_side // multiple * multiple)
        while width * height > max_pixels:
            if width >= height:
                width -= multiple
            else:
                height -= multiple
        if (width, height) != (sw, sh):
            images[0] = images[0].resize((width, height), Image.LANCZOS)
    elif width is None or height is None:
        width, height = match_source_size(fam, images[0].size, 1024)
    check_output_size(fam, int(width), int(height))
    target = float(width) / float(height)
    mask_index = 1 if getattr(localized_edit, "mode", None) == "mask" else None
    blobs: list[bytes] = []
    for index, img in enumerate(images):
        if full_fidelity:
            img = img if img.mode in ("RGB", "RGBA") else img.convert("RGBA")
        elif img.mode in ("RGBA", "LA", "P"):
            rgba = img.convert("RGBA")
            flat = Image.new("RGB", rgba.size, (255, 255, 255))
            flat.paste(rgba, mask = rgba.getchannel("A"))
            img = flat
        else:
            img = img.convert("RGB")
        if pad_to_output and not full_fidelity:
            iw, ih = img.size
            ratio = iw / float(ih)
            if abs(ratio - target) > 0.01 * target:
                pw, ph = (round(ih * target), ih) if ratio < target else (iw, round(iw / target))
                fill = (0, 0, 0) if index == mask_index else (255, 255, 255)
                canvas = Image.new("RGB", (max(pw, iw), max(ph, ih)), fill)
                canvas.paste(img, ((canvas.width - iw) // 2, (canvas.height - ih) // 2))
                img = canvas
        buf = io.BytesIO()
        # Transport only (sd.cpp decodes it back): zlib level 1 is lossless and faster than Pillow's default.
        img.save(buf, format = "PNG", compress_level = 1)
        blobs.append(buf.getvalue())
    return int(width), int(height), blobs


@dataclass(frozen = True)
class _NativeRedraw:
    workflow: str
    source: Any
    mask: Any
    strength: float
    mask_blur: Optional[int] = None

    @property
    def size(self) -> tuple[int, int]:
        return self.source.size

    def request_fields(self) -> dict[str, Any]:
        return {
            "init_image": _png_data_url(self.source),
            "mask_image": _png_data_url(self.mask) if self.mask is not None else None,
            "strength": self.strength,
        }

    def finish(self, image: Any) -> Any:
        """sd.cpp re-encodes the whole picture, so what lies outside the mask is put back from the source."""
        if self.mask is None:
            return image
        from core.inference.diffusion_mask import blur_mask, overlay_with_mask

        return overlay_with_mask(image, self.source, blur_mask(self.mask, self.mask_blur))


def _extend_blur(mask: Any) -> int:
    """The engine redraws the kept picture a shade off, so a hard edge shows as a box around it."""
    from PIL import ImageOps

    kept = ImageOps.invert(mask).getbbox()
    short = min(kept[2] - kept[0], kept[3] - kept[1]) if kept else 0
    return min(64, round(short * 0.05))


_REDRAW_STRENGTH = {"img2img": 0.75, "inpaint": 1.0, "upscale": 0.35}


def _png_data_url(image: Any) -> str:
    import io

    buf = io.BytesIO()
    image.save(buf, format = "PNG", compress_level = 1)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _native_redraw(
    fam: Any,
    init_image: str,
    mask_image: Optional[str],
    strength: Optional[float],
    upscale: Optional[float],
    mask_blur: Optional[int],
    width: Optional[int],
    height: Optional[int],
) -> _NativeRedraw:
    from PIL import Image

    from core.inference.diffusion import (
        _clamp_max_side,
        _fit_within,
        _snap_to_multiple,
        decode_b64_image,
    )
    from core.inference.diffusion_conditioning import check_output_size
    from core.inference.image_color import condition_srgb

    source = condition_srgb(decode_b64_image(init_image, mode = "RGB"), in_place = True)
    mask = decode_b64_image(mask_image, mode = "L") if mask_image is not None else None
    multiple = int(getattr(fam, "dimension_multiple", 16) or 16)
    max_side = min(2048, int(getattr(fam, "max_output_side", 2048) or 2048))
    if mask is not None:
        workflow = "inpaint"
        source = _clamp_max_side(source, max_side)
    elif upscale is not None and upscale > 1:
        workflow = "upscale"
        iw, ih = source.size
        factor = min(float(upscale), 4.0, max_side / float(max(iw, ih)))
        if factor <= 1.0:
            raise ValueError(
                f"Upscale would not enlarge this image: its longest side ({max(iw, ih)}px) already "
                f"meets the {max_side}px output limit. Use a smaller source image."
            )
        source = source.resize((round(iw * factor), round(ih * factor)), Image.LANCZOS)
    else:
        workflow = "img2img"
        source = _fit_within(
            source, min(max_side, width or max_side), min(max_side, height or max_side)
        )
    source = _snap_to_multiple(source, multiple)
    check_output_size(fam, *source.size)
    if mask is not None and mask.size != source.size:
        mask = mask.resize(source.size, Image.NEAREST)
    return _NativeRedraw(
        workflow = workflow,
        source = source,
        mask = mask,
        strength = _REDRAW_STRENGTH[workflow] if strength is None else float(strength),
        mask_blur = mask_blur,
    )


def sd_cpp_binary_runs_family(binary: Optional[str], fam: Any) -> bool:
    """Checks the binary for the family's arch marker; family_sd_cpp_supported only checks assets."""
    return binary_carries_marker(binary, getattr(fam, "sd_cpp_arch_marker", None))


def managed_sd_cpp_accelerator() -> Optional[str]:
    """The accelerator class of the managed sd-server install, else of the managed sd-cli (an
    unowned SD_SERVER_PATH the router drops leaves the CLI to run), or None."""
    try:
        for binary in (find_sd_server_binary(), find_sd_cpp_binary()):
            accelerator = _installed_accelerator_of(binary) if binary else None
            if accelerator:
                return accelerator
    except Exception:  # noqa: BLE001
        pass
    return None


def sd_cpp_binaries_all_cpu() -> bool:
    """Whether every sd.cpp binary a load could run (server, else CLI) is a managed CPU install.
    An unowned SD_SERVER_PATH / SD_CLI_PATH build may render on a GPU, so it never counts."""
    try:
        binaries = [b for b in (find_sd_server_binary(), find_sd_cpp_binary()) if b]
        return bool(binaries) and all(_installed_accelerator_of(b) == "cpu" for b in binaries)
    except Exception:  # noqa: BLE001
        return False


def _installed_accelerator_of(binary: Optional[str]) -> Optional[str]:
    """Not _accelerator_changed: the load only needs to know if the tree was replaced underneath it."""
    # Root the binary is IN: a legacy tree would read "unrecorded" on both sides.
    root = owning_managed_root(binary)
    if root is None:
        return None
    try:
        return _installer_module().installed_accelerator(root)
    except Exception:  # noqa: BLE001 -- cannot tell; the comparison sees None on both sides
        return None


def note_accelerator_failure_from_output(
    binary: Optional[str],
    output: str,
    *,
    source: str = "diffusion",
    card: Optional[str] = None,
) -> None:
    """Records an unrunnable build from its output; never raises; image path records none."""
    if not binary or not output:
        return
    try:
        if not output_shows_accelerator_failure(output):
            return
        accelerator = _installed_accelerator_of(binary)
        if not accelerator or not fallback_accelerator_for(accelerator):
            return
        decisive = output_shows_decisive_accelerator_failure(output)
        logger.warning(
            "%s.sd_cpp_accelerator_runtime_failure: the %s stable-diffusion.cpp build failed "
            "on this host mid-generation (%s); the %s build is the fallback",
            source,
            accelerator,
            "the message names the build, acting on it now"
            if decisive
            else "the message does not establish the build as the cause, counting it",
            fallback_accelerator_for(accelerator),
        )
        note_accelerator_runtime_failure(accelerator, proven = decisive, card = card)
    except Exception as exc:  # noqa: BLE001
        logger.debug("could not record the sd.cpp accelerator failure: %s", exc)


def note_unlaunchable_accelerator_build(
    binary: Optional[str],
    *,
    source: str = "diffusion",
    card: Optional[str] = None,
) -> None:
    """Record an unlaunchable build (no output to read); a missing execute bit looks the same."""
    if not binary:
        return
    try:
        accelerator = _installed_accelerator_of(binary)
        if not accelerator or not fallback_accelerator_for(accelerator):
            return
        logger.warning(
            "%s.sd_cpp_accelerator_launch_failure: the %s stable-diffusion.cpp build could "
            "not be launched on this host; counting it, the %s build is the fallback",
            source,
            accelerator,
            fallback_accelerator_for(accelerator),
        )
        note_accelerator_runtime_failure(
            accelerator, proven = accelerator_probe_failure_is_decisive(accelerator), card = card
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("could not record the sd.cpp launch failure: %s", exc)


def _install_kwargs(accelerator: str) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"accelerator": accelerator}
    if _accelerator_class_of(accelerator) == "cuda":
        from core.inference.sd_cpp_engine import host_cuda_runtime_major
        major = host_cuda_runtime_major()
        if major:
            kwargs["cuda_major"] = major
    return kwargs


def _unrunnable_build(exc: BaseException) -> bool:
    try:
        return isinstance(exc, _installer_module().UnrunnableBuildError)
    except Exception:  # noqa: BLE001 -- an installer without the probe raises nothing of the kind
        return False


def _install_down_the_ladder(_install: Callable[..., Any], accelerator: str) -> tuple[Any, str]:
    """Install ``accelerator``, stepping down (rocm -> vulkan -> cpu) while the loader refuses the bundle.
    Returns ``(path, accelerator installed)``."""
    current = accelerator
    tried: set[str] = set()
    refused: list[str] = []

    def _note_refused(fingerprint: dict) -> None:
        # A loader refusal: a library or driver update is the repair, so it lifts this record too.
        fingerprint = {**fingerprint, "libraries": _library_fingerprint()}
        for klass in refused:
            note_accelerator_runtime_failure(klass, proven = True, fingerprint = fingerprint)

    while True:
        known = refused_build_reason(current)
        try:
            if known:
                raise _installer_module().UnrunnableBuildError(
                    known, accelerator = current, asset = "", tag = None
                )
            path = _install(**_install_kwargs(current))
        except Exception as exc:  # noqa: BLE001
            if not _unrunnable_build(exc):
                if refused:
                    _note_refused(_pin_fingerprint())
                raise
            klass = _accelerator_class_of(current)
            tried.add(klass)
            refused.append(klass)
            if not known:
                _note_refused_build(klass, str(exc))
            nxt = fallback_accelerator_for(klass)
            logger.warning(
                "sd_cpp.unrunnable_build: %s; %s",
                exc,
                f"installing the {nxt} build instead" if nxt else "no fallback build to try",
            )
            if not nxt or _accelerator_class_of(nxt) in tried:
                _note_refused(_pin_fingerprint())
                raise
            current = nxt
            path = find_sd_cpp_binary()
            if (
                _installed_accelerator_of(path) != _accelerator_class_of(nxt)
                or _pin_moved(path, nxt)
                or not _server_binary_runnable(path)
            ):
                continue
            # The retried build was refused again and the step below it is still installed: nothing to fetch.
        # Keyed on the installed build: a fallback may carry a tag other than the pin.
        if refused:
            _note_refused(_accelerator_fingerprint(path) if path else _pin_fingerprint())
        return path, current


def _note_install_failure(exc: BaseException) -> None:
    text = str(exc)
    if not _unrunnable_build(exc):
        note_native_start_failure(NATIVE_FAILURE_INSTALL, text)
    elif any(f"0x{code:08X}" in text for code in _WINDOWS_IMAGE_LOAD_FAILURE_STATUSES):
        note_native_start_failure(NATIVE_FAILURE_DLL, text)
    else:
        note_native_start_failure(NATIVE_FAILURE_EXEC, text)


def _pin_fingerprint() -> dict:
    try:
        want = _installer_module()._pinned_tag()
    except Exception:  # noqa: BLE001
        want = None
    return {"bundle": want, **_host_fingerprint()}


def _skip_unloadable_rocm(accelerator: str) -> str:
    """Before any fetch: a stalled or cut-short ~300 MB ROCm download records no strike, so every load would retry it."""
    klass = _accelerator_class_of(accelerator)
    nxt = fallback_accelerator_for(klass) if klass == "rocm" else None
    if not nxt:
        return accelerator
    try:
        # Only the default release is known to need the host runtime; an override may bundle it.
        inst = _installer_module()
        if inst._repo() != inst.DEFAULT_REPO or inst._pinned_tag() != inst.DEFAULT_TAG:
            return accelerator
        if rocm_runtime_resolvable() is not False:
            return accelerator
        if not accelerator_runtime_failed(klass):
            logger.warning(
                "sd_cpp.rocm_runtime_absent: %s; installing the %s build instead",
                accelerator_fallback_reason(klass),
                nxt,
            )
            note_accelerator_runtime_failure(klass, proven = True)
    except Exception as exc:  # noqa: BLE001 - a failed preflight leaves the request as it was
        logger.debug("ROCm runtime preflight failed: %s", exc)
        return accelerator
    return nxt


def ensure_sd_cpp_binary(*, allow_install: bool = True, accelerator: str = "cpu") -> Optional[str]:
    """Never raises: None means no usable binary and tells the router to fall back to diffusers."""
    found = find_sd_cpp_binary()
    usable = bool(found) and _usable_or_discard_managed(found)
    if usable and not _needs_reinstall(found, accelerator):
        return found
    if not allow_install:
        return found
    # Only once a fetch is due: an installed build may carry its runtime beside the binary.
    accelerator = _skip_unloadable_rocm(accelerator)
    with _install_lock:
        found = find_sd_cpp_binary()
        usable = bool(found) and _usable_or_discard_managed(found)
        if usable and not _needs_reinstall(found, accelerator):
            return found
        # A wrong-accelerator binary beats none, so a failed reinstall (no asset, no network) keeps it.
        fallback = found if usable else None
        try:
            _install = _installer_module().install
        except Exception as exc:  # noqa: BLE001 -- import path / module issues are non-fatal
            logger.warning("sd-cli installer import failed: %s", exc)
            note_native_start_failure(
                NATIVE_FAILURE_INSTALL, f"the sd-cli installer could not be imported: {exc}"
            )
            return fallback
        # Claim for the whole install incl. download, or a generation is overwritten mid-run.
        with _tree_claimed_for_install() as claimed:
            if not claimed:
                note_native_start_failure(
                    NATIVE_FAILURE_INSTALL,
                    "the native engine folder is in use by a running generation, so it was not installed yet",
                )
                return fallback  # something is running in there; retry on a later load
            try:
                path, used = _install_down_the_ladder(_install, accelerator)
                logger.info("sd-cli installed at %s", path)
                _note_if_installed_build_is_dead(str(path), used)
                return str(path)
            except Exception as exc:  # noqa: BLE001 -- download/extract failure -> fall back
                logger.warning("sd-cli auto-install failed: %s", exc)
                _note_install_failure(exc)
                if _incomplete_tree_replacement(exc):
                    # Partial sweep may have removed the fallback; re-find via the usability gate, since a fresh POSIX copy lacks its exec bit until _make_executable runs.
                    refound = find_sd_cpp_binary()
                    return refound if refound and _usable_or_discard_managed(refound) else None
                if fallback is not None and not refused_build_reason(accelerator):
                    _note_failed_upgrade(accelerator)
                    _note_failed_pin_upgrade(accelerator)
                return fallback


def ensure_sd_server_binary(
    *, allow_install: bool = True, accelerator: str = "cpu"
) -> Optional[str]:
    """Installs sd-server even when an older sd-cli exists, since the archive ships both binaries."""
    found = find_sd_server_binary()
    usable = bool(found) and _usable_or_discard_managed(found)
    # Before _accelerator_changed, which says unchanged while the tree is in use.
    if usable and _superseded_legacy_server(found, accelerator):
        return None
    if usable and not _needs_reinstall(found, accelerator):
        return found
    if not allow_install:
        return found
    accelerator = _skip_unloadable_rocm(accelerator)
    with _install_lock:
        found = find_sd_server_binary()
        usable = bool(found) and _usable_or_discard_managed(found)
        if usable and _superseded_legacy_server(found, accelerator):
            return None
        if usable and not _needs_reinstall(found, accelerator):
            return found
        # Keep a usable wrong-accelerator server if the matching one cannot be fetched
        fallback = found if usable else None
        try:
            _install = _installer_module().install
        except Exception as exc:  # noqa: BLE001 -- import path / module issues are non-fatal
            logger.warning("sd-server installer import failed: %s", exc)
            note_native_start_failure(
                NATIVE_FAILURE_INSTALL, f"the sd-server installer could not be imported: {exc}"
            )
            return fallback
        with _tree_claimed_for_install() as claimed:
            if not claimed:
                note_native_start_failure(
                    NATIVE_FAILURE_INSTALL,
                    "the native engine folder is in use by a running generation, so it was not installed yet",
                )
                return fallback  # something is running in there; retry on a later load
            try:
                _path, accelerator = _install_down_the_ladder(_install, accelerator)
            except Exception as exc:  # noqa: BLE001 -- download/extract failure -> fall back
                logger.warning("sd-server auto-install failed: %s", exc)
                _note_install_failure(exc)
                # Also when only the CLI survives: the following ensure_sd_cpp_binary probe would re-download.
                if _incomplete_tree_replacement(exc):
                    # The fallback may name a copy the partial sweep removed; a fresh extract skipped _make_executable.
                    refound = find_sd_server_binary()
                    return refound if refound and _usable_or_discard_managed(refound) else None
                if (
                    fallback is not None or find_sd_cpp_binary() is not None
                ) and not refused_build_reason(accelerator):
                    _note_failed_upgrade(accelerator)
                    _note_failed_pin_upgrade(accelerator)
                return fallback
        installed = find_sd_server_binary()
        _note_if_installed_build_is_dead(installed, accelerator)
        # Finder may return a legacy server for another accelerator; return None, not the fallback, so the freshly installed sd-cli runs.
        if installed and _needs_reinstall(installed, accelerator):
            return None
        return installed or fallback


def native_variant_reference_refusal(state: Any) -> Optional[str]:
    """Why the native engine refuses a reference / edit call on this load, for a checkpoint that needs its own
    diffusers pipeline (``pipeline_class_variants``: FLUX.2 klein 9B KV), else None. sd.cpp runs such a file through
    the family's stock graph: the same math without input images, another model with them (the KV checkpoint's
    reference tokens attend only to themselves at a fixed timestep; sd.cpp has no reference K/V cache,
    leejet/stable-diffusion.cpp#1341)."""
    fam = getattr(state, "family", None)
    if fam is None or not getattr(fam, "pipeline_class_variants", ()):
        return None
    try:
        variant = family_pipeline_class(
            fam,
            getattr(state, "repo_id", None),
            getattr(state, "gguf_filename", None),
            getattr(state, "display_repo_id", None),
            # a generic file named KV only by its caller-supplied base
            getattr(state, "base_repo", None),
        )
    except Exception:  # noqa: BLE001 - unreadable: the family's own native gates decide
        return None
    if not variant or variant == getattr(fam, "pipeline_class", None):
        return None
    return (
        f"This checkpoint runs reference edits only through diffusers' {variant}: the native sd.cpp engine has no "
        "support for its reference image cache (leejet/stable-diffusion.cpp#1341) and would run it as a different "
        "model. Text to image works here. For reference edits, load it with the diffusers engine on a CUDA, ROCm or "
        "XPU GPU, or use the stock FLUX.2 klein 9B."
    )


@dataclass(frozen = True)
class _SdState:
    """The loaded native checkpoint: resolved asset paths + run settings. ``server`` is the resident
    ``sd-server`` process (the model is loaded once, inside it) when ``mode == "server"``; in the
    ``"oneshot"`` fallback it is ``None`` and each generation re-runs ``sd-cli``."""

    repo_id: str
    base_repo: str
    family: DiffusionFamily
    device: str
    files: SdCppModelFiles
    display_repo_id: Optional[str] = None
    vae_format: Optional[str] = None
    native_speed: str = "off"
    offload_flags: tuple[str, ...] = ()
    threads: Optional[int] = None
    sampling_method: Optional[str] = None
    flow_shift: Optional[float] = None
    scheduler: Optional[str] = None
    # The base's shipped ``sample_sigmas`` grid, sent as custom sigmas; None keeps sd.cpp's own schedule.
    sample_sigmas: Optional[tuple[float, ...]] = None
    server: Optional[SdCppServer] = None
    mode: str = "server"
    # Token kept so LoRA adapters selected at generate time can be fetched from the Hub.
    hf_token: Optional[str] = None
    load_lora_specs: tuple[tuple[str, float], ...] = ()
    resolved: Optional[dict] = None
    # GGUF basename this load committed, since some variants pick their text encoder by filename.
    gguf_filename: Optional[str] = None
    # Kept so the delete guard reconstructs the same encoder pick without re-probing.
    flux2_inner_dim: Optional[int] = None
    # Accelerator at choice time (None on the server path): one-shot re-resolves sd-cli per image and must detect swaps.
    sd_accelerator: Optional[str] = None
    # None unless a single resolved CUDA/ROCm card; others cannot use the VRAM floor.
    physical_gpu_id: Optional[int] = None
    # This load's card, as the failure record names cards.
    selected_card: Optional[str] = None
    # UNSLOTH_DIFFUSION_SD_CPP_DEVICE placement: its label, and the env every spawn gets to open only that card.
    off_torch_device: Optional[str] = None
    child_env: tuple[tuple[str, str], ...] = ()
    # The converted LoRAs of an sd-cli load; an sd-server keeps its own.
    lora_copies: KeptLoraCopies = field(default_factory = KeptLoraCopies, repr = False, compare = False)
    # The user picked the GPU (a gpu_ids pool or UNSLOTH_DIFFUSION_SD_CPP_DEVICE): never moved to CPU behind their back.
    gpu_explicit: bool = False
    multi_gpu: Optional[dict[str, Any]] = None
    split_physical_gpu_id: Optional[int] = None
    vram_budget: Optional[str] = None
    # Set at load from sd_cpp_weights_prompt, so status polls never spawn a --help.
    weights_prompt: bool = True

    def spawn_env(self) -> Optional[dict[str, str]]:
        return dict(self.child_env) or None

    def vram_budget_args(self) -> list[str]:
        return ["--max-vram", self.vram_budget] if self.vram_budget else []

    @property
    def placed_ordinal(self) -> Optional[int]:
        """Torch ordinal of ``physical_gpu_id`` (a split's diffusion card); without it card-sharing helpers (upsampler) split over all GPUs."""
        physical = (
            self.physical_gpu_id if self.physical_gpu_id is not None else self.split_physical_gpu_id
        )
        if physical is None or self.off_torch_device is not None:
            return None
        try:
            from utils.hardware import get_parent_visible_gpu_ids
            visible = [int(i) for i in get_parent_visible_gpu_ids()]
            return visible.index(int(physical))
        except Exception:  # noqa: BLE001
            return None


def _offload_with_device_pin_impl(
    offload: tuple[str, ...] | list[str],
    binary: Optional[str],
    ordinal: Optional[int],
    split: Any = None,
) -> list[str]:
    """``offload`` plus the ``--backend`` pin for whichever build is about to run it."""
    flags = list(offload)
    if ordinal is None:
        return flags
    device_name = sd_cpp_device_name_for_ordinal(binary, ordinal)
    if device_name is None:
        # `Vulkan0` is not a physical index; pin by card name instead.
        selected_name, selected_position = physical_card_name(ordinal)
        device_name = sd_cpp_device_named(binary, selected_name, position = selected_position)
    if split is not None and device_name is not None and int(split.primary) == int(ordinal):
        second = sd_cpp_device_name_for_ordinal(binary, int(split.secondary))
        if second is not None and second != device_name:
            layer = bool(split.layer) and _layer_split_supported(binary)
            pinned = device_backend_flags(
                f"{device_name}&{second}" if layer else device_name,
                flags,
                te_device = second,
                vae_device = second if split.vae_on_secondary else None,
            )
            if layer:
                # auto-fit would demand the whole model on each listed card; the budgets size sd.cpp's block cut
                budgets = ",".join(
                    f"{name}={int(mib) / 1024:.2f}"
                    for name, mib in zip((device_name, second), split.budgets_mib)
                )
                pinned += ["--auto-fit", "off", "--max-vram", budgets]
            return [*flags, *pinned]
        logger.info(
            "sd_cpp.multigpu: one card (cuda:%s %s)",
            split.secondary,
            "has no device name in this build"
            if second is None
            else f"resolves to {second} as well",
        )
    return [*flags, *device_backend_flags(device_name, flags)]


def _split_physical_gpu_id(ordinal: int) -> Optional[int]:
    """Physical id of torch ordinal ``ordinal`` (a split's diffusion card), or None."""
    try:
        from utils.hardware import get_parent_visible_gpu_ids
        visible = [int(i) for i in get_parent_visible_gpu_ids()]
        return visible[int(ordinal)] if 0 <= int(ordinal) < len(visible) else None
    except Exception:  # noqa: BLE001 -- unknown keeps the helpers on every card, as before
        return None


def _backend_devices(committed_flags: tuple[str, ...]) -> set[str]:
    """Every device a committed ``--backend`` assignment names (``diffusion=CUDA0,te=CUDA1`` -> CUDA0, CUDA1)."""
    out: set[str] = set()
    for index, flag in enumerate(committed_flags[:-1]):
        if flag != "--backend":
            continue
        for part in str(committed_flags[index + 1]).split(","):
            _key, sep, value = part.partition("=")
            for name in (value if sep else part).split("&"):
                name = name.strip()
                if name and name.lower() != "cpu":
                    out.add(name.lower())
    return out


def _resolved_server_physical_gpu_id(
    binary: Optional[str], device: str, ordinal: Optional[int], committed_flags: tuple[str, ...]
) -> Optional[int]:
    """Physical id for a provably single-device resident sd-server."""
    if device != "cuda" or "--offload-to-cpu" in committed_flags:
        return None
    if len(_backend_devices(committed_flags)) > 1:
        return None
    try:
        from utils.hardware import get_parent_visible_gpu_ids
        visible = [int(i) for i in get_parent_visible_gpu_ids()]
    except Exception:  # noqa: BLE001 -- don't block on a flaky probe (timeout etc.)
        return None
    local_ordinal = ordinal
    if local_ordinal is None:
        if len(visible) != 1:
            return None
        local_ordinal = 0
    if local_ordinal < 0 or local_ordinal >= len(visible):
        return None
    device_name = sd_cpp_device_name_for_ordinal(binary, local_ordinal)
    if device_name is None:
        return None
    if ordinal is not None:
        # Attributable only when the argv contains the resolved pin; a failed probe is no evidence.
        specs = [
            committed_flags[index + 1]
            for index, flag in enumerate(committed_flags[:-1])
            if flag == "--backend"
        ]
        if not any(device_name in spec for spec in specs):
            return None
    return visible[local_ordinal]


def _memory_policy(memory_mode: Optional[str], cpu_offload: bool) -> str:
    """Maps memory knobs to sd-cli offload; only meaningful off-CPU (forced sd_cpp / MPS)."""
    mode = (memory_mode or "").strip().lower()
    if mode == "low_vram":
        return OFFLOAD_SEQUENTIAL
    if mode == "balanced":
        return OFFLOAD_GROUP
    if cpu_offload and mode in ("", "auto"):
        return OFFLOAD_MODEL
    return OFFLOAD_NONE


def _unmeasured_card_free_mib(
    klass: Optional[str], description: Optional[str], ordinal: Optional[int]
) -> "tuple[Optional[int], Optional[int]]":
    """Free/total MiB of unmeasured card read without device context: amdgpu sysfs for sole AMD
    Vulkan card, nvidia-smi for pinned CUDA card (else sd.cpp's first); (None, None) if unsure."""
    try:
        if klass == "cuda":
            from core.inference.diffusion_device import smi_free_total_mib

            free, total = smi_free_total_mib(0 if ordinal is None else int(ordinal))
            # A CPU torch lists no CUDA devices, so that reads nothing; a sole unmasked card is unambiguous.
            if free is None and not ordinal and os.environ.get("CUDA_VISIBLE_DEVICES") is None:
                free, total = _sole_nvidia_card_mib()
            return free, total
        from core.inference.video_minimax_h3 import amdgpu_vram_reading, vulkan_device_is_amd
        if klass == "vulkan" and vulkan_device_is_amd(description):
            free, total = amdgpu_vram_reading()
            if free is not None:
                return free >> 20, None if total is None else total >> 20
    except Exception:  # noqa: BLE001 -- an unreadable card keeps the offload
        pass
    return None, None


def _sole_nvidia_card_mib() -> "tuple[Optional[int], Optional[int]]":
    """(free, total) MiB of the machine's only NVIDIA GPU from nvidia-smi, without torch; (None, None) otherwise."""
    import subprocess

    smi = shutil.which("nvidia-smi")
    if not smi:
        return None, None
    out = subprocess.run(
        [
            smi,
            "--query-gpu=memory.total,memory.used,mig.mode.current",
            "--format=csv,noheader,nounits",
        ],
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        timeout = 10,
    )
    rows = [r.split(",") for r in out.stdout.strip().splitlines() if r.strip()]
    if out.returncode != 0 or len(rows) != 1 or rows[0][2].strip().lower() == "enabled":
        return None, None
    total, used = int(float(rows[0][0])), int(float(rows[0][1]))
    return max(total - used, 0), total


def _offload_would_exhaust_host_ram(
    files: Any,
    klass: Optional[str],
    description: Optional[str],
    ordinal: Optional[int] = None,
) -> bool:
    """--offload-to-cpu forces every weight into anonymous host RAM (``*=cpu`` params, which also turns off sd.cpp's
    auto-fit). When RAM cannot hold them, auto drops it as long as the card holds the diffusion model: auto-fit then
    places the DiT on the card first and spills the text encoder / VAE to RAM or disk itself. Unreadable keeps it."""
    from core.inference.diffusion_small_host import host_ram_mib, host_reserve_mib
    from core.inference.sd_cpp_multigpu import CARD_RESERVE_MIB, TEXT_ENCODER_FIELDS, file_mib

    dit = file_mib(getattr(files, "diffusion_model", None))
    weights = dit + sum(file_mib(getattr(files, f, None)) for f in ("vae", *TEXT_ENCODER_FIELDS))
    total, available = host_ram_mib()
    if not dit or available is None or weights <= available - host_reserve_mib(total):
        return False
    from core.inference.diffusion_memory import _user_budget_reserve_mib

    free, card_total = _unmeasured_card_free_mib(klass, description, ordinal)
    # sd.cpp's auto-fit takes no VRAM cap, so a lowered VRAM Budget keeps the offload it can enforce.
    if free is None or _user_budget_reserve_mib(card_total or free) > 0:
        return False
    if dit + CARD_RESERVE_MIB > free:
        return False
    logger.info(
        "sd_cpp.placement: offloading %s MiB of weights exceeds host RAM (%s MiB available); the card's %s MiB "
        "free holds the %s MiB diffusion model, so auto-fit places them",
        weights,
        available,
        free,
        dit,
    )
    return True


def _offload_host_spare_mib(files: Any) -> Optional[int]:
    """Host RAM (Windows: commit headroom) left after the offloaded weights and the host reserve; None when unread."""
    try:
        from core.inference.diffusion_small_host import (
            host_commit_mib,
            host_ram_mib,
            host_reserve_mib,
        )
        from core.inference.sd_cpp_multigpu import TEXT_ENCODER_FIELDS, file_mib

        total, available = host_ram_mib()
        commit = host_commit_mib()
        if available is not None and commit is not None:
            available = min(available, commit)
        if available is None:
            return None
        weights = sum(
            file_mib(getattr(files, f, None))
            for f in ("diffusion_model", "vae", *TEXT_ENCODER_FIELDS)
        )
        return available - weights - host_reserve_mib(total)
    except Exception as exc:  # noqa: BLE001
        logger.debug("sd_cpp.vae_tile: host RAM unreadable: %s", exc)
        return None


def _cpu_vae_conv_direct(binary: Optional[str]) -> bool:
    """False when ``binary`` is too old to pick direct conv, or a speed profile turns it off for a VAE on the CPU."""
    if not binary or not sd_cpp_args_mod.sd_cpp_supports_conv_direct_mode(binary):
        return False
    speed = sd_cpp_args_mod.native_speed_flags(
        sd_cpp_args_mod.NATIVE_SPEED_DEFAULT, ("--vae-on-cpu",), binary_accelerator(binary), binary
    )
    return "off" not in speed


_RAM_SETTLE_S = 2.0


def _settled_host_spare_mib(files: Any, cancel_event: threading.Event) -> Optional[int]:
    """Spare RAM, re-read up to ``_RAM_SETTLE_S`` while short: an evicted model's memory is still being returned."""
    spare = _offload_host_spare_mib(files)
    deadline = time.monotonic() + _RAM_SETTLE_S
    while spare is not None and spare < 0 and time.monotonic() < deadline:
        if cancel_event.wait(0.25):
            break
        spare = _offload_host_spare_mib(files)
    return spare


def _with_mmap_when_ram_short(
    offload: Any,
    files: Any,
    binary: Optional[str],
    device: Optional[str],
    cancel_event: threading.Event,
) -> tuple[str, ...]:
    """Call once the old model is gone, so the RAM reading sees the memory it gave back."""
    flags = tuple(offload or ())
    if device == "cpu" or "--offload-to-cpu" not in flags or "--mmap" in flags:
        return flags
    if not sd_cpp_args_mod.gpu_offload_maps_weights(binary, flags):
        return flags
    spare = _settled_host_spare_mib(files, cancel_event)
    if spare is None or spare >= 0:
        return flags
    logger.info(
        "sd_cpp.placement: free RAM is %s MiB short of the offloaded weights; mapping them from disk (--mmap)",
        -spare,
    )
    return flags + ("--mmap",)


def _cpu_vae_tile_size(
    files: Any,
    binary: Optional[str],
    family: Optional[str] = None,
) -> Optional[int]:
    """CPU VAE tile from host RAM left by the offloaded weights; None = 256 px. Windows: commit headroom caps it.
    ``family`` with a measured whole decode first tries a tile covering its largest output."""
    if not sd_cpp_args_mod.sd_cpp_vae_tile_size_in_pixels(binary):
        return None
    spare = _offload_host_spare_mib(files)
    # The "cpu" rows hold for a direct-conv decode: 1024 px takes 2818 MiB, and 6658 MiB with im2col (ROCm builds).
    # Without it, and on a Mac, the "metal" rows.
    where = "cpu" if sys.platform != "darwin" and _cpu_vae_conv_direct(binary) else "metal"
    size = sd_cpp_args_mod.cpu_vae_tile_size(
        spare, whole_tiles = sd_cpp_args_mod.whole_vae_tiles(family, where, binary)
    )
    logger.info("sd_cpp.vae_tile: CPU VAE tile %s px (spare host RAM %s MiB)", size or 256, spare)
    return size


# Card classes whose free VRAM Studio can read without torch (nvidia-smi; amdgpu sysfs for a sole AMD Vulkan card).
_GPU_VAE_CLASSES = ("cuda", "vulkan")


def _offload_on_apple_metal(klass: Optional[str]) -> bool:
    """True for the macOS bundle (recorded ``cpu``) or a Metal build on a physical Apple Silicon Mac (unified memory)."""
    if (klass or "cpu") not in ("cpu", "metal"):
        return False
    try:
        return sd_cpp_args_mod._runs_on_apple_metal()
    except Exception:  # noqa: BLE001 -- unsure keeps the CPU VAE
        return False


def _offload_card_limit_mib(
    klass: Optional[str], description: Optional[str], ordinal: Optional[int]
) -> Optional[int]:
    """Free VRAM of the card the offload load renders on, less the card reserve (or a larger VRAM Budget reserve),
    read without a device context; None when unread."""
    if klass not in _GPU_VAE_CLASSES:
        return None
    try:
        from core.inference.diffusion_memory import _user_budget_reserve_mib
        from core.inference.sd_cpp_multigpu import CARD_RESERVE_MIB

        free, total = _unmeasured_card_free_mib(klass, description, ordinal)
        if free is None:
            return None
        reserve = max(CARD_RESERVE_MIB, int(_user_budget_reserve_mib(total or free) or 0))
        return int(free) - reserve
    except Exception as exc:  # noqa: BLE001 -- a failed reading keeps the CPU VAE
        logger.debug("sd_cpp.vae_gpu: card unreadable: %s", exc)
        return None


def _offload_vae_flags(
    policy: str,
    files: Any,
    binary: Optional[str],
    klass: Optional[str],
    ordinal: Optional[int],
    description: Optional[str] = None,
    family: Optional[str] = None,
) -> list[str]:
    """Offload flags with the VAE and text encoder placed. Under --offload-to-cpu every weight sits in host RAM and
    sd.cpp evicts the denoiser's card copies for the decode, so on a CUDA / Vulkan card whose free VRAM Studio reads
    (an off-torch AMD / Intel card auto-offloads here) the VAE decodes on the card in the largest tile its free VRAM
    holds, and the text encoder joins it when the card has ``GPU_TE_MIN_FREE_MIB`` free. On Apple Metal the VAE moves
    to the GPU, its tile sized from the host RAM left after the weights, and the text encoder joins it when
    ``metal_te_fits``. Otherwise (other
    accelerators, latent-unit builds, an unread card, too little VRAM) both stay on the CPU, the VAE with a RAM-sized
    tile. A ``family`` with a measured whole decode first tries a tile covering its largest output (one tile = the
    untiled decode)."""
    if policy not in (OFFLOAD_MODEL, OFFLOAD_SEQUENTIAL):
        return offload_flags(policy)
    limit = vae = gpu_tile = None
    whole: tuple = ()
    metal = _offload_on_apple_metal(klass)
    if (klass in _GPU_VAE_CLASSES or metal) and sd_cpp_args_mod.sd_cpp_vae_tile_size_in_pixels(
        binary
    ):
        limit = (
            _offload_host_spare_mib(files)
            if metal
            else _offload_card_limit_mib(klass, description, ordinal)
        )
        try:
            from core.inference.sd_cpp_multigpu import file_mib
            vae = file_mib(getattr(files, "vae", None))
        except Exception:  # noqa: BLE001
            vae = None
        # Vulkan whole decode only on sd.cpp#113 builds: without it, gfx1151 runs it 2-3x slower than 1024 px tiles.
        whole = sd_cpp_args_mod.whole_vae_tiles(family, "metal" if metal else klass, binary)
        gpu_tile = sd_cpp_args_mod.gpu_vae_tile_size(limit, vae, whole_tiles = whole)
    if metal:
        te_gpu = sd_cpp_args_mod.metal_te_fits(family, limit, vae, gpu_tile, whole)
    else:
        te_gpu = bool(gpu_tile) and sd_cpp_args_mod.gpu_te_fits(limit)
    logger.info(
        "sd_cpp.vae_gpu: offload VAE on %s, text encoder on %s (%s card free after reserve %s MiB, VAE %s MiB)",
        f"the card, {gpu_tile} px tiles" if gpu_tile else "the CPU",
        "the card" if te_gpu else "the CPU",
        "metal (unified memory)" if metal else klass,
        limit,
        vae,
    )
    if gpu_tile:
        return offload_flags(policy, vae_on_cpu = False, vae_tile_size = gpu_tile, te_on_cpu = not te_gpu)
    ram_tile = (
        _cpu_vae_tile_size(files, binary, family) if family else _cpu_vae_tile_size(files, binary)
    )
    return offload_flags(policy, vae_tile_size = ram_tile)


def _cpu_backend_offload(
    flags: Any,
    files: Any,
    binary: Optional[str],
    family: Optional[str] = None,
) -> list[str]:
    """``flags`` for a restart onto the CPU backend: no device pin, no --mmap (``mmap_flags`` decides that there).
    A GPU VAE tile was sized from the card's free VRAM, so it is dropped and the VAE moves to the CPU."""
    flags = [f for f in without_device_backend_flags(flags) if f != "--mmap"]
    if "--offload-to-cpu" not in flags or "--vae-on-cpu" in flags or "--vae-tile-size" not in flags:
        return flags
    out: list[str] = []
    skip = False
    for f in flags:
        if skip:
            skip = False
        elif f == "--vae-tile-size":
            skip = True
        elif f == "--offload-to-cpu":
            out += [f, "--clip-on-cpu", "--vae-on-cpu"]
        elif f != "--clip-on-cpu":
            out.append(f)
            if f == "--vae-tiling":
                size = (
                    _cpu_vae_tile_size(files, binary, family)
                    if family
                    else _cpu_vae_tile_size(files, binary)
                )
                if size:
                    out += ["--vae-tile-size", str(int(size))]
    return out


def _native_speed_for(speed_mode: Optional[str]) -> str:
    mode = (speed_mode or "off").strip().lower()
    return mode if mode in ("default", "max") else "off"


@dataclass
class _SdLoading:
    """An in-flight asset download, polled for progress."""

    repo_id: str
    base_repo: str
    # Companion asset repos (VAE / text encoders) so the delete-cached guard protects them
    asset_repos: tuple[str, ...] = ()
    expected_bytes: int = 0
    downloaded_bytes: int = 0
    error: Optional[str] = None
    off_torch_device: Optional[str] = None
    # (fetch repo, filename) -> (blob key, size) of each file still downloading; its ``*.incomplete`` bytes count
    # until it lands, so several files moving together move the bar.
    inflight_files: dict[tuple[str, str], tuple[str, int]] = field(default_factory = dict)
    # Partials already on disk when the fetch began: a process-unique one counts only past these.
    inflight_baseline: dict[str, int] = field(default_factory = dict)
    # Highest count reported: a file's partial vanishes a moment before its full size is added.
    reported_bytes: int = 0


@dataclass
class _SdGen:
    """An in-flight generation, updated from parsed sd-cli progress lines."""

    total_steps: int
    step: int = 0
    first_step_at: float = 0.0
    eta_seconds: Optional[float] = None
    # Per sampling pass denominators (Hires fix: base, refine); empty = one pass of ``total_steps``.
    passes: tuple[int, ...] = ()
    pass_index: int = 0
    pass_offset: int = 0
    preview: Optional[str] = None
    preview_seq: int = 0


def _batch_gen(passes: tuple[int, ...], batch_size: Any) -> _SdGen:
    """sd.cpp samples a batch one image after another, each restarting its step count: one bar for the whole batch."""
    # A 1-step pass prints only "1/1", so nothing marks the next image: track one image, as before.
    if min(passes) > 1:
        passes = passes * max(1, int(batch_size or 1))
    return _SdGen(total_steps = sum(passes), passes = passes if len(passes) > 1 else ())


def _batch_one_by_one(state: Any) -> bool:
    """Whether a batch may go to the server as one request per image. sd.cpp samples a batch one image after the other
    and decodes them all at the end; a server whose weights stay on their device moves none between requests and keeps the
    encoded prompt, so single requests give the same images in the same time, each as soon as it is done. 0 keeps one."""
    if os.environ.get("UNSLOTH_SD_CPP_BATCH_ONE_BY_ONE", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    if state.vram_budget is not None or without_device_backend_flags(state.offload_flags):
        return False
    # Short of memory, the engine reads what it dropped or could not place again for every request.
    if getattr(state.server, "model_dropped", False):
        return False
    return state.device == "cpu" or getattr(state.server, "weights_on_device", None) is True


def _estimate_eta(total_steps: int, step: int, first_step_at: float, now: float) -> Optional[float]:
    steps_since_first = step - 1
    if not first_step_at or steps_since_first <= 0:
        return None
    per_step = (now - first_step_at) / steps_since_first
    return max(0.0, (total_steps - step) * per_step)


def _family_rng_kwargs(fam: Any) -> dict[str, str]:
    """``rng=`` for an sd-server start when the family pins one (``sd_cpp_rng``), else nothing."""
    rng = getattr(fam, "sd_cpp_rng", None)
    return {"rng": rng} if rng else {}


def _family_metal_vae_conv_direct(fam: Any) -> bool:
    """True on macOS when the family's VAE takes Metal direct conv by default (``sd_cpp_metal_vae_conv_direct``).
    Always False elsewhere, so other hosts call sd-server / sd-cli with exactly the same kwargs as before."""
    return sys.platform == "darwin" and bool(getattr(fam, "sd_cpp_metal_vae_conv_direct", False))


def _family_start_kwargs(fam: Any) -> dict[str, Any]:
    """Per-family sd-server start kwargs: ``rng`` (``_family_rng_kwargs``) and the Metal VAE direct conv default."""
    kwargs: dict[str, Any] = dict(_family_rng_kwargs(fam))
    if _family_metal_vae_conv_direct(fam):
        kwargs["metal_vae_conv_direct"] = True
    return kwargs


def _request_extra_sample_args(state: Any) -> Optional[str]:
    """Per-checkpoint ``extra_sample_args``: only MOSS-Image sends any (its negative-branch skip window)."""
    if getattr(getattr(state, "family", None), "name", None) != MOSS_IMAGE_FAMILY_NAME:
        return None
    return sd_cpp_args_mod.moss_uncond_skip_sample_args(
        getattr(state, "repo_id", None),
        getattr(state, "display_repo_id", None),
        getattr(state, "base_repo", None),
        getattr(state, "gguf_filename", None),
    )


def _vae_tile(
    state: Any,
    engine: Any,
    width: int,
    height: int,
    has_refs: bool = False,
) -> Optional["sd_cpp_args_mod.VaeTile"]:
    """``vae_tile_for_picture`` for the engine that renders this picture. None after a move to the CPU backend, whose
    server got a tile of its own. Not whole on a Mac, nor with references: the engine encodes them in the same tile,
    and one of another shape than the picture would be cut."""
    if getattr(state, "device", None) == "cpu":
        return None
    return sd_cpp_args_mod.vae_tile_for_picture(
        getattr(state, "offload_flags", ()),
        getattr(state.family, "name", None),
        getattr(engine, "binary", None),
        width,
        height,
        whole = not (has_refs or sys.platform == "darwin"),
    )


def _request_ref_image_args(state: Any, has_refs: bool) -> Optional[str]:
    return sd_cpp_args_mod.ref_image_args_for_family(
        getattr(getattr(state, "family", None), "name", None), has_refs
    )


def _request_scheduler(state: Any) -> Optional[str]:
    """The family's ``--scheduler``; None under custom sigmas (they replace the schedule) or the kill switch."""
    if getattr(state, "sample_sigmas", None) or not sd_cpp_args_mod.family_scheduler_enabled():
        return None
    return getattr(state, "scheduler", None)


def _request_flow_shift(state: Any, width: int, height: int) -> Optional[float]:
    """The family's ``--flow-shift``; Krea 2 Raw follows output size, variants apply under the family scheduler."""
    if getattr(state.family, "name", None) == "krea-2" and krea2_raw_checkpoint(
        state.gguf_filename,
        getattr(state, "display_repo_id", None),
        state.repo_id,
        state.base_repo,
    ):
        return krea2_sd_cpp_flow_shift(width, height)
    if _request_scheduler(state) and getattr(state.family, "sd_cpp_flow_shift_variants", ()):
        # Not base_repo: an unnamed dev GGUF can fall back to the family's schnell base.
        return sd_cpp_flow_shift_for(
            state.family,
            getattr(state, "gguf_filename", None),
            getattr(state, "repo_id", None),
            getattr(state, "display_repo_id", None),
        )
    return state.flow_shift


_EMBEDDED_GUIDANCE_FAMILIES = ("flux.1", "flux.1-kontext", "flux.2-dev")
# diffusers computes cond + g * (cond - uncond): g is standard CFG minus 1, and any g > 0 enables guidance.
_CFG_MINUS_ONE_FAMILIES = ("z-image", "krea-2")


def _qwen_nfc_prompt(state: Any, text: Optional[str]) -> Optional[str]:
    """sd.cpp's embedded tokenizer skips the NFC step; external tokenizer.json files apply their own."""
    if not text or state.files.tokenizer or os.environ.get("UNSLOTH_SD_CPP_QWEN_NFC") == "0":
        return text
    encoders = getattr(state.family, "sd_cpp_text_encoders", None) or ()
    # The file name too: MiniMax-H3's Qwen3-VL encoder lives in a repo not named after Qwen.
    if not any("qwen" in f"{repo}/{file}".lower() for repo, file, _kind in encoders):
        return text
    import unicodedata

    return unicodedata.normalize("NFC", text)


def _map_guidance(
    fam: DiffusionFamily, guidance: Optional[float]
) -> tuple[Optional[float], Optional[float]]:
    """(cfg_scale, guidance) for sd-cli. Guidance-distilled FLUX runs cfg 1.0 plus the embedded guidance; the rest
    (FLUX.2-klein included: no guidance embedder) use real CFG, 1.0 when <= 1. Always explicit: sd.cpp defaults to 7.0."""
    if fam.name in _EMBEDDED_GUIDANCE_FAMILIES:
        return 1.0, (float(guidance) if guidance is not None else None)
    if fam.name in _CFG_MINUS_ONE_FAMILIES:
        return (float(guidance) + 1.0 if guidance is not None and guidance > 0.0 else 1.0), None
    cfg = float(guidance) if (guidance is not None and guidance > 1.0) else 1.0
    return cfg, None


def _negative_prompt_guidance_threshold(fam: DiffusionFamily) -> Optional[float]:
    """sd.cpp drops a negative prompt unless _map_guidance gives cfg > 1; embedded-guidance families never use one."""
    if fam.name in _EMBEDDED_GUIDANCE_FAMILIES:
        return None
    return 0.0 if fam.name in _CFG_MINUS_ONE_FAMILIES else 1.0


def _assert_shards_beside_index(kind: str, path: str) -> None:
    """sd-cli resolves a ``*.safetensors.index.json`` encoder's shards relative to the index, so every shard it names
    must sit in the same snapshot directory. The shards are fetched as their own assets, which normally lands them
    there; a cache split across two roots could not, and sd-cli would then fail deep in the load. Say so here."""
    if not str(path).endswith(".safetensors.index.json"):
        return
    try:
        with open(path, encoding = "utf-8") as fh:
            shards = set((json.load(fh).get("weight_map") or {}).values())
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"cannot read the {kind} shard index '{path}': {exc}") from exc
    missing = sorted(s for s in shards if not (Path(path).parent / s).exists())
    if missing:
        raise RuntimeError(
            f"the {kind} encoder's shards {missing} are not beside its index in '{Path(path).parent}'; "
            "clear that model from the cache and load it again"
        )


def _colocate_shards(index_path: str, fetched: dict[str, str]) -> None:
    """Put every shard an encoder index names beside it, when the shard was fetched into the OTHER cache root.

    ``_fetch_assets`` resolves each file through either root, so after a cache-folder change the index can come from
    the old root while its shards land in the active one. sd-cli only looks beside the index, and an offline user
    cannot repair that by re-downloading, so each missing shard is hard-linked (else copied) into the index's snapshot
    directory, under the name the repo itself gives it. ``fetched`` maps a shard's file name to the path it was
    resolved to. Best-effort: anything left missing is reported by ``_assert_shards_beside_index``."""
    if not str(index_path).endswith(".safetensors.index.json"):
        return
    try:
        with open(index_path, encoding = "utf-8") as fh:
            shards = set((json.load(fh).get("weight_map") or {}).values())
    except (OSError, ValueError):
        return
    parent = Path(index_path).parent
    for shard in sorted(shards):
        target = parent / shard
        source = fetched.get(shard)
        if not source or not Path(source).is_file():
            continue
        real = Path(source).resolve()
        size = real.stat().st_size
        if target.exists():
            # A complete shard is left alone; a short one (an earlier copy cut off) is replaced.
            if target.stat().st_size == size:
                continue
            with contextlib.suppress(OSError):
                target.unlink()
        # A hard link, else a copy, never a symlink: each cache root is deleted and unmounted on its own, so a link
        # from one into the other would dangle, or a cache scan would treat the other root's blob as this one's.
        try:
            os.link(real, target)
            continue
        except OSError:
            pass
        # Copy to a temp name then rename, so a cut-off copy never passes the existence check.
        partial = target.with_name(f".{target.name}.{os.getpid()}.partial")
        try:
            shutil.copyfile(real, partial)
            if partial.stat().st_size != size:
                raise OSError(f"short copy of {real}")
            os.replace(partial, target)
        except OSError:
            with contextlib.suppress(OSError):
                partial.unlink()


def _fetch_repo_map(assets: list[tuple[str, str, str]], hf_token: Optional[str]) -> dict[str, str]:
    """Gated base goes to its mirror; a mirror goes back to a cached repack, sparing an existing install a re-download; decided per repo so staging and load agree."""
    by_repo: dict[str, list[str]] = {}
    for repo, filename, _kind in assets:
        by_repo.setdefault(repo, []).append(filename)
    return {
        # Both roots searched: an upstream copy in the pre-change root is kept, not re-pulled.
        repo: prefer_cached_legacy_source(
            prefer_ungated_mirror(repo, hf_token, files = names, other_root = True), names
        )
        for repo, names in by_repo.items()
    }


class _NeverRaised(Exception):
    """Placeholder ``except`` target for a hub layout with no LocalEntryNotFoundError."""


def _cached_text_encoder_alternative(repo: str, filename: str, kind: str) -> Optional[str]:
    """A cached other precision of this encoder when *filename* itself is not loadable from the
    cache, else None. Network-free (``try_to_load_from_cache``)."""
    alternatives = sd_cpp_text_encoder_cached_alternatives(repo, filename, kind)
    if not alternatives:
        return None
    from core.inference.diffusion import DiffusionBackend

    if DiffusionBackend._hub_file_is_loadable(repo, filename):
        return None
    for alternative in alternatives:
        if DiffusionBackend._hub_file_is_loadable(repo, alternative):
            return alternative
    return None


def _local_entry_not_found_error() -> type[BaseException]:
    """Imported lazily so a changed hub layout degrades to the raw error, never breaks the import."""
    try:
        from huggingface_hub.errors import LocalEntryNotFoundError
        return LocalEntryNotFoundError
    except Exception:  # noqa: BLE001 -- an unexpected hub layout keeps the raw error
        return _NeverRaised


def _with_mirrors(repo_ids) -> tuple[str, ...]:
    """Repo ids, their ungated mirrors and repacks; extras are safe, the guard re-decides."""
    out: list[str] = []
    for rid in repo_ids:
        if not rid:
            continue
        out.append(rid)
        mirror = mirror_repo(rid)
        if mirror:
            out.append(mirror)
        legacy = legacy_source_repo(rid)
        if legacy:
            out.append(legacy)
    return tuple(dict.fromkeys(out))


def _assert_pick_is_not_speech(
    repo_id: str,
    gguf_filename: Optional[str],
    hf_token: Optional[str] = None,
    allow_network: bool = True,
) -> None:
    """The shared speech refusal, imported lazily so this module keeps its import cost."""
    from .diffusion_compat import assert_pick_is_not_speech
    assert_pick_is_not_speech(repo_id, gguf_filename, hf_token, allow_network)


# "this thread never ran a load", which is not the same answer as "its load selected no card".
_UNREAD_LOADING_CARD = object()


class SdCppDiffusionBackend:
    """Native sd.cpp backend with the diffusers ``DiffusionBackend`` method surface."""

    # Class-level defaults so an instance built with ``__new__`` answers before any load ran.
    _loading_cards = None
    _committed_loading_card: Optional[str] = None
    # Thread-local like _loading_card: a rejected concurrent load must not move it.
    _loading_families = None
    _loading_family_default: Any = None
    # This load's card replicas (sd_cpp_replicas.ReplicaPool), None with one server.
    _replicas: Any = None

    def __init__(self, engine: Optional[SdCppEngine] = None) -> None:
        self._lock = threading.Lock()
        self._generate_lock = threading.Lock()
        self._engine = engine  # resolved lazily on first load so import stays cheap
        # An injected engine pins one-shot; a fallback-cached one must not, so a server that becomes available can still be used on the next load.
        self._engine_injected = engine is not None
        self._state: Optional[_SdState] = None
        self._loading: Optional[_SdLoading] = None
        self._load_token = 0
        # Replaced (never cleared) per load, so a cancelled asset pull stays cancelled.
        self._cancel_event = threading.Event()
        self._active_generate_cancel: Optional[threading.Event] = None
        self._active_generate_account: Optional[str] = None
        # In-flight load's sd-server before _state commits; unload can stop it mid-startup.
        self._pending_server: Optional[SdCppServer] = None
        # status() must not reap a server being replaced, or the handover kills its successor.
        self._replacing_server: Optional[SdCppServer] = None
        self._gen: Optional[_SdGen] = None
        # Set when an accelerator install was skipped for a busy tree; the load retries it once free.
        self._deferred_accelerator_install = False
        # Created here but unset: an explicit None would be this thread's answer forever.
        self._loading_cards = threading.local()
        # unload() stops outside the lock, so fields read idle while the process still runs.
        self._stopping_servers = 0
        # Set once the GPU graph is unrunnable (ggml unsupported-op abort); CPU restarts once per load.
        self._cpu_backend_forced = False
        self._replicas = None

    @property
    def is_loaded(self) -> bool:
        return self._state is not None

    @property
    def runs_off_torch_device(self) -> bool:
        """Pending loads count (training would cancel them); resident state must sit off torch."""
        loading = getattr(self, "_loading", None)
        if loading is not None and loading.error is not None:
            loading = None
        held = [x for x in (self._state, loading) if x is not None]
        return bool(held) and all(getattr(x, "off_torch_device", None) for x in held)

    def _loading_card_store(self) -> threading.local:
        """Lazily, so an instance built with ``__new__`` (the unit-test seam) still answers."""
        store = getattr(self, "_loading_cards", None)
        if store is None:
            store = threading.local()
            self._loading_cards = store
        return store

    @property
    def _loading_card(self) -> Optional[str]:
        """The card THIS worker's load selected (a cancelled load's worker can overlap its
        replacement). Off a load thread, the last committed load's card."""
        own = getattr(self._loading_card_store(), "card", _UNREAD_LOADING_CARD)
        return self._committed_loading_card if own is _UNREAD_LOADING_CARD else own

    @_loading_card.setter
    def _loading_card(self, value: Optional[str]) -> None:
        # Thread-local; _committed_loading_card goes out with _state, since a started load may not commit.
        self._loading_card_store().card = value

    def _clear_loading_card(self) -> None:
        """Back to no own answer (not None): load threads are pooled."""
        try:
            del self._loading_card_store().card
        except AttributeError:
            pass

    def _loading_family_store(self) -> threading.local:
        """Lazily, so an instance built with ``__new__`` (the unit-test seam) still answers."""
        store = getattr(self, "_loading_families", None)
        if store is None:
            store = threading.local()
            self._loading_families = store
        return store

    @property
    def _loading_family(self) -> Any:
        """The family THIS worker is loading. Off a load thread, the last one begun."""
        return getattr(self._loading_family_store(), "family", self._loading_family_default)

    @_loading_family.setter
    def _loading_family(self, value: Any) -> None:
        self._loading_family_store().family = value
        # Per-instance value for off-thread readers; a rejected concurrent load can move it, so the worker must read its thread-local first, never this.
        self._loading_family_default = value

    def _reserve_stop(self, count: int = 1) -> None:
        """Claim ``count`` pending stops. MUST be called under ``_lock`` in the same block that
        unpublishes the servers: incrementing afterwards leaves a gap in which _state,
        _pending_server and the count are all empty while the process is still running."""
        self._stopping_servers += count

    def _stop_reserved(self, server: Any) -> None:
        """Stop a reserved server; never raises, as teardown must not fail a load or unload."""
        try:
            server.stop()
        except Exception as exc:  # noqa: BLE001 -- a stop that fails must not fail the caller
            logger.warning("sd-server stop failed: %s", exc)
        finally:
            with self._lock:
                self._stopping_servers -= 1

    def _stop_server(self, server: Any) -> None:
        """Reserve and stop in one go, for a caller that is not already holding ``_lock``."""
        with self._lock:
            self._reserve_stop()
        self._stop_reserved(server)

    @staticmethod
    def _resolved_accelerator(card: Optional[str] = None) -> str:
        """preferred_accelerator applied here so all four call sites agree, or they reinstall each other; the lazy import avoids an import cycle."""
        from core.inference.diffusion_engine_router import image_install_accelerator
        return preferred_accelerator(
            image_install_accelerator(getattr(resolve_diffusion_device_target(), "backend", "cpu")),
            card,
        )

    def _load_accelerator(self) -> str:
        card = self._loading_card
        return image_family_install_accelerator(
            self._resolved_accelerator(card), self._loading_family, card
        )

    @property
    def parses_prompt_attention(self) -> bool:
        return getattr(getattr(self, "_state", None), "weights_prompt", True)

    def _resolve_engine(self) -> SdCppEngine:
        """The SdCppEngine, installing the binary on first use. Raises if unusable."""
        if self._engine is not None and self._engine.is_available():
            # Check the cached engine too: it may predate the family. Only when it names a path, since a no-binary test seam would refuse every marked family.
            cached_binary = getattr(self._engine, "binary", None)
            if cached_binary:
                self._refuse_incapable_build(cached_binary, "sd-cli")
            return self._engine
        # Host accelerator, never cpu: this is also the one-shot fallback, and asking for CPU there reinstalls the plain bundle over a working GPU build.
        binary = ensure_sd_cpp_binary(
            allow_install = _install_allowed() and not _tree_in_use(self),
            accelerator = self._load_accelerator(),
        )
        if not binary:
            raise RuntimeError("sd-cli (stable-diffusion.cpp) binary is unavailable.")
        self._refuse_incapable_build(binary, "sd-cli")
        self._engine = SdCppEngine(binary = binary)
        return self._engine

    def _refuse_incapable_build(self, binary: Optional[str], name: str) -> None:
        """Re-checks here: router verdict is local and server and CLI may differ; else a one-shot backend reports ready then dies on first generation."""
        fam = self._loading_family
        if fam is None or sd_cpp_binary_runs_family(binary, fam):
            return
        raise RuntimeError(
            f"the {name} build at {binary} predates {getattr(fam, 'name', 'this model')} support. "
            "Reinstall the native engine (delete the managed stable-diffusion.cpp install, or point "
            "SD_CLI_PATH / SD_SERVER_PATH at a build from after upstream added it)."
        )

    def _resolve_backend(self) -> tuple[str, Optional[str], Optional[SdCppEngine]]:
        """An injected engine forces one-shot for tests; a lazily cached fallback engine does not."""
        if self._engine_injected and self._engine is not None:
            return "oneshot", None, self._resolve_engine()
        accelerator = self._load_accelerator()
        # Upgrades replace running binaries (ETXTBSY / Windows locks): defer until teardown.
        upgrade_pending = _tree_in_use(self) or _managed_tree_in_use()
        self._deferred_accelerator_install = upgrade_pending
        server_binary = ensure_sd_server_binary(
            allow_install = _install_allowed() and not upgrade_pending, accelerator = accelerator
        )
        if (
            server_binary is not None
            and not sd_cpp_binary_runs_family(server_binary, self._loading_family)
            and self._loading_family is not None
        ):
            # Not fatal alone: the one-shot path resolves its own sd-cli, and _resolve_engine vets that one.
            logger.warning(
                "sd-server at %s predates %s support; trying the one-shot sd-cli instead",
                server_binary,
                getattr(self._loading_family, "name", "this model"),
            )
            server_binary = None
        if server_binary is not None:
            return "server", server_binary, None
        logger.warning(
            "sd-server not found; falling back to one-shot sd-cli (reloads the model per image)."
        )
        return "oneshot", None, self._resolve_engine()

    def _upgrade_server_after_teardown(self, server_binary: Optional[str]) -> Optional[str]:
        """Installs under both locks once nothing runs from the tree, also when server_binary is None, or a CUDA request keeps the old CPU CLI."""
        if not _install_allowed():
            return server_binary
        try:
            accelerator = self._load_accelerator()
            # Judge the tree by its binary (sd-cli on serverless installs) or every deferred load reinstalls.
            probe = server_binary or find_sd_cpp_binary()
            if probe is None or not _accelerator_changed(probe, accelerator):
                return server_binary
            logger.info("installing the %s sd.cpp build now the managed tree is free", accelerator)
            return (
                ensure_sd_server_binary(allow_install = True, accelerator = accelerator)
                or server_binary
            )
        except Exception as exc:  # noqa: BLE001 -- an upgrade may never fail the load
            logger.warning("sd.cpp accelerator upgrade failed: %s", exc)
            return server_binary

    def _upgraded_or_refused(
        self, server_binary: Optional[str], *, mode: str, engine: Optional[Any]
    ) -> Optional[str]:
        """Land the deferred install, then answer the question the router could not: the teardown
        upgrade is never fatal, so the build about to start can still be the condemned one."""
        upgraded = self._upgrade_server_after_teardown(server_binary)
        running = upgraded if mode == "server" else getattr(engine, "binary", None)
        if running and not usable_or_recorded_failure(
            running, self._load_accelerator(), self._loading_card
        ):
            raise RuntimeError(
                "the sd.cpp build in the managed tree is recorded as failing on this host "
                "and the replacement for it could not be installed."
            )
        return upgraded

    @pauses_background_embedding
    def begin_load(
        self,
        repo_id: str,
        *,
        # Same name, position and default as DiffusionBackend.begin_load or every load TypeErrors; covers model assets only, not the binary install.
        local_files_only: bool = False,
        display_repo_id: Optional[str] = None,
        gguf_filename: Optional[str] = None,
        base_repo: Optional[str] = None,
        family_override: Optional[str] = None,
        hf_token: Optional[str] = None,
        cpu_offload: bool = False,
        memory_mode: Optional[str] = None,
        speed_mode: Optional[str] = None,
        # Diffusers-only knobs, accepted for a uniform call and ignored; sd.cpp has no torchao.
        text_encoder_quant: Optional[str] = None,
        transformer_quant: Optional[str] = None,
        transformer_quant_fast_accum: Optional[bool] = None,
        transformer_prequant_path: Optional[str] = None,
        attention_backend: Optional[str] = None,
        transformer_cache: Optional[str] = None,
        transformer_cache_threshold: Optional[float] = None,
        # Accepted for interface parity; native is GGUF-only (router forces diffusers otherwise).
        model_kind: Optional[str] = None,
        # Native applies LoRA per generation; kept as load_lora_specs so omitted loras on generate keeps them.
        loras: Optional[list[tuple[str, float]]] = None,
        gpu_ids: Optional[list[int]] = None,
        # The ordinal the ROUTE already ranked, so the preflight and the load agree on one card
        gpu_ordinal: Optional[int] = None,
        # Accepted for parity; native never raises the unified-memory refusal.
        allow_oversized_load: bool = False,
        # Accepted for parity and ignored: sd.cpp has no Studio INT8 attention kernel.
        int8_attention: Optional[str] = None,
        on_load_ready: Optional[Callable[[DiffusionFamily], None]] = None,
    ) -> dict[str, Any]:
        """Validate, then fetch on a daemon thread, returns at once; an empty token must become None, since a literal empty string breaks the anonymous fallback."""
        hf_token = hf_token.strip() if hf_token and hf_token.strip() else None
        from core.inference.diffusion_engine_router import off_torch_sd_cpp_device

        off_torch = off_torch_sd_cpp_device()
        gpu_explicit = bool(gpu_ids) or off_torch is not None
        if off_torch is not None:
            gpu_ids, gpu_ordinal = None, None
        # Same fallback the diffusers and video backends take: direct callers pass gpu_ids alone,
        # and without resolving them here native would silently drop the pick; a route-resolved
        # winner is never re-ranked against VRAM that has since moved.
        auto_ordinal = gpu_ordinal is None and not gpu_ids and off_torch is None
        if gpu_ordinal is None and gpu_ids:
            gpu_ordinal = (
                resolve_selected_cuda_ordinal(gpu_ids)
                if resolve_diffusion_device_target().device == "cuda"
                else None
            )
        if not gguf_filename:
            raise ValueError(
                "gguf_filename is required: the native engine loads single-file GGUF checkpoints only."
            )
        # Family falls back to the filename, as the route validated, so basename-only keywords still load.
        fam = detect_family_for_pick(repo_id, gguf_filename, family_override)
        if fam is None:
            raise ValueError(
                f"'{repo_id}' is not a supported diffusion image model. Supported families: "
                f"{', '.join(supported_family_names())}. If this is a variant of one of them, "
                f"pass family_override with that family name."
            )
        if not family_sd_cpp_supported(fam):
            raise ValueError(f"Family '{fam.name}' has no native sd.cpp asset mapping.")
        if auto_ordinal:
            # Automatic ranks the torch cards too, after validation, unless sd.cpp runs on one torch cannot see.
            gpu_ordinal = auto_cuda_ordinal_for_load()
        gpu_ordinals: Any = None
        if (
            off_torch is None
            and multigpu_all_enabled()
            and resolve_diffusion_device_target().device == "cuda"
        ):
            if gpu_ids and len(set(gpu_ids)) > 1:
                gpu_ordinals = resolve_selected_cuda_ordinals(gpu_ids)
            elif not gpu_ids:
                gpu_ordinals = AUTOMATIC_ORDINALS
        self._loading_family = fam

        base = resolve_base_repo(fam, base_repo)
        # Offline-only here, deliberately: begin_load returns at once by contract
        inner_dim = self._flux2_inner_dim(
            repo_id, gguf_filename, fam, hf_token, allow_network = False
        )
        # Companion links for _asset_specs repos so the delete guard protects them; FLUX.2's encoder
        # is in a GGUF repo, not the base (which alone left it deletable); best-effort.
        try:
            from hub.utils.companion_assets import record_companion_link
            for asset_repo in dict.fromkeys(
                r
                for r, _f, kind in self._asset_specs(repo_id, gguf_filename, fam, inner_dim)
                if kind != "diffusion_model"
            ):
                record_companion_link(repo_id, asset_repo)
            record_companion_link(repo_id, base)
        except Exception as exc:  # noqa: BLE001
            logger.debug("sd_cpp.companion_link_record_failed: %s", exc)
        with self._lock:
            if self._loading is not None and self._loading.error is None:
                raise RuntimeError("A diffusion load is already in progress.")
            # A superseding load stops in-flight generation, or the old run may save an image after it starts.
            if self._active_generate_cancel is not None:
                self._active_generate_cancel.set()
            self._load_token += 1
            token = self._load_token
            # New event per load: clear() would un-cancel a still-running pull.
            cancel_event = threading.Event()
            self._cancel_event = cancel_event
            self._loading = _SdLoading(
                repo_id = repo_id,
                base_repo = base,
                asset_repos = tuple(
                    dict.fromkeys(
                        r
                        for r, _f, kind in self._asset_specs(repo_id, gguf_filename, fam, inner_dim)
                        if kind != "diffusion_model"
                    )
                ),
                off_torch_device = off_torch.label if off_torch is not None else None,
            )

        account_thread(
            target = hub_replay.carry(self._run_load),
            kwargs = dict(
                repo_id = repo_id,
                display_repo_id = display_repo_id,
                local_files_only = local_files_only,
                gguf_filename = gguf_filename,
                base = base,
                explicit_base = bool((base_repo or "").strip()),
                fam = fam,
                family_override = family_override,
                hf_token = hf_token,
                cpu_offload = cpu_offload,
                memory_mode = memory_mode,
                speed_mode = speed_mode,
                gpu_ordinal = gpu_ordinal,
                gpu_explicit = gpu_explicit,
                off_torch = off_torch,
                _load_token = token,
                _cancel_event = cancel_event,
                loras = normalize_load_lora_specs(loras),
                on_load_ready = on_load_ready,
                **({"_gpu_ordinals": gpu_ordinals} if gpu_ordinals else {}),
            ),
            daemon = True,
        ).start()
        return self.status()

    @_invalidates_gpu_memory("sd.cpp load")
    @with_load_selection
    def _run_load(
        self,
        *,
        repo_id: str,
        display_repo_id: Optional[str] = None,
        gguf_filename: str,
        base: str,
        explicit_base: bool = False,
        fam: DiffusionFamily,
        family_override: Optional[str] = None,
        hf_token: Optional[str],
        # Cache-only when set: Hub calls are skipped or resolve from disk, so no load pulls bytes.
        local_files_only: bool = False,
        cpu_offload: bool = False,
        memory_mode: Optional[str] = None,
        speed_mode: Optional[str] = None,
        gpu_ordinal: Optional[int] = None,
        gpu_explicit: bool = False,
        off_torch: Any = None,
        _load_token: int,
        _cancel_event: Optional[threading.Event] = None,
        loras: Optional[tuple[tuple[str, float], ...]] = None,
        on_load_ready: Optional[Callable[[DiffusionFamily], None]] = None,
    ) -> None:
        # This load's own event: a later load replaces self._cancel_event rather than clearing it.
        cancel_event = _cancel_event if _cancel_event is not None else self._cancel_event
        # Outside so the backstop can unpublish it; a leaked one blocks every later install.
        started: Optional[SdCppServer] = None
        # Once, before anything asks: every resolution in this load must give the same answer.
        self._loading_card = selected_card_identity(gpu_ordinal)
        page_read_ahead.load_started("images")
        try:
            # Resolve the binary up front so an install failure surfaces before the multi-GB pull.
            mode, server_binary, engine = self._resolve_backend()
            if mode == "server":
                # Probe the server binary before the pull, so an unrunnable build fails before downloads.
                assert server_binary is not None
                if not _server_binary_runnable(server_binary):
                    logger.warning(
                        "sd-server at %s is present but not runnable; trying one-shot sd-cli.",
                        server_binary,
                    )
                    # Resolve once: an install between calls could mean two different binaries.
                    fallback: Optional[SdCppEngine] = None
                    try:
                        fallback = self._resolve_engine()
                        usable = fallback.version() is not None
                    except Exception:  # noqa: BLE001
                        usable = False
                    if not usable or fallback is None:
                        note_unlaunchable_accelerator_build(server_binary, card = self._loading_card)
                        raise RuntimeError("sd-server binary is present but not runnable.")
                    mode, server_binary, engine = "oneshot", None, fallback
            # Pin the accelerator at choice time; an install during download can replace sd-server.
            server_accelerator = _installed_accelerator_of(server_binary)
            # Same for the one-shot CLI, or the swap check could never fire.
            engine_accelerator = _installed_accelerator_of(getattr(engine, "binary", None))
            if mode == "oneshot":
                # version() is None when a present binary can't run; fail now, not on the first generation
                assert engine is not None
                if engine.version() is None:
                    note_unlaunchable_accelerator_build(
                        getattr(engine, "binary", None),
                        card = self._loading_card,
                    )
                    raise RuntimeError("sd-cli binary is present but not runnable.")

            # Swap once so size probe and download agree; speech refusal runs before any fetch.
            _assert_pick_is_not_speech(
                repo_id, gguf_filename, hf_token, allow_network = not local_files_only
            )
            inner_dim = self._flux2_inner_dim(
                repo_id, gguf_filename, fam, hf_token, allow_network = not local_files_only
            )
            specs = self._asset_specs(
                repo_id, gguf_filename, fam, inner_dim, local_only = local_files_only
            )
            fetch_repo = _fetch_repo_map(specs, hf_token)
            assets = [(fetch_repo[repo], fn, kind) for repo, fn, kind in specs]
            with self._lock:
                if self._load_token == _load_token and self._loading is not None:
                    self._loading.asset_repos = tuple(
                        dict.fromkeys(r for r, _f, kind in specs if kind != "diffusion_model")
                    )
            # Record from post-probe specs incl. fetch ids, or a 9B encoder goes unguarded.
            try:
                from hub.utils.companion_assets import record_companion_link
                for asset_repo in dict.fromkeys(
                    rid
                    for repo, _f, kind in specs
                    if kind != "diffusion_model"
                    for rid in (repo, fetch_repo.get(repo, repo))
                ):
                    record_companion_link(repo_id, asset_repo)
            except Exception as exc:  # noqa: BLE001 -- bookkeeping never fails a load
                logger.debug("sd_cpp.companion_link_record_failed: %s", exc)
            # Preflight post-swap repos so a gated companion fails before the prefetch.
            self._preflight_companion_repos(
                self._assets_by_repo(assets),
                fetch_repo.get(repo_id, repo_id),
                hf_token,
                local_files_only = local_files_only,
            )
            # Skipped offline: the size probe is a Hub round trip only for the progress bar.
            if not local_files_only:
                self._set_expected_bytes(assets, hf_token)
            paths = self._fetch_assets(
                assets,
                hf_token,
                cancel_event = cancel_event,
                local_files_only = local_files_only,
                vision_optional = not getattr(fam, "edit", False),
            )
            # A renamed or local FLUX.3 GGUF loaded under the other variant would run the wrong defaults (steps, CFG,
            # negative prompt); the same refusal as the diffusers loader, before any native state is committed.
            from core.inference.diffusion_families import assert_flux3_checkpoint_matches_family

            assert_flux3_checkpoint_matches_family(fam, paths["diffusion_model"])
            from core.inference.diffusion_content import sd_cpp_gguf_refusal

            refusal = sd_cpp_gguf_refusal(paths["diffusion_model"])
            if refusal is not None:
                raise ValueError(refusal)
            sample_sigmas, grid_base = _base_sample_sigmas(
                repo_id,
                base,
                hf_token,
                family = fam.name,
                explicit_base = explicit_base,
                local_files_only = local_files_only,
                named_base = named_variant_base(fam, repo_id, gguf_filename),
            )
            if grid_base != base:
                # The card can name a base begin_load did not know; link it so the delete guard keeps its index.
                try:
                    from hub.utils.companion_assets import record_companion_link
                    record_companion_link(repo_id, grid_base)
                except Exception as exc:  # noqa: BLE001 -- bookkeeping never fails a load
                    logger.debug("sd_cpp.companion_link_record_failed: %s", exc)

            page_read_ahead.note(paths.values())
            files = SdCppModelFiles(
                diffusion_model = paths["diffusion_model"],
                vae = paths.get("vae"),
                clip_l = paths.get("clip_l"),
                clip_g = paths.get("clip_g"),
                t5xxl = paths.get("t5xxl"),
                llm = paths.get("llm"),
                llm_vision = paths.get("llm_vision"),
                qwen2vl = paths.get("qwen2vl"),
                tokenizer = paths.get("tokenizer"),
            )
            device = (
                off_torch.accelerator
                if off_torch is not None
                else resolve_diffusion_device_target().device
            )
            # A paravirtual Mac GPU runs sd.cpp on the CPU backend (see metal_text_encoder_flags), so record that.
            if sd_cpp_args_mod.forces_cpu_backend(device):
                device = "cpu"
            torch_device = device

            def _running() -> tuple[Optional[str], Optional[str]]:
                if mode == "server":
                    return server_accelerator, server_binary
                return engine_accelerator, getattr(engine, "binary", None)

            def _placement(
                run_accelerator: Optional[str], binary: Optional[str]
            ) -> tuple[str, tuple[str, ...]]:
                # Read off the build this load runs, never the requested one. SD_SERVER_PATH /
                # SD_CLI_PATH builds carry no install record, so their own device listing says.
                if run_accelerator is None and binary:
                    run_accelerator = sd_cpp_listed_device(binary)[0]
                klass = _accelerator_class_of(run_accelerator) if run_accelerator else None
                # A CPU torch with a GPU build renders on an unmeasured card, so auto offloads.
                unmeasured = (
                    torch_device == "cpu" and off_torch is None and klass in ("vulkan", "cuda")
                )
                placed = klass if unmeasured else torch_device
                # CUDA/XPU torch may run the CPU build; MPS does not (bundle renders on Metal).
                if klass == "cpu" and off_torch is None and torch_device in ("cuda", "xpu"):
                    placed = "cpu"
                # Honor speed everywhere; offload only off-CPU (on CPU weights are resident, so the flags are no-ops)
                if placed == "cpu":
                    return placed, ()
                if unmeasured and _offload_would_exhaust_host_ram(
                    files,
                    klass,
                    sd_cpp_listed_device(binary)[1] if binary else None,
                    gpu_ordinal,
                ):
                    unmeasured = False
                policy = _memory_policy(memory_mode, cpu_offload or unmeasured)
                return placed, tuple(
                    _offload_vae_flags(
                        policy,
                        files,
                        binary,
                        klass or placed,
                        gpu_ordinal,
                        sd_cpp_listed_device(binary)[1] if binary else None,
                        family = fam.name,
                    )
                )

            device, offload = _placement(*_running())
            spawn_env = off_torch.child_env() if off_torch is not None else None

            @functools.lru_cache(maxsize = 1)
            def _diffusion_weight_types() -> Optional[frozenset[str]]:
                return sd_cpp_args_mod.gguf_quantized_weight_types(files.diffusion_model)

            # Device pin is added where flags reach a binary, which can change later (deferred
            # install, re-resolve, one-shot fallback); the route's card applies only while placement
            # is CUDA, as a deferred upgrade can move a CPU-bundle load onto the selected GPU.
            selected_ordinal = gpu_ordinal

            def _ordinal() -> Optional[int]:
                return selected_ordinal if device == "cuda" else None

            split_memo: dict[tuple, Any] = {}
            replica_memo: dict[tuple, Any] = {}

            def _replica_plan() -> Any:
                """Card replicas of this load (None = one server); may drop a companion split for one-card servers."""
                key = (mode, device, _ordinal(), tuple(offload), _running()[1])
                if key not in replica_memo:
                    replica_memo[key] = sd_cpp_replicas.plan_for_load(
                        files,
                        primary = _ordinal(),
                        offload = offload,
                        split = _raw_split(),
                        binary = _running()[1],
                        device = device,
                        off_torch = off_torch,
                        server_mode = mode == "server",
                    )
                return replica_memo[key]

            def _masked_primary() -> Optional[int]:
                """The primary's card when a dropped split runs it one-card: masked to it, so its argv carries no pin."""
                plan = _replica_plan()
                return plan.primary if plan is not None and plan.drop_split else None

            def _split() -> Any:
                if _masked_primary() is not None:
                    return None
                return _raw_split()

            def _raw_split() -> Any:
                key = (device, _ordinal(), tuple(offload), _running()[1])
                if key not in split_memo:
                    split_memo[key] = (
                        split_for_load(
                            files,
                            primary = _ordinal(),
                            offload = offload,
                            layer_ok = _layer_split_supported(_running()[1]),
                            logger = logger,
                        )
                        if device == "cuda" and off_torch is None
                        else None
                    )
                return split_memo[key]

            def _split_arg() -> tuple:
                split = _split()
                return () if split is None else (split,)

            def _pin_ordinal() -> Optional[int]:
                if _masked_primary() is not None:
                    return None
                split = _split()
                return int(split.primary) if split is not None else _ordinal()

            def _with_mask(env: Optional[dict[str, str]]) -> Optional[dict[str, str]]:
                masked = _masked_primary()
                if masked is None:
                    return env
                return {
                    **(env or {}),
                    "CUDA_VISIBLE_DEVICES": sd_cpp_replicas.cuda_mask_entry(masked),
                }

            native_speed = _native_speed_for(speed_mode)

            # Teardown and commit run under _generate_lock, taken only now: abort and wait for a generation begun during the download, so no stale image persists.
            with self._lock:
                if self._load_token != _load_token:
                    return  # superseded / cancelled
                if self._active_generate_cancel is not None:
                    self._active_generate_cancel.set()
            with self._generate_lock:
                with self._lock:
                    if self._load_token != _load_token:
                        return  # superseded / cancelled while waiting
                    old_state = self._state
                    self._state = None  # the old model is being torn down
                    if old_state is not None and old_state.server is not None:
                        self._reserve_stop()
                    old_replicas = self._close_replicas_locked()
                if old_state is not None and old_state.server is not None:
                    self._stop_reserved(old_state.server)
                self._stop_closed_replicas(old_replicas)
                # Tree is free now, so the deferred install lands; not gated on resolved mode, since a serverless install resolves one-shot because the deferral skipped it.
                if self._deferred_accelerator_install:
                    self._deferred_accelerator_install = False
                    upgraded = self._upgraded_or_refused(server_binary, mode = mode, engine = engine)
                    if mode == "server":
                        server_binary = upgraded
                    # This load's own install IS the decision; both pins move.
                    server_accelerator = _installed_accelerator_of(server_binary)
                    engine_accelerator = _installed_accelerator_of(getattr(engine, "binary", None))
                    # The upgrade may have landed or kept the old build; place for whichever runs.
                    device, offload = _placement(*_running())
                # A new checkpoint gets a fresh GPU try: the old abort says nothing about it.
                self._cpu_backend_forced = False
                server: Optional[SdCppServer] = None
                if mode == "server":
                    assert server_binary is not None
                    # Re-resolve under the reader claim, held until _pending_server is published; an install may have swept this path during the download.
                    with _tree_reader(server_binary, cancel_event):
                        refreshed = ensure_sd_server_binary(
                            allow_install = False,
                            accelerator = self._load_accelerator(),
                        )
                        if refreshed and refreshed != server_binary:
                            logger.info(
                                "sd-server moved during the asset download: %s -> %s",
                                server_binary,
                                refreshed,
                            )
                            server_binary = refreshed
                        if not server_binary or not _server_binary_runnable(server_binary):
                            logger.warning(
                                "sd-server is no longer usable after the asset download; "
                                "falling back to one-shot sd-cli."
                            )
                            mode, server_binary, engine = "oneshot", None, self._resolve_engine()
                            # Pin off THIS engine; the earlier pin was taken against None.
                            engine_accelerator = _installed_accelerator_of(
                                getattr(engine, "binary", None)
                            )
                            device, offload = _placement(*_running())
                        elif _installed_accelerator_of(server_binary) != server_accelerator:
                            raise RuntimeError(
                                "The stable-diffusion.cpp server binary was replaced by an install "
                                "for a different accelerator while this model was loading. Try the "
                                "load again."
                            )
                        else:
                            _refuse_off_torch_build_mismatch(off_torch, server_binary)
                            server = SdCppServer(server_binary)
                            # Publish inside the claim and recheck cancel under the unload lock, since an unload in the revalidation gap would miss the server and hold the device.
                            with self._lock:
                                if self._load_token != _load_token or cancel_event.is_set():
                                    server = None
                                else:
                                    started = server
                                    self._pending_server = server
                            if server is None:
                                raise SdCppCancelled()
                if mode == "server":
                    assert server_binary is not None
                    assert server is not None
                    # Clear started, not server (None on fallback); a started server stays published until _state takes it, or installs overwrite the live binary.
                    started_ok = False
                    offload = _with_mmap_when_ram_short(
                        offload, files, server_binary, device, cancel_event
                    )
                    try:
                        server_offload = _offload_with_device_pin_impl(
                            offload, server_binary, _pin_ordinal(), *_split_arg()
                        )
                        spawn_env = _with_mask(
                            _sd_cpp_spawn_env(
                                off_torch,
                                device,
                                _pin_ordinal(),
                                offload,
                                server_offload,
                                _diffusion_weight_types,
                            )
                        )
                        server.start(
                            files,
                            vae_format = fam.sd_cpp_vae_format,
                            offload = server_offload,
                            native_speed = native_speed,
                            threads = _default_threads(),
                            env = spawn_env,
                            **_family_start_kwargs(fam),
                        )
                        _server_previews(server)
                        started_ok = True
                    except SdCppCancelled:
                        server.stop()
                        raise
                    except Exception as start_exc:  # noqa: BLE001
                        logger.warning(
                            "sd-server failed to start (%s); falling back to one-shot sd-cli.",
                            start_exc,
                        )
                        # The error carries the build's own output.
                        note_accelerator_failure_from_output(
                            server_binary,
                            str(start_exc),
                            card = self._loading_card,
                        )
                        server.stop()
                        # Unpublish first: a stale _pending_server blocks the sd-cli install this fallback needs.
                        with self._lock:
                            if self._pending_server is server:
                                self._pending_server = None
                        server = None
                        # Keep the fallback engine, or sd_accelerator is None and generation rejects it.
                        fallback: Optional[SdCppEngine] = None
                        cached = getattr(self._engine, "binary", None)
                        if cached and _installed_accelerator_of(cached) != self._load_accelerator():
                            # The failure just recorded can move the preferred build off a cached sd-cli.
                            self._engine = None
                        try:
                            fallback = self._resolve_engine()
                            usable = fallback.version() is not None
                        except Exception:  # noqa: BLE001
                            usable = False
                        if not usable or fallback is None:
                            raise start_exc
                        engine = fallback
                        # Pinned here: the fallback was resolved after the download; the
                        # pre-download answer would refuse it.
                        engine_accelerator = _installed_accelerator_of(
                            getattr(fallback, "binary", None)
                        )
                        mode = "oneshot"
                        device, offload = _placement(*_running())
                    finally:
                        if not started_ok:
                            with self._lock:
                                if self._pending_server is started:
                                    self._pending_server = None
                if mode == "oneshot" and (
                    _installed_accelerator_of(getattr(engine, "binary", None)) != engine_accelerator
                ):
                    # Refuse at load: recording the replacement would make later checks agree with it.
                    raise RuntimeError(
                        "The stable-diffusion.cpp binary was replaced by an install for a "
                        "different accelerator while this model was loading. Try the load again."
                    )
                if mode == "oneshot":
                    _refuse_off_torch_build_mismatch(off_torch, getattr(engine, "binary", None))
                    offload = _with_mmap_when_ram_short(
                        offload, files, getattr(engine, "binary", None), device, cancel_event
                    )
                committed_offload_flags = tuple(
                    _offload_with_device_pin_impl(
                        offload,
                        server_binary if mode == "server" else getattr(engine, "binary", None),
                        _pin_ordinal(),
                        *_split_arg(),
                    )
                )
                # Recomputed for what is committed: a deferred install or the one-shot fallback can move placement.
                spawn_env = _sd_cpp_spawn_env(
                    off_torch,
                    device,
                    _pin_ordinal(),
                    offload,
                    committed_offload_flags,
                    _diffusion_weight_types,
                )
                if mode == "server":
                    spawn_env = _with_mask(spawn_env)
                state = _SdState(
                    repo_id = repo_id,
                    display_repo_id = display_repo_id,
                    # The card's base when it shipped the grid, as the diffusers route reports it.
                    base_repo = grid_base if sample_sigmas else base,
                    family = family_for_checkpoint(
                        fam, gguf_filename, repo_id, display_repo_id, base
                    ),
                    device = device,
                    files = files,
                    vae_format = fam.sd_cpp_vae_format,
                    native_speed = native_speed,
                    # Pinned to the binary this load committed to, since a deferred install or fallback may change it.
                    offload_flags = committed_offload_flags,
                    threads = _default_threads(),
                    sampling_method = fam.sd_cpp_sampling_method,
                    flow_shift = fam.sd_cpp_flow_shift,
                    scheduler = fam.sd_cpp_scheduler,
                    sample_sigmas = sample_sigmas,
                    server = server,
                    mode = mode,
                    hf_token = hf_token,
                    load_lora_specs = normalize_load_lora_specs(loras),
                    resolved = build_resolved_record(
                        {"family_override": _family_override_resolved(family_override, fam)}
                    ),
                    gguf_filename = gguf_filename,
                    flux2_inner_dim = inner_dim,
                    # Only one-shot needs it: sd-cli is re-resolved per image, with nothing else to verify it.
                    sd_accelerator = engine_accelerator if mode == "oneshot" else None,
                    # Never on an off-torch card: the parent-visible ids are torch's, so CUDA0 would name one of them.
                    physical_gpu_id = (
                        (
                            _split_physical_gpu_id(_masked_primary())
                            if _masked_primary() is not None
                            else _resolved_server_physical_gpu_id(
                                server_binary,
                                device,
                                _ordinal(),
                                committed_offload_flags,
                            )
                        )
                        if mode == "server" and off_torch is None
                        else None
                    ),
                    selected_card = self._loading_card,
                    multi_gpu = (
                        _split().describe()
                        if _split() is not None
                        and len(_backend_devices(committed_offload_flags)) > 1
                        else None
                    ),
                    split_physical_gpu_id = (
                        _split_physical_gpu_id(_split().primary)
                        if _split() is not None
                        and len(_backend_devices(committed_offload_flags)) > 1
                        else None
                    ),
                    off_torch_device = off_torch.label if off_torch is not None else None,
                    child_env = tuple(sorted((spawn_env or {}).items())),
                    gpu_explicit = gpu_explicit,
                    weights_prompt = sd_cpp_weights_prompt(
                        fam,
                        server_binary if mode == "server" else getattr(engine, "binary", None),
                    ),
                )
                superseded = False
                orphan: Optional[SdCppServer] = None
                with self._lock:
                    if self._load_token != _load_token:
                        # Reserved in the same block that unpublishes it, so the tree never reads idle.
                        superseded = True
                        if server is not None:
                            self._reserve_stop()
                            orphan = server
                    else:
                        self._state = state
                        plan = _replica_plan() if mode == "server" else None
                        self._replicas = (
                            sd_cpp_replicas.ReplicaPool(self, state, plan, token = _load_token)
                            if plan is not None
                            else None
                        )
                        # With _state, past the supersession check.
                        self._committed_loading_card = self._loading_card
                        self._loading = None
                        if on_load_ready is not None:
                            on_load_ready(fam)
                    # A started server stays published in _state or the pending stop, so _tree_in_use still sees it.
                    if self._pending_server is started:
                        self._pending_server = None
                if orphan is not None:
                    self._stop_reserved(orphan)
                if superseded:
                    return
                page_read_ahead.loaded("images")
                logger.info(
                    "sd_cpp.loaded: repo=%s gguf=%s device=%s mode=%s speed=%s offload_flags=%s",
                    state.repo_id,
                    state.gguf_filename,
                    f"{state.device} ({state.off_torch_device}, outside torch)"
                    if state.off_torch_device
                    else state.device,
                    state.mode,
                    state.native_speed,
                    without_device_backend_flags(state.offload_flags) or "none",
                )
        except SdCppCancelled:
            return
        except Exception as exc:  # noqa: BLE001 -- surfaced via load_progress
            if self._load_token != _load_token:
                return
            try:
                logger.error("sd_cpp.load_failed: %s", exc)
            except Exception:  # noqa: BLE001 - an unencodable console must not lose the error the client polls for
                pass
            if self._state is not None:
                # Displaced pipeline: give its account back GPU residency, drop its records.
                from .gpu_arbiter import DIFFUSION, restore_media_need, restore_owner_account
                from hub.services.models.account_access import restore_resident_metadata

                restore_owner_account(DIFFUSION)
                restore_media_need(DIFFUSION)
                restore_resident_metadata("diffusion")
            # Redact filesystem paths before this reaches /images/load-progress (as diffusers does).
            from utils.native_path_leases import redact_native_paths

            with self._lock:
                if self._load_token == _load_token and self._loading is not None:
                    self._loading.error = redact_native_paths(str(exc))
        finally:
            # Backstop for an unexpected raise between start() and _state, which would wedge the tree.
            if started is not None:
                with self._lock:
                    if self._pending_server is started:
                        self._pending_server = None
            # The card was this load's, not this worker's.
            self._clear_loading_card()

    def download_plan(
        self,
        repo_id: str,
        *,
        gguf_filename: Optional[str] = None,
        base_repo: Optional[str] = None,
        family_override: Optional[str] = None,
        model_kind: Optional[str] = None,
        hf_token: Optional[str] = None,
        **_load_kwargs: Any,
    ) -> dict[str, Any]:
        """Must plan for the engine the load will pick; the wrong one stages files the load never opens."""
        if not gguf_filename:
            raise ValueError(
                "gguf_filename is required: the native engine loads single-file GGUF checkpoints only."
            )
        fam = detect_family_for_pick(repo_id, gguf_filename, family_override)
        if fam is None or not family_sd_cpp_supported(fam):
            # Unreachable through the route, but a direct caller gets the same message begin_load would raise
            raise ValueError(f"'{repo_id}' has no native sd.cpp asset mapping.")
        # Same reason as the diffusers plan: this is what stages the download.
        _assert_pick_is_not_speech(repo_id, gguf_filename, hf_token)

        specs = self._asset_specs(
            repo_id,
            gguf_filename,
            fam,
            self._flux2_inner_dim(repo_id, gguf_filename, fam, hf_token),
        )
        by_repo = self._assets_by_repo(specs)

        # Stage from the fetch repo: some asset repos are gated and anonymous staging would 401.
        fetch_repo = _fetch_repo_map(specs, hf_token)
        # Merge, don't reassign: two upstreams can share a fetch repo; reassigning drops one.
        merged: dict[str, list[str]] = {}
        for repo, names in by_repo.items():
            into = merged.setdefault(fetch_repo[repo], [])
            into.extend(n for n in names if n not in into)
        by_repo = merged
        # A named variant's load reads its model_index.json for the grid; planned so locality cannot skip it.
        if base_repo:
            explicit = resolve_base_repo(fam, base_repo)
            variants = {b.lower() for b in getattr(fam, "named_variant_bases", ()) or ()}
            # As given: that is the cache entry the load reads.
            grid_base = explicit if explicit.lower() in variants else None
        else:
            grid_base = named_variant_base(fam, repo_id, gguf_filename)
        if fam.name in _SAMPLE_SIGMAS_FAMILIES and grid_base:
            names = by_repo.setdefault(_grid_fetch_repo(grid_base, hf_token), [])
            if "model_index.json" not in names:
                names.append("model_index.json")
        fetch_repo_id = fetch_repo.get(repo_id, repo_id)
        # AFTER the swap: preflighting the upstream id would refuse the very picks the ungated mirror exists to rescue
        self._preflight_companion_repos(by_repo, fetch_repo_id, hf_token)
        sizes = self._plan_file_sizes(by_repo, hf_token)
        entries: list[dict[str, Any]] = []
        total = 0
        # Local import, since diffusion.py is the heavier module and routes already load this one.
        from core.inference.diffusion import DiffusionBackend

        for repo, names in by_repo.items():
            total += int(sum(sizes.get((repo, n), 0) for n in names))
            # Same missing-file filter as diffusers, but sized and loadable: a stale live-root copy shadows a good one. required_bytes stays unfiltered.
            missing = [
                n
                for n in names
                if not DiffusionBackend._hub_file_is_loadable(repo, n, None, sizes.get((repo, n)))
            ]
            if not missing:
                continue
            entries.append(
                {
                    "repo_id": repo,
                    # A stable scope lets repeated picks adopt an in-flight download.
                    "files": list(names),
                    "bytes": int(sum(sizes.get((repo, n), 0) for n in missing)),
                    # Only the transformer entry carries the GGUF filename; VAE and encoder entries are plain files.
                    "gguf_filename": gguf_filename if repo == fetch_repo_id else None,
                    # Compared against the post-swap id: a gated pick staged from its mirror differs.
                    "checkpoint": repo == fetch_repo_id and gguf_filename in missing,
                }
            )
        return {
            "entries": entries,
            "total_bytes": sum(entry["bytes"] for entry in entries),
            "required_bytes": total,
            "checkpoint_bytes": int(sizes.get((fetch_repo_id, gguf_filename), 0)),
        }

    @staticmethod
    def _assets_by_repo(specs: list[tuple[str, str, str]]) -> dict[str, list[str]]:
        """Repo -> needed files, first-seen (transformer first); shared repos yield one entry."""
        by_repo: dict[str, list[str]] = {}
        for repo, filename, kind in specs:
            # A local GGUF directory is already on disk; nothing to stage or preflight for it.
            if kind == "diffusion_model":
                try:
                    if Path(repo).expanduser().exists():
                        continue
                except (OSError, RuntimeError, ValueError):
                    pass  # unresolvable home / invalid path characters -> a remote id
            names = by_repo.setdefault(repo, [])
            if filename not in names:
                names.append(filename)
        return by_repo

    @staticmethod
    def _preflight_companion_repos(
        by_repo: dict[str, list[str]],
        repo_id: str,
        hf_token: Optional[str],
        *,
        local_files_only: bool = False,
    ) -> None:
        """Refuses unreadable gated companion repos before any byte is fetched; run from both plan and _run_load, skipped if local_files_only."""
        if local_files_only:
            return
        from core.inference.diffusion import _assert_base_repo_accessible

        for repo, names in by_repo.items():
            # Companions only: the picker only lists repos it could already read.
            if repo != repo_id and names:
                # A VAE-only repo has no pipeline manifest; probe a staged asset.
                _assert_base_repo_accessible(repo, hf_token, names[0])

    def preflight_base_access(
        self,
        repo_id: str,
        fam: Optional[DiffusionFamily],
        *,
        gguf_filename: Optional[str] = None,
        model_kind: Optional[str] = None,
        base_repo: Optional[str] = None,
        hf_token: Optional[str] = None,
        allow_network: bool = True,  # noqa: ARG002 -- signature parity; no speech probe here
    ) -> None:
        """Runs in the route before the GPU is taken, so a refusal never evicts the resident chat model."""
        if fam is None or not gguf_filename:
            return
        # Post-swap, as the plan and the load are: the swap is pure, so all three decide alike
        specs = self._asset_specs(
            repo_id,
            gguf_filename,
            fam,
            self._flux2_inner_dim(repo_id, gguf_filename, fam, hf_token),
        )
        fetch_repo = _fetch_repo_map(specs, hf_token)
        self._preflight_companion_repos(
            self._assets_by_repo([(fetch_repo[r], fn, kind) for r, fn, kind in specs]),
            fetch_repo.get(repo_id, repo_id),
            hf_token,
        )

    @staticmethod
    def _plan_file_sizes(
        by_repo: dict[str, list[str]], hf_token: Optional[str]
    ) -> dict[tuple[str, str], int]:
        """(repo, filename) -> size in bytes, best-effort (0 for anything the Hub will not answer).
        A missing size only understates the manager's progress total; it must not fail the plan,
        which is the cheap pre-flight for a load that would otherwise download inline."""
        out: dict[tuple[str, str], int] = {}
        try:
            from huggingface_hub import HfApi
            api = HfApi(token = hf_token)
        except Exception:  # noqa: BLE001 -- sizes are best-effort
            return out
        for repo, names in by_repo.items():
            try:
                for info in api.get_paths_info(repo, paths = names, expand = False):
                    out[(repo, getattr(info, "path", ""))] = int(getattr(info, "size", 0) or 0)
            except Exception:  # noqa: BLE001 -- one unreadable repo is non-fatal
                continue
        return out

    @staticmethod
    def _flux2_inner_dim(
        repo_id: str,
        gguf_filename: str,
        fam: DiffusionFamily,
        hf_token: Optional[str],
        *,
        allow_network: bool = True,
    ) -> Optional[int]:
        """FLUX.2 size or None via memoised header-only probe; others skip it (network-free)."""
        if fam.name != "flux.2-klein":
            return None
        return flux2_inner_dim_for_pick(
            repo_id, gguf_filename, hf_token, allow_network = allow_network
        )

    def _asset_specs(
        self,
        repo_id: str,
        gguf_filename: str,
        fam: DiffusionFamily,
        inner_dim: Optional[int] = None,
        local_only: bool = False,
    ) -> list[tuple[str, str, str]]:
        """(repo, filename, kind) for every file sd-cli needs. ``kind`` is the SdCppModelFiles
        field; the transformer reuses the diffusers GGUF. Offline / ``local_only`` swaps an uncached
        encoder for a cached other precision so the UI plan and the load agree."""
        specs: list[tuple[str, str, str]] = [(repo_id, gguf_filename, "diffusion_model")]
        if fam.sd_cpp_vae:
            specs.append((fam.sd_cpp_vae[0], fam.sd_cpp_vae[1], "vae"))
        offline = local_only
        if not offline:
            from utils.utils import hf_env_offline
            offline = hf_env_offline()
        # Encoder per variant: from the header if read, else load identity (renames go silent).
        for terepo, tefile, kind in sd_cpp_text_encoders_for(
            fam, repo_id, gguf_filename, inner_dim = inner_dim
        ):
            if offline:
                tefile = _cached_text_encoder_alternative(terepo, tefile, kind) or tefile
            specs.append((terepo, tefile, kind))
        tokenizer = getattr(fam, "sd_cpp_tokenizer", None)
        if tokenizer:
            specs.append((tokenizer[0], tokenizer[1], "tokenizer"))
        return specs

    def _set_expected_bytes(
        self, assets: list[tuple[str, str, str]], hf_token: Optional[str]
    ) -> None:
        """Best-effort total download size for the progress bar (0 if unknown), and the blob key of each file so
        ``load_progress`` can count the bytes of files still downloading."""
        total = 0
        inflight: dict[tuple[str, str], tuple[str, int]] = {}
        try:
            from huggingface_hub import HfApi
            from core.inference.diffusion import _sibling_blob_key

            api = HfApi(token = hf_token)
            # Size from the fetch repo: a gated vendor id answers anonymous users with nothing.
            fetch_repo = _fetch_repo_map(assets, hf_token)
            for repo, fn, kind in assets:
                # Only the transformer can be a local path; others are always HF ids.
                if kind == "diffusion_model" and Path(repo).expanduser().exists():
                    continue
                source = fetch_repo.get(repo, repo)
                try:
                    info = api.get_paths_info(source, paths = [fn], expand = False)
                    for it in info:
                        size = int(getattr(it, "size", 0) or 0)
                        total += size
                        key = _sibling_blob_key(it)
                        if key and size:
                            inflight[(source, fn)] = (key, size)
                except Exception:  # noqa: BLE001 -- one missing size is non-fatal
                    continue
        except Exception:  # noqa: BLE001 -- estimate is best-effort
            total = 0
            inflight = {}
        baseline = self._inflight_partials({repo for repo, _fn in inflight}) if inflight else {}
        loading = self._loading
        if loading is not None:
            loading.inflight_baseline = baseline
            loading.inflight_files = inflight
            loading.expected_bytes = total

    @staticmethod
    def _inflight_partials(repos) -> dict[str, int]:
        """``{path: bytes}`` of every ``blobs/*.incomplete`` of ``repos`` across cache roots; {} if unreadable."""
        try:
            from core.inference.diffusion import DiffusionBackend
            return DiffusionBackend._incomplete_blob_sizes(repos)
        except Exception:  # noqa: BLE001 -- progress is best-effort
            return {}

    @classmethod
    def _inflight_bytes(cls, loading: "_SdLoading") -> int:
        """Bytes written so far of the planned files still downloading, each capped at its size."""
        # One atomic copy: downloads pop entries as they land.
        files = tuple(loading.inflight_files.items())
        if not files:
            return 0
        from hub.utils.hf_cache_state import incomplete_blob_hash

        wanted = {(repo, key): size for (repo, _fn), (key, size) in files}
        baseline = loading.inflight_baseline
        by_key: dict[tuple[str, str], int] = {}
        for repo in {repo for repo, _key in wanted}:
            for path, size in cls._inflight_partials((repo,)).items():
                name = Path(path).name
                key = incomplete_blob_hash(name)
                if (repo, key) not in wanted:
                    continue
                # ``<key>.incomplete`` is appended to on resume, so all of it is this file; a process-unique
                # ``<key>.<8 hex>.incomplete`` from before this fetch is not.
                if name != f"{key}.incomplete":
                    size = max(0, size - baseline.get(path, 0))
                by_key[(repo, key)] = max(
                    by_key.get((repo, key), 0), min(size, wanted[(repo, key)])
                )
        # Landed but not yet returned (the download child still finishing): the blob is whole on disk, so count it
        # now rather than hold the bar flat until the call returns and its size is added.
        for repo, key in wanted:
            for blob in cls._landed_blobs(repo, key):
                try:
                    landed = blob.stat().st_size
                except OSError:
                    continue
                by_key[(repo, key)] = max(
                    by_key.get((repo, key), 0), min(landed, wanted[(repo, key)])
                )
        return sum(by_key.values())

    @staticmethod
    def _landed_blobs(repo: str, key: str) -> list[Path]:
        """``blobs/<key>`` of ``repo`` in every cache root that holds it; [] if unreadable."""
        try:
            from core.inference.diffusion import DiffusionBackend
            return [
                d / "blobs" / key
                for d in DiffusionBackend._hub_cache_repo_dirs(repo)
                if (d / "blobs" / key).is_file()
            ]
        except Exception:  # noqa: BLE001 -- progress is best-effort
            return []

    def _fetch_assets(
        self,
        assets: list[tuple[str, str, str]],
        hf_token: Optional[str],
        cancel_event: Optional[threading.Event] = None,
        local_files_only: bool = False,
        vision_optional: bool = True,
    ) -> dict[str, str]:
        """Offline loads resolve assets from the HF cache only and a miss fails here; cancel_event belongs to this load so a replacement load cannot un-cancel it."""
        from utils.hf_xet_fallback import hf_hub_download_with_xet_fallback

        # Callers without a per-load event (tests, direct use) fall back to the current one.
        cancel = cancel_event if cancel_event is not None else self._cancel_event
        paths: dict[str, str] = {}
        # Shard file name -> where it resolved: the kind repeats per shard, so ``paths`` keeps only the last one.
        shard_paths: dict[str, str] = {}
        # Asset repos (some gated, never the base) are swapped per repo over the whole file list, as
        # download_plan does, so the load pulls from the staged repo.
        fetch_repo = _fetch_repo_map(assets, hf_token)
        assets = [(fetch_repo[repo], fn, kind) for repo, fn, kind in assets]

        def _fetch_one(repo: str, fn: str, kind: str, event: threading.Event) -> Optional[str]:
            """One asset's local path, or None for a skipped optional projector; ``event`` stops its download."""
            local_root = Path(repo).expanduser()
            if kind == "diffusion_model" and local_root.exists():
                path = str(resolve_local_gguf_child(local_root, fn))
            else:
                # Resolve via the import-time cache root too, or moved assets re-download / 401.
                try:
                    path = hf_hub_download_with_xet_fallback(
                        repo,
                        fn,
                        hf_token,
                        cancel_event = event,
                        reuse_other_cache_root = True,
                        local_files_only = local_files_only,
                        gguf_header_delta = True,
                    )
                except _local_entry_not_found_error() as exc:
                    # Not fetchable: an encoder whose default precision changed may be cached as an older quant.
                    alternative = _cached_text_encoder_alternative(repo, fn, kind)
                    if alternative is not None:
                        logger.warning(
                            "sd_cpp.text_encoder_cached_quant: %s/%s is not cached and cannot be "
                            "downloaded; using the cached %s",
                            repo,
                            fn,
                            alternative,
                        )
                        path = hf_hub_download_with_xet_fallback(
                            repo,
                            alternative,
                            hf_token,
                            cancel_event = event,
                            reuse_other_cache_root = True,
                            local_files_only = True,
                            gguf_header_delta = True,
                        )
                    else:
                        # Only fires under local_files_only; hub text omits repo/file and this string is the UI toast.
                        if not local_files_only:
                            raise
                        if kind == "llm_vision" and vision_optional:
                            # Only edit reads the projector; text-to-image still loads without it.
                            logger.info(
                                "sd_cpp.llm_vision_not_cached: %s/%s, editing unavailable", repo, fn
                            )
                            return None
                        raise RuntimeError(
                            f"'{fn}' is not in the local cache for '{repo}', and this load may not "
                            f"download (it was not user-initiated). Open the model from the Images "
                            f"page to fetch it."
                        ) from exc
            with self._lock:
                if self._loading is not None:
                    # Landed: its partial no longer counts, its full size does.
                    self._loading.inflight_files.pop((repo, fn), None)
                    try:
                        self._loading.downloaded_bytes += os.path.getsize(path)
                    except OSError:
                        pass
            return path

        from core.inference.diffusion_download_pool import download_workers, run_downloads

        # Several files download together (cache lookups need no pool); results come back in asset order.
        fetched = run_downloads(
            [functools.partial(_fetch_one, repo, fn, kind) for repo, fn, kind in assets],
            cancel = cancel,
            cancelled = lambda: SdCppCancelled("load cancelled"),
            workers = 1 if local_files_only else download_workers(len(assets)),
        )
        for (repo, fn, kind), path in zip(assets, fetched):
            if path is None:
                continue
            paths[kind] = path
            if kind.endswith("_shard"):
                shard_paths[fn.rsplit("/", 1)[-1]] = path
        for kind, path in paths.items():
            _colocate_shards(path, shard_paths)
            _assert_shards_beside_index(kind, path)
        return paths

    def load_progress(self) -> dict[str, Any]:
        loading = self._loading
        if loading is not None and loading.error:
            return _progress("error", error = loading.error)
        if loading is None:
            return _progress("ready" if self._state is not None else None)
        downloaded = loading.downloaded_bytes
        try:
            downloaded += self._inflight_bytes(loading)
        except Exception:  # noqa: BLE001 -- a cache scan must not break the progress poll
            pass
        # Never backwards: a landed file's partial is gone a moment before its full size is added.
        downloaded = max(downloaded, loading.reported_bytes)
        loading.reported_bytes = downloaded
        expected = loading.expected_bytes
        if expected > 0 and downloaded >= expected * 0.999:
            return _progress("finalizing", min(downloaded, expected), expected, 1.0)
        fraction = min(downloaded / expected, 1.0) if expected > 0 else 0.0
        return _progress("downloading", downloaded, expected, fraction)

    def loading_repo_ids(self) -> tuple[str, ...]:
        """In-flight repo ids, companions and mirrors included, for the delete guard to refuse."""
        with self._lock:
            loading = self._loading
            if loading is None or loading.error is not None:
                return ()
            ids = (loading.repo_id, loading.base_repo, *loading.asset_repos)
            return _with_mirrors(ids)

    def loaded_repo_ids(self) -> tuple[str, ...]:
        """Companion repos a loaded native model reads from disk; delete guard refuses them."""
        with self._lock:
            state = self._state
            if state is None:
                return ()
            fam = state.family
            repos = [state.repo_id, state.base_repo]
            if fam.sd_cpp_vae:
                repos.append(fam.sd_cpp_vae[0])
            if getattr(fam, "sd_cpp_tokenizer", None):
                repos.append(fam.sd_cpp_tokenizer[0])
            # Matches _asset_specs (committed header dim, else repo id and GGUF filename) so the
            # delete guard protects the downloaded encoder; never re-probed, runs under _lock.
            repos.extend(
                terepo
                for terepo, _f, _k in sd_cpp_text_encoders_for(
                    fam,
                    state.repo_id,
                    state.gguf_filename,
                    inner_dim = state.flux2_inner_dim,
                )
            )
            return _with_mirrors(repos)

    def _native_binary(self, state: _SdState) -> Optional[str]:
        """The sd.cpp binary this load runs: the resident server's, else the one-shot engine's."""
        binary = getattr(state.server, "binary", None) if state.server is not None else None
        return binary or getattr(getattr(self, "_engine", None), "binary", None)

    def _native_reference_fidelity(self, state: Optional[_SdState]) -> bool:
        """Whether this load's build reads reference images with their alpha and their own size."""
        if state is None:
            return False
        binary = self._native_binary(state)
        return bool(binary) and binary_carries_marker(
            binary, _REFERENCE_FIDELITY_MARKER, unreadable = False
        )

    def _native_edit_ready(self, state: Optional[_SdState]) -> bool:
        """Unified edit needs projector and edit marker; edit-only needs each only if declared."""
        if state is None:
            return False
        fam = state.family
        marker = getattr(fam, "sd_cpp_edit_marker", None)
        if getattr(fam, "edit", False):
            if _family_reads_vision(fam) and not state.files.llm_vision:
                return False
            if not marker:
                return True
        elif not (getattr(fam, "unified_edit", False) and marker and state.files.llm_vision):
            return False
        binary = self._native_binary(state)
        if not binary:
            return False
        return binary_carries_marker(binary, marker, unreadable = False)

    def _native_reference_ready(self, state: Optional[_SdState], workflow: Optional[str]) -> bool:
        """Projector-free references (FLUX.3): sd.cpp feeds them through the VAE, so the arch gate that admitted the
        load is all a reference call needs. A reference-edit family's Edit is that same call."""
        if state is None or not getattr(state.family, "sd_cpp_reference", False):
            return False
        if workflow == "edit":
            return bool(getattr(state.family, "reference_edit", False))
        return workflow in (None, "reference")

    def _native_redraw_ready(
        self,
        state: Optional[_SdState],
        *,
        cached: bool = False,
    ) -> bool:
        if state is None or state.mode != "server" or state.server is None:
            return False
        fam = state.family
        if getattr(fam, "edit", False) or _layer_count(fam):
            return False
        if not (
            getattr(fam, "sd_cpp_init_image", False) or getattr(fam, "img2img_pipeline_class", None)
        ):
            return False
        return _server_accepts(state.server, ("init_image", "mask_image"), cached = cached)

    @holds_inference
    def _generate_impl(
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
        # Batched prompt/seed lists are rejected here: sd-cli would render them serially.
        prompts: Optional[list[str]] = None,
        seeds: Optional[list[int]] = None,
        init_image: Optional[str] = None,
        mask_image: Optional[str] = None,
        strength: Optional[float] = None,
        upscale: Optional[float] = None,
        reference_images: Optional[list[str]] = None,  # GPU/diffusers-only (FLUX.2)
        workflow: Optional[str] = None,
        reference_resolution: Optional[int] = None,
        localized_edit: Any = None,
        # LoRA (id, weight) pairs, resolved up front: prompt tags for sd-cli, structured lora for sd-server.
        loras: Optional[list[tuple[str, float]]] = None,
        # ControlNet is diffusers-only; rejected by the guard below (accepted for parity).
        controlnet: Optional[tuple[str, str, str, float, float, float]] = None,
        # load_identity() of the caller's status() read; refuse rather than run a different load (#9448)
        expected_load: Optional[LoadIdentity] = None,
        expected_load_loras: Optional[tuple] = None,
        # Interface parity only: the activation guard is diffusers-only.
        allow_oversized: bool = False,
        hires: Any = None,
        live_preview: Optional[bool] = None,
        mask_blur: Optional[int] = None,
        extending: bool = False,
    ) -> dict[str, Any]:
        import tempfile

        from PIL import Image

        from core.inference import diffusion_lora

        # Edit-only families: an input image with no workflow is an edit (re-checked under the lock below).
        loaded = self._state
        if (
            workflow is None
            and init_image is not None
            and loaded is not None
            and getattr(loaded.family, "edit", False)
        ):
            workflow = "edit"
        conditioned = workflow in ("edit", "reference")
        if conditioned:
            if init_image is None:
                raise ValueError(f"The {workflow} workflow requires a source image (init_image).")
            if reference_resolution is not None:
                # No such control natively: sd.cpp sizes every input image to the output area itself.
                raise ValueError(
                    "Reference detail is not adjustable on the native sd.cpp engine: it resizes "
                    "each input image to the output area. Leave reference_resolution unset."
                )
        redrawing = not conditioned and init_image is not None
        if not conditioned and (
            workflow is not None
            or reference_images
            or reference_resolution is not None
            or localized_edit is not None
        ):
            raise ValueError(
                "Reference images and localized edits need the edit or reference workflow on the "
                "native sd.cpp engine."
            )
        if (
            not redrawing
            and not conditioned
            and (mask_image is not None or (upscale is not None and upscale > 1))
        ):
            raise ValueError("This workflow requires a source image (init_image).")
        if prompts is not None or seeds is not None:
            raise ValueError(
                "Batched prompt/seed lists are not supported on the native sd.cpp engine "
                "(it renders serially); run on a GPU (diffusers) for batched generation, "
                "or use batch_size for a serial native batch."
            )
        # strength 0/None disables ControlNet (matches diffusers), so no-op it rather than 400
        if controlnet is not None and controlnet[3] in (None, 0, 0.0):
            controlnet = None
        if controlnet is not None:
            raise ValueError(
                "ControlNet is not yet supported on the native sd.cpp engine; run on a GPU "
                "(diffusers) for ControlNet conditioning."
            )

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
                # A resident server can exit while idle: drop stale state so clients reload instead.
                server_gone = (
                    state.mode == "server"
                    and state.server is not None
                    and not state.server.is_alive()
                )
                if server_gone and not self._ended_for_job(state):
                    self._state = None
                    self._retire_replicas_locked()
                    raise RuntimeError(DIFFUSION_NOT_LOADED_MSG)
                # Same window as the diffusers engine: a replacement can commit while this waits (#9448)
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
                # Publish step 0 before slow setup so a reload probe does not read idle.
                self._gen = _batch_gen((int(steps),), batch_size)
            try:
                redraw: Optional[_NativeRedraw] = None
                if server_gone:
                    state = self._restart_after_stop(state, cancel)
                ref_pngs: list[bytes] = []
                edit_only = bool(getattr(state.family, "edit", False))
                if edit_only and not conditioned:
                    raise ValueError(
                        f"{state.family.name} is an image-editing model: provide an input image."
                    )
                if edit_only and workflow == "reference":
                    raise ValueError(
                        f"The reference workflow is not supported for the '{state.family.name}' "
                        "model family."
                    )
                if conditioned or reference_images:
                    variant_refusal = native_variant_reference_refusal(state)
                    if variant_refusal:
                        raise ValueError(variant_refusal)
                from core.inference.diffusion_conditioning import edit_takes_extra_images

                # Qwen-Image-Edit reads refs as 'Picture N'; multi-image edit runs natively.
                if (
                    reference_images
                    and not getattr(state.family, "reference", False)
                    and not edit_takes_extra_images(state.family)
                ):
                    raise ValueError(
                        f"Reference images are not supported for the '{state.family.name}' "
                        "model family."
                    )
                if conditioned:
                    from core.inference.diffusion_conditioning import check_conditioned_fields

                    check_conditioned_fields(
                        workflow,
                        state.family,
                        mask_image = mask_image,
                        strength = strength,
                        upscale = upscale,
                        controlnet = controlnet,
                        localized_edit = localized_edit,
                    )
                    if not (
                        self._native_edit_ready(state)
                        or self._native_reference_ready(state, workflow)
                    ):
                        raise ValueError(
                            f"Image editing is not available for '{state.family.name}' on the native "
                            "sd.cpp engine with this build and its assets."
                        )
                    width, height, ref_pngs = _native_condition_images(
                        state.family,
                        init_image,
                        reference_images,
                        localized_edit,
                        width,
                        height,
                        full_fidelity = self._native_reference_fidelity(state),
                        pad_to_output = state.mode == "server" and state.server is not None,
                        source_sized = edit_only,
                    )
                elif redrawing:
                    if not self._native_redraw_ready(state):
                        raise ValueError(
                            f"Transform, Inpaint, Extend and Upscale are not available for "
                            f"'{state.family.name}' on the native sd.cpp engine."
                        )
                    redraw = _native_redraw(
                        state.family,
                        init_image,
                        mask_image,
                        strength,
                        upscale,
                        mask_blur,
                        width,
                        height,
                    )
                    if extending and redraw.mask is not None and mask_blur is None:
                        redraw = replace(redraw, mask_blur = _extend_blur(redraw.mask))
                    width, height = redraw.size
                    # sd.cpp samples only this share of the steps and counts those.
                    sampled = min(int(int(steps) * redraw.strength), int(steps) - 1) + 1
                    self._gen = _batch_gen((sampled,), batch_size)
                elif width is None or height is None:
                    raise ValueError("width and height are required for this workflow.")
                else:
                    from core.inference.diffusion_conditioning import check_output_size
                    check_output_size(state.family, int(width), int(height))
                hires_plan = None
                if hires is not None:
                    from core.inference import diffusion_hires

                    if conditioned or redrawing:
                        raise ValueError("Hires fix runs on text to image only.")
                    hires_plan = diffusion_hires.plan_sd_cpp(
                        state.family,
                        hires,
                        mode = state.mode,
                        binary = getattr(state.server, "binary", None),
                        width = int(width),
                        height = int(height),
                        steps = int(steps),
                    )
                    # sd.cpp samples the base and Hires schedules separately, each reporting its own denominator.
                    self._gen = _batch_gen((int(steps), int(hires_plan.refine_steps)), batch_size)
                if seed is None:
                    seed = int.from_bytes(os.urandom(6), "big") & ((1 << 53) - 1)
                else:
                    seed = int(seed)
                cfg_scale, flux_guidance = _map_guidance(state.family, guidance)
                if cfg_scale <= 1.0:
                    negative_prompt = None
                # Resolve selected LoRAs up front (a bad id gives a clear 400). Drop weight-0 rows BEFORE the support
                # gate so an only-disabled request stays a no-op.
                lora_resolved: list = []
                active_loras = [(i, w) for (i, w) in (loras or []) if w != 0]
                if active_loras:
                    if not diffusion_lora.supports_lora(
                        engine = "sd_cpp",
                        family = state.family.name,
                        model_kind = "gguf",
                        transformer_quant = None,
                    ):
                        raise diffusion_lora.LoraSelectionError(
                            f"LoRA is not supported for {state.family.name} on the native "
                            "sd.cpp engine."
                        )
                    lora_resolved = diffusion_lora.resolve_specs(
                        active_loras,
                        family = state.family.name,
                        hf_token = state.hf_token,
                        cancel_event = cancel,
                    )

                def result_for(images: list, seeds: list[int]) -> dict[str, Any]:
                    blurred = redraw is not None and redraw.mask is not None and mask_blur
                    return {
                        **({"mask_blur": int(mask_blur)} if blurred else {}),
                        "images": list(images),
                        "seed": int(seed),
                        "seeds": list(seeds),
                        "negative_prompt": negative_prompt or None,
                        "repo_id": state.display_repo_id or state.repo_id,
                        # The repo id does not say which GGUF quant ran.
                        "model_kind": "gguf",
                        "gguf_filename": state.gguf_filename,
                        # Offload is real (sd-cli flags), so record it; omitting it persisted null for every native image.
                        "transformer_quant": None,
                        "text_encoder_quant": None,
                        "memory_mode": None,
                        # Policy flags only: a --backend pin is a card choice, not offload.
                        "offload_policy": (
                            "active"
                            if without_device_backend_flags(state.offload_flags)
                            else "none"
                        ),
                        "speed_mode": state.native_speed,
                        "cpu_offload": bool(without_device_backend_flags(state.offload_flags)),
                        "workflow": (
                            workflow if conditioned else redraw.workflow if redraw else "txt2img"
                        ),
                        "reference_resolution": None,
                        "localized_edit": getattr(localized_edit, "mode", None)
                        if conditioned
                        else None,
                    }

                text = _qwen_nfc_prompt(state, prompt)
                negative = _qwen_nfc_prompt(state, negative_prompt)
                layers = _layer_count(state.family) or None
                finished = finished_images.current()
                # Per-request input encoding keeps those batches whole; LoRAs stay loaded; sd-cli runs per image anyway.
                if layers or (
                    state.mode == "server"
                    and (
                        hires_plan is not None
                        or ref_pngs
                        or redraw is not None
                        or not _batch_one_by_one(state)
                    )
                ):
                    finished = None

                def hand_over(images: list, seeds: list[int]) -> None:
                    finished.offer(images, lambda: result_for(images, seeds))

                try:
                    if state.mode == "server" and state.server is not None:
                        images, seeds = self._generate_server(
                            state,
                            prompt = text,
                            negative_prompt = negative,
                            width = width,
                            height = height,
                            steps = steps,
                            seed = seed,
                            batch_size = batch_size,
                            cfg_scale = cfg_scale,
                            flux_guidance = flux_guidance,
                            lora_resolved = lora_resolved,
                            cancel = cancel,
                            ref_pngs = ref_pngs,
                            layers = layers,
                            hires_plan = hires_plan,
                            live_preview = live_preview,
                            redraw = redraw,
                            on_images = hand_over if finished is not None else None,
                        )
                    else:
                        images, seeds = self._generate_oneshot(
                            state,
                            prompt = text,
                            negative_prompt = negative,
                            width = width,
                            height = height,
                            steps = steps,
                            seed = seed,
                            batch_size = batch_size,
                            cfg_scale = cfg_scale,
                            flux_guidance = flux_guidance,
                            lora_resolved = lora_resolved,
                            cancel = cancel,
                            ref_pngs = ref_pngs,
                            layers = layers,
                            on_images = hand_over if finished is not None else None,
                        )
                except RuntimeError as exc:
                    # The mid-render hipBLAS death the video path records too; not a cancellation.
                    if not cancel.is_set() and DIFFUSION_CANCELLED_MSG not in str(exc):
                        # The binary that ran it: on the server path `self._engine` is None.
                        _failed_binary = getattr(
                            getattr(state, "server", None), "binary", None
                        ) or getattr(getattr(self, "_engine", None), "binary", None)
                        note_accelerator_failure_from_output(
                            _failed_binary,
                            str(exc),
                            source = "diffusion",
                            card = getattr(state, "selected_card", None),
                        )
                    raise
                # Under _lock like cancel_generate so check and cancel cannot interleave.
                with self._lock:
                    if cancel.is_set():
                        raise RuntimeError(DIFFUSION_CANCELLED_MSG)
                    if self._active_generate_cancel is cancel:
                        self._active_generate_cancel = None
                        self._active_generate_account = None
                result = result_for(images, seeds)
                if hires_plan is not None:
                    result["hires"] = diffusion_hires.result_block(hires_plan)
                logger.info(
                    "diffusion.generated: %s",
                    format_generation_for_log(
                        result,
                        engine = "sd_cpp",
                        steps = steps,
                        strength = strength,
                        loras = active_loras,
                    ),
                )
                return result
            except SdCppCancelled as exc:
                raise RuntimeError(DIFFUSION_CANCELLED_MSG) from exc
            finally:
                self._gen = None
                with self._lock:
                    if self._active_generate_cancel is cancel:
                        self._active_generate_cancel = None
                        self._active_generate_account = None

    # Only __wrapped__: inspect.signature (the routes' keyword probes) then reads _generate_impl's parameters.
    @functools.wraps(_generate_impl, assigned = ())
    def generate(self, **kwargs: Any) -> dict[str, Any]:
        """Today's render on the primary server, unless this load has card replicas: then the FIFO line in front of
        every server, which still sends a request straight to an idle primary."""
        pool = getattr(self, "_replicas", None)
        if pool is None or pool.closed:
            return self._generate_impl(**kwargs)
        return self._generate_on_replicas(pool, kwargs)

    @holds_inference
    def _generate_on_replicas(self, pool: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
        # Held while queued too, as a render waiting on _generate_lock is on the one-server path.
        return pool.run_batch(kwargs)

    def _start_replica(self, pool: Any, lane: Any, mmap: bool) -> "_SdCppReplicaLane":
        """Start one more sd-server for ``pool``'s load, masked to ``lane``'s card, and the lane backend driving it."""
        state = pool.state
        binary = state.server.binary
        server = SdCppServer(binary)
        if not pool.publish_server(lane, server):
            raise SdCppCancelled("the load was unloaded before the replica started")
        env = dict(state.child_env)
        env["CUDA_VISIBLE_DEVICES"] = sd_cpp_replicas.cuda_mask_entry(lane.ordinal)
        server.start(
            state.files,
            vae_format = state.vae_format,
            # No --backend pin: inside the mask the card is the child's only device (the one-card argv).
            offload = list(without_device_backend_flags(state.offload_flags)),
            native_speed = state.native_speed,
            threads = state.threads,
            env = env,
            extra_args = ["--mmap"] if mmap and "--mmap" not in state.offload_flags else None,
            **_family_start_kwargs(state.family),
        )
        lane_state = replace(
            state,
            server = server,
            selected_card = selected_card_identity(lane.ordinal),
            physical_gpu_id = _split_physical_gpu_id(lane.ordinal),
            multi_gpu = None,
            split_physical_gpu_id = None,
            child_env = tuple(sorted(env.items())),
        )
        return _SdCppReplicaLane(lane_state)

    def _generate_server(
        self,
        state: _SdState,
        *,
        prompt: str,
        negative_prompt: Optional[str],
        width: int,
        height: int,
        steps: int,
        seed: int,
        batch_size: int,
        cfg_scale: Optional[float],
        flux_guidance: Optional[float],
        lora_resolved: list,
        cancel: threading.Event,
        ref_pngs: Optional[list[bytes]] = None,
        layers: Optional[int] = None,
        hires_plan: Any = None,
        live_preview: Optional[bool] = None,
        redraw: Optional[_NativeRedraw] = None,
        on_images: Optional[Callable[[list, list[int]], None]] = None,
    ) -> tuple[list, list[int]]:
        """Chunked at base+offset so per-image seeds reproduce; LoRA goes in the structured lora field, since the sdcpp API ignores lora tags in the prompt.
        ``on_images`` gets every finished image so far while more are left; the batch then goes out one image per request."""
        import io
        import os
        import shutil

        from PIL import Image

        from core.inference import diffusion_lora, sd_cpp_torch_vae

        assert state.server is not None
        total = max(1, int(batch_size))
        # CPU-only FLUX.2 renders: the server returns the final latent and torch decodes it (sd_cpp_torch_vae).
        out_w, out_h = hires_plan.target if hires_plan is not None else (int(width), int(height))
        torch_vae = {
            "on": sd_cpp_torch_vae.applies(state, layers = layers)
            and sd_cpp_torch_vae.fits_host_ram(out_w, out_h)
        }

        from core.inference.diffusion_preview import preview_wanted

        show_preview = (
            preview_wanted(live_preview) and not layers and _server_previews(state.server)
        )
        preview_kwargs = {"on_preview": self._on_preview} if show_preview else {}

        def _torch_decoder_ready() -> bool:
            # Load the decoder before asking for a latent: a bad file then costs no re-render.
            try:
                sd_cpp_torch_vae.prepare(state.files.vae)
                return True
            except Exception as exc:  # noqa: BLE001 -- sd.cpp's own decode is the fallback
                torch_vae["on"] = False
                sd_cpp_torch_vae.note_fallback(f"{type(exc).__name__}: {exc}")
                return False

        def _render(server: Any, payload: dict, timeout: float) -> list:
            """One chunk's PIL images, from torch's decode of the server's latents when that applies."""
            accepts = getattr(server, "img_gen_accepts", None)
            if (
                torch_vae["on"]
                and callable(accepts)
                and accepts((sd_cpp_torch_vae.SERVER_FEATURE,))
                and _torch_decoder_ready()
            ):
                latents = None
                try:
                    latents = server.img_gen_latents(
                        payload,
                        on_step = self._on_log,
                        cancel_event = cancel,
                        total_timeout = timeout,
                        **preview_kwargs,
                    )
                    return sd_cpp_torch_vae.decode(
                        latents, state.files.vae, threads = state.threads, cancel_event = cancel
                    )
                except SdCppCancelled:
                    raise
                except Exception as exc:  # noqa: BLE001 -- sd.cpp's own decode is the fallback
                    # A failed, timed-out or dead render re-raises; only latents this client cannot use fall back.
                    if latents is None and not isinstance(exc, SdCppLatentFormatError):
                        raise
                    torch_vae["on"] = False
                    sd_cpp_torch_vae.note_fallback(f"{type(exc).__name__}: {exc}")
                    if cancel.is_set():
                        raise SdCppCancelled("sd-server generation was cancelled.") from exc
                    timeout = max(deadline - time.monotonic(), 1.0)
            blobs = server.img_gen(
                payload,
                on_step = self._on_log,
                cancel_event = cancel,
                total_timeout = timeout,
                **preview_kwargs,
            )
            return [Image.open(io.BytesIO(b)) for b in blobs]

        # sd.cpp's image seed is signed int64; mask base and derived seeds to that range.
        base_seed = int(seed) & ((1 << 63) - 1)
        images: list = []
        seeds: list[int] = []
        redraw_fields = redraw.request_fields() if redraw is not None else {}

        # Stage LoRAs in a per-request subdir of lora-model-dir to stop leaks; removed after.
        lora_payload: Optional[list[dict]] = None
        lora_stages: list[Path] = []

        def _stage_loras(server: Any) -> Optional[list[dict]]:
            """The ``lora`` block, with the adapters staged into THIS server's lora-model-dir."""
            copies = getattr(server, "lora_copies", None)
            if not lora_resolved or not server.lora_dir:
                if copies is not None:
                    copies.begin(())
                return None
            stage = Path(server.lora_dir) / f"gen_{os.urandom(6).hex()}"
            lora_stages.append(stage)
            materialized = diffusion_lora.materialize_native_dir(
                lora_resolved,
                stage,
                real_files = True,
                family = getattr(state.family, "name", None),
                kept = copies,
            )
            return [
                {"path": f"{stage.name}/{Path(m.path).name}", "multiplier": float(m.weight)}
                for m in materialized
            ]

        # One deadline for all chunks (server caps images per job); each gets what is left.
        deadline = time.monotonic() + NATIVE_GENERATION_TIMEOUT_S
        # One same-build respawn per request; a second loss moves this load to CPU where the rung applies. Persists nothing.
        device_respawned = False
        device_losses = 0
        vram_restarted = False
        hires_payload: Optional[dict] = None
        hires_staged: list[Path] = []

        def _stage_hires(server: Any) -> Optional[dict]:
            """The ``hires`` block, with a model upscaler staged into THIS server's upscaler dir."""
            if hires_plan is None:
                return None
            from core.inference import diffusion_hires, diffusion_upscalers

            upscaler_id = hires_plan.params.upscaler
            staged_name = None
            if diffusion_upscalers.is_model_upscaler(upscaler_id):
                if not server.lora_dir:
                    raise ValueError(
                        "The native server has no upscaler directory for a model upscaler."
                    )
                staged_name, staged = diffusion_hires.stage_sd_cpp_upscaler(
                    upscaler_id, server.lora_dir, cancel = cancel
                )
                hires_staged.append(staged)
            return diffusion_hires.sd_cpp_payload(
                hires_plan.params,
                int(steps),
                hires_plan.target,
                diffusion_hires.sd_cpp_upscaler_name(upscaler_id, staged_name),
                request_steps = hires_plan.request_steps,
            )

        try:
            lora_payload = _stage_loras(state.server)
            hires_payload = _stage_hires(state.server)
            offset = 0
            while offset < total:
                if cancel.is_set():
                    raise SdCppCancelled("sd-server generation was cancelled.")
                # Asked again per image: a decode may drop the model, a restart may offload it. The rest is then one request.
                single = on_images is not None and _batch_one_by_one(state)
                count = min(1 if single else _MAX_SERVER_BATCH, total - offset)
                chunk_seed = (base_seed + offset) & ((1 << 63) - 1)
                payload = build_img_gen_request(
                    prompt = prompt,
                    negative_prompt = negative_prompt or None,
                    width = int(width),
                    height = int(height),
                    steps = int(steps),
                    seed = chunk_seed,
                    batch_count = count,
                    sample_method = state.sampling_method,
                    scheduler = _request_scheduler(state),
                    flow_shift = _request_flow_shift(state, int(width), int(height)),
                    custom_sigmas = (
                        sd_cpp_sample_sigmas(state.sample_sigmas, int(steps))
                        if state.sample_sigmas
                        else None
                    ),
                    cfg_scale = cfg_scale,
                    distilled_guidance = flux_guidance,
                    lora = lora_payload,
                    ref_images = [
                        "data:image/png;base64," + base64.b64encode(b).decode("ascii")
                        for b in ref_pngs or []
                    ],
                    qwen_image_layers = layers,
                    hires = hires_payload,
                    extra_sample_args = _request_extra_sample_args(state),
                    ref_image_args = _request_ref_image_args(state, bool(ref_pngs)),
                    vae_tile = _vae_tile(state, state.server, out_w, out_h, bool(ref_pngs)),
                    preview = SERVER_PREVIEW_MODE if show_preview else None,
                    **redraw_fields,
                )
                if "vae_tiling_params" in payload and self._cpu_backend_forced:
                    del payload["vae_tiling_params"]
                try:
                    rendered = _render(state.server, payload, max(deadline - time.monotonic(), 1.0))
                except RuntimeError as first_exc:
                    # A ggml unsupported-op abort killed the server: this graph cannot run on the GPU backend at all,
                    # so restart the model on the CPU backend once and retry this chunk. A lost Vulkan device needs a
                    # fresh device: respawn the same build once. A VRAM refusal restarts once under a smaller
                    # budget. Any other death propagates.
                    exc = first_exc
                    while True:
                        moved_to_cpu = False
                        vram_budget: Optional[str] = None
                        server = self._restart_server_on_cpu_backend(state, str(exc), cancel)
                        if server is None and output_shows_vulkan_device_lost(str(exc)):
                            device_losses += 1
                            if device_losses >= 2:
                                server = self._restart_server_on_cpu_backend(
                                    state, str(exc), cancel, after_device_loss = True
                                )
                                if server is None:
                                    raise RuntimeError(
                                        f"{exc} {_REPEATED_DEVICE_LOSS_HINT}"
                                    ) from exc
                                moved_to_cpu = True
                            elif not device_respawned:
                                server = self._respawn_server_after_device_loss(
                                    state, str(exc), cancel
                                )
                                device_respawned = server is not None
                        if server is None and not vram_restarted:
                            server, vram_budget = self._restart_server_with_vram_headroom(
                                state, str(exc), cancel
                            )
                            vram_restarted = server is not None
                        if server is None:
                            raise exc
                        old_server = state.server
                        state = replace(state, server = server)
                        if vram_budget is not None:
                            state = replace(state, vram_budget = vram_budget)
                        if moved_to_cpu:
                            # Placement follows the server: the flags the CPU server got, no Vulkan pin.
                            state = replace(
                                state,
                                device = "cpu",
                                offload_flags = tuple(
                                    without_device_backend_flags(state.offload_flags)
                                ),
                                physical_gpu_id = None,
                                multi_gpu = None,
                                split_physical_gpu_id = None,
                            )
                        if self._cpu_backend_forced:
                            payload.pop("vae_tiling_params", None)
                        self._hand_over_replacement(state, server, old_server)
                        # The old server's stop removed its scratch dir, and the staged adapters with it.
                        if lora_payload is not None:
                            lora_payload = _stage_loras(server)
                            if lora_payload is None:
                                raise RuntimeError(
                                    "The replacement native server has no LoRA directory for the selected LoRAs."
                                )
                            payload["lora"] = list(lora_payload)
                        if hires_plan is not None:
                            # The replacement has its own scratch dir: stage the upscaler there again.
                            hires_payload = _stage_hires(server)
                            payload["hires"] = dict(hires_payload)
                        try:
                            rendered = _render(
                                server, payload, max(deadline - time.monotonic(), 1.0)
                            )
                            break
                        except RuntimeError as retry_exc:
                            exc = retry_exc
                device_losses = 0
                # All-or-nothing per chunk; a layered generation decodes layers + 1 images.
                expected = count * ((layers + 1) if layers else 1)
                if not cancel.is_set() and len(rendered) != expected:
                    raise RuntimeError(
                        f"sd-server returned {len(rendered)} of {expected} requested images in the batch."
                    )
                kept = _keep_layers(rendered, layers or 0)
                if redraw is not None:
                    kept = [redraw.finish(im) for im in kept]
                images.extend(_native_output_image(state.family, im) for im in kept)
                # sd.cpp advances the seed per generation; every layer of one carries that seed.
                per = len(kept) // count if count else 1
                seeds.extend(
                    (chunk_seed + i // max(1, per)) & ((1 << 63) - 1) for i in range(len(kept))
                )
                offset += count
                if on_images is not None and offset < total:
                    on_images(images, seeds)
        finally:
            for stage in lora_stages:
                shutil.rmtree(stage, ignore_errors = True)
            for staged in hires_staged:
                try:
                    staged.unlink()
                except OSError:
                    pass
        return images, seeds

    def _begin_replacement(self, state: _SdState) -> bool:
        """Mark ``state.server`` as being replaced, under ``_lock``, before the caller stops it, so status() reports
        the load as still loaded instead of reaping it. False when an unload already took the state: no restart."""
        with self._lock:
            if self._state is None or self._state.server is not state.server:
                return False
            self._replacing_server = state.server
            return True

    def _end_replacement(self, old_server: Any) -> None:
        with self._lock:
            if self._replacing_server is old_server:
                self._replacing_server = None

    def _hand_over_replacement(
        self,
        state: _SdState,
        server: SdCppServer,
        old_server: Any,
        *,
        same_placement: bool = False,
    ) -> None:
        """Publish a restarted sd-server into ``_state`` in the same locked step that drops it from
        ``_pending_server``, so an unload always sees it in one of the two. Only while ``_state`` still holds the
        server being replaced: when an unload cleared it or a superseding load replaced it, stop the replacement
        and cancel instead of generating on an untracked process or overwriting the newer load."""
        with self._lock:
            if self._pending_server is server:
                self._pending_server = None
            if self._replacing_server is old_server:
                self._replacing_server = None
            published = self._state is not None and self._state.server is old_server
            if published:
                self._state = state
                # The primary restarted (another backend, a VRAM budget, a lost device): replicas started from the
                # old placement would repeat its failure, so they go. After a Stop nothing failed: they stay.
                if not same_placement:
                    self._retire_replicas_locked()
            else:
                self._reserve_stop()
        if not published:
            self._stop_reserved(server)
            raise SdCppCancelled("sd-server generation was cancelled.")

    def _start_replacement(
        self, state: _SdState, server: SdCppServer, cancel: threading.Event, **start_kwargs: Any
    ) -> Optional[SdCppServer]:
        """Start a published-as-pending replacement sd-server for this generation; None when it fails.

        The start blocks for the model load (up to its startup timeout) while the caller holds
        ``_generate_lock``. ``cancel_generate()`` and a superseding load only set ``cancel``, so a watcher stops
        the pending server when that happens: the readiness wait bails at once and the generation raises
        ``SdCppCancelled`` instead of loading a replacement nobody wants."""
        done = threading.Event()

        def _watch() -> None:
            while not done.is_set():
                if cancel.wait(0.25):
                    server.stop()
                    return

        watcher = threading.Thread(target = _watch, name = "sd-server-replacement-cancel", daemon = True)
        watcher.start()
        failed = False
        try:
            server.start(state.files, **start_kwargs, **_family_start_kwargs(state.family))
            _server_previews(server)
        except Exception:  # noqa: BLE001 -- the original server error is the more useful one
            failed = True
        finally:
            done.set()
            watcher.join()
        if failed or cancel.is_set():
            with self._lock:
                if self._pending_server is server:
                    self._pending_server = None
            server.stop()
            self._end_replacement(state.server)
            if cancel.is_set():
                raise SdCppCancelled("sd-server generation was cancelled.")
            return None
        # Still pending on success: _hand_over_replacement publishes it, so an unload never misses it.
        return server

    def _respawn_server_after_device_loss(
        self, state: _SdState, error_text: str, cancel: threading.Event
    ) -> Optional[SdCppServer]:
        """Restart this checkpoint's sd-server on the same build after a lost Vulkan device; None if that
        does not apply. The Vulkan spec makes VK_ERROR_DEVICE_LOST recoverable only by creating a new device,
        which the running server never does, so every later job on it would fail. No build strike: a lost
        device (a TDR or a scheduler reset) says nothing about whether this build runs here."""
        if not output_shows_vulkan_device_lost(error_text):
            return None
        if state.server is None or cancel.is_set():
            return None
        if not self._begin_replacement(state):
            return None
        logger.warning(
            "sd-server lost its Vulkan device; restarting it on the same build. Details: %s",
            error_text[:300],
        )
        state.server.stop()
        server = SdCppServer(state.server.binary)
        with self._lock:
            self._pending_server = server
        return self._start_replacement(
            state,
            server,
            cancel,
            vae_format = state.vae_format,
            offload = state.offload_flags,
            native_speed = state.native_speed,
            threads = state.threads,
            env = state.spawn_env(),
            extra_args = state.vram_budget_args(),
        )

    def _ended_for_job(self, state: _SdState) -> bool:
        """Studio ended this load's sd-server to stop a render: the load stays and the next request restarts it."""
        return getattr(state.server, "ended_for_job", False) is True

    def _restart_after_stop(self, state: _SdState, cancel: threading.Event) -> _SdState:
        """Start this load's sd-server again as it last ran. A failed start drops the load, as a dead server does."""
        if self._begin_replacement(state):
            logger.info("sd-server was ended to stop a render; starting it again")
            old_server = state.server
            server = SdCppServer(old_server.binary)
            with self._lock:
                self._pending_server = server
            extra_args = state.vram_budget_args()
            if self._cpu_backend_forced:
                offload = _cpu_backend_offload(
                    state.offload_flags,
                    state.files,
                    old_server.binary,
                    getattr(state.family, "name", None),
                )
                extra_args = list(CPU_BACKEND_FLAGS)
            else:
                # Free RAM may have changed since the load.
                offload = _with_mmap_when_ram_short(
                    state.offload_flags, state.files, old_server.binary, state.device, cancel
                )
                state = replace(state, offload_flags = offload)
            started = self._start_replacement(
                state,
                server,
                cancel,
                vae_format = state.vae_format,
                offload = offload,
                native_speed = state.native_speed,
                threads = state.threads,
                env = state.spawn_env(),
                extra_args = extra_args,
            )
            if started is not None:
                state = replace(state, server = started)
                self._hand_over_replacement(state, started, old_server, same_placement = True)
                return state
            logger.warning("sd-server could not start again; clearing loaded state")
        with self._lock:
            if self._state is not None and self._state.server is state.server:
                self._state = None
                self._retire_replicas_locked()
        raise RuntimeError(DIFFUSION_NOT_LOADED_MSG)

    def _restart_server_with_vram_headroom(
        self, state: _SdState, error_text: str, cancel: threading.Event
    ) -> tuple[Optional[SdCppServer], Optional[str]]:
        """Restarts sd-server with --max-vram after a VRAM refusal and returns (server, budget) or
        (None, None); reuses the first budget since a contended restart plans too little."""
        if not sd_cpp_args_mod.is_vram_refusal_text(error_text):
            return None, None
        if state.device == "cpu" or self._cpu_backend_forced:
            return None, None
        if state.server is None or cancel.is_set():
            return None, None
        binary = state.server.binary
        # A two-card split already carries per-device budgets, and an older build rejects the flag.
        if "--max-vram" in state.offload_flags or "--max-vram" not in sd_cpp_graph_cut_options(
            binary
        ):
            return None, None
        planned = dict(getattr(state.server, "planned_free_vram_mib", None) or {})
        budget = state.vram_budget or sd_cpp_args_mod.image_vram_retry_budget(
            planned, _backend_devices(state.offload_flags)
        )
        if budget is None or ("=" in budget and not _layer_split_supported(binary)):
            return None, None
        if not self._begin_replacement(state):
            return None, None
        logger.warning(
            "sd-server refused the render for VRAM; restarting it with --max-vram %s (half the free VRAM this "
            "load first planned with; the refusing server planned with, in MiB: %s) and retrying once. "
            "Details: %s",
            budget,
            planned,
            error_text[:300],
        )
        state.server.stop()
        server = SdCppServer(binary)
        with self._lock:
            self._pending_server = server
        started = self._start_replacement(
            state,
            server,
            cancel,
            vae_format = state.vae_format,
            offload = state.offload_flags,
            native_speed = state.native_speed,
            threads = state.threads,
            env = state.spawn_env(),
            extra_args = ["--max-vram", budget],
        )
        return started, (budget if started is not None else None)

    def _restart_server_on_cpu_backend(
        self,
        state: _SdState,
        error_text: str,
        cancel: threading.Event,
        *,
        after_device_loss: bool = False,
    ) -> Optional[SdCppServer]:
        """Relaunch this checkpoint's sd-server with ``--backend cpu``; None if that does not apply.

        ggml's Metal backend checks every node against ``ggml_metal_device_supports_op`` and calls
        ``GGML_ABORT`` when one is not implemented for that device, because a single-backend graph
        has nowhere else to put the node -- there is no per-op CPU fallback. The whole sd-server
        dies with SIGABRT mid-generation, so the user sees "the native image renderer stopped
        unexpectedly" with no way forward. Observed on macos-14 arm64 with FLUX.2-klein-4B Q2_K: the
        encoder is already pinned to CPU and the abort then moves into the denoise loop
        (`unsupported op 'MUL_MAT' -> ggml_abort` under `sample_k_diffusion`).

        ``--backend cpu`` is the only flag that changes which backend EXECUTES the graph
        (``--offload-to-cpu`` moves parameters, not compute), so the restart runs the same
        checkpoint slower rather than not at all. Done once per load: the second abort, or any other
        cause of death, is surfaced to the caller.

        ``after_device_loss``: the respawned server lost its Vulkan device too (a host whose driver resets the
        card on every render). Only on the CPU-torch Vulkan route, the one route with a CPU rung, and never for a
        GPU the user picked. For this load only and nothing is persisted: the next load tries Vulkan again.
        """
        if after_device_loss:
            if not _device_loss_cpu_fallback_applies(state):
                return None
        elif not is_ggml_unsupported_op_abort(error_text):
            return None
        if self._cpu_backend_forced or state.device == "cpu":
            return None  # already on CPU: the abort is not a backend-placement problem
        if state.server is None or cancel.is_set():
            return None
        server_binary = find_sd_server_binary()
        if not server_binary:
            return None
        # First Mac rung: move only the text encoder to the CPU (latched); a repeat abort goes to the CPU backend.
        te_rung = (
            not after_device_loss
            and "--clip-on-cpu" not in state.offload_flags
            and sd_cpp_args_mod.latch_metal_te_on_cpu()
        )
        if not self._begin_replacement(state):
            return None
        if te_rung:
            logger.warning(
                "sd-server aborted on an op Metal cannot run; restarting it with the text encoder on the CPU "
                "(the denoiser and VAE stay on Metal). Details: %s",
                error_text[:300],
            )
            state.server.stop()
            server = SdCppServer(server_binary)
            with self._lock:
                self._pending_server = server
            return self._start_replacement(
                state,
                server,
                cancel,
                vae_format = state.vae_format,
                offload = list(state.offload_flags),
                native_speed = state.native_speed,
                threads = state.threads,
                env = state.spawn_env(),
                extra_args = state.vram_budget_args(),
            )
        if after_device_loss:
            logger.warning(
                "sd-server lost its Vulkan device again after a restart; this model now renders on the CPU "
                "backend (slower) until it is loaded again, which tries Vulkan first. Details: %s",
                error_text[:300],
            )
        else:
            logger.warning(
                "sd-server aborted on an op the '%s' backend cannot run; restarting on the CPU "
                "backend (slower, but it completes). Details: %s",
                state.device,
                error_text[:300],
            )
        self._cpu_backend_forced = True
        state.server.stop()
        server = SdCppServer(server_binary)
        with self._lock:
            self._pending_server = server
        return self._start_replacement(
            state,
            server,
            cancel,
            vae_format = state.vae_format,
            # WITHOUT the device pin. sd.cpp joins repeated --backend values into one spec instead of replacing,
            # and an explicit diffusion=CUDA0 outranks the bare `cpu` default, so leaving the pin on would restart
            # the server onto the very backend that just aborted.
            offload = _cpu_backend_offload(
                state.offload_flags,
                state.files,
                server_binary,
                getattr(state.family, "name", None),
            ),
            native_speed = state.native_speed,
            threads = state.threads,
            env = state.spawn_env(),
            extra_args = list(CPU_BACKEND_FLAGS),
        )

    def _generate_oneshot(
        self,
        state: _SdState,
        *,
        prompt: str,
        negative_prompt: Optional[str],
        width: int,
        height: int,
        steps: int,
        seed: int,
        batch_size: int,
        cfg_scale: Optional[float],
        flux_guidance: Optional[float],
        lora_resolved: list,
        cancel: threading.Event,
        ref_pngs: Optional[list[bytes]] = None,
        layers: Optional[int] = None,
        on_images: Optional[Callable[[list, list[int]], None]] = None,
    ) -> tuple[list, list[int]]:
        """One-shot sd-cli LoRA uses --lora-model-dir plus <lora:ALIAS:w> prompt tags that sd-cli
        parses out."""
        import tempfile

        from PIL import Image

        from core.inference import diffusion_lora

        engine = self._resolve_engine()
        extra_args: list[str] = []
        if state.vae_format:
            extra_args += ["--vae-format", state.vae_format]
        flow_shift = _request_flow_shift(state, int(width), int(height))
        if flow_shift is not None:
            extra_args += ["--flow-shift", repr(float(flow_shift))]
        if state.sample_sigmas:
            sigmas = sd_cpp_sample_sigmas(state.sample_sigmas, int(steps))
            extra_args += ["--sigmas", ",".join(repr(float(x)) for x in sigmas)]
        extra_sample_args = _request_extra_sample_args(state)
        if extra_sample_args:
            extra_args += ["--extra-sample-args", extra_sample_args]
        ref_image_args = _request_ref_image_args(state, bool(ref_pngs))
        if ref_image_args:
            extra_args += ["--ref-image-args", ref_image_args]

        images = []
        seeds: list[int] = []
        with tempfile.TemporaryDirectory(prefix = "sdcpp_gen_") as tmpdir:
            # Materialize LoRAs into a scan dir and inject <lora:ALIAS:w> tags (deduped).
            eff_prompt = prompt
            lora_dir: Optional[str] = None
            if lora_resolved:
                materialized = diffusion_lora.materialize_native_dir(
                    lora_resolved,
                    Path(tmpdir) / "loras",
                    family = getattr(state.family, "name", None),
                    kept = state.lora_copies,
                )
                eff_prompt = diffusion_lora.inject_prompt_tags(prompt, materialized)
                lora_dir = str(Path(tmpdir) / "loras")
            else:
                state.lora_copies.begin(())
            # Inside the run's temporary directory, so every exit path removes them.
            ref_paths: list[str] = []
            for i, blob in enumerate(ref_pngs or []):
                ref_path = Path(tmpdir) / f"ref_{i + 1:02d}.png"
                ref_path.write_bytes(blob)
                ref_paths.append(str(ref_path))
            for index in range(max(1, int(batch_size))):
                if cancel.is_set():
                    raise RuntimeError(DIFFUSION_CANCELLED_MSG)
                # Mask to int64; 53 bits would collide large explicit seeds.
                seed_i = (seed + index) & ((1 << 63) - 1)
                out_path = str(Path(tmpdir) / f"img_{index}.png")
                params = SdCppGenParams(
                    prompt = eff_prompt,
                    negative_prompt = negative_prompt or None,
                    width = int(width),
                    height = int(height),
                    steps = int(steps),
                    cfg_scale = cfg_scale,
                    guidance = flux_guidance,
                    seed = seed_i,
                    sampling_method = state.sampling_method,
                    scheduler = _request_scheduler(state),
                    batch_count = 1,
                    lora_dir = lora_dir,
                    lora_apply_mode = "auto" if lora_dir else None,
                    ref_images = tuple(ref_paths),
                    qwen_image_layers = layers,
                    rng = getattr(state.family, "sd_cpp_rng", None),
                )
                # Hold installs off while sd-cli runs; injected engines may have no binary.
                with _tree_reader(getattr(engine, "binary", None), cancel):
                    # Re-resolve inside the claim, per image: an install may have moved sd-cli, and a batch releases the claim between images.
                    engine = self._resolve_engine()
                    # Refuse a different-accelerator CLI: device/offload policy was chosen for the old one.
                    if (
                        _installed_accelerator_of(getattr(engine, "binary", None))
                        != state.sd_accelerator
                    ):
                        raise RuntimeError(
                            "The stable-diffusion.cpp binary was replaced by an install for a "
                            "different accelerator while this model was loaded. Load the model "
                            "again."
                        )
                    oneshot = functools.partial(
                        engine.generate,
                        state.files,
                        params,
                        output_path = out_path,
                        offload = sd_cpp_args_mod.with_vae_tile(
                            state.offload_flags,
                            _vae_tile(state, engine, int(width), int(height), bool(ref_pngs)),
                        )
                        or None,
                        native_speed = state.native_speed,
                        threads = state.threads,
                        extra_args = extra_args or None,
                        env = state.spawn_env(),
                        on_log = self._on_log,
                        cancel_event = cancel,
                        **(
                            {"metal_vae_conv_direct": True}
                            if _family_metal_vae_conv_direct(state.family)
                            else {}
                        ),
                    )
                    try:
                        oneshot()
                    except RuntimeError as exc:
                        if not (
                            is_ggml_unsupported_op_abort(str(exc))
                            and "--clip-on-cpu" not in state.offload_flags
                            and state.device != "cpu"
                            and not cancel.is_set()
                            and sd_cpp_args_mod.latch_metal_te_on_cpu()
                        ):
                            raise
                        logger.warning(
                            "sd-cli aborted on an op Metal cannot run; retrying with the text encoder on the CPU. "
                            "Details: %s",
                            str(exc)[:300],
                        )
                        oneshot()
                outputs = sd_cli_output_paths(out_path, (layers + 1) if layers else 1)
                for path in _keep_layers(outputs, layers or 0):
                    with Image.open(path) as im:
                        images.append(_native_output_image(state.family, im.copy()))
                    seeds.append(seed_i)
                if on_images is not None and index + 1 < int(batch_size):
                    on_images(images, seeds)
        return images, seeds

    def _on_log(self, line: str) -> None:
        gen = self._gen
        if gen is None or gen.total_steps <= 0:
            return
        # A log line counts other things ("[V] conditioning cache stored (1/4)"): at 4 steps that read as step 1.
        if line.startswith("["):
            return
        for a, b in _STEP_RE.findall(line):
            a, b = int(a), int(b)
            if gen.passes:
                i = gen.pass_index
                nxt = (i + 1) % len(gen.passes)
                # Next pass begins when this one completes, not on a repeat of its last line.
                if (
                    nxt != i
                    and b == gen.passes[nxt]
                    and gen.step >= gen.pass_offset + gen.passes[i]
                    and (b != gen.passes[i] or a < b)
                ):
                    gen.pass_offset = gen.pass_offset + gen.passes[i] if nxt else 0
                    gen.pass_index = i = nxt
                if b != gen.passes[i]:
                    continue
                a += gen.pass_offset
            elif b != gen.total_steps:
                continue
            now = time.time()
            gen.step = min(a, gen.total_steps)
            if gen.first_step_at == 0.0:
                gen.first_step_at = now
            gen.eta_seconds = _estimate_eta(gen.total_steps, gen.step, gen.first_step_at, now)

    def _on_preview(self, preview: dict[str, Any]) -> None:
        gen = self._gen
        if gen is not None:
            gen.preview = "data:image/png;base64," + str(preview["b64_json"])
            gen.preview_seq += 1

    def generate_progress(self) -> dict[str, Any]:
        pool = getattr(self, "_replicas", None)
        split = pool.split_progress() if pool is not None else None
        if split is not None and split[1] > 0:
            step, steps, since = split
            return {
                "active": True,
                "step": step,
                "total_steps": steps,
                "fraction": min(step / steps, 1.0),
                "eta_seconds": _estimate_eta(steps, step, since, time.time()),
            }
        gen = self._gen
        if gen is None or gen.total_steps <= 0:
            # A render on a card replica when the primary is idle.
            gen = next(
                (
                    g
                    for g in (getattr(b, "_gen", None) for b in self._replica_backends())
                    if g is not None and g.total_steps > 0
                ),
                None,
            )
        if gen is None or gen.total_steps <= 0:
            pool = getattr(self, "_replicas", None)
            return {
                "active": bool(pool is not None and pool.has_waiting()),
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
            "preview": gen.preview,
            "preview_seq": gen.preview_seq,
        }

    def _close_replicas_locked(self) -> tuple[Any, list[Any]]:
        """Under ``_lock``: unpublish this load's replicas and reserve their stops in the same step, as for the
        primary, so the tree never reads idle while one still runs."""
        pool = getattr(self, "_replicas", None)
        self._replicas = None
        if pool is None:
            return None, []
        servers = pool.close()
        self._reserve_stop(len(servers))
        return pool, servers

    def _reserve_replica_stop(self) -> None:
        with self._lock:
            self._reserve_stop()

    def _retire_replicas_locked(self) -> None:
        """Under ``_lock``, when the primary died: its replicas go with the load, stopped off this thread."""
        closed = self._close_replicas_locked()
        if closed[1]:
            threading.Thread(
                target = self._stop_closed_replicas,
                args = (closed,),
                name = "sd-server-replicas-stop",
                daemon = True,
            ).start()

    def _stop_closed_replicas(self, closed: tuple[Any, list[Any]]) -> None:
        pool, servers = closed
        for server in servers:
            self._stop_reserved(server)
        if pool is not None:
            pool.wait_idle()

    def _replica_backends(self) -> list[Any]:
        pool = getattr(self, "_replicas", None)
        return pool.lane_backends() if pool is not None else []

    def stop_waiting_work(self, account: Optional[str] = None) -> bool:
        pool = getattr(self, "_replicas", None)
        return bool(pool is not None and pool.cancel_waiting(account))

    def cancel_generate(self, expected_account: Optional[str] = None) -> bool:
        """Native runner polls this event and kills the sd-cli process tree, so stop lands within
        one poll."""
        waiting = self.stop_waiting_work(expected_account)
        replicas = [b.cancel_generate(expected_account) for b in self._replica_backends()]
        return self._cancel_own_generate(expected_account) or any(replicas) or waiting

    def _cancel_own_generate(self, expected_account: Optional[str] = None) -> bool:
        with self._lock:
            cancel = self._active_generate_cancel
            if cancel is None:
                return False
            # Rechecked under the lock that bound it: the slot may have changed hands.
            if expected_account is not None and self._active_generate_account not in (
                None,
                expected_account,
            ):
                return False
            cancel.set()
            return True

    # ── Unload / status ──────────────────────────────────────────────────────
    @_invalidates_gpu_memory("sd.cpp unload")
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

                pool = getattr(self, "_replicas", None)
                if any(
                    b._active_generate_cancel is not None
                    and b._active_generate_account != expected_account
                    for b in (self, *self._replica_backends())
                ) or (pool is not None and pool.has_foreign_waiting(expected_account)):
                    raise GpuBusyForAnotherAccountError(DIFFUSION, 1)
                require_resident_control(
                    DIFFUSION, self._state.repo_id if self._state is not None else None
                )
            # Under lock: begin_load rebinds this attr; unlocked reads may set a stale event.
            self._cancel_event.set()
            if self._active_generate_cancel is not None:
                self._active_generate_cancel.set()
            state = self._state
            self._state = None
            self._replacing_server = None
            self._load_token += 1
            self._loading = None
            # Grab a mid-start() uncommitted server too so we can stop it (startup is abortable).
            pending = self._pending_server
            self._pending_server = None
            # Reserve before fields clear, or a probe reads idle and reinstalls over a live process.
            to_stop = [
                srv
                for srv in (state.server if state is not None else None, pending)
                if srv is not None
            ]
            if pending is not None and state is not None and pending is state.server:
                to_stop = to_stop[:1]
            self._reserve_stop(len(to_stop))
            replicas = self._close_replicas_locked()
        # Stop the resident server outside the lock (terminate can take seconds); a mid-flight generation unwinds as
        # the process goes away.
        for srv in to_stop:
            self._stop_reserved(srv)
        self._stop_closed_replicas(replicas)
        # Wait for a signalled generation to exit: callers treat return as "device is free".
        with self._generate_lock:
            pass
        if state is not None:
            state.lora_copies.close()
        from core.inference import sd_cpp_torch_vae

        sd_cpp_torch_vae.release()
        return self.status()

    def _metal_vae_conv_status(self, state: Any) -> dict[str, Any]:
        """``metal_vae_conv_direct`` (on Apple Metal only): whether the VAE takes direct conv and why."""
        from core.inference import sd_cpp_args

        offload = list(state.offload_flags or ())
        if not sd_cpp_args._runs_on_apple_metal(offload):
            return {}
        binary = getattr(state.server, "binary", None) or getattr(self._engine, "binary", None)
        if "--conv-direct" in offload[:-1]:
            value = str(offload[offload.index("--conv-direct") + 1]).strip().lower()
            on = value in ("on", "vae=on") or "vae=on" in value.split(",")
            return {
                "metal_vae_conv_direct": {"enabled": on, "reason": f"user --conv-direct {value}"}
            }
        if "--vae-conv-direct" in offload:
            return {"metal_vae_conv_direct": {"enabled": True, "reason": "user --vae-conv-direct"}}
        if "--diffusion-conv-direct" in offload:
            return {
                "metal_vae_conv_direct": {
                    "enabled": False,
                    "reason": "user --diffusion-conv-direct (the VAE stays on sd.cpp's auto)",
                }
            }
        family_default = _family_metal_vae_conv_direct(getattr(state, "family", None))
        on, reason = sd_cpp_args.metal_vae_conv_direct_decision(offload, binary, family_default)
        if on:
            if not (binary and sd_cpp_args.sd_cpp_supports_conv_direct_mode(binary)):
                return {
                    "metal_vae_conv_direct": {
                        "enabled": False,
                        "reason": "off: this sd.cpp build does not list --conv-direct",
                    }
                }
            speed = sd_cpp_args.native_speed_flags(
                getattr(state, "native_speed", None), offload, None, binary, family_default
            )
            if sd_cpp_args.METAL_VAE_CONV_DIRECT_MODE not in speed:
                return {
                    "metal_vae_conv_direct": {
                        "enabled": False,
                        "reason": "off: the speed profile launches with --diffusion-conv-direct instead",
                    }
                }
        return {"metal_vae_conv_direct": {"enabled": on, "reason": reason}}

    def status(self) -> dict[str, Any]:
        state = self._state
        # A resident sd-server can exit after load; drop stale state so clients reload, not 500 each time.
        if (
            state is not None
            and state.mode == "server"
            and state.server is not None
            and state.server is not self._replacing_server
            and not state.server.is_alive()
            and not self._ended_for_job(state)
        ):
            with self._lock:
                # Re-checked under the lock: a generation stopping it for a replacement marks it first.
                reap = self._state is state and state.server is not self._replacing_server
                if reap:
                    logger.warning("sd-server exited after load; clearing loaded state")
                    self._state = None
                    self._retire_replicas_locked()
            if reap:
                state = None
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
                "engine": "sd_cpp",
                "native_mode": None,
                "supports_lora": False,
                "supports_controlnet": False,
                "workflows": [],
                "conditioning": None,
            }
        from core.inference import diffusion_lora
        from core.inference.diffusion_conditioning import conditioning_capabilities
        from hub.utils.gguf import extract_quant_token

        if getattr(state.family, "edit", False):
            workflows = ["edit"] if self._native_edit_ready(state) else []
        else:
            workflows = ["txt2img"]
            if self._native_edit_ready(state):
                workflows += ["reference", "edit"]
            elif self._native_reference_ready(state, "reference"):
                workflows.append("reference")
                if self._native_reference_ready(state, "edit"):
                    workflows.append("edit")
            if self._native_redraw_ready(state, cached = True):
                workflows += ["img2img", "upscale", "inpaint", "outpaint"]
        conditioning = conditioning_capabilities(state.family, workflows)
        # No reference detail natively: sd.cpp sizes inputs to the output area.
        conditioning["reference_resolutions"] = []
        full_fidelity = self._native_reference_fidelity(state)
        conditioning["alpha"] = full_fidelity
        notes: list[str] = []
        # The alpha / padding notes are about the unified family's RGBA path; edit-only families are RGB, source-sized.
        if "edit" in workflows and getattr(state.family, "unified_edit", False):
            if not full_fidelity:
                notes.append(
                    "Transparent parts of input images are filled with white on this native build."
                )
                if state.mode == "server":
                    notes.append(
                        "Input images with a different shape from the output are padded to its "
                        "aspect ratio on this native build."
                    )
            # Measured with upstream c92d73c: 3.7% of pixels stayed transparent at guidance 1, 47.1% at 6.
            notes.append(
                "For transparent output on the native engine, raise Guidance above 1 (upstream uses 6)."
            )
        conditioning["notes"] = notes
        lora_reason = diffusion_lora.lora_unavailable_reason(
            engine = "sd_cpp", family = state.family.name, model_kind = "gguf", transformer_quant = None
        )

        return {
            "loaded": True,
            "repo_id": state.repo_id,
            "display_repo_id": state.display_repo_id,
            "family": state.family.name,
            "base_repo": state.base_repo,
            "device": state.device,
            "dtype": "gguf",
            "model_kind": "gguf",
            "gguf_filename": state.gguf_filename,
            "gguf_variant": extract_quant_token(state.gguf_filename)
            if state.gguf_filename
            else None,
            # Offload flags passed to sd-cli, minus the --backend pin (a card choice, not an offload).
            "cpu_offload": bool(without_device_backend_flags(state.offload_flags)),
            "offload_policy": (
                "active" if without_device_backend_flags(state.offload_flags) else "none"
            ),
            "vae_tiling": False,
            "memory_mode": None,
            "speed_mode": state.native_speed,
            "speed_optims": [],
            "text_encoder_quant": None,
            "transformer_quant": None,
            "attention_backend": None,
            "transformer_cache": None,
            **self._metal_vae_conv_status(state),
            "resolved": state.resolved,
            "engine": "sd_cpp",
            "supports_lora": lora_reason is None,
            "lora_unavailable_reason": lora_reason,
            "load_lora_specs": format_load_lora_specs(state.load_lora_specs),
            "supports_controlnet": False,
            "supports_negative_prompt": state.family.name not in _EMBEDDED_GUIDANCE_FAMILIES,
            "negative_prompt_min_guidance": _negative_prompt_guidance_threshold(state.family),
            "supports_guidance": True,
            "supports_live_preview": bool(
                state.server is not None
                and not _layer_count(state.family)
                and _server_previews(state.server, cached = True)
            ),
            "prompt_hint": state.family.prompt_hint,
            # "server" = resident sd-server (load once); "oneshot" = legacy per-image sd-cli.
            "native_mode": state.mode,
            "parses_prompt_attention": self.parses_prompt_attention,
            # txt2img always; reference and edit only where this build and its loaded assets run them.
            "workflows": workflows,
            "conditioning": conditioning,
            **_native_hires_status(state),
            # not after a restart onto the CPU backend, whose argv has no device pin
            **(
                {"multi_gpu": state.multi_gpu}
                if state.multi_gpu is not None and not self._cpu_backend_forced
                else {}
            ),
            **self._replica_status(),
        }

    def _replica_status(self) -> dict[str, Any]:
        """``replicas`` only for a load that has them (one server keeps main's status)."""
        pool = getattr(self, "_replicas", None)
        if pool is None or pool.closed:
            return {}
        return {"replicas": pool.describe()}


class _SdCppReplicaLane(SdCppDiffusionBackend):
    """One card replica: renders through the backend's own generate code on its own sd-server. It never restarts
    itself; a failure retires it and the pool sends the request to another server."""

    def __init__(self, state: _SdState) -> None:
        super().__init__()
        self._state = state

    def _ended_for_job(self, state: _SdState) -> bool:
        return False

    def _restart_server_on_cpu_backend(self, *_args: Any, **_kwargs: Any) -> Optional[SdCppServer]:
        return None

    def _respawn_server_after_device_loss(
        self, *_args: Any, **_kwargs: Any
    ) -> Optional[SdCppServer]:
        return None

    def _restart_server_with_vram_headroom(
        self, *_args: Any, **_kwargs: Any
    ) -> tuple[Optional[SdCppServer], Optional[str]]:
        return None, None


SERVER_PREVIEW_MODE = "proj"


def _server_accepts(
    server: Any,
    features: tuple[str, ...],
    *,
    cached: bool = False,
) -> bool:
    """``cached``: status polls must not read capabilities, which can block behind a running job."""
    if cached:
        known = getattr(server, "_img_gen_features", None)
        return isinstance(known, dict) and all(known.get(key) is True for key in features)
    accepts = getattr(server, "img_gen_accepts", None)
    return bool(callable(accepts) and accepts(features))


def _server_previews(server: Any, *, cached: bool = False) -> bool:
    return _server_accepts(server, ("preview",), cached = cached)


def _native_hires_status(state: Any) -> dict[str, Any]:
    try:
        from core.inference import diffusion_hires
        hires, reason = diffusion_hires.sd_cpp_capability(
            state.family,
            mode = state.mode,
            binary = getattr(getattr(state, "server", None), "binary", None),
        )
    except Exception as exc:  # noqa: BLE001 - a broken probe hides the control, never the status
        logger.debug("sd_cpp.hires: capability probe failed: %s", exc)
        hires, reason = None, None
    return {"hires": hires, "hires_unavailable_reason": reason, "upscale_models": []}


def _install_allowed() -> bool:
    """Whether lazy binary install is permitted (UNSLOTH_DIFFUSION_SD_CPP_INSTALL)."""
    val = os.environ.get("UNSLOTH_DIFFUSION_SD_CPP_INSTALL", "auto").strip().lower()
    return val not in ("0", "off", "false", "no")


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


_sd_cpp_backend: Optional[SdCppDiffusionBackend] = None
_sd_cpp_backend_lock = threading.RLock()


def get_sd_cpp_backend() -> SdCppDiffusionBackend:
    global _sd_cpp_backend
    if _sd_cpp_backend is None:
        # Polls build it from worker threads; two cold callers must not each construct one.
        with _sd_cpp_backend_lock:
            if _sd_cpp_backend is None:
                _sd_cpp_backend = SdCppDiffusionBackend()
    return _sd_cpp_backend


def generation_in_flight() -> bool:
    """Read the active-generation marker without constructing or locking the backend."""
    backend = _sd_cpp_backend
    if backend is None:
        return False
    pool = getattr(backend, "_replicas", None)
    return (
        backend._gen is not None
        or any(getattr(b, "_gen", None) is not None for b in backend._replica_backends())
        or bool(pool is not None and pool.has_waiting())
    )
