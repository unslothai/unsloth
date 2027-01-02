# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""No torch / diffusers imports; sd-cli is installed on first use."""

from __future__ import annotations

import base64
import contextlib
import contextvars
import json
import math
import logging
import functools
import os
import re
import shutil
import struct
import sys
import threading
import time
import weakref
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from core.inference.inference_gate import holds_inference, pauses_background_embedding
from core.inference.diffusion_auto_policy import build_resolved_record, format_generation_for_log
from core.inference.native_unused_settings import IMAGE_SPEEDS, unused_record
from core.inference.diffusion_compat import flux2_inner_dim_for_pick
from core.inference.diffusion_device import (
    auto_cuda_ordinal_for_load,
    cuda_ordinals_older_than_engine,
    refuse_card_older_than_engine,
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
from core.inference import (
    diffusion_bg_compile,
    finished_images,
    hub_replay,
    media_load_ids,
    page_read_ahead,
    sd_cpp_replicas,
)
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
    carry_load_budget,
    _user_budget_reserve_mib,
    _vram_budget_fraction,
    vram_budget_scope,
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
    resolve_sd_cpp_sampling,
    sd_cli_output_paths,
    sd_cpp_sampler_options,
    set_request_vae_tile,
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
from utils.hf_cache_settings import carry_media_hub_cache
from utils.card_names import (
    normalized_card_name as _normalized_card_name,
    without_driver_tag as _without_driver_tag,
)
from utils.subprocess_compat import (
    windows_hidden_subprocess_kwargs,
    windows_loader_error_boxes_suppressed,
)

logger = get_logger(__name__)

_STEP_RE = re.compile(r"(\d+)\s*/\s*(\d+)")

# Reentrant: _usable_or_discard_managed also runs inside an install.
_install_lock = threading.RLock()

_install_cancelled: contextvars.ContextVar[Optional[Callable[[], bool]]] = contextvars.ContextVar(
    "sd_cpp_install_cancelled", default = None
)


@contextlib.contextmanager
def install_stops_when(cancelled: Callable[[], bool]):
    reset = _install_cancelled.set(cancelled)
    try:
        yield
    finally:
        _install_cancelled.reset(reset)


def _install_check() -> Optional[Callable[[], None]]:
    cancelled = _install_cancelled.get()
    if cancelled is None:
        from core.inference.chat_swap_kv import preparing_load_token

        preflight = preparing_load_token()
        if preflight is None:
            return None
        cancelled = lambda: preflight.cancelled  # noqa: E731

    def check() -> None:
        if cancelled():
            raise SdCppCancelled("Diffusion load was cancelled.")

    return check


@contextlib.contextmanager
def _install_turn():
    check = _install_check()
    while not _install_lock.acquire(timeout = -1 if check is None else 0.5):
        check()
    try:
        yield
    finally:
        _install_lock.release()


# Held only across the state change; readers never take _install_lock, so no lock cycle.
_tree_state = threading.Condition()
_tree_readers = 0
_tree_installing = False
_TREE_WAIT_TIMEOUT_S = 900.0
# Nothing notifies on cancel, so poll.
_TREE_WAIT_TICK_S = 0.5


@contextlib.contextmanager
def _tree_claimed_for_install():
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
    """Claims only managed binaries, else unrelated bundle downloads would block them."""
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
                    # The video path recognises only its own cancel sentinel.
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


_MAX_SERVER_BATCH = 8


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
    """Without an explicit base, the card's base_model names it, so a Turbo GGUF does not read 2.1's index."""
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
            # The tag is repo-author metadata, so it must pass the trust check.
            if tag and _is_trusted_diffusion_repo(tag):
                base = canonical_base(tag)
            elif tag is None and named_base:
                base = named_base
        elif not explicit_base and named_base:
            base = named_base
        # Online loads must read the repo the plan staged (_grid_fetch_repo).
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
    """Must match the assets' per-repo swap, so the load reads where the plan staged it."""
    files = ["model_index.json"]
    return prefer_cached_legacy_source(prefer_ungated_mirror(base, hf_token, files = files), files)


from core.inference.cpu_quota import _cgroup_cpu_limit  # noqa: E402,F401  (tests patch it here)


@functools.lru_cache(maxsize = 1)
def _libc() -> Any:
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


_FAST_PERF_LEVELS = ("super", "performance")


def _apple_performance_cores() -> Optional[int]:
    """sd.cpp reads perflevel0 only; lower tiers named Super/Performance are fast cores too."""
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


# 0 keeps one sd.cpp thread per physical core on small SMT hosts.
SD_CPP_CPU_SMT_ENV = "UNSLOTH_DIFFUSION_CPU_SMT"
SD_CPP_CPU_SMT_MAX_CORES = 4


def _linux_hybrid_cpu(sysfs: str = "/sys/devices") -> bool:
    try:
        with open(f"{sysfs}/cpu_atom/cpus", encoding = "utf-8") as f:
            return bool(f.read().strip())
    except OSError:
        return False


def _smt_threads_enabled() -> bool:
    return os.environ.get(SD_CPP_CPU_SMT_ENV, "").strip().lower() not in ("0", "false", "no", "off")


_RELATION_PROCESSOR_CORE = 0


def _parse_windows_cores(buf: bytes) -> Optional[tuple[int, bool]]:
    """(cores, hybrid); byte 9 of each record is EfficiencyClass."""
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
    """Hybrid hosts keep one thread per core: ggml's even split would wait on E cores."""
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
    if not cpu:
        return None
    return cpu if cpu <= 4 else cpu // 2


def _allowed_cpus() -> Optional[int]:
    try:
        return len(os.sched_getaffinity(0)) or None
    except (AttributeError, OSError):
        return None


def _cpus_restricted(cpu: Optional[int]) -> bool:
    if not cpu:
        return False
    allowed = _allowed_cpus()
    limit = _cgroup_cpu_limit()
    return (allowed is not None and allowed < cpu) or (limit is not None and limit < cpu)


def _explicit_threads() -> Optional[int]:
    """None keeps sd.cpp's default, which ignores the affinity mask."""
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
        # sd.cpp never reads cpu.max, so pass a quota-set count even if it equals sd_default.
        limit = _cgroup_cpu_limit() if sys.platform.startswith("linux") else None
        if limit is not None and threads == limit:
            return threads
        if threads == sd_default:
            return None
        # At <= 4 CPUs, SMT siblings help, so keep sd.cpp's count unless CPUs are restricted.
        if sd_default is not None and threads < sd_default and not _cpus_restricted(cpu):
            return None
        return threads
    return None


# The win-cpu-x64 build needs the MSVC runtime but does not ship it.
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


# Only runnable verdicts are cached; the TTL covers host libraries removed later.
_RUNNABLE_TTL_S = 300.0


def _server_binary_runnable(binary: str) -> bool:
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
    """(runnable, decisive): a flaky probe passes but is not decisive."""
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
        note_native_start_failure(NATIVE_FAILURE_EXEC, f"{os.path.basename(str(binary))}: {exc}")
        return False, True
    except Exception:  # noqa: BLE001 -- don't block on a flaky probe
        return True, False
    # Negative is signal death; Windows loader failures are large positives.
    failure = classify_start_status(binary, proc.returncode)
    if failure is not None:
        note_native_start_failure(*failure)
    return (
        proc.returncode >= 0
        and proc.returncode not in (126, 127)
        and proc.returncode not in _WINDOWS_IMAGE_LOAD_FAILURE_STATUSES
    ), True


def _usable_or_discard_managed(binary: str) -> bool:
    if _server_binary_runnable(binary):
        _forget_refused_build(binary)
        return True
    if not is_managed_binary(binary):
        logger.warning(
            "sd.cpp binary %s is not runnable; leaving it alone (not an Unsloth-owned install we may "
            "replace). Delete its directory to have Unsloth reinstall the prebuilt.",
            binary,
        )
        return True  # Not ours to replace; the router's own probe still refuses it.
    if not _install_lock.acquire(blocking = False):
        return False  # another load may have written this file but not recorded it yet
    try:
        if refused_build_reason(_installed_accelerator_of(binary)):
            # Kept so a repaired PC runs it without a download.
            logger.warning(
                "sd.cpp binary %s still cannot start on this PC; not downloading it again", binary
            )
            return True
        if _server_binary_runnable(binary):
            return True
        logger.warning(
            "managed sd.cpp binary %s is not runnable; removing it so it reinstalls", binary
        )
        Path(binary).unlink()
    except OSError as exc:
        logger.warning("could not remove the unusable managed binary %s: %s", binary, exc)
        return True  # Returning False would loop on reinstalls.
    finally:
        _install_lock.release()
    return False


_HELP_TEXT_CACHE: dict[tuple[str, int, int], str] = {}
_HELP_TEXT_CACHE_MAX = 8
_help_text_cache_lock = threading.Lock()


def _help_cache_key(binary: str) -> Optional[tuple]:
    # The spawn resolves a bare name via PATH, so only explicit paths are cached.
    if not os.path.dirname(binary):
        return None
    # ctime_ns makes a same-size, same-mtime replacement re-probe.
    return binary_scan.file_identity(binary)


def _sd_cpp_probe_output(binary: str, *args: str) -> Optional[str]:
    """Old builds exit 1 on --help, so identifying output counts at any exit code."""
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
    # A binary replaced mid-run must not leave this text under the old build's key.
    if cache_key is not None and _help_cache_key(str(binary)) == cache_key:
        with _help_text_cache_lock:
            for stale in [k for k in _HELP_TEXT_CACHE if k[0] == cache_key[0]]:
                del _HELP_TEXT_CACHE[stale]
            while len(_HELP_TEXT_CACHE) >= _HELP_TEXT_CACHE_MAX:
                del _HELP_TEXT_CACHE[next(iter(_HELP_TEXT_CACHE))]
            _HELP_TEXT_CACHE[cache_key] = text
    return text


# --version is "unknown" on release prebuilts, so --help is checked.
_H3_HELP_MARKER = "--ref-video"


def sd_cpp_supports_minimax_h3(binary: str) -> bool:
    """Unreadable help counts as supported: version() already refuses unrunnable builds."""
    text = _sd_cpp_probe_output(binary, "--help")
    if text is None:
        return True
    return help_text_supports_minimax_h3(text)


def help_text_supports_minimax_h3(help_text: str) -> bool:
    return _H3_HELP_MARKER in help_text


def sd_cpp_binary_vets_for_h3(binary: str) -> bool:
    text = _sd_cpp_probe_output(binary, "--help")
    if text is None:
        return True
    return help_text_identifies_sd_cpp(text) and help_text_supports_minimax_h3(text)


def sd_cpp_graph_cut_options(binary: Optional[str]) -> frozenset[str]:
    """sd-cli rejects unknown flags, so unreadable help yields none."""
    if not binary:
        return frozenset()
    text = _sd_cpp_probe_output(binary, "--help")
    if text is None or "--max-vram" not in text:
        return frozenset()
    return frozenset(flag for flag in ("--max-vram", "--stream-layers") if flag in text)


# Older builds have a bare --auto-fit, so "off" fails as "unknown argument: off".
_AUTO_FIT_ON_OFF = re.compile(r"--auto-fit\s+on\|off")


def _layer_split_supported(binary: Optional[str]) -> bool:
    if not binary:
        return False
    text = _sd_cpp_probe_output(binary, "--help")
    return text is not None and "--max-vram" in text and _AUTO_FIT_ON_OFF.search(text) is not None


# --help names the device classes with SageAttention kernels; others refuse the model at start.
_SAGE_HELP_NAMES = {"cuda": "CUDA", "rocm": "HIP", "vulkan": "Vulkan", "metal": "Metal"}
_SAGE_HELP_ENTRY = re.compile(r"^\s*--sage-attn\b(.*(?:\n\s{8,}(?!-).*)*)", re.MULTILINE)
SAGE_CUDA_MIN_CC = (8, 0)


def sage_cuda_card_ok(accelerator: Optional[str], cuda_cc: "Optional[tuple[int, int]]") -> bool:
    return (
        _accelerator_class_of(accelerator) != "cuda"
        or cuda_cc is None
        or tuple(cuda_cc) >= SAGE_CUDA_MIN_CC
    )


def sd_cpp_supports_sage_attn(binary: Optional[str], accelerator: Optional[str]) -> bool:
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
    if not binary:
        return False
    return accelerator_verdict_keeps_gpu(sd_cpp_accelerator_device_verdict(binary))


def h3_gpu_build_expected(binary: Optional[str], accelerator: str) -> bool:
    """Whether H3 should render on the GPU, judged before anything is installed; unknown is False."""
    if binary is None:
        import platform
        return bool(
            _installer_module().pinned_release_ships(
                system = platform.system(),
                machine = platform.machine(),
                **_install_kwargs(accelerator),
            )
        )
    if _tree_installing:
        return False
    with _tree_reader(binary):
        return sd_cpp_accelerator_device_verdict(binary) is True


def native_package_missing(accelerator: str) -> bool:
    import platform
    try:
        return (
            _installer_module().host_has_package(
                system = platform.system(),
                machine = platform.machine(),
                **_install_kwargs(accelerator),
            )
            is False
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("native package check failed: %s", exc)
        return False


def native_host_label(accelerator: str) -> str:
    import platform

    names = {"cuda": "CUDA", "rocm": "ROCm", "vulkan": "Vulkan"}
    label = f"{platform.system()} {platform.machine()} with {names.get(accelerator, accelerator)}"
    try:
        lacking = _installer_module().pinned_arm64_cuda_shortfall(
            system = platform.system(), machine = platform.machine(), **_install_kwargs(accelerator)
        )
    except Exception:  # noqa: BLE001
        lacking = None
    return f"{label} here (it needs {lacking})" if lacking else label


def accelerator_verdict_keeps_gpu(verdict: Optional[bool]) -> bool:
    return True if verdict is None else verdict


def sd_cpp_accelerator_device_verdict(binary: str) -> Optional[bool]:
    """None means unreadable, not evidence of a changed build."""
    text = _sd_cpp_probe_output(binary, "--list-devices")
    _remember_device_listing(binary, text)
    if text is None:
        return None
    return _listing_names_a_card(text)


def _listing_names_a_card(text: str) -> Optional[bool]:
    names = [line.split("\t", 1)[0].strip() for line in text.splitlines() if "\t" in line]
    if not names:
        return None
    return any(name.upper() != "CPU" for name in names)


# Vulkan excluded: its ordinals are another namespace.
_PHYSICAL_INDEX_DEVICE_PREFIXES: tuple[str, ...] = ("CUDA", "ROCM")


def sd_cpp_device_name_for_ordinal(binary: Optional[str], ordinal: Optional[int]) -> Optional[str]:
    if not binary or ordinal is None:
        return None
    from core.inference.torch_free import torch_absent

    if torch_absent():
        # The ordinal is a row of nvidia-smi and CUDA may count the fastest card first: the name tells.
        name, position = physical_card_name(ordinal)
        if named := vulkan_twin_on_bus(binary, ordinal) or sd_cpp_device_named(
            binary, name, position = position
        ):
            return named
    text = sd_cpp_device_listing(binary)
    if text is not None:
        for line in text.splitlines():
            name = line.split("\t", 1)[0].strip()
            head = name.rstrip("0123456789")
            if head.upper() not in _PHYSICAL_INDEX_DEVICE_PREFIXES:
                continue
            if name[len(head) :] == str(ordinal):
                return name
    # Warn rather than refuse: an unknown argument is fatal in sd.cpp (old builds).
    logger.warning(
        "sd_cpp.device_pin_unresolved: this build does not report a CUDA/ROCm device %s "
        "(--list-devices %s), so the graph runs on its own default device",
        ordinal,
        "was unreadable" if text is None else "does not list it",
    )
    return None


# HIP builds log "ROCm devices", so only CUDA builds match.
_CUDA_INIT_RE = re.compile(r"ggml_cuda_init: found \d+ CUDA devices")
_CUDA_DEVICE_CC_RE = re.compile(
    r"^\s*Device (\d+): .*?, compute capability (\d+)\.(\d+)", re.MULTILINE
)


# The accelerator verdict always re-probes; it never reads this cache.
_LAST_DEVICE_LISTING: dict = {}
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
    """None on ROCm, error or timeout; indices match CUDA sd.cpp's."""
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
    """The ordinal counts only if argv pins it; else every visible card must qualify."""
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
    """Whether ggml-vulkan reports ``device_name`` (Vulkan0 when unpinned) as unified memory, whose
    free memory sums every heap, GTT of the pinned weights included. None when unsure.
    """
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


_VULKAN_DEVICE_CORES_RE = re.compile(
    r"^ggml_vulkan: (\d+) = .*\| matrix cores: (\S+)", re.MULTILINE
)


def sd_cpp_vulkan_lacks_matrix_cores(binary: Optional[str], device_name: Optional[str]) -> bool:
    match = re.fullmatch(r"vulkan(\d+)", device_name or "Vulkan0", re.IGNORECASE)
    text = _cached_device_listing(binary) if binary and match else None
    cores = {int(m.group(1)): m.group(2) for m in _VULKAN_DEVICE_CORES_RE.finditer(text or "")}
    return bool(match) and cores.get(int(match.group(1))) == "none"


_GGML_DEVICE_PREFIXES: tuple[str, ...] = ("CUDA", "ROCM", "VULKAN", "SYCL", "METAL", "OPENCL")


# ROCR filters agents first, then HIP or CUDA_VISIBLE_DEVICES indexes the rest.
_ROCR_MASK_VAR = "ROCR_VISIBLE_DEVICES"
_HIP_MASK_VARS = ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
_OPAQUE_MASK_VAR = "GPU_DEVICE_ORDINAL"


def _mask_entries(value: Optional[str]) -> "Optional[list[int]]":
    """None for a UUID mask: it says nothing about enumeration order."""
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
            # CUDA hides everything after a negative entry.
            break
        out.append(index)
    return out


def _physical_index_of(ordinal: int, env: Optional[dict] = None) -> "tuple[Optional[int], bool]":
    """(HIP device id, a mask was set); None when masks cannot compose."""
    source = os.environ if env is None else env
    # Windows HIP has no ROCr layer, so ROCR_VISIBLE_DEVICES masks nothing there.
    rocr = None if sys.platform == "win32" else source.get(_ROCR_MASK_VAR)
    # An empty HIP_VISIBLE_DEVICES does not shadow CUDA_VISIBLE_DEVICES.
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
            # The inner mask indexes what the outer one left.
            try:
                visible = [visible[index] for index in entries]
            except IndexError:
                return None, True
    if visible is None or ordinal >= len(visible):
        return None, True
    return visible[ordinal], True


def _card_lookup_inventory() -> dict:
    """Blocks off the event loop: an unknown inventory would blame the failure on every card."""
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
    """index is vendor-local, so other vendors' cards must not match."""
    return [
        device
        for device in ((inventory or {}).get("devices") or [])
        if isinstance(device, dict)
        and device.get("index") is not None
        and device.get("vendor") == "amd"
    ]


def _physical_position_of(hip_index: int) -> "tuple[Optional[str], Optional[int]]":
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
    # Count by name, as `sd_cpp_device_named` indexes; `_card_identity` adds the gfx target and would split one name.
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
            return name, None
        if _normalized_card_name(other) == wanted:
            position += 1
    return name, position


def physical_card_name(ordinal: Optional[int]) -> "tuple[Optional[str], Optional[int]]":
    """Position counts physical cards: Vulkan reads no HIP mask."""
    if ordinal is None:
        return None, None
    from core.inference.diffusion_device import torchless_cuda_cards

    if (cards := torchless_cuda_cards()) is not None:
        names = [str(card.get("name") or "").strip() for card in cards]
        if not 0 <= ordinal < len(names) or not names[ordinal]:
            return None, None
        return names[ordinal], names[:ordinal].count(names[ordinal])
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


def vulkan_twin_on_bus(binary: Optional[str], ordinal: Optional[int]) -> Optional[str]:
    """Vulkan may number two cards of one model in another order than nvidia-smi."""
    wanted = _normalized_card_name(physical_card_name(ordinal)[0] or "")
    twins = set()
    for line in (sd_cpp_device_listing(binary) or "").splitlines() if binary and wanted else ():
        name, _tab, description = line.partition("\t")
        if (
            name.startswith("Vulkan")
            and _normalized_card_name(_without_driver_tag(description)) == wanted
        ):
            twins.add(name.strip())
    if len(twins) < 2:
        return None
    try:
        from core.inference.diffusion_device import (
            physical_gpu_id_for_ordinal,
            torchless_cuda_cards,
        )
        from core.inference.llama_cpp import LlamaCppBackend
        from utils.hardware import nvidia

        cards = torchless_cuda_cards()
        gpu = physical_gpu_id_for_ordinal(ordinal) if cards is None else cards[ordinal]["index"]
        bus = nvidia.get_pci_bus_ids().get(gpu)
        for row in LlamaCppBackend._run_vulkan_probe(binary) if bus else ():
            name = f"Vulkan{row['index']}"
            if name in twins and nvidia._normalize_bus_id(row.get("pci_id") or "") == bus:
                return name
    except Exception as exc:  # noqa: BLE001
        logger.debug("could not match the Vulkan devices by bus: %s", exc)
    return None


def sd_cpp_device_named(
    binary: Optional[str],
    card_name: Optional[str],
    *,
    position: Optional[int] = None,
    listing: Optional[str] = None,
) -> Optional[str]:
    """position breaks ties assuming RADV and HIP order one vendor's GPUs alike."""
    if not binary or not card_name:
        return None
    wanted = _normalized_card_name(card_name)
    if not wanted:
        return None
    text = listing if listing is not None else sd_cpp_device_listing(binary)
    if text is None:
        return None
    # Containment confuses `RX 7600` with `RX 7600 XT`; equality fails on a driver tag.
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
        # Even a single match may not be the card at that position.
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
    """Only this path requires H3 support; image generation must still work on user builds."""
    binary = ensure_sd_cpp_binary(allow_install = allow_install, accelerator = accelerator)
    if not binary:
        return binary
    # One --help call: a second spawn could read another build.
    help_text = _sd_cpp_probe_output(binary, "--help")
    if help_text is None:
        return binary
    # Identity before capability: unrelated tools also expose --ref-video (#8507).
    identified = help_text_identifies_sd_cpp(help_text)
    if identified and help_text_supports_minimax_h3(help_text):
        return binary
    fault = "does not advertise MiniMax-H3 support" if identified else "is not stable-diffusion.cpp"
    if not is_managed_binary(binary):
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
        logger.warning("managed sd.cpp binary %s %s", binary, fault)
        return None
    # Claim only around the unlink: claims are not reentrant and ensure claims the tree.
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
    import sys

    studio_dir = Path(__file__).resolve().parents[3]
    if str(studio_dir) not in sys.path:
        sys.path.insert(0, str(studio_dir))
    import install_sd_cpp_prebuilt

    return install_sd_cpp_prebuilt


# Stops a host with no asset for its GPU re-downloading on every load.
_failed_accelerator_upgrades: set[str] = set()


_failed_pin_upgrades: set[tuple[str, str]] = set()
_PIN_UPGRADE_ENV = "UNSLOTH_SD_CPP_AUTO_UPGRADE"


def _pin_upgrade_disabled() -> bool:
    return os.environ.get(_PIN_UPGRADE_ENV, "").strip().lower() in ("0", "false", "no", "off")


def _pin_moved(binary: str, accelerator: str) -> bool:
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


# Per accelerator class, builds that did not start here, so none is downloaded again.
_REFUSED_BUILDS_KEY = "sd_cpp_refused_builds"
# Allows for repairs the fingerprint cannot see.
_REFUSED_BUILD_RETRY_S = 7 * 24 * 3600.0
_LIBRARY_FINGERPRINT_TTL_S = 5.0
_library_fingerprint_memo: Optional[tuple[float, str]] = None


def _library_fingerprint() -> str:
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
        # Skip the engine's folder: another build there is no repair.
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
        seen.add(("ld.so.cache", os.stat("/etc/ld.so.cache").st_mtime_ns))
    except OSError:
        pass
    return hashlib.sha256(repr(sorted(seen, key = repr)).encode()).hexdigest()[:16]


def _requested_build_fingerprint(accelerator: str) -> dict:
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
    """binary is None when the bundle was refused before it was installed."""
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
    """CUDA bundles are not started before install, so check right after."""
    if not binary or not is_managed_binary(binary) or _server_binary_runnable(binary):
        return
    failure = last_native_start_failure()
    why = failure[1] if failure else f"{os.path.basename(binary)} did not start"
    logger.warning("sd_cpp.installed_build_cannot_start: %s build: %s", accelerator, why)
    _note_refused_build(accelerator, why, binary)


def refused_build_reason(accelerator: Optional[str]) -> Optional[str]:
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
    """The binary starts: drop its record, unless about a newer build this one was kept over."""
    if not _install_lock.acquire(blocking = False):
        return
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
    try:
        _failed_accelerator_upgrades.add(_installer_module().accelerator_class(accelerator))
    except Exception:  # noqa: BLE001
        pass


# ROCm needs the host's HIP/BLAS runtime, hence Vulkan.
_ACCELERATOR_FALLBACK: dict[str, str] = {"rocm": "vulkan", "vulkan": "cpu", "cuda": "cpu"}


def _vulkan_cpu_rung_applies() -> bool:
    """Unknown keeps the CPU rung; XPU and ROCm hosts leave the GPU only on decisive evidence."""
    try:
        from utils.hardware.hardware import DeviceType, get_device
        return get_device() == DeviceType.CPU
    except Exception:  # noqa: BLE001
        return True


def _cuda_cpu_rung_applies() -> bool:
    """Only a CPU torch may step CUDA down to CPU: a CUDA torch has diffusers."""
    try:
        from utils.hardware.hardware import DeviceType, get_device
        return get_device() == DeviceType.CPU
    except Exception:  # noqa: BLE001
        return False


# The upstream ROCm archive omits these; the host supplies them.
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
    """Fresh process: torch's ROCm wheel already loaded its own sonames in this one."""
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
    """Not ldconfig -p: its cache can omit ROCm libraries the loader resolves."""
    missing = _rocm_missing_sonames_fresh()
    return None if missing is None else not missing


def rocm_runtime_missing_sonames() -> Optional[list[str]]:
    """[] if all load; None if unaskable (Windows, macOS, probe failure)."""
    missing = _rocm_missing_sonames_fresh()
    return None if missing is None else list(missing)


ACCELERATOR_FALLBACK_CLEAR_HINT = (
    "to retry the failed GPU build after fixing that, clear the record with "
    "DELETE /api/settings/diffusion-accelerator-fallback (or restart with "
    "UNSLOTH_DIFFUSION_SD_CPP_VULKAN_FALLBACK=0 to never fall back)"
)


def accelerator_fallback_reason(accelerator: Optional[str]) -> str:
    if _accelerator_class_of(accelerator) != "rocm":
        return "its build did not list a GPU"
    if os.name == "nt":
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
    """Decisive for ROCm only if its runtime is proven absent; else two strikes apply."""
    klass = _accelerator_class_of(accelerator)
    if klass == "cuda":
        # llama.cpp's CUDA build already proved the driver works.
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


_ACCELERATOR_RUNTIME_FAILURES_KEY = "sd_cpp_accelerator_runtime_failures"
_accelerator_runtime_failures: dict[str, dict] = {}

_AMBIGUOUS_FAILURE_STRIKES = 2
# Rule 2 stopped counting Vulkan device-lost errors.
_FAILURE_RULE = 2


def _record_under_current_rule(klass: str, record: Optional[dict]) -> Optional[dict]:
    if not isinstance(record, dict) or klass != "vulkan":
        return record
    if int(record.get("rule", 1) or 1) >= _FAILURE_RULE:
        return record
    return _decisive_evidence_only(record)


def _decisive_evidence_only(record: Optional[dict]) -> Optional[dict]:
    if not isinstance(record, dict):
        return record
    proven_cards = {
        name: {"strikes": 0, "proven": True}
        for name, entry in (record.get("per_card") or {}).items()
        if isinstance(entry, dict) and entry.get("proven")
    }
    unscoped = _unscoped_evidence(record)
    # Proof without per-card tallies is record-wide, limited to the record's cards, if any.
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
        # A card without its own entry would divert on another's proof.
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
    """An unreadable component is None, which keeps the record applying."""
    fp: dict = {"bundle": None}
    try:
        root = owning_managed_root(binary) if binary else _discovered_managed_root()
        record = _installer_module().read_install_record(root or managed_install_root())
        if isinstance(record, dict):
            tag = record.get("tag")
            fp["bundle"] = str(tag) if tag else None
    except Exception:  # noqa: BLE001
        pass
    fp.update(_host_fingerprint())
    return fp


# Safe to memoise: baked into the torch wheel, unlike the cards.
_RUNTIME_FINGERPRINT_MEMO: Optional[dict] = None
_HOST_FINGERPRINT_MEMO: Optional[dict] = None


def _runtime_fingerprint() -> dict:
    global _RUNTIME_FINGERPRINT_MEMO
    if _RUNTIME_FINGERPRINT_MEMO is not None:
        return dict(_RUNTIME_FINGERPRINT_MEMO)
    fp: dict = {"runtime": None}
    try:
        import torch  # noqa: PLC0415
        runtime = getattr(torch.version, "hip", None) or getattr(torch.version, "cuda", None)
        fp["runtime"] = str(runtime) if runtime else None
    except Exception:  # noqa: BLE001
        pass
    _RUNTIME_FINGERPRINT_MEMO = dict(fp)
    return fp


def _card_identity(device: dict) -> Optional[str]:
    """`AMD Radeon(TM) Graphics` is both gfx1103 and gfx1151."""
    name = device.get("name")
    gfx = device.get("gfx_candidates") or device.get("gfx") or device.get("arch")
    if isinstance(gfx, (list, tuple)):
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


_NO_CUDA_BUILD = "@no CUDA build"


def selected_card_identity(ordinal: "Optional[int]") -> "Optional[str]":
    if ordinal is None:
        return None
    if ordinal in cuda_ordinals_older_than_engine():
        return f"{physical_card_name(ordinal)[0] or 'NVIDIA'}{_NO_CUDA_BUILD}"
    try:
        from utils.hardware.amd import get_hip_id_by_gpu_index

        physical_index, masked = _physical_index_of(ordinal)
        if physical_index is None:
            return None
        inventory = _card_lookup_inventory()
        if (inventory or {}).get("unknown"):
            return None
        devices = _amd_inventory_rows(inventory)
        # A HIP id; the inventory is in amd-smi order, so translate it.
        hip_by_row = get_hip_id_by_gpu_index()
        if hip_by_row:
            physical_index = next(
                (row for row, hip in hip_by_row.items() if hip == physical_index), None
            )
            if physical_index is None:
                return None
        elif len(devices) != 1:
            return None
        selected = next((d for d in devices if d.get("index") == physical_index), None)
        if selected is None:
            return None
        return _card_identity(selected)
    except Exception:  # noqa: BLE001
        return None


def _host_fingerprint() -> dict:
    """Cards are re-read every call: a memo would freeze the unknown sentinel."""
    if _HOST_FINGERPRINT_MEMO is not None:
        return dict(_HOST_FINGERPRINT_MEMO)
    fp: dict = {"gpus": None}
    fp.update(_runtime_fingerprint())
    try:
        from utils.hardware.hardware import get_physical_gpu_inventory

        # A wedged driver must not stall a load.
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
    """Only values known on both sides that differ end a record: probes are flaky."""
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
        return {
            "strikes": int(record.get("strikes", 0) or 0),
            "proven": bool(record.get("proven", False)),
        }
    if not per_card:
        return {"strikes": 0, "proven": False}
    scoped = sum(int((entry or {}).get("strikes", 0) or 0) for entry in per_card.values())
    return {"strikes": max(int(record.get("strikes", 0) or 0) - scoped, 0), "proven": False}


def _stored_accelerator_runtime_failures() -> dict[str, dict]:
    try:
        from storage.studio_db import get_app_setting
        from utils.account_context import OWNER, run_as

        # Owner-scoped: which build runs depends on the machine, not the user.
        stored = run_as(OWNER, get_app_setting, _ACCELERATOR_RUNTIME_FAILURES_KEY, None)
    except Exception:  # noqa: BLE001
        return {}
    if isinstance(stored, str):
        try:
            import json
            stored = json.loads(stored)
        except ValueError:
            return {}
    if isinstance(stored, (list, tuple, set)):
        # Early builds wrote a plain list of accelerator names.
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
    """Pass fingerprint if the build was already replaced."""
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
        # An unreadable None must not erase what could invalidate this record.
        fingerprint = _fingerprint_with_known_fields_kept(previous.get("fingerprint"), fingerprint)
    strikes = (previous or {}).get("strikes", 0) + 1
    cards = [c for c in ((previous or {}).get("cards") or []) if c]
    if card and card not in cards:
        cards = sorted([*cards, card])
    # One card's proof or strikes must not convict another.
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
    """Fills gaps in current from previous; only valid once they are known not to contradict."""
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
    """A named card ignores other cards' evidence; unnamed evidence counts."""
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
    record = _record_under_current_rule(klass, record)
    if klass == "vulkan" and not _vulkan_cpu_rung_applies():
        return _decisive_evidence_only(record)
    if klass == "cuda" and not _cuda_cpu_rung_applies():
        return None
    return record


_GRAPHICS_BUILD_NAMES = {"cuda": "CUDA", "vulkan": "Vulkan", "rocm": "ROCm"}


def _library_update_lifts_failure(klass: Optional[str]) -> bool:
    stored = _stored_accelerator_runtime_failures()
    while klass in _ACCELERATOR_FALLBACK:
        record = _accelerator_runtime_failures.get(klass) or stored.get(klass) or {}
        if (record.get("fingerprint") or {}).get("libraries"):
            return True
        klass = _ACCELERATOR_FALLBACK[klass]
    return False


def processor_notice(
    wanted: Optional[str],
    binary: Optional[str],
    card: Optional[str] = None,
    *,
    what: str = "pictures",
) -> Optional[str]:
    try:
        klass = _accelerator_class_of(wanted)
        installed = _installed_accelerator_of(binary)
        # None: the user's own engine, which may well draw on the card.
        if klass not in _GRAPHICS_BUILD_NAMES or installed is None:
            return None
        remedy = "Update the graphics card's driver, then load the model again."
        if installed == "cuda" and cuda_build_lacks_card(installed, card):
            if _engine_held_by_another_model(what):
                return (
                    f"The CUDA build of the engine {_cuda_build_gap(card)}, and the build that fits cannot be "
                    f"installed while another model uses the engine, so {what} cannot be made. Unload the other "
                    "model, then load this one again."
                )
            return (
                f"The CUDA build of the engine {_cuda_build_gap(card)}, and the build that fits could not be "
                f"downloaded, so {what} cannot be made. Connect this PC to the internet, then restart Studio "
                "and load the model again."
            )
        if installed in _GRAPHICS_BUILD_NAMES:
            # Only what the load already read: a notice never starts the engine.
            listing = _cached_device_listing(binary)
            if listing is None or _listing_names_a_card(listing) is not False:
                return None
            klass, why = installed, "does not find the graphics card"
        elif (preferred := _accelerator_class_of(preferred_accelerator(klass, card))) == "cpu":
            why = "does not run on this PC"
            if cuda_build_lacks_card(klass, card):
                why = f"{_cuda_build_gap(card)} and its Vulkan build cannot be used here"
                remedy = "Update the graphics card's driver, then restart Studio and load the model again."
                if _old_card_was_picked(card):
                    remedy = "Choose the newer NVIDIA card, then load the model again."
            elif not _library_update_lifts_failure(klass):
                remedy = "Studio tries the card again after the next update of the engine."
        elif not native_package_missing(preferred):
            klass, why = preferred, "is not installed"
            # A failed download is not repeated before a restart.
            remedy = (
                "Connect this PC to the internet, then restart Studio and load the model again."
            )
        else:
            return None
        name = _GRAPHICS_BUILD_NAMES[klass]
    except Exception as exc:  # noqa: BLE001 -- a notice never fails a load
        logger.debug("could not tell why the processor is used: %s", exc)
        return None
    return f"The {name} build of the engine {why}, so {what} are made on the processor and take much longer. {remedy}"


def off_torch_build_mismatch(off_torch: Any, binary: Optional[str]) -> Optional[str]:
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
    """An offline ensure may return another accelerator's build, which dies mid-render."""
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
    fingerprint = _accelerator_fingerprint()
    records = _stored_accelerator_runtime_failures()
    records.update(_accelerator_runtime_failures)
    # Only the report is gated, so it cannot say disabled yet diverting.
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
    """The in-process mirror must be cleared too, or it keeps diverting."""
    global _rocm_missing_memo
    # Clearing is the retry after fixing the runtime, so re-probe it.
    _rocm_missing_memo = None
    _accelerator_runtime_failures.clear()
    _persist_accelerator_runtime_failures({})
    _persist_refused_builds({})


_INVALID_KERNEL_IMAGE = "device kernel image is invalid"
_ACCELERATOR_DECISIVE_FAILURE_MARKERS: tuple[str, ...] = (
    "hipblassetstream",
    "cublas_status_invalid_value",
    "hiperrornobinaryforgpu",
    "no kernel image is available",
    _INVALID_KERNEL_IMAGE,
    "invalid device function",
    "errorincompatibledriver",
    "vk_error_incompatible_driver",
)

_ACCELERATOR_AMBIGUOUS_FAILURE_MARKERS: tuple[str, ...] = (
    "unspecified launch failure",
    "hip error",
    "rocm error",
    "rocblas error",
    "memory access fault by gpu node",
    # No VK_ERROR_DEVICE_LOST: the Vulkan spec makes it recoverable by recreating the device.
    "errorinitializationfailed",
    "vk_error_initialization_failed",
)

# Windows loader deaths print nothing, so only the exit status shows them.
_WINDOWS_IMAGE_LOAD_FAILURE_STATUSES: tuple[int, ...] = (
    0xC0000135,  # STATUS_DLL_NOT_FOUND: a DLL the image imports is missing
    0xC0000139,  # STATUS_ENTRYPOINT_NOT_FOUND: it is present but the wrong build
    0xC0000142,  # STATUS_DLL_INIT_FAILED: it loaded and its DllMain refused
)

_EXIT_STATUS_RE = re.compile(r"sd-cli exited (-?\d+)")


def output_shows_image_load_failure(text: Optional[str]) -> bool:
    """Also accepts the signed reading of the unsigned NTSTATUS."""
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


# Deliberately omits sd.cpp's "Cannot set backend to CK" warning: working builds print it too.
_ACCELERATOR_RUNTIME_FAILURE_MARKERS: tuple[str, ...] = (
    _ACCELERATOR_DECISIVE_FAILURE_MARKERS + _ACCELERATOR_AMBIGUOUS_FAILURE_MARKERS
)

# Checked BEFORE either predicate: "ROCm error: out of memory" contains "rocm error".
_ACCELERATOR_CAPACITY_FAILURE_MARKERS: tuple[str, ...] = (
    "out of memory",
    "outofmemory",
    "out of device memory",
    "out_of_device_memory",
    "outofdevicememory",
    "out_of_host_memory",
    "outofhostmemory",
    "hiperroroutofmemory",
    "cudaerrormemoryallocation",
    "failed to allocate",
    "cannot allocate memory",
    "memory allocation failed",
    "alloc_failed",
    "allocation failure",
    "insufficient memory",
    "not enough memory",
    # Not the "cannot make enough memory available" warning: completed renders print it too.
    "failed during workspace capacity check",
    "failed during workspace allocation",
    "failed during allocated capacity check",
)


def output_shows_capacity_failure(text: Optional[str]) -> bool:
    if not text:
        return False
    lowered = str(text).lower()
    return any(marker in lowered for marker in _ACCELERATOR_CAPACITY_FAILURE_MARKERS)


# Recoverable by creating a new device, so neither a build strike nor a fatal error.
_VULKAN_DEVICE_LOST_MARKERS: tuple[str, ...] = ("errordevicelost", "vk_error_device_lost")


def output_shows_vulkan_device_lost(text: Optional[str]) -> bool:
    if not text:
        return False
    lowered = str(text).lower()
    return any(marker in lowered for marker in _VULKAN_DEVICE_LOST_MARKERS)


# Must match no failure marker.
_REPEATED_DEVICE_LOSS_HINT = (
    "The GPU lost its Vulkan device twice in a row (usually a driver reset during the render). Try Low VRAM "
    "memory mode, a smaller resolution or a smaller quant, or load the model again to retry on the GPU."
)


def _with_low_vram_budget_hint(state: Any, exc: Exception) -> Exception:
    """Adds the VRAM Budget hint when sd.cpp declined under that setting's cap."""
    # A block split carries its budgets in the offload flags.
    capped = (state.vram_cap and state.device != "vulkan") or (
        "--max-vram" in state.offload_flags
        and _user_budget_reserve_mib(1 << 20, state.vram_fraction) > 0
    )
    if capped and sd_cpp_args_mod.is_vram_refusal_text(str(exc)):
        return RuntimeError(f"{exc} {sd_cpp_args_mod.LOW_VRAM_BUDGET_HINT}")
    return exc


def _device_loss_cpu_fallback_applies(state: Any) -> bool:
    if getattr(state, "device", None) != "vulkan" or getattr(state, "off_torch_device", None):
        return False
    if getattr(state, "gpu_explicit", False):
        return False
    return fallback_accelerator_for("vulkan") == "cpu" and _vulkan_cpu_rung_applies()


def output_shows_accelerator_failure(text: Optional[str]) -> bool:
    if not text:
        return False
    if output_shows_capacity_failure(text):
        return False
    if output_shows_image_load_failure(text):
        return True
    lowered = str(text).lower()
    return any(marker in lowered for marker in _ACCELERATOR_RUNTIME_FAILURE_MARKERS)


def output_shows_decisive_accelerator_failure(text: Optional[str]) -> bool:
    if not text:
        return False
    if output_shows_capacity_failure(text):
        return False
    if output_shows_image_load_failure(text):
        return True
    lowered = str(text).lower()
    return any(marker in lowered for marker in _ACCELERATOR_DECISIVE_FAILURE_MARKERS)


# Imported but not shipped by the Windows ROCm bundle; the AMD HIP SDK provides it.
_WINDOWS_ROCM_HOST_DLLS: tuple[str, ...] = ("hipblas.dll",)
_windows_rocm_skip_logged = False


def _on_windows() -> bool:
    return os.name == "nt"


def windows_rocm_build_mode() -> str:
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
    """File search only: loading hipblas.dll here would clash with torch's rocBLAS."""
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
    if not _on_windows() or not sd_cpp_vulkan_fallback_enabled():
        return False
    mode = windows_rocm_build_mode()
    if mode == "force":
        return False
    return mode == "off" or bool(windows_hip_runtime_missing_dlls())


def _integrated_radeon_prefers_vulkan(accelerator: Optional[str], card: Optional[str]) -> bool:
    """Windows, gfx1151: our Vulkan build drew 1.24x to 1.45x as fast as upstream's ROCm."""
    if windows_rocm_build_mode() != "auto" or not mirror_vulkan_preferred(accelerator, card):
        return False
    try:
        import torch

        from core.inference.host_pinning import device_integrated_status

        # Any graphics card keeps ROCm: all share one installed engine, which must not change per pick.
        count = torch.cuda.device_count()
        return count > 0 and all(device_integrated_status(i) is True for i in range(count))
    except Exception:  # noqa: BLE001
        return False


def _vulkan_was_only_faster() -> bool:
    return _integrated_radeon_prefers_vulkan("rocm", None) and not windows_rocm_build_skipped()


def _old_card_was_picked(card: Optional[str]) -> bool:
    return bool(card) and card.endswith(_NO_CUDA_BUILD)


def _cuda_build_gap(card: Optional[str] = None) -> Optional[str]:
    if _old_card_was_picked(card):
        return "has no code for this graphics card"
    try:
        installer = _installer_module()
        lacks_host = installer.pinned_cuda_lacks_host
        # The higher floor first: a newer card never pays for reading the CUDA line from disk.
        if lacks_host("13") and lacks_host(_install_kwargs("cuda").get("cuda_major")):
            return "has no code for this graphics card"
        if installer.pinned_cuda_needs_newer_driver():
            return "needs NVIDIA driver 550 or newer"
    except Exception as exc:  # noqa: BLE001 -- an unread card keeps the CUDA build
        logger.debug("could not compare the CUDA build with the card: %s", exc)
    return None


def cuda_build_lacks_card(accelerator: Optional[str], card: Optional[str] = None) -> bool:
    return _accelerator_class_of(accelerator) == "cuda" and _cuda_build_gap(card) is not None


_old_nvidia_card_logged = False


def _build_for_old_nvidia_card(card: Optional[str] = None) -> str:
    global _old_nvidia_card_logged
    from core.inference.diffusion_engine_router import nvidia_runs_vulkan_build

    if sd_cpp_vulkan_fallback_enabled() and nvidia_runs_vulkan_build():
        build = "vulkan"
    else:
        # Beside a newer card "cuda" stays: the load then says to choose that card.
        build = "cuda" if _old_card_was_picked(card) else "cpu"
    if not _old_nvidia_card_logged:
        _old_nvidia_card_logged = True
        logger.info(
            "sd_cpp.cuda_skipped: the CUDA stable-diffusion.cpp build %s; using the %s build",
            _cuda_build_gap(card),
            build,
        )
    return build


def refuse_card_without_a_build(ordinal: Optional[int]) -> None:
    card = selected_card_identity(ordinal)
    if _old_card_was_picked(card) and preferred_accelerator("cuda", card) == "cuda":
        refuse_card_older_than_engine(ordinal)


def engine_build_info(
    wanted: Optional[str],
    binary: Optional[str],
    card: Optional[str] = None,
) -> Optional[dict[str, str]]:
    """For the page: the engine's build, when it is not the usual one for the card."""
    if not cuda_build_lacks_card(wanted, card) or _installed_accelerator_of(binary) != "vulkan":
        return None
    return {
        "name": _GRAPHICS_BUILD_NAMES["vulkan"],
        "reason": f"The CUDA build of the engine {_cuda_build_gap(card)}, so the Vulkan build is used.",
    }


def preferred_accelerator(accelerator: Optional[str], card: Optional[str] = None) -> str:
    """Runs first in an ensure ladder, so a crashed build is not installed again."""
    global _windows_rocm_skip_logged
    chosen = accelerator or "auto"
    klass = _accelerator_class_of(accelerator) or chosen
    prefers_vulkan = klass == "rocm" and _integrated_radeon_prefers_vulkan(accelerator, card)
    if prefers_vulkan or (klass == "rocm" and windows_rocm_build_skipped()):
        if not _windows_rocm_skip_logged:
            _windows_rocm_skip_logged = True
            if prefers_vulkan:
                logger.info(
                    "sd_cpp.windows_rocm_skipped: using the Vulkan stable-diffusion.cpp build; it is faster "
                    "than the ROCm build on a Radeon that shares the PC's memory "
                    "(UNSLOTH_SD_CPP_WINDOWS_ROCM=1 to use ROCm)"
                )
            else:
                logger.info(
                    "sd_cpp.windows_rocm_skipped: using the Vulkan stable-diffusion.cpp build; the ROCm "
                    "build needs the AMD HIP SDK 7.x or 10.x runtime (%s), found on neither PATH nor HIP_PATH. "
                    "Install it from %s to use the ROCm build (UNSLOTH_SD_CPP_WINDOWS_ROCM=1 to use it anyway)",
                    ", ".join(windows_hip_runtime_missing_dlls() or _WINDOWS_ROCM_HOST_DLLS),
                    _hip_sdk_url(),
                )
        chosen = klass = "vulkan"
    if cuda_build_lacks_card(klass, card):
        chosen = klass = _build_for_old_nvidia_card(card)
    seen: set[str] = set()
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
    """The pinned mirror ships no ROCm bundle."""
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
    """A half-replaced tree must not be memoised as a failed upgrade, or it gets served."""
    try:
        return isinstance(exc, _installer_module().SupersededBinaryError)
    except Exception:  # noqa: BLE001 -- cannot tell -> an ordinary failure
        return False


def _tree_in_use(backend: Any) -> bool:
    if backend is None:
        return False
    state = getattr(backend, "_state", None)
    if state is not None and getattr(state, "server", None) is not None:
        return True
    if getattr(backend, "_pending_server", None) is not None:
        return True
    if getattr(backend, "_stopping_servers", 0):
        return True  # stop() has not returned: the process is alive
    pool = getattr(backend, "_replicas", None)
    if pool is not None and pool.holds_server():
        return True
    return getattr(backend, "_active_generate_cancel", None) is not None


def _engine_held_by_another_model(what: str) -> bool:
    held = _external_tree_holder_alive() or bool(_tree_readers)
    return held or (what == "clips" and _tree_in_use(_sd_cpp_backend))


def _managed_tree_in_use() -> bool:
    """Replacing a running binary fails (ETXTBSY), so upgrades wait; the unlocked read is deliberate."""
    return _tree_in_use(_sd_cpp_backend) or _external_tree_holder_alive()


# Other backends' processes in the managed tree; weak so they cannot pin it.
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
    root = owning_managed_root(binary)
    if root is None:
        return False
    if _managed_tree_in_use():
        return False
    try:
        mod = _installer_module()
        want = mod.accelerator_class(accelerator)
        if want in _failed_accelerator_upgrades:
            return False
        return _record_mismatch(mod, root, want) and not refused_build_reason(want)
    except Exception:  # noqa: BLE001 -- cannot tell -> keep the existing binary
        return False


def _record_mismatch(mod, root: Path, want: str) -> bool:
    """A CPU target leaves an unrecorded install alone."""
    have = mod.installed_accelerator(root)
    if want == "cpu":
        return have is not None and have != "cpu"
    return have != want


def _superseded_legacy_server(binary: Optional[str], accelerator: str) -> bool:
    """Skips a legacy server only if it mismatches and the current install records ships_server false."""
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
    from core.inference.sd_cpp_cudnn import SD_CPP_FILE_GLOBS
    found = binary_scan.contains_each_or_none(path, [marker.encode()], family = SD_CPP_FILE_GLOBS)
    return None if found is None else found[0]


def binary_carries_marker(
    binary: Optional[str],
    marker: Optional[str],
    *,
    unreadable: bool = True,
) -> bool:
    """Unreadable binaries pass by default, so a failed stat cannot refuse a working host."""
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
    if getattr(fam, "condition_image_mode", "RGB") == "RGBA" and im.mode in ("RGBA", "LA", "P"):
        return im.convert("RGBA")
    return im.convert("RGB")


def _layer_count(fam: Any) -> int:
    return int(getattr(fam, "layer_count", 0) or 0)


def _layered_canvas_size(fam: Any, size: tuple[int, int]) -> tuple[int, int]:
    """Copy of diffusion._layered_canvas; this module never imports torch."""
    import math

    iw, ih = size
    area = float(getattr(fam, "layer_resolution", 640) or 640) ** 2
    ratio = float(iw) / float(max(1, ih))
    width = math.sqrt(area * ratio)
    height = width / ratio
    return max(32, int(round(width / 32)) * 32), max(32, int(round(height / 32)) * 32)


def _keep_layers(items: list, layers: int) -> list:
    """Drop sd.cpp's input reconstruction, the first of each layers + 1 group."""
    if not layers:
        return list(items)
    per = layers + 1
    return [item for i, item in enumerate(items) if i % per]


def _family_reads_vision(fam: Any) -> bool:
    return any(kind == "llm_vision" for _r, _f, kind in getattr(fam, "sd_cpp_text_encoders", ()))


# Marker of builds keeping reference alpha (e112ab5) and no centre-crop (78557f8/e012065).
_REFERENCE_FIDELITY_MARKER = "error: allocate memory for channel promotion"


def _register_sd_cpp_markers() -> None:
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
    reference: bool = False,
    device: Optional[str] = None,
) -> tuple[int, int, list[bytes]]:
    """Older builds need references flattened over white, else transparency becomes noise."""
    import io
    import math

    from PIL import Image

    from core.inference.diffusion_conditioning import (
        check_output_size,
        decode_condition_images,
        edit_start_side,
        fit_photo_to_output,
        match_source_size,
        off_by_rounding,
        reference_output_size,
    )
    from core.inference.diffusion_flux3 import is_flux3_family, match_reference, reference_matches

    images = decode_condition_images(fam, init_image, reference_images, localized_edit)
    if source_sized and _layer_count(fam):
        sw, sh = images[0].size
        snapped = (max(16, int(round(sw / 16)) * 16), max(16, int(round(sh / 16)) * 16))
        width, height = _layered_canvas_size(fam, snapped)
        if images[0].size != (width, height):
            images[0] = images[0].resize((width, height), Image.LANCZOS)
    elif width is None or height is None:
        width, height = (
            reference_output_size(fam, images[0].size, device)
            if reference
            else match_source_size(fam, images[0].size, edit_start_side(fam.name, device))
        )
    check_output_size(fam, int(width), int(height))
    if is_flux3_family(fam) and (len(images) == 1 or width * height <= 1024 * 1024):
        # sd.cpp shrinks a larger photo without smoothing it, which costs detail.
        if reference_matches(images[0].size, width, height):
            images[0] = match_reference(images[0], width, height)
    if getattr(fam, "name", None) == "flux.1-kontext":
        images[0] = fit_photo_to_output(images[0], int(width), int(height))
    if getattr(fam, "edit_output_size", False) and images[0].size != (width, height):
        # Scale it, the padding below would add a white border.
        if off_by_rounding(images[0].size, int(width), int(height), fam.dimension_multiple):
            images[0] = images[0].resize((int(width), int(height)), Image.LANCZOS)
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
    sigmas: Optional[list[float]] = None
    # The picture and its mask at their own size, to put back outside the mask.
    kept: Any = None
    kept_mask: Any = None
    follow_tone: bool = False

    @property
    def size(self) -> tuple[int, int]:
        return self.source.size

    def request_fields(self, steps: int) -> dict[str, Any]:
        return {
            "init_image": _png_data_url(self.source),
            "mask_image": _png_data_url(self.mask) if self.mask is not None else None,
            "strength": 1.0 if self.sigmas else _redraw_request_strength(steps, self.strength),
        }

    def finish(self, image: Any) -> Any:
        if self.kept is None:
            return image
        from core.inference.diffusion_mask import blur_mask, keep_outside_mask, overlay_with_mask

        if self.follow_tone:
            return keep_outside_mask(image, self.kept, self.kept_mask, True)
        soft = blur_mask(self.kept_mask, self.mask_blur)
        return overlay_with_mask(image, self.kept, soft, self.kept_mask)


def _extend_blur(mask: Any) -> int:
    from PIL import ImageOps

    kept = ImageOps.invert(mask).getbbox()
    short = min(kept[2] - kept[0], kept[3] - kept[1]) if kept else 0
    return min(64, round(short * 0.05))


_REFERENCE_EXTENDS = (
    2,
    1,
)


def _widened_sides(mask: Any) -> int:
    kept = mask.convert("L").point(lambda value: 255 * (value < 128)).getbbox()
    if not kept or kept[1] > 0 or kept[3] < mask.height:
        return 0
    return (kept[0] > 0) + (kept[2] < mask.width)


def _extend_reference(fam: Any, redraw: _NativeRedraw) -> Optional[bytes]:
    from core.inference.diffusion_flux3 import FLUX3_KLEIN_FAMILY_NAME

    if fam.name != FLUX3_KLEIN_FAMILY_NAME:
        return None
    if _widened_sides(redraw.kept_mask) not in _REFERENCE_EXTENDS:
        return None
    from PIL import Image

    from core.inference.diffusion_flux3_redraw import extend_reference_size

    small = redraw.source.resize(extend_reference_size(*redraw.size), Image.LANCZOS)
    return _png_bytes(small)


_REDRAW_STRENGTH = {"img2img": 0.75, "inpaint": 1.0, "upscale": 0.35}


def _redraw_steps(steps: int, strength: float) -> int:
    from core.inference.diffusion_hires import RULE_FLOW, steps_run
    return max(1, steps_run(steps, strength, RULE_FLOW))


def _redraw_request_strength(steps: int, strength: float) -> float:
    """sd.cpp runs int(steps * strength) + 1 steps; the -0.5 cancels the extra one on whole products."""
    if strength >= 1.0:
        return strength
    return (_redraw_steps(steps, strength) - 0.5) / max(1, int(steps))


def _upscale_sigmas(shift: Optional[float], steps: int, strength: float) -> Optional[list[float]]:
    from core.inference.diffusion_hires import upscale_schedule
    left = upscale_schedule(shift, steps, strength)
    return left and [*(shift * u / (1.0 + (shift - 1.0) * u) for u in left), 0.0]


def _png_bytes(image: Any) -> bytes:
    import io

    buf = io.BytesIO()
    image.save(buf, format = "PNG", compress_level = 1)
    return buf.getvalue()


def _png_data_url(image: Any) -> str:
    return "data:image/png;base64," + base64.b64encode(_png_bytes(image)).decode("ascii")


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
        picture_to_keep,
    )
    from core.inference.diffusion_conditioning import check_output_size
    from core.inference.image_color import condition_srgb

    source = condition_srgb(decode_b64_image(init_image, mode = "RGB"), in_place = True)
    mask = decode_b64_image(mask_image, mode = "L") if mask_image is not None else None
    multiple = int(getattr(fam, "dimension_multiple", 16) or 16)
    max_side = min(2048, int(getattr(fam, "max_output_side", 2048) or 2048))
    kept = kept_mask = None
    if mask is not None:
        workflow = "inpaint"
        kept = _clamp_max_side(picture_to_keep(init_image, source), max_side)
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
    if mask is not None:
        kept_mask = mask if mask.size == kept.size else mask.resize(kept.size, Image.NEAREST)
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
        kept = kept,
        kept_mask = kept_mask,
    )


def sd_cpp_binary_runs_family(binary: Optional[str], fam: Any) -> bool:
    return binary_carries_marker(binary, getattr(fam, "sd_cpp_arch_marker", None))


def managed_sd_cpp_accelerator() -> Optional[str]:
    try:
        for binary in (find_sd_server_binary(), find_sd_cpp_binary()):
            accelerator = _installed_accelerator_of(binary) if binary else None
            if accelerator:
                return accelerator
    except Exception:  # noqa: BLE001
        pass
    return None


def sd_cpp_binaries_all_cpu() -> bool:
    """Unowned env-path builds may use a GPU, so do not count as CPU."""
    try:
        binaries = [b for b in (find_sd_server_binary(), find_sd_cpp_binary()) if b]
        return bool(binaries) and all(_installed_accelerator_of(b) == "cpu" for b in binaries)
    except Exception:  # noqa: BLE001
        return False


def _installed_accelerator_of(binary: Optional[str]) -> Optional[str]:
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
        fingerprint = None
        if _INVALID_KERNEL_IMAGE in output.lower():
            # The driver is too old for the build: its update lifts the record.
            fingerprint = {**_accelerator_fingerprint(), "libraries": _library_fingerprint()}
        note_accelerator_runtime_failure(
            accelerator, proven = decisive, fingerprint = fingerprint, card = card
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("could not record the sd.cpp accelerator failure: %s", exc)


def note_unlaunchable_accelerator_build(
    binary: Optional[str],
    *,
    source: str = "diffusion",
    card: Optional[str] = None,
) -> None:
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
            accelerator,
            proven = accelerator_probe_failure_is_decisive(accelerator),
            # A driver or library update can make it start, so either lifts the record.
            fingerprint = {**_accelerator_fingerprint(), "libraries": _library_fingerprint()},
            card = card,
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
    check = _install_check()
    if check is not None:
        check()
        _install = functools.partial(_install, check_cancelled = check)
    current = accelerator
    tried: set[str] = set()
    refused: list[str] = []

    def _note_refused(fingerprint: dict) -> None:
        # A library or driver update can fix a loader refusal, so it lifts this record too.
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
            # Beside an old card a pick may switch CUDA and Vulkan builds: keep the archives.
            keep = {"keep_archives": True} if cuda_ordinals_older_than_engine() else {}
            path = _install(**_install_kwargs(current), **keep)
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
            if klass == "vulkan" and "rocm" not in tried and _vulkan_was_only_faster():
                nxt = "rocm"
            elif nxt and _accelerator_class_of(nxt) in tried:
                nxt = fallback_accelerator_for(nxt)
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
        # Keyed on the installed build: a fallback's tag may differ from the pin.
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
    """Runs before any fetch: a cut-short ROCm download records no strike, so every load would retry it."""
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
    """None tells the router to fall back to diffusers. Raises only SdCppCancelled."""
    found = find_sd_cpp_binary()
    usable = bool(found) and _usable_or_discard_managed(found)
    if usable and not _needs_reinstall(found, accelerator):
        return found
    if not allow_install:
        return found
    # Only once a fetch is due: an installed build may carry its runtime beside the binary.
    accelerator = _skip_unloadable_rocm(accelerator)
    with _install_turn():
        found = find_sd_cpp_binary()
        usable = bool(found) and _usable_or_discard_managed(found)
        if usable and not _needs_reinstall(found, accelerator):
            return found
        # A wrong-accelerator binary beats none, so a failed reinstall keeps it.
        fallback = found if usable else None
        try:
            _install = _installer_module().install
        except Exception as exc:  # noqa: BLE001 -- import path / module issues are non-fatal
            logger.warning("sd-cli installer import failed: %s", exc)
            note_native_start_failure(
                NATIVE_FAILURE_INSTALL, f"the sd-cli installer could not be imported: {exc}"
            )
            return fallback
        # The claim covers the download too, or a generation is overwritten mid-run.
        with _tree_claimed_for_install() as claimed:
            if not claimed:
                note_native_start_failure(
                    NATIVE_FAILURE_INSTALL,
                    "the native engine folder is in use by a running generation, so it was not installed yet",
                )
                return fallback
            try:
                path, used = _install_down_the_ladder(_install, accelerator)
                logger.info("sd-cli installed at %s", path)
                _note_if_installed_build_is_dead(str(path), used)
                return str(path)
            except SdCppCancelled:
                raise
            except Exception as exc:  # noqa: BLE001 -- download/extract failure -> fall back
                logger.warning("sd-cli auto-install failed: %s", exc)
                _note_install_failure(exc)
                if _incomplete_tree_replacement(exc):
                    # The partial sweep may have removed the fallback; a fresh POSIX copy lacks its exec bit.
                    refound = find_sd_cpp_binary()
                    return refound if refound and _usable_or_discard_managed(refound) else None
                if fallback is not None and not refused_build_reason(accelerator):
                    _note_failed_upgrade(accelerator)
                    _note_failed_pin_upgrade(accelerator)
                return fallback


def ensure_sd_server_binary(
    *, allow_install: bool = True, accelerator: str = "cpu"
) -> Optional[str]:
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
    with _install_turn():
        found = find_sd_server_binary()
        usable = bool(found) and _usable_or_discard_managed(found)
        if usable and _superseded_legacy_server(found, accelerator):
            return None
        if usable and not _needs_reinstall(found, accelerator):
            return found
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
                return fallback
            try:
                _path, accelerator = _install_down_the_ladder(_install, accelerator)
            except SdCppCancelled:
                raise
            except Exception as exc:  # noqa: BLE001 -- download/extract failure -> fall back
                logger.warning("sd-server auto-install failed: %s", exc)
                _note_install_failure(exc)
                # Also when only the CLI survives: the following ensure_sd_cpp_binary probe would re-download.
                if _incomplete_tree_replacement(exc):
                    # The fallback may name a copy the partial sweep removed.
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
        # The finder may return another accelerator's legacy server; None lets sd-cli run.
        if installed and _needs_reinstall(installed, accelerator):
            return None
        return installed or fallback


def native_variant_reference_refusal(state: Any) -> Optional[str]:
    """sd.cpp has no reference K/V cache (leejet/stable-diffusion.cpp#1341), so KV edits would run wrongly."""
    fam = getattr(state, "family", None)
    if fam is None or not getattr(fam, "pipeline_class_variants", ()):
        return None
    try:
        variant = family_pipeline_class(
            fam,
            getattr(state, "repo_id", None),
            getattr(state, "gguf_filename", None),
            getattr(state, "display_repo_id", None),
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
    repo_id: str
    base_repo: str
    family: DiffusionFamily
    device: str
    files: SdCppModelFiles
    display_repo_id: Optional[str] = None
    vae_format: Optional[str] = None
    native_speed: str = "off"
    offload_flags: tuple[str, ...] = ()
    # The VRAM Budget this load began with, and the --max-vram it gives this server when lowered.
    vram_fraction: Optional[float] = None
    vram_cap: Optional[str] = None
    # False once sd.cpp refused a picture under the limit for other programs' memory: Windows then pages.
    limit_to_room: bool = True
    threads: Optional[int] = None
    sampling_method: Optional[str] = None
    flow_shift: Optional[float] = None
    scheduler: Optional[str] = None
    # The base's shipped sigma grid; None keeps sd.cpp's own schedule.
    sample_sigmas: Optional[tuple[float, ...]] = None
    server: Optional[SdCppServer] = None
    mode: str = "server"
    hf_token: Optional[str] = None
    load_lora_specs: tuple[tuple[str, float], ...] = ()
    resolved: Optional[dict] = None
    gguf_filename: Optional[str] = None
    flux2_inner_dim: Optional[int] = None
    # Accelerator at choice time (None for server); one-shot re-resolves sd-cli and must detect swaps.
    sd_accelerator: Optional[str] = None
    physical_gpu_id: Optional[int] = None
    selected_card: Optional[str] = None
    # UNSLOTH_DIFFUSION_SD_CPP_DEVICE placement; every spawn gets child_env to open only that card.
    off_torch_device: Optional[str] = None
    child_env: tuple[tuple[str, str], ...] = ()
    lora_copies: KeptLoraCopies = field(default_factory = KeptLoraCopies, repr = False, compare = False)
    # User picked the GPU: never silently moved to CPU.
    gpu_explicit: bool = False
    multi_gpu: Optional[dict[str, Any]] = None
    split_physical_gpu_id: Optional[int] = None
    vram_budget: Optional[str] = None
    # Set at load, so status polls never spawn a --help.
    weights_prompt: bool = True
    processor_notice: Optional[str] = None
    engine_build: Optional[dict] = None
    crash_restarted: bool = False

    def spawn_env(self) -> Optional[dict[str, str]]:
        return dict(self.child_env) or None

    def vram_budget_args(self) -> list[str]:
        """Every start of this load's server passes these; a refusal retry's budget is never above the cap."""
        budget = self.vram_budget or self.vram_cap
        return ["--max-vram", budget] if budget else []

    @property
    def placed_ordinal(self) -> Optional[int]:
        """Torch ordinal of the placed card; without it, card-sharing helpers (upsampler) split over all GPUs."""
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
    flags = list(offload)
    if ordinal is None:
        return flags
    device_name = sd_cpp_device_name_for_ordinal(binary, ordinal)
    if device_name is None:
        # `Vulkan0` is not a physical index; pin by card name.
        selected_name, selected_position = physical_card_name(ordinal)
        device_name = vulkan_twin_on_bus(binary, ordinal) or sd_cpp_device_named(
            binary, selected_name, position = selected_position
        )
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
                # Auto-fit would demand the whole model on each listed card.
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
    try:
        from utils.hardware import get_parent_visible_gpu_ids
        visible = [int(i) for i in get_parent_visible_gpu_ids()]
        return visible[int(ordinal)] if 0 <= int(ordinal) < len(visible) else None
    except Exception:  # noqa: BLE001 -- unknown keeps the helpers on every card, as before
        return None


def _backend_devices(committed_flags: tuple[str, ...]) -> set[str]:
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
        # Attributable only if the argv has the resolved pin; a failed probe is no evidence.
        specs = [
            committed_flags[index + 1]
            for index, flag in enumerate(committed_flags[:-1])
            if flag == "--backend"
        ]
        if not any(device_name in spec for spec in specs):
            return None
    return visible[local_ordinal]


# sd.cpp plans renders by the driver's free VRAM, which on a Windows Radeon omits what other programs hold.
_SHARED_GPU_KEEP_FREE_MIB = 1024
# Up to this much held by others, sd.cpp copes alone; a limit makes an edit 7 % slower.
_SHARED_GPU_OTHERS_OK_MIB = 512
_SHARED_GPU_READ_S = 1.0
_shared_gpu_reader: Optional[threading.Thread] = None


def _shared_gpu_held_mib() -> Optional[int]:
    global _shared_gpu_reader
    from core.inference.llama_cpp import _windows_amd_others_bytes

    if _shared_gpu_reader is not None and _shared_gpu_reader.is_alive():
        return None
    found: list[Optional[int]] = []
    reader = threading.Thread(
        target = lambda: found.append(_windows_amd_others_bytes()),
        name = "sd-cpp-gpu-memory",
        daemon = True,
    )
    _shared_gpu_reader = reader
    started = time.monotonic()
    reader.start()
    reader.join(_SHARED_GPU_READ_S)
    held = found[0] if found else None
    logger.debug("sd_cpp.vram_budget: GPU memory read in %.3f s", time.monotonic() - started)
    return None if held is None else held >> 20


def _shared_gpu_vram_cap(binary: Optional[str], flags: Sequence[str]) -> Optional[str]:
    from core.inference import diffusion_memory

    if (
        "--offload-to-cpu" not in flags
        or "--max-vram" in flags
        or sys.platform != "win32"
        or not sd_cpp_args_mod.explicit_vram_budget_enabled()
        or "--max-vram" not in sd_cpp_graph_cut_options(binary)
    ):
        return None
    total = diffusion_memory._system_memory_mib()[0]
    own = diffusion_memory.vulkan_radeon_chip_dedicated_mib()
    if total is None or own is None:
        return None
    others = _shared_gpu_held_mib()
    if others is None or others <= _SHARED_GPU_OTHERS_OK_MIB:
        logger.info("sd_cpp.vram_budget: no limit (other programs hold %s MiB)", others)
        return None
    room = own + total // 2 - others - _SHARED_GPU_KEEP_FREE_MIB
    cap = f"{int(max(room, 1024) / 1024 * 100) / 100:.2f}"
    logger.info("sd_cpp.vram_budget: --max-vram %s (other programs hold %s MiB)", cap, others)
    return cap


def _order_size(
    width: Optional[int],
    height: Optional[int],
    batch_size: int,
    *,
    kind: tuple,
    redraw: Optional[str],
    references: Sequence[str],
    scale: float,
    loras: Any,
) -> Optional[tuple[tuple, int, int]]:
    import base64
    import io

    from PIL import Image

    def pixels(data: str) -> int:
        raw = data.partition(",")[2] if data.startswith("data:") else data
        with Image.open(io.BytesIO(base64.b64decode(raw))) as head:
            return head.width * head.height

    try:
        size = max((width or 0) * (height or 0), pixels(redraw) if redraw else 0)
        kind = (*kind, redraw is not None, tuple(sorted(name for name, _weight in loras or ())))
        return kind, int(size * scale * scale) * max(1, batch_size), sum(map(pixels, references))
    except Exception:  # noqa: BLE001
        return None


def _without_shared_gpu_cap(state: Any, error_text: str) -> Any:
    room_cap = getattr(state.server, "room_cap", None)
    if room_cap and not state.vram_budget and sd_cpp_args_mod.is_vram_refusal_text(error_text):
        logger.warning(
            "sd_cpp.other_programs: the picture does not fit in --max-vram %s; retrying without the limit. Details: %s",
            room_cap,
            error_text[:300],
        )
        return replace(state, limit_to_room = False)
    if state.device != "vulkan" or not state.vram_cap or state.vram_budget:
        return None
    if not sd_cpp_args_mod.is_vram_refusal_text(error_text):
        return None
    logger.warning(
        "sd_cpp.vram_budget: the picture does not fit in --max-vram %s; retrying without the limit. Details: %s",
        state.vram_cap,
        error_text[:300],
    )
    return replace(state, vram_cap = None)


def _image_vram_cap(
    binary: Optional[str],
    device: str,
    cards: Sequence[int],
    flags: Sequence[str],
    fraction: Optional[float],
) -> Optional[str]:
    """``--max-vram`` for a VRAM Budget lowered below the default, else None. ``cards``: torch
    ordinals the server renders on; empty means sd.cpp picks, so the card with the least room
    counts.
    """
    if device == "vulkan":
        # A pinned NVIDIA card does not share the RAM.
        return (
            None if any(card is not None for card in cards) else _shared_gpu_vram_cap(binary, flags)
        )
    if device != "cuda" or fraction is None or _user_budget_reserve_mib(1 << 20, fraction) <= 0:
        return None
    # A block split already carries one budget per card.
    if "--max-vram" in flags or "--max-vram" not in sd_cpp_graph_cut_options(binary):
        return None
    if not sd_cpp_args_mod.explicit_vram_budget_enabled():
        return None
    floor = sd_cpp_args_mod.GRAPH_CUT_MIN_BUDGET_BYTES / float(1 << 30)
    caps: dict[int, float] = {}
    try:
        from core.inference.diffusion_device import torchless_cuda_cards
        from utils.hardware import get_visible_gpu_utilization, gpu_query, hardware

        with gpu_query.fresh_reads():
            readings = torchless_cuda_cards()
            if not readings:
                if not hardware._cuda_order_matches_smi():
                    cards = ()
                readings = get_visible_gpu_utilization(no_context = True).get("devices", [])
        for entry in readings:
            total = entry.get("vram_total_gb", entry.get("memory_total_gb"))
            used = entry.get("vram_used_gb")
            if total is None or used is None:
                continue
            reserve = _user_budget_reserve_mib(int(float(total) * 1024), fraction) << 20
            free = int((float(total) - float(used)) * (1 << 30)) - reserve
            # Too little left still gets the minimum, never no cap.
            caps[int(entry["visible_ordinal"])] = (
                sd_cpp_args_mod.graph_cut_budget_gib(free) or floor
            )
    except Exception as exc:  # noqa: BLE001 -- an unreadable card decides nothing
        logger.debug("sd_cpp.vram_budget: %s", exc)
    chosen = [caps.get(int(card)) for card in cards] or list(caps.values())
    if not chosen or None in chosen:
        logger.info("sd_cpp.vram_budget: no cap, the render card's memory is unreadable")
        return None
    if len(cards) == 2 and "--backend" in flags and _layer_split_supported(binary):
        modules = dict(
            part.split("=", 1) for part in flags[flags.index("--backend") + 1].split(",")
        )
        cap = f"{modules['diffusion']}={chosen[0]:.2f},{modules['te']}={chosen[1]:.2f}"
    else:
        cap = f"{min(chosen):.2f}"
    logger.info("sd_cpp.vram_budget: --max-vram %s (budget %.3f)", cap, fraction)
    return cap


def _memory_policy(memory_mode: Optional[str], cpu_offload: bool) -> str:
    mode = (memory_mode or "").strip().lower()
    if mode == "low_vram":
        return OFFLOAD_SEQUENTIAL
    if mode == "balanced":
        return OFFLOAD_GROUP
    if cpu_offload and mode in ("", "auto"):
        return OFFLOAD_MODEL
    return OFFLOAD_NONE


def _nvidia_smi_card_mib(ordinal: Optional[int]) -> "tuple[Optional[int], Optional[int]]":
    from core.inference.diffusion_device import smi_free_total_mib
    try:
        free, total = smi_free_total_mib(0 if ordinal is None else int(ordinal))
        # A CPU torch lists no CUDA devices; a sole unmasked card is unambiguous.
        if free is None and not ordinal and os.environ.get("CUDA_VISIBLE_DEVICES") is None:
            free, total = _sole_nvidia_card_mib()
        if free is None and ordinal is not None:
            free, total = _torchless_card_mib(int(ordinal))
        return free, total
    except Exception:  # noqa: BLE001 -- a size of "[N/A]" is no reading
        return None, None


def _unmeasured_card_free_mib(
    klass: Optional[str], description: Optional[str], ordinal: Optional[int]
) -> "tuple[Optional[int], Optional[int]]":
    try:
        if klass == "cuda":
            free, total = _nvidia_smi_card_mib(ordinal)
            return (free, total) if free is not None else _ram_of_a_shared_card_mib()
        from core.inference.video_minimax_h3 import amdgpu_vram_reading, vulkan_device_is_amd
        if klass == "vulkan" and vulkan_device_is_amd(description):
            free, total = amdgpu_vram_reading()
            if free is not None:
                return free >> 20, None if total is None else total >> 20
    except Exception:  # noqa: BLE001 -- an unreadable card keeps the offload
        pass
    return None, None


def _ram_of_a_shared_card_mib() -> "tuple[Optional[int], Optional[int]]":
    """(free, total) MiB of a card whose memory is the RAM (DGX Spark): nvidia-smi has no size for it."""
    from core.inference.diffusion_small_host import host_commit_mib, host_ram_mib
    from core.inference.llama_cpp import LlamaCppBackend

    if not LlamaCppBackend._integrated_cuda_selection_is_all_shared(None):
        return None, None
    total, available = host_ram_mib()
    readings = [free for free in (available, host_commit_mib()) if free is not None]
    if not total or not readings:
        return None, None
    # CUDA may say more than the computer has.
    pool = max(LlamaCppBackend._integrated_cuda_pool_total_mib().values(), default = total)
    return min(*readings, pool, total), min(pool, total)


def _torchless_card_mib(ordinal: int) -> "tuple[Optional[int], Optional[int]]":
    from core.inference.diffusion_device import torchless_cuda_cards

    cards = torchless_cuda_cards() or []
    card = cards[ordinal] if 0 <= ordinal < len(cards) else {}
    total, used = card.get("memory_total_gb"), card.get("vram_used_gb")
    if total is None or used is None:
        return None, None
    return int(max(total - used, 0) * 1024), int(total * 1024)


def _nvidia_card_rows() -> "list[tuple[int, int]]":
    """(free, total) MiB of every NVIDIA card, in CUDA's order; empty when a row may not be the CUDA device."""
    from utils.hardware import hardware as hw
    from utils.hardware.nvidia import _is_npu, query_rows

    rows = query_rows("memory.total,memory.used,mig.mode.current,name", timeout = 10)
    rows = [row for row in rows or () if not _is_npu(row[-1])]
    if any(row[2].lower() == "enabled" for row in rows):
        return []
    if len(rows) > 1 and (hw.IS_ROCM or not hw._cuda_order_matches_smi()):
        return []
    sizes = [(int(float(row[0])), int(float(row[1]))) for row in rows]
    return [(max(total - used, 0), total) for total, used in sizes]


def _sole_nvidia_card_mib() -> "tuple[Optional[int], Optional[int]]":
    rows = _nvidia_card_rows()
    return rows[0] if len(rows) == 1 else (None, None)


def _engine_card_free_mib(ordinal: Optional[int]) -> "tuple[Optional[int], Optional[int]]":
    rows = [] if os.environ.get("CUDA_VISIBLE_DEVICES") is not None else _nvidia_card_rows()
    card = int(ordinal or 0)
    return rows[card] if 0 <= card < len(rows) else (None, None)


_CARD_TIE_MIB = 256


def _streamed_room_mib(files: Any) -> int:
    """Free MiB of a card on which the text encoder, the steps and the decode all run while the weights wait in RAM."""
    from core.inference.sd_cpp_multigpu import CARD_RESERVE_MIB, DENOISE_HEADROOM_MIB, file_mib

    steps = file_mib(getattr(files, "diffusion_model", None)) + DENOISE_HEADROOM_MIB
    return CARD_RESERVE_MIB + max(steps, sd_cpp_args_mod.GPU_TE_MIN_FREE_MIB)


def _roomier_nvidia_card(
    files: Any,
    binary: Optional[str],
    planned: Optional[int] = None,
) -> Optional[int]:
    """With weights in RAM the engine takes the first card, not the emptiest; another than it, or than the planned
    one, only if that lacks room."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") is not None:
        return planned
    try:
        free = [row[0] for row in _nvidia_card_rows()]
    except Exception as exc:  # noqa: BLE001
        logger.debug("sd_cpp.placement: NVIDIA cards unreadable: %s", exc)
        return planned
    first = planned or 0
    if len(free) < 2 or first >= len(free):
        return planned
    need = _streamed_room_mib(files)
    best = max(range(len(free)), key = lambda card: (free[card], -card))
    if free[first] >= need or free[best] - free[first] <= _CARD_TIE_MIB:
        return planned
    if sd_cpp_device_name_for_ordinal(binary, best) is None:
        return planned
    logger.info(
        "sd_cpp.placement: graphics card %s (%s MiB free) instead of card %s (%s of %s MiB free)",
        best,
        free[best],
        first,
        free[first],
        need,
    )
    return best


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


# What an edit takes above the denoiser file where that is more than a new picture's room: Qwen-Image-2.1-Turbo
# Q4_K_M (4005 MiB) edited a 1024 px picture with 10,640 MiB in use (Radeon 8060S, Windows, Vulkan).
_EDIT_ABOVE_DENOISER_MIB = {"qwen-image-2.1": 6_635}


def streamed_card_peak_mib(
    files: Any,
    memory_mode: Optional[str],
    ordinal: Optional[int],
    family: Optional[str] = None,
) -> Optional[int]:
    """What a load without PyTorch takes of a graphics card when its weights wait in RAM and pass through the card one
    part at a time, with the text encoder and decode still on the card. None: another plan, or a GPU that shares the RAM."""
    from core.inference.diffusion_engine_router import off_torch_sd_cpp_device
    from core.inference.video_sd_cpp import host_device

    klass = host_device()
    if klass not in ("cuda", "vulkan") or off_torch_sd_cpp_device() is not None:
        return None
    binary = find_sd_server_binary() or find_sd_cpp_binary()
    picked = _picked_vulkan_device(binary, ordinal) if klass == "vulkan" else None
    if klass == "vulkan" and (_vulkan_card_row(binary, picked) or {"is_igpu": True}).get("is_igpu"):
        return None
    description = sd_cpp_listed_device(binary, picked)[1] if klass == "vulkan" else None
    if _memory_policy(memory_mode, True) == OFFLOAD_NONE or _offload_would_exhaust_host_ram(
        files, klass, description, ordinal
    ):
        return None
    room = _streamed_room_mib(files)
    edit = _EDIT_ABOVE_DENOISER_MIB.get(family or "")
    if edit is None:
        return room
    from core.inference.sd_cpp_multigpu import file_mib

    return max(room, file_mib(getattr(files, "diffusion_model", None)) + edit)


_VIDEO_ONLY_FIELDS = ("high_noise_diffusion_model", "embeddings_connectors", "audio_vae")


def _offload_host_spare_mib(files: Any) -> Optional[int]:
    """Host RAM (Windows: commit headroom) left after the weights and host reserve; None when unread."""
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
            for f in ("diffusion_model", "vae", *TEXT_ENCODER_FIELDS, *_VIDEO_ONLY_FIELDS)
        )
        return available - weights - host_reserve_mib(total)
    except Exception as exc:  # noqa: BLE001
        logger.debug("sd_cpp.vae_tile: host RAM unreadable: %s", exc)
        return None


def _cpu_vae_conv_direct(binary: Optional[str]) -> bool:
    if not binary or not sd_cpp_args_mod.sd_cpp_supports_conv_direct_mode(binary):
        return False
    speed = sd_cpp_args_mod.native_speed_flags(
        sd_cpp_args_mod.NATIVE_SPEED_DEFAULT, ("--vae-on-cpu",), binary_accelerator(binary), binary
    )
    return "off" not in speed


_RAM_SETTLE_S = 2.0


def _settled_host_spare_mib(
    files: Any,
    cancel_event: threading.Event,
    need_mib: int = 0,
) -> Optional[int]:
    """Re-read while short: an evicted model's memory is still being returned."""
    spare = _offload_host_spare_mib(files)
    deadline = time.monotonic() + _RAM_SETTLE_S
    while spare is not None and spare < need_mib and time.monotonic() < deadline:
        if cancel_event.wait(0.25):
            break
        spare = _offload_host_spare_mib(files)
    return spare


_SHARED_GPU_COMPUTE_MIB = 3072
# --params-backend ends auto-fit, which would load an encoder bigger than free RAM.
_SHARED_GPU_FLAGS = ("--clip-on-cpu", "--params-backend", "te=cpu")


def _shared_gpu_flags(
    files: Any,
    binary: Optional[str],
    device: Optional[str],
    cancel_event: threading.Event,
    family: Optional[str] = None,
    ordinal: Optional[int] = None,
) -> tuple[str, ...]:
    from core.inference.diffusion_memory import free_apu_dedicated_mib, small_windows_radeon_pc
    from core.inference.host_pinning import rocm_is_integrated

    if device != "cuda" or not rocm_is_integrated(ordinal):
        return ()
    if not sd_cpp_args_mod.sd_cpp_supports_flag(binary, "--params-backend"):
        return ()
    # sd.cpp may drop flash attention on Vulkan at each start: 4 GB more at 1024 px.
    vulkan = binary_accelerator(binary) == "vulkan"
    attention = (sd_cpp_args_mod.LEGACY_DIFFUSION_FA,) if vulkan else ()
    if small_windows_radeon_pc():
        # On Windows a mapped file counts beside the GPU's copy, so no --mmap.
        logger.info(
            "sd_cpp.placement: the GPU shares 16 GB of RAM; the text encoder runs on the processor"
        )
        return _SHARED_GPU_FLAGS + attention + _shared_gpu_vae_tile(files, binary, family, ordinal)
    mapped = _SHARED_GPU_FLAGS + ("--mmap",)
    if not sd_cpp_args_mod.gpu_offload_maps_weights(binary, mapped):
        return ()
    own = free_apu_dedicated_mib(ordinal)
    spare = _settled_host_spare_mib(files, cancel_event, _SHARED_GPU_COMPUTE_MIB - own)
    if spare is not None:
        spare += own
    if spare is None or spare >= _SHARED_GPU_COMPUTE_MIB:
        return ()
    logger.info(
        "sd_cpp.placement: the GPU shares the RAM and %s MiB are missing for all weights; the text encoder runs on "
        "the processor from its file",
        _SHARED_GPU_COMPUTE_MIB - spare,
    )
    if sys.platform == "win32" and spare >= 0:
        # The weights fit without mapping, which on Windows counts them a second time.
        mapped = _SHARED_GPU_FLAGS
    return mapped + attention + _shared_gpu_vae_tile(files, binary, family, ordinal)


def _shared_gpu_vae_tile(
    files: Any,
    binary: Optional[str],
    family: Optional[str],
    ordinal: Optional[int],
    free_mib: Optional[int] = None,
) -> tuple[str, ...]:
    try:
        from core.inference.diffusion_memory import shared_gpu_room_mib
        from core.inference.sd_cpp_multigpu import TEXT_ENCODER_FIELDS, file_mib

        encoders = sum(file_mib(getattr(files, f, None)) for f in TEXT_ENCODER_FIELDS)
        vae = file_mib(getattr(files, "vae", None))
        room = shared_gpu_room_mib(
            file_mib(files.diffusion_model) + vae, encoders, ordinal, free_mib
        )
        if room is None or not sd_cpp_args_mod.sd_cpp_vae_tile_size_in_pixels(binary):
            return ()
        tile = sd_cpp_args_mod.gpu_vae_tile_size(
            room, vae, whole_tiles = sd_cpp_args_mod.whole_vae_tiles(family, "vulkan", binary)
        )
    except Exception as exc:  # noqa: BLE001 -- sd.cpp retries a refused decode in tiles
        logger.debug("sd_cpp.vae_tile: shared memory unreadable: %s", exc)
        return ()
    return ("--vae-tiling", "--vae-tile-size", str(tile or sd_cpp_args_mod.VAE_SMALL_TILE))


def _vulkan_chip_flags(
    offload: tuple[str, ...],
    files: Any,
    binary: Optional[str],
    device: Optional[str],
    cancel_event: threading.Event,
    family: Optional[str],
) -> tuple[str, ...]:
    """``_shared_gpu_flags`` for a Radeon in the processor that only the Vulkan engine drives. The offload keeps a
    copy of the weights in RAM beside the GPU's, which is the same memory here. Empty keeps the offload."""
    from core.inference.diffusion_memory import _user_budget_reserve_mib, small_windows_radeon_pc
    from core.inference.sd_cpp_multigpu import file_mib
    from core.inference.video_minimax_h3 import vulkan_device_is_amd

    if (
        device != "vulkan"
        or offload[:2] != ("--offload-to-cpu", "--clip-on-cpu")
        or not sd_cpp_args_mod.sd_cpp_supports_flag(binary, "--params-backend")
    ):
        return ()
    if sys.platform == "win32":
        spare = _settled_host_spare_mib(files, cancel_event) if small_windows_radeon_pc() else None
        if spare is None or spare < 0:
            return ()  # Other PCs are not measured; weights that do not fit are mapped, as before.
        flags = _SHARED_GPU_FLAGS
    else:
        flags = _SHARED_GPU_FLAGS + ("--mmap",)
        if not sd_cpp_args_mod.gpu_offload_maps_weights(binary, flags):
            return ()
        spare = _settled_host_spare_mib(files, cancel_event, _SHARED_GPU_COMPUTE_MIB)
        if spare is None or spare >= _SHARED_GPU_COMPUTE_MIB:
            return ()
    row = _vulkan_card_row(binary)
    if row is None or not row.get("is_igpu") or not vulkan_device_is_amd(row.get("name")):
        return ()
    free = int(row["free_mib"])
    on_chip = file_mib(files.diffusion_model) + file_mib(getattr(files, "vae", None))
    if on_chip > free or _user_budget_reserve_mib(free) > 0:
        return ()
    logger.info(
        "sd_cpp.placement: the GPU shares the RAM and %s MiB stay free beside all weights; no second copy of them",
        spare,
    )
    tile = _shared_gpu_vae_tile(files, binary, family, None, free)
    return flags + (sd_cpp_args_mod.LEGACY_DIFFUSION_FA,) + tile


def _commit_saving_flags(
    flags: tuple[str, ...],
    files: Any,
    binary: Optional[str],
    device: str,
    cancel_event: threading.Event,
    family: Optional[str] = None,
    ordinal: Optional[int] = None,
) -> tuple[str, ...]:
    from . import sd_cpp_windows_room as windows_room
    from .diffusion_memory import _windows_commit_room_for_blocks_mib
    from .diffusion_small_host import host_ram_mib
    from .llama_cpp import _NVIDIA_GPU_NAME_RE
    from utils.hardware import get_parent_visible_gpu_ids
    from utils.hardware import hardware as hw

    try:
        # PyTorch for Radeon also calls its device "cuda".
        if (device == "cuda" and hw.IS_ROCM) or (
            room := _windows_commit_room_for_blocks_mib()
        ) is None:
            return ()
        weights = windows_room.weights_of(files, family)
        beside = windows_room.ENGINE_MIB[device] + windows_room.RESERVE_MIB
        if room >= windows_room.most(weights) + beside:
            return ()
        if not weights.denoiser or (ordinal is None and len(get_parent_visible_gpu_ids()) > 1):
            return ()
        if device == "vulkan":
            row = _vulkan_card_row(binary, _picked_vulkan_device(binary, ordinal))
            if row is None or row.get("is_igpu"):
                return ()
            if not _NVIDIA_GPU_NAME_RE.search(str(row.get("name") or "")):
                return ()
            free = int(row["free_mib"])
        else:
            free, _total = _unmeasured_card_free_mib("cuda", None, ordinal)
            if free is None and ordinal is not None:
                free, _total = _engine_card_free_mib(ordinal)
        if free is None:
            return ()
        if "--offload-to-cpu" in flags:
            needs = windows_room.offload_needs(weights, flags)
        elif flags[:3] == _CUDA_RESIDENT_START:
            needs = windows_room.resident_needs(weights)
        elif not flags:
            if (ram := host_ram_mib()[1]) is None:
                return ()
            needs = windows_room.own_placement_needs(weights, free, ram)
        else:
            return ()
        needs += beside
        deadline = time.monotonic() + _RAM_SETTLE_S
        while room < needs and time.monotonic() < deadline and not cancel_event.wait(0.25):
            if (room := _windows_commit_room_for_blocks_mib()) is None:
                return ()
        if room >= needs:
            return ()
        if not flags:
            offload = _offload_vae_flags(
                OFFLOAD_MODEL, files, binary, device, ordinal, family = family
            )
        else:
            offload = flags if "--offload-to-cpu" in flags else ("--offload-to-cpu", *flags)
        saving = windows_room.smallest(weights, offload, room - windows_room.ENGINE_MIB[device])
        if not sd_cpp_args_mod.gpu_offload_maps_weights(binary, saving):
            return ()
    except Exception as exc:  # noqa: BLE001
        logger.debug("sd_cpp.windows_room: not answered (%r)", exc)
        return ()
    logger.info(
        "sd_cpp.placement: RAM plus page file have %s MiB free and this load needs %s MiB; the weights are read "
        "from their files instead (--mmap)",
        room,
        needs,
    )
    return saving


def _with_mmap_when_ram_short(
    offload: Any,
    files: Any,
    binary: Optional[str],
    device: Optional[str],
    cancel_event: threading.Event,
    family: Optional[str] = None,
    ordinal: Optional[int] = None,
    automatic: bool = False,
) -> tuple[str, ...]:
    """Call once the old model is gone, so the RAM reading sees the memory it freed."""
    flags = tuple(offload or ())
    if not flags:
        shared = _shared_gpu_flags(files, binary, device, cancel_event, family, ordinal)
        if shared or not automatic:
            return shared
    if automatic and device in ("cuda", "vulkan"):
        saving = _commit_saving_flags(flags, files, binary, device, cancel_event, family, ordinal)
        if saving:
            return saving
    if device == "cpu" or "--offload-to-cpu" not in flags or "--mmap" in flags:
        return flags
    if automatic:
        shared = _vulkan_chip_flags(flags, files, binary, device, cancel_event, family)
        if shared:
            return shared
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
    """None means 256 px tiles."""
    if not sd_cpp_args_mod.sd_cpp_vae_tile_size_in_pixels(binary):
        return None
    spare = _offload_host_spare_mib(files)
    # The rows hold only for a direct-conv decode; im2col needs over twice the memory (1536 px: 15 GB).
    direct = sys.platform != "darwin" and _cpu_vae_conv_direct(binary)
    whole = sd_cpp_args_mod.whole_vae_tiles(family, "cpu", binary) if direct else ()
    size = sd_cpp_args_mod.cpu_vae_tile_size(spare, whole_tiles = whole)
    logger.info("sd_cpp.vae_tile: CPU VAE tile %s px (spare host RAM %s MiB)", size or 256, spare)
    return size


_GPU_VAE_CLASSES = ("cuda", "vulkan")


def _offload_on_apple_metal(klass: Optional[str]) -> bool:
    """The macOS bundle is recorded as ``cpu``."""
    if (klass or "cpu") not in ("cpu", "metal"):
        return False
    try:
        return sd_cpp_args_mod._runs_on_apple_metal()
    except Exception:  # noqa: BLE001 -- unsure keeps the CPU VAE
        return False


VULKAN_CARD_READING_ENV = "UNSLOTH_SD_CPP_VULKAN_CARD_READING"
_IGPU_SMALL_SHARE_MIB = 8192
# Left free beside the weights: a 2048 px picture took up to 10.5 GB with a decode in one piece.
_IGPU_RESIDENT_ROOM_MIB = 12288
# A GPU encoder changes the picture; a 2048 px decode in one piece took 6 GB of the RAM left to Windows.
_IGPU_RESIDENT_FLAGS = (
    *_SHARED_GPU_FLAGS,
    sd_cpp_args_mod.LEGACY_DIFFUSION_FA,
    "--vae-tiling",
    "--vae-tile-size",
    str(sd_cpp_args_mod.GPU_VAE_TILE_SIZES[0]),
)


def _vulkan_card_row(binary: Optional[str], device_name: Optional[str] = None) -> Optional[dict]:
    if not binary or (os.environ.get(VULKAN_CARD_READING_ENV) or "").strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    ):
        return None
    try:
        from core.inference.llama_cpp import LlamaCppBackend
        rows = [r for r in LlamaCppBackend._run_vulkan_probe(binary) or () if r.get("type_known")]
    except Exception as exc:  # noqa: BLE001 -- a failed reading keeps the CPU VAE
        logger.debug("sd_cpp.vae_gpu: Vulkan card unreadable: %s", exc)
        return None
    if device_name:
        row = next((r for r in rows if f"Vulkan{r.get('index')}" == device_name), None)
    else:
        row = next((r for r in rows if not r.get("is_igpu")), rows[0] if rows else None)
    return row if row is not None and row.get("free_mib") else None


def _picked_vulkan_device(binary: Optional[str], ordinal: Optional[int]) -> Optional[str]:
    return None if ordinal is None else sd_cpp_device_name_for_ordinal(binary, ordinal)


def _radeon_of_several_mib(row: Optional[dict]) -> "Optional[tuple[int, Optional[int]]]":
    from core.inference.video_minimax_h3 import amdgpu_vram_reading, vulkan_device_is_amd

    if row is None or not row.get("pci_id") or not vulkan_device_is_amd(row.get("name")):
        return None
    free, total = amdgpu_vram_reading(row["pci_id"])
    return None if free is None else (free >> 20, None if total is None else total >> 20)


def _igpu_reserved_mib() -> int:
    try:
        if sys.platform == "win32":
            from core.inference.llama_cpp import LlamaCppBackend
            size = LlamaCppBackend._igpu_dedicated_memory_bytes(ordinals_are_vulkan = True)
        else:
            from core.inference.video_minimax_h3 import amdgpu_vram_reading
            size = amdgpu_vram_reading()[1]
    except Exception as exc:  # noqa: BLE001
        logger.debug("sd_cpp.placement: reserved GPU memory unreadable: %s", exc)
        return 0
    mib = int(size or 0) >> 20
    return mib if mib > _IGPU_SMALL_SHARE_MIB else 0


def _igpu_reserved_free_mib(row: dict, reserved: int) -> int:
    """The driver's figures add the shared RAM; all use is taken to be in the reserved part."""
    shared = max(0, int(row.get("total_mib") or 0) - reserved)
    return max(0, min(reserved, int(row["free_mib"]) - shared))


def _vulkan_card_free_mib(
    binary: Optional[str],
    files: Any,
    read: Optional[Callable[[Optional[str]], Optional[dict]]] = None,
) -> "tuple[Optional[int], Optional[int]]":
    row = (read or _vulkan_card_row)(binary)
    if row is None:
        return None, None
    if not row.get("is_igpu"):
        return int(row["free_mib"]), int(row.get("total_mib") or 0) or None
    spare = _offload_host_spare_mib(files)
    return (None, None) if spare is None else (min(int(row["free_mib"]), max(0, spare)), None)


def _igpu_reserved_holds_model(
    files: Any,
    binary: Optional[str],
    read: Optional[Callable[[Optional[str]], Optional[dict]]] = None,
) -> bool:
    from core.inference.diffusion_memory import _user_budget_reserve_mib
    from core.inference.sd_cpp_multigpu import file_mib
    from core.inference.video_minimax_h3 import vulkan_device_is_amd

    reserved = _igpu_reserved_mib()
    if not reserved or not sd_cpp_args_mod.gpu_vae_tile_size(reserved, 0):
        return False
    row = (read or _vulkan_card_row)(binary)
    # On Linux the reserved memory can be a Radeon's beside the Intel GPU sd.cpp uses.
    if row is None or not row.get("is_igpu") or not vulkan_device_is_amd(row.get("name")):
        return False
    if (
        _user_budget_reserve_mib(reserved) > 0
        or not sd_cpp_args_mod.sd_cpp_supports_flag(binary, "--params-backend")
        or not sd_cpp_args_mod.sd_cpp_vae_tile_size_in_pixels(binary)
    ):
        return False
    dit = file_mib(getattr(files, "diffusion_model", None))
    weights = dit + file_mib(getattr(files, "vae", None))
    free = _igpu_reserved_free_mib(row, reserved)
    spare = _offload_host_spare_mib(files)
    if not dit or spare is None or spare + weights < 0:
        return False
    fits = weights + _IGPU_RESIDENT_ROOM_MIB <= free
    logger.info(
        "sd_cpp.placement: %s MiB of weights %s the %s MiB free in the GPU's own %s MiB",
        weights,
        "stay in" if fits else "do not fit",
        free,
        reserved,
    )
    return fits


KEEP_ON_CARD_ENV = "UNSLOTH_SD_CPP_KEEP_ON_CARD"
# Left free beside the weights with CARD_RESERVE_MIB. FLUX.2 klein at 2048 px with two reference photos takes
# 7132 MiB for its steps; the tile size already leaves the room of its own decode.
_CARD_RESIDENT_ROOM_MIB = 8192


def _weights_on_card(flags: Any) -> bool:
    """A plan without a CUDA pin whose denoiser and VAE stay on the GPU while the text encoder waits in RAM."""
    flags = tuple(flags or ())
    n = 1 if flags[:1] == _SHARED_GPU_FLAGS[:1] else 0
    return flags[n : n + 2] == _SHARED_GPU_FLAGS[1:]


def _weights_off_card(state: Any) -> Any:
    flags = tuple(getattr(state, "offload_flags", ()) or ())
    if _cuda_resident(state):
        return replace(state, offload_flags = ("--offload-to-cpu", *flags))
    if getattr(state, "device", None) != "vulkan" or not _weights_on_card(flags):
        return state
    n = 1 if flags[:1] == _SHARED_GPU_FLAGS[:1] else 0
    return replace(state, offload_flags = ("--offload-to-cpu", *flags[:n], *flags[n + 2 :]))


# Only an automatic offload plan without its first flag starts like this.
_CUDA_RESIDENT_START = (sd_cpp_args_mod.LEGACY_DIFFUSION_FA, "--vae-tiling", "--vae-tile-size")
# What a 2048 px picture, the largest the page offers, takes above the weights (RTX 5090, sd-server's peak).
_CUDA_LARGEST_PICTURE_MIB = {"flux.2-klein": 12_000, "z-image": 13_500}


def _cuda_resident(state: Any) -> bool:
    flags = tuple(getattr(state, "offload_flags", ()) or ())
    return getattr(state, "device", None) == "cuda" and flags[:3] == _CUDA_RESIDENT_START


def _picture_model_resident(state: Any) -> bool:
    return _cuda_resident(state) or _weights_on_card(getattr(state, "offload_flags", ()))


def _reports_offload(state: Any) -> bool:
    if _picture_model_resident(state) and "--vae-on-cpu" not in state.offload_flags:
        return False
    return bool(without_device_backend_flags(state.offload_flags))


def _cuda_resident_flags(
    offload: Sequence[str],
    files: Any,
    binary: Optional[str],
    family: Optional[str],
    ordinal: Optional[int],
) -> Optional[tuple[str, ...]]:
    """Offload flags minus the CPU copies if the card has room for the model and a picture; else None. Not beside other models."""
    from core.inference.diffusion_memory import _user_budget_reserve_mib
    from core.inference.sd_cpp_multigpu import CARD_RESERVE_MIB, TEXT_ENCODER_FIELDS, file_mib
    from utils.hardware import get_parent_visible_gpu_ids
    from utils.multi_model_settings import get_multi_model_mode

    flags = tuple(offload)
    if (
        (os.environ.get(KEEP_ON_CARD_ENV) or "").strip().lower() in ("0", "off", "false", "no")
        or flags[:4] != ("--offload-to-cpu", *_CUDA_RESIDENT_START)
        or get_multi_model_mode() != "off"
        # A mask that lists several cards: the reading below would be the first one's alone.
        or (ordinal is None and len(get_parent_visible_gpu_ids()) > 1)
    ):
        return None
    free, total = _unmeasured_card_free_mib("cuda", None, ordinal)
    if free is None and ordinal is not None:
        free, total = _engine_card_free_mib(ordinal)
    dit, vae = (file_mib(getattr(files, f, None)) for f in ("diffusion_model", "vae"))
    if free is None or not dit or _user_budget_reserve_mib(total or free) > 0:
        return None
    weights = dit + vae + sum(file_mib(getattr(files, f, None)) for f in TEXT_ENCODER_FIELDS)
    room = int(free) - CARD_RESERVE_MIB - weights
    largest = _CUDA_LARGEST_PICTURE_MIB.get(family or "")
    if largest and flags[4] == "2048" and sd_cpp_args_mod.vae_attn_chunked(binary):
        fits = room >= largest
    else:
        tile = sd_cpp_args_mod.gpu_vae_tile_size(
            room + vae, vae, whole_tiles = sd_cpp_args_mod.whole_vae_tiles(family, "cuda", binary)
        )
        fits = room >= _CARD_RESIDENT_ROOM_MIB and str(tile) == flags[4]
    logger.info(
        "sd_cpp.placement: %s MiB of weights %s the %s MiB free on the graphics card",
        weights,
        "stay in" if fits else "are copied for each picture: too little room beside them in",
        free,
    )
    return flags[1:] if fits else None


def _card_ran_out(error_text: str) -> bool:
    return sd_cpp_args_mod.is_vram_refusal_text(error_text) or sd_cpp_args_mod.is_device_oom_text(
        error_text
    )


def _card_resident_flags(
    offload: Sequence[str],
    files: Any,
    binary: Optional[str],
    family: Optional[str],
    read: Callable[[Optional[str]], Optional[dict]],
) -> Optional[tuple[str, ...]]:
    """The offload plan without its copy of the weights at each picture, for a Vulkan card that holds them.
    The text encoder and the tiles stay as they are, so the picture does too. None keeps the offload."""
    from core.inference.diffusion_memory import _user_budget_reserve_mib
    from core.inference.sd_cpp_multigpu import CARD_RESERVE_MIB, file_mib

    flags = tuple(offload)
    if (
        (os.environ.get(KEEP_ON_CARD_ENV) or "").strip().lower() in ("0", "off", "false", "no")
        or flags[:1] != ("--offload-to-cpu",)
        or "--vae-on-cpu" in flags
        or "--vae-tile-size" not in flags
        or not sd_cpp_args_mod.sd_cpp_supports_flag(binary, "--params-backend")
    ):
        return None
    row = read(binary)
    if row is None or row.get("is_igpu"):
        return None
    free, total = int(row["free_mib"]), int(row.get("total_mib") or 0)
    dit, vae = (file_mib(getattr(files, f, None)) for f in ("diffusion_model", "vae"))
    if not dit or _user_budget_reserve_mib(total or free) > 0:
        return None
    room = free - CARD_RESERVE_MIB - dit
    tile = sd_cpp_args_mod.gpu_vae_tile_size(
        room, vae, whole_tiles = sd_cpp_args_mod.whole_vae_tiles(family, "vulkan", binary)
    )
    fits = (
        room - vae >= _CARD_RESIDENT_ROOM_MIB
        and str(tile) == flags[flags.index("--vae-tile-size") + 1]
    )
    logger.info(
        "sd_cpp.placement: %s MiB of weights %s the %s MiB free on the graphics card",
        dit + vae,
        "stay in" if fits else "are copied for each picture: too little room beside them in",
        free,
    )
    if not fits:
        return None
    n = 2 if "--clip-on-cpu" in flags[1:2] else 1
    return (*flags[1:n], *_SHARED_GPU_FLAGS[1:], *flags[n:])


def _offload_card_limit_mib(
    klass: Optional[str],
    description: Optional[str],
    ordinal: Optional[int],
    reading: "Optional[tuple[Optional[int], Optional[int]]]" = None,
) -> Optional[int]:
    """Free MiB less the card reserve or a larger VRAM Budget one, read without device context; None if unread."""
    if klass not in _GPU_VAE_CLASSES:
        return None
    try:
        from core.inference.diffusion_memory import _user_budget_reserve_mib
        from core.inference.sd_cpp_multigpu import CARD_RESERVE_MIB

        free, total = reading or _unmeasured_card_free_mib(klass, description, ordinal)
        if free is None and klass == "cuda":
            free, total = _engine_card_free_mib(ordinal)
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
    off_torch_vulkan: bool = False,
    read: Optional[Callable[[Optional[str]], Optional[dict]]] = None,
) -> list[str]:
    """sd.cpp evicts the denoiser's card copies to decode, so the VAE may use the card's free VRAM."""
    if policy not in (OFFLOAD_MODEL, OFFLOAD_SEQUENTIAL):
        return offload_flags(policy)
    limit = vae = gpu_tile = None
    decode_only = False
    whole: tuple = ()
    metal = _offload_on_apple_metal(klass)
    if (klass in _GPU_VAE_CLASSES or metal) and sd_cpp_args_mod.sd_cpp_vae_tile_size_in_pixels(
        binary
    ):
        row = (read or _vulkan_card_row)(binary) if off_torch_vulkan else None
        if metal:
            limit = _offload_host_spare_mib(files)
        elif row is None or not row.get("is_igpu"):
            limit = _offload_card_limit_mib(
                klass, description, ordinal, _radeon_of_several_mib(row)
            )
            if (
                limit is not None
                and klass == "cuda"
                # A size from nvidia-smi is memory of the card's own, also on an RTX Spark.
                and _nvidia_smi_card_mib(ordinal)[0] is None
                and _ram_of_a_shared_card_mib()[0] is not None
            ):
                # The weights wait in the same memory.
                spare = _offload_host_spare_mib(files)
                limit = limit if spare is None else min(limit, spare)
        # An integrated card reports the little it reserves, but renders from the RAM: read below.
        if limit is None and off_torch_vulkan:
            limit = _offload_card_limit_mib(
                klass, description, ordinal, _vulkan_card_free_mib(binary, files, read)
            )
            decode_only = limit is not None
        try:
            from core.inference.sd_cpp_multigpu import file_mib
            vae = file_mib(getattr(files, "vae", None))
        except Exception:  # noqa: BLE001
            vae = None
        # Vulkan whole decode only on sd.cpp#113 builds: without it, gfx1151 runs it slower than 1024 px tiles.
        whole = sd_cpp_args_mod.whole_vae_tiles(family, "metal" if metal else klass, binary)
        gpu_tile = sd_cpp_args_mod.gpu_vae_tile_size(limit, vae, whole_tiles = whole)
    if metal:
        te_gpu = sd_cpp_args_mod.metal_te_fits(family, limit, vae, gpu_tile, whole)
    else:
        # A card read through the Vulkan library only decodes: klein's encode changed pictures there.
        te_gpu = bool(gpu_tile) and not decode_only and sd_cpp_args_mod.gpu_te_fits(limit)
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
    """A GPU VAE tile was sized from the card's free VRAM: drop it and move the VAE to the CPU."""
    if _weights_on_card(flags):
        return []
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


def _steps_only_on_card(state: Any) -> Any:
    """For a lost Vulkan device: same object unless an offload load also encoded or decoded on the card."""
    flags = list(getattr(state, "offload_flags", ()) or ())
    resident = _weights_on_card(flags)
    if (
        getattr(state, "device", None) != "vulkan"
        or not (resident or "--offload-to-cpu" in flags)
        or "--vae-tile-size" not in flags
        or {"--vae-on-cpu", "--backend"} & set(flags)
    ):
        return state
    files, binary = state.files, getattr(state.server, "binary", None)
    if resident:
        at = flags.index("--vae-tile-size")
        size = _cpu_vae_tile_size(files, binary, getattr(state.family, "name", None))
        flags[at : at + 2] = ["--vae-tile-size", str(int(size))] if size else []
        return replace(state, offload_flags = (*flags, "--vae-on-cpu"))
    moved = _cpu_backend_offload(flags, files, binary, getattr(state.family, "name", None))
    if "--mmap" in flags:
        moved.append("--mmap")
    return replace(state, offload_flags = tuple(moved))


def _native_speed_for(speed_mode: Optional[str]) -> str:
    mode = (speed_mode or "off").strip().lower()
    return mode if mode in ("default", "max") else "off"


@dataclass
class _SdLoading:
    repo_id: str
    base_repo: str
    asset_repos: tuple[str, ...] = ()
    expected_bytes: int = 0
    downloaded_bytes: int = 0
    error: Optional[str] = None
    off_torch_device: Optional[str] = None
    # (fetch repo, filename) -> (blob key, size)
    inflight_files: dict[tuple[str, str], tuple[str, int]] = field(default_factory = dict)
    # Partial bytes on disk at fetch start; not counted as progress.
    inflight_baseline: dict[str, int] = field(default_factory = dict)
    # Highest count reported: a file's partial vanishes just before its full size is added.
    reported_bytes: int = 0


@dataclass
class _SdGen:
    total_steps: int
    step: int = 0
    first_step_at: float = 0.0
    eta_seconds: Optional[float] = None
    # Steps per sampling pass; empty means one pass of total_steps.
    passes: tuple[int, ...] = ()
    pass_index: int = 0
    pass_offset: int = 0
    preview: Optional[str] = None
    preview_seq: int = 0


def _batch_gen(passes: tuple[int, ...], batch_size: Any) -> _SdGen:
    # A 1-step pass prints only "1/1", so nothing marks the next image: track one image.
    if min(passes) > 1:
        passes = passes * max(1, int(batch_size or 1))
    return _SdGen(total_steps = sum(passes), passes = passes if len(passes) > 1 else ())


def _only_shares_the_ram(state: Any) -> bool:
    """An offload on a PC whose every Vulkan device is a chip with the RAM as its memory: the copy per request stays
    inside the RAM (Ryzen AI Max, FLUX.2 klein: 0.9 to 1.9% for four). Mapped files may be read
    from the disk again, so they do not count."""
    flags = tuple(state.offload_flags or ())
    if state.device != "vulkan" or "--offload-to-cpu" not in flags or "--mmap" in flags:
        return False
    binary, index = getattr(state.server, "binary", None), 0
    while (uma := sd_cpp_vulkan_device_is_uma(binary, f"Vulkan{index}", probe = False)) is not None:
        if not uma:
            return False
        index += 1
    return index > 0


def _batch_one_by_one(state: Any) -> bool:
    """One request per image is free only while the server's weights stay on their device."""
    if os.environ.get("UNSLOTH_SD_CPP_BATCH_ONE_BY_ONE", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    if state.vram_budget is not None:
        return False
    shares_ram = _only_shares_the_ram(state)
    if (
        without_device_backend_flags(state.offload_flags)
        and not _picture_model_resident(state)
        and not shares_ram
    ):
        return False
    # Short of memory, the engine rereads what it dropped or could not place for every request.
    if getattr(state.server, "model_dropped", False):
        return False
    if state.device == "cpu" or shares_ram or _weights_on_card(state.offload_flags):
        # With the encoder in RAM the engine names no placement; it keeps the encoded prompt for the next request.
        return True
    return getattr(state.server, "weights_on_device", None) is True


def _estimate_eta(total_steps: int, step: int, first_step_at: float, now: float) -> Optional[float]:
    steps_since_first = step - 1
    if not first_step_at or steps_since_first <= 0:
        return None
    per_step = (now - first_step_at) / steps_since_first
    return max(0.0, (total_steps - step) * per_step)


def _family_rng_kwargs(fam: Any) -> dict[str, str]:
    rng = getattr(fam, "sd_cpp_rng", None)
    return {"rng": rng} if rng else {}


def _family_metal_vae_conv_direct(fam: Any) -> bool:
    return sys.platform == "darwin" and bool(getattr(fam, "sd_cpp_metal_vae_conv_direct", False))


def _family_start_kwargs(fam: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = dict(_family_rng_kwargs(fam))
    if _family_metal_vae_conv_direct(fam):
        kwargs["metal_vae_conv_direct"] = True
    return kwargs


def _request_extra_sample_args(state: Any) -> Optional[str]:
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
    """No whole-picture tile with references or on a Mac: references share it and could be cut."""
    if getattr(state, "device", None) == "cpu":
        return None
    return sd_cpp_args_mod.vae_tile_for_picture(
        getattr(state, "offload_flags", ()),
        getattr(state.family, "name", None),
        getattr(engine, "binary", None),
        width,
        height,
        whole = not (has_refs or sys.platform == "darwin"),
        refs = has_refs,
    )


def _request_ref_image_args(
    state: Any,
    ref_pngs: Optional[list[bytes]],
    width: int = 0,
    height: int = 0,
    redrawing: bool = False,
) -> Optional[str]:
    from core.inference.diffusion_flux3 import is_flux3_family, reference_matches

    pngs, size = ref_pngs or [], (int(width), int(height))
    if pngs and redrawing:
        # sd.cpp enlarges the small reference to 1 MP otherwise, which costs time and copies its border.
        ref_width, ref_height = struct.unpack(">II", pngs[0][16:24])
        return f"vae_input_max_pixels={ref_width * ref_height}"
    area = size[0] * size[1]
    if pngs and area > 1024 * 1024 and state.family.name == "flux.1-kontext":
        # sd.cpp reads the photo at 1 MP at most, which puts it small into the corner of a larger output.
        return f"vae_input_max_pixels={area}"
    if (
        len(pngs) == 1
        and area > 1024 * 1024
        and is_flux3_family(state.family)
        and struct.unpack(">II", pngs[0][16:24]) == size
        and reference_matches(size, *size)
    ):
        return f"vae_input_max_pixels={area}"
    return sd_cpp_args_mod.ref_image_args_for_family(
        getattr(getattr(state, "family", None), "name", None), bool(pngs)
    )


def _request_scheduler(state: Any) -> Optional[str]:
    """None under custom sigmas (they replace the schedule) or the kill switch."""
    if getattr(state, "sample_sigmas", None) or not sd_cpp_args_mod.family_scheduler_enabled():
        return None
    return getattr(state, "scheduler", None)


def _request_flow_shift(state: Any, width: int, height: int) -> Optional[float]:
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
# diffusers computes cond + g * (cond - uncond): g is CFG minus 1, and any g > 0 enables guidance.
_CFG_MINUS_ONE_FAMILIES = ("z-image", "krea-2")


def _qwen_nfc_prompt(state: Any, text: Optional[str]) -> Optional[str]:
    """sd.cpp's embedded tokenizer skips the NFC step; external tokenizer.json files apply their own."""
    if not text or state.files.tokenizer or os.environ.get("UNSLOTH_SD_CPP_QWEN_NFC") == "0":
        return text
    encoders = getattr(state.family, "sd_cpp_text_encoders", None) or ()
    # MiniMax-H3's Qwen3-VL encoder repo is not named after Qwen.
    if not any("qwen" in f"{repo}/{file}".lower() for repo, file, _kind in encoders):
        return text
    import unicodedata

    return unicodedata.normalize("NFC", text)


def _map_guidance(
    fam: DiffusionFamily, guidance: Optional[float]
) -> tuple[Optional[float], Optional[float]]:
    """(cfg_scale, guidance) for sd-cli; cfg is always explicit: sd.cpp defaults to 7.0."""
    if fam.name in _EMBEDDED_GUIDANCE_FAMILIES:
        return 1.0, (float(guidance) if guidance is not None else None)
    if fam.name in _CFG_MINUS_ONE_FAMILIES:
        return (float(guidance) + 1.0 if guidance is not None and guidance > 0.0 else 1.0), None
    cfg = float(guidance) if (guidance is not None and guidance > 1.0) else 1.0
    return cfg, None


def _negative_prompt_guidance_threshold(fam: DiffusionFamily) -> Optional[float]:
    """sd.cpp drops a negative prompt unless _map_guidance gives cfg > 1."""
    if fam.name in _EMBEDDED_GUIDANCE_FAMILIES:
        return None
    return 0.0 if fam.name in _CFG_MINUS_ONE_FAMILIES else 1.0


def _assert_shards_beside_index(kind: str, path: str) -> None:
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
    """After a cache-folder change, shards can land away from their index; sd-cli looks only beside it."""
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
            if target.stat().st_size == size:
                continue
            with contextlib.suppress(OSError):
                target.unlink()
        # Never a symlink: each cache root is deleted and unmounted on its own, so a link would dangle.
        try:
            os.link(real, target)
            continue
        except OSError:
            pass
        # Rename last, so a cut-off copy never passes the existence check.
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
    """Decided per repo so staging and load agree."""
    by_repo: dict[str, list[str]] = {}
    for repo, filename, _kind in assets:
        by_repo.setdefault(repo, []).append(filename)
    return {
        repo: prefer_cached_legacy_source(
            prefer_ungated_mirror(repo, hf_token, files = names, other_root = True), names
        )
        for repo, names in by_repo.items()
    }


class _NeverRaised(Exception):
    """``except`` placeholder when the hub lacks LocalEntryNotFoundError."""


def _cached_text_encoder_alternative(repo: str, filename: str, kind: str) -> Optional[str]:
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
    try:
        from huggingface_hub.errors import LocalEntryNotFoundError
        return LocalEntryNotFoundError
    except Exception:  # noqa: BLE001 -- an unexpected hub layout keeps the raw error
        return _NeverRaised


def _with_mirrors(repo_ids) -> tuple[str, ...]:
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
    from .diffusion_compat import assert_pick_is_not_speech
    assert_pick_is_not_speech(repo_id, gguf_filename, hf_token, allow_network)


# Means this thread never ran a load; None means its load selected no card.
_UNREAD_LOADING_CARD = object()


_PLAN_PARTS = {"diffusion_model": "model", "vae": "vae", "tokenizer": "tokenizer"}


class SdCppDiffusionBackend:
    _loading_cards = None
    _committed_loading_card: Optional[str] = None
    # Thread-local like _loading_card: a rejected concurrent load must not move it.
    _loading_families = None
    _loading_family_default: Any = None
    _replicas: Any = None

    def __init__(self, engine: Optional[SdCppEngine] = None) -> None:
        self._lock = threading.Lock()
        self._generate_lock = threading.Lock()
        self._engine = engine
        # An injected engine pins one-shot; a cached fallback must not, so a later load can use a server.
        self._engine_injected = engine is not None
        self._state: Optional[_SdState] = None
        self._loading: Optional[_SdLoading] = None
        self._load_token = 0
        # Replaced (never cleared) per load, so a cancelled asset pull stays cancelled.
        self._cancel_event = threading.Event()
        self._active_generate_cancel: Optional[threading.Event] = None
        self._active_generate_account: Optional[str] = None
        # Set before _state commits, so unload can stop a server mid-startup.
        self._pending_server: Optional[SdCppServer] = None
        # status() must not reap a server being replaced, or the handover kills its successor.
        self._replacing_server: Optional[SdCppServer] = None
        self._gen: Optional[_SdGen] = None
        self._deferred_accelerator_install = False
        # The card stays unset: an explicit None would be this thread's answer forever.
        self._loading_cards = threading.local()
        # unload() stops outside the lock, so fields read idle while the process runs.
        self._stopping_servers = 0
        # Set when ggml aborts on an unsupported op; CPU restarts once per load.
        self._cpu_backend_forced = False
        self._replicas = None

    @property
    def is_loaded(self) -> bool:
        return self._state is not None

    @property
    def runs_off_torch_device(self) -> bool:
        """True only if resident state and any pending load are off torch; training would cancel a pending one."""
        loading = getattr(self, "_loading", None)
        if loading is not None and loading.error is not None:
            loading = None
        held = [x for x in (self._state, loading) if x is not None]
        return bool(held) and all(getattr(x, "off_torch_device", None) for x in held)

    def _loading_card_store(self) -> threading.local:
        store = getattr(self, "_loading_cards", None)
        if store is None:
            store = threading.local()
            self._loading_cards = store
        return store

    @property
    def _loading_card(self) -> Optional[str]:
        """This thread's own load's card; off a load thread, the last committed load's card."""
        own = getattr(self._loading_card_store(), "card", _UNREAD_LOADING_CARD)
        return self._committed_loading_card if own is _UNREAD_LOADING_CARD else own

    @_loading_card.setter
    def _loading_card(self, value: Optional[str]) -> None:
        self._loading_card_store().card = value

    def _clear_loading_card(self) -> None:
        """Deletes rather than sets None: load threads are pooled."""
        try:
            del self._loading_card_store().card
        except AttributeError:
            pass

    def _loading_family_store(self) -> threading.local:
        store = getattr(self, "_loading_families", None)
        if store is None:
            store = threading.local()
            self._loading_families = store
        return store

    @property
    def _loading_family(self) -> Any:
        return getattr(self._loading_family_store(), "family", self._loading_family_default)

    @_loading_family.setter
    def _loading_family(self, value: Any) -> None:
        self._loading_family_store().family = value
        # For off-thread readers only: a rejected concurrent load can move it.
        self._loading_family_default = value

    def _reserve_stop(self, count: int = 1) -> None:
        """Call under _lock in the block that unpublishes servers, or a running process looks idle."""
        self._stopping_servers += count

    def _stop_reserved(self, server: Any) -> None:
        try:
            server.stop()
        except Exception as exc:  # noqa: BLE001 -- a stop that fails must not fail the caller
            logger.warning("sd-server stop failed: %s", exc)
        finally:
            with self._lock:
                self._stopping_servers -= 1

    def _stop_server(self, server: Any) -> None:
        """For callers not already holding _lock."""
        with self._lock:
            self._reserve_stop()
        self._stop_reserved(server)

    @staticmethod
    def _resolved_accelerator(card: Optional[str] = None) -> str:
        """All call sites must agree on the accelerator, or they reinstall each other's build."""
        from core.inference.diffusion_engine_router import image_install_accelerator
        return preferred_accelerator(
            image_install_accelerator(getattr(resolve_diffusion_device_target(), "backend", "cpu")),
            card,
        )

    def _processor_notice(self, binary: Optional[str]) -> Optional[str]:
        from core.inference.diffusion_engine_router import image_install_accelerator
        backend = getattr(resolve_diffusion_device_target(), "backend", "cpu")
        return processor_notice(image_install_accelerator(backend), binary, self._loading_card)

    def _engine_build(self, binary: Optional[str]) -> Optional[dict[str, str]]:
        from core.inference.diffusion_engine_router import image_install_accelerator
        backend = getattr(resolve_diffusion_device_target(), "backend", "cpu")
        return engine_build_info(image_install_accelerator(backend), binary, self._loading_card)

    def _load_accelerator(self) -> str:
        card = self._loading_card
        return image_family_install_accelerator(
            self._resolved_accelerator(card), self._loading_family, card
        )

    @property
    def parses_prompt_attention(self) -> bool:
        return getattr(getattr(self, "_state", None), "weights_prompt", True)

    def _resolve_engine(self) -> SdCppEngine:
        if self._engine is not None and self._engine.is_available():
            cached_binary = getattr(self._engine, "binary", None)
            if cached_binary:
                self._refuse_incapable_build(cached_binary, "sd-cli")
            return self._engine
        # Never ask for cpu here: that reinstalls the plain bundle over a working GPU build.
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
        fam = self._loading_family
        if fam is None or sd_cpp_binary_runs_family(binary, fam):
            return
        raise RuntimeError(
            f"the {name} build at {binary} predates {getattr(fam, 'name', 'this model')} support. "
            "Reinstall the native engine (delete the managed stable-diffusion.cpp install, or point "
            "SD_CLI_PATH / SD_SERVER_PATH at a build from after upstream added it)."
        )

    def _resolve_backend(self) -> tuple[str, Optional[str], Optional[SdCppEngine]]:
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
        """Call under both locks once nothing runs from the tree."""
        if not _install_allowed():
            return server_binary
        try:
            accelerator = self._load_accelerator()
            # Judge the tree by sd-cli on serverless installs, or every deferred load reinstalls.
            probe = server_binary or find_sd_cpp_binary()
            if probe is None or not _accelerator_changed(probe, accelerator):
                return server_binary
            logger.info("installing the %s sd.cpp build now the managed tree is free", accelerator)
            return (
                ensure_sd_server_binary(allow_install = True, accelerator = accelerator)
                or server_binary
            )
        except SdCppCancelled:
            raise
        except Exception as exc:  # noqa: BLE001 -- an upgrade may never fail the load
            logger.warning("sd.cpp accelerator upgrade failed: %s", exc)
            return server_binary

    def _upgraded_or_refused(
        self, server_binary: Optional[str], *, mode: str, engine: Optional[Any]
    ) -> Optional[str]:
        """The teardown upgrade is never fatal, so the build about to start can still be condemned."""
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
        # Must match DiffusionBackend.begin_load; covers model assets only.
        local_files_only: bool = False,
        display_repo_id: Optional[str] = None,
        gguf_filename: Optional[str] = None,
        base_repo: Optional[str] = None,
        family_override: Optional[str] = None,
        hf_token: Optional[str] = None,
        cpu_offload: bool = False,
        memory_mode: Optional[str] = None,
        speed_mode: Optional[str] = None,
        # Diffusers-only knobs: the load record names the ones that were asked for as unused.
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
        # Ordinal the route already ranked, so preflight and load agree on one card.
        gpu_ordinal: Optional[int] = None,
        # Accepted for parity; native never raises the unified-memory refusal.
        allow_oversized_load: bool = False,
        int8_attention: Optional[str] = None,
        lora_fuse: Optional[str] = None,
        on_load_ready: Optional[Callable[[DiffusionFamily], None]] = None,
    ) -> dict[str, Any]:
        hf_token = hf_token.strip() if hf_token and hf_token.strip() else None
        from core.inference.diffusion_engine_router import off_torch_sd_cpp_device

        off_torch = off_torch_sd_cpp_device()
        gpu_explicit = bool(gpu_ids) or off_torch is not None
        if off_torch is not None:
            gpu_ids, gpu_ordinal = None, None
        # Never re-rank a route-resolved ordinal: free VRAM moves.
        auto_ordinal = gpu_ordinal is None and not gpu_ids and off_torch is None
        if gpu_ordinal is None and gpu_ids:
            gpu_ordinal = (
                resolve_selected_cuda_ordinal(gpu_ids)
                if resolve_diffusion_device_target().device == "cuda"
                else None
            )
        if gpu_ids:
            refuse_card_without_a_build(gpu_ordinal)
        if not gguf_filename:
            raise ValueError(
                "gguf_filename is required: the native engine loads single-file GGUF checkpoints only."
            )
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
        # Offline only: begin_load returns at once by contract.
        inner_dim = self._flux2_inner_dim(
            repo_id, gguf_filename, fam, hf_token, allow_network = False
        )
        # The delete guard needs these links: FLUX.2's encoder is in a GGUF repo, not the base.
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
            # Stop in-flight generation, or it may save an image after this load starts.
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
            target = carry_media_hub_cache(carry_load_budget(hub_replay.carry(self._run_load))),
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
                requested = {
                    "text_encoder_quant": text_encoder_quant,
                    "attention_backend": attention_backend,
                    "int8_attention": int8_attention,
                    "transformer_cache": transformer_cache,
                    "lora_fuse": lora_fuse,
                },
                **({"_gpu_ordinals": gpu_ordinals} if gpu_ordinals else {}),
            ),
            daemon = True,
        ).start()
        return self.status()

    @_invalidates_gpu_memory("sd.cpp load")
    @with_load_selection
    @vram_budget_scope("image", load = True)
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
        requested: Optional[dict[str, Any]] = None,
    ) -> None:
        cancel_event = _cancel_event if _cancel_event is not None else self._cancel_event
        # Outside so the backstop can unpublish it; a leaked one blocks every later install.
        started: Optional[SdCppServer] = None
        # Set once, first: every resolution in this load must give the same answer.
        self._loading_card = selected_card_identity(gpu_ordinal)
        page_read_ahead.load_started("images")
        try:
            # An install failure must surface before the multi-GB pull.
            with install_stops_when(cancel_event.is_set):
                mode, server_binary, engine = self._resolve_backend()
            if mode == "server":
                assert server_binary is not None
                if not _server_binary_runnable(server_binary):
                    logger.warning(
                        "sd-server at %s is present but not runnable; trying one-shot sd-cli.",
                        server_binary,
                    )
                    # Resolve once: an install between calls could mean two binaries.
                    fallback: Optional[SdCppEngine] = None
                    try:
                        with install_stops_when(cancel_event.is_set):
                            fallback = self._resolve_engine()
                        usable = fallback.version() is not None
                    except SdCppCancelled:
                        raise
                    except Exception:  # noqa: BLE001
                        usable = False
                    if not usable or fallback is None:
                        note_unlaunchable_accelerator_build(server_binary, card = self._loading_card)
                        raise RuntimeError("sd-server binary is present but not runnable.")
                    mode, server_binary, engine = "oneshot", None, fallback
            # An install during the download can replace sd-server.
            server_accelerator = _installed_accelerator_of(server_binary)
            engine_accelerator = _installed_accelerator_of(getattr(engine, "binary", None))
            if mode == "oneshot":
                assert engine is not None
                if engine.version() is None:
                    note_unlaunchable_accelerator_build(
                        getattr(engine, "binary", None),
                        card = self._loading_card,
                    )
                    raise RuntimeError("sd-cli binary is present but not runnable.")

            # The speech refusal must run before any fetch.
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
            # A gated companion must fail before the prefetch.
            self._preflight_companion_repos(
                self._assets_by_repo(assets),
                fetch_repo.get(repo_id, repo_id),
                hf_token,
                local_files_only = local_files_only,
            )
            if not local_files_only:
                self._set_expected_bytes(assets, hf_token)
            paths = self._fetch_assets(
                assets,
                hf_token,
                cancel_event = cancel_event,
                local_files_only = local_files_only,
                vision_optional = not getattr(fam, "edit", False),
            )
            # A renamed FLUX.3 GGUF loaded as the other variant would run the wrong defaults.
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
                # The card can name a base begin_load did not know; the delete guard needs the link.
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
            if device == "cpu" and off_torch is None and sd_cpp_args_mod.metal_without_torch():
                device = "mps"
            if sd_cpp_args_mod.forces_cpu_backend(device):
                device = "cpu"
            torch_device = device
            automatic_memory = not cpu_offload and (memory_mode or "").strip().lower() in (
                "",
                "auto",
            )
            selected_ordinal = gpu_ordinal

            def _running() -> tuple[Optional[str], Optional[str]]:
                if mode == "server":
                    return server_accelerator, server_binary
                return engine_accelerator, getattr(engine, "binary", None)

            def _placement(
                run_accelerator: Optional[str], binary: Optional[str]
            ) -> tuple[str, tuple[str, ...]]:
                nonlocal selected_ordinal
                selected_ordinal = gpu_ordinal
                # SD_SERVER_PATH / SD_CLI_PATH builds carry no install record.
                if run_accelerator is None and binary:
                    run_accelerator = sd_cpp_listed_device(binary)[0]
                klass = _accelerator_class_of(run_accelerator) if run_accelerator else None
                # A CPU torch with a GPU build renders on an unmeasured card, so auto offloads.
                unmeasured = (
                    torch_device == "cpu" and off_torch is None and klass in ("vulkan", "cuda")
                )
                placed = klass if unmeasured else torch_device
                # CUDA/XPU torch may run the CPU build; MPS renders on Metal.
                if klass == "cpu" and off_torch is None and torch_device in ("cuda", "xpu"):
                    placed = "cpu"
                if placed == "cpu":
                    return placed, ()
                picked = _picked_vulkan_device(binary, gpu_ordinal) if placed == "vulkan" else None
                description = None
                if binary:
                    description = sd_cpp_listed_device(binary, *([picked] if picked else ()))[1]
                read = functools.lru_cache(maxsize = None)(
                    functools.partial(_vulkan_card_row, device_name = picked)
                    if picked
                    else _vulkan_card_row
                )
                automatic = unmeasured and automatic_memory
                if (
                    automatic
                    and klass == "vulkan"
                    and _igpu_reserved_holds_model(files, binary, read)
                ):
                    return placed, _IGPU_RESIDENT_FLAGS
                engine_may_choose = (
                    unmeasured
                    and klass == "cuda"
                    and not gpu_explicit
                    # It would also take a GTX 900 / 10, which it has no code for.
                    and not cuda_ordinals_older_than_engine()
                )
                if engine_may_choose:
                    selected_ordinal = _roomier_nvidia_card(files, binary, gpu_ordinal)
                if unmeasured and _offload_would_exhaust_host_ram(
                    files,
                    klass,
                    description,
                    selected_ordinal,
                ):
                    unmeasured = automatic = False
                policy = _memory_policy(memory_mode, cpu_offload or unmeasured)
                if policy == OFFLOAD_NONE:
                    # Auto-fit chooses, and may use every card.
                    selected_ordinal = None if engine_may_choose else gpu_ordinal
                flags = tuple(
                    _offload_vae_flags(
                        policy,
                        files,
                        binary,
                        klass or placed,
                        selected_ordinal,
                        description,
                        family = fam.name,
                        off_torch_vulkan = placed == "vulkan",
                        read = read,
                    )
                )
                resident = None
                if automatic and klass == "cuda":
                    if mode == "server":
                        resident = _cuda_resident_flags(
                            flags, files, binary, fam.name, selected_ordinal
                        )
                elif automatic:
                    resident = _card_resident_flags(flags, files, binary, fam.name, read)
                return placed, resident or flags

            device, offload = _placement(*_running())
            spawn_env = off_torch.child_env() if off_torch is not None else None

            @functools.lru_cache(maxsize = 1)
            def _diffusion_weight_types() -> Optional[frozenset[str]]:
                return sd_cpp_args_mod.gguf_quantized_weight_types(files.diffusion_model)

            def _ordinal() -> Optional[int]:
                return selected_ordinal if device in ("cuda", "vulkan") else None

            split_memo: dict[tuple, Any] = {}
            replica_memo: dict[tuple, Any] = {}

            def _same_cards_without_torch() -> Any:
                on_card = tuple(offload[:3]) == _CUDA_RESIDENT_START
                if gpu_explicit or not automatic_memory:
                    return None
                if not on_card and "--offload-to-cpu" not in offload:
                    return None

                def same_plan(card: int) -> bool:
                    binary = _running()[1]
                    own = _offload_vae_flags(
                        OFFLOAD_MODEL, files, binary, device, card, family = fam.name
                    )
                    if on_card:
                        own = _cuda_resident_flags(own, files, binary, fam.name, card) or ()
                    return sd_cpp_replicas.plan_covers(own, offload)

                try:
                    return sd_cpp_replicas.torchless_selection(_ordinal(), same_plan)
                except Exception as exc:  # noqa: BLE001 -- unreadable cards keep one server
                    logger.debug("sd_cpp.replicas: cards unreadable without PyTorch: %s", exc)
                    return None

            def _replica_plan() -> Any:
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
                        without_torch = _same_cards_without_torch(),
                    )
                return replica_memo[key]

            def _masked_primary() -> Optional[int]:
                plan = _replica_plan()
                if plan is None:
                    return None
                # Equal cards leave the ordinal unset; sd.cpp then picks the emptiest card, which the second server gets.
                return plan.primary if plan.drop_split or _ordinal() is None else None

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

            vram_fraction = _vram_budget_fraction()

            def _vram_cap(binary: Optional[str], flags: Sequence[str]) -> Optional[str]:
                if off_torch is not None:
                    return None
                split, masked = _split(), _masked_primary()
                if masked is not None:
                    cards = [masked]
                elif split is not None and len(_backend_devices(tuple(flags))) > 1:
                    cards = [split.primary, split.secondary]
                else:
                    cards = [_pin_ordinal()] if "--backend" in flags else []
                return _image_vram_cap(binary, device, cards, flags, vram_fraction)

            native_speed = _native_speed_for(speed_mode)

            # Abort and wait for a generation begun during the download, so no stale image persists.
            with self._lock:
                if self._load_token != _load_token:
                    return
                if self._active_generate_cancel is not None:
                    self._active_generate_cancel.set()
            with self._generate_lock:
                with self._lock:
                    if self._load_token != _load_token:
                        return
                    old_state = self._state
                    self._state = None
                    if old_state is not None and old_state.server is not None:
                        self._reserve_stop()
                    old_replicas = self._close_replicas_locked()
                if old_state is not None and old_state.server is not None:
                    self._stop_reserved(old_state.server)
                self._stop_closed_replicas(old_replicas)
                if old_state is not None:
                    from core.inference import sd_cpp_torch_vae
                    sd_cpp_torch_vae.release()
                # Not gated on mode: the deferral can make a serverless install resolve to one-shot.
                if self._deferred_accelerator_install:
                    self._deferred_accelerator_install = False
                    with install_stops_when(cancel_event.is_set):
                        upgraded = self._upgraded_or_refused(
                            server_binary, mode = mode, engine = engine
                        )
                    if mode == "server":
                        server_binary = upgraded
                    server_accelerator = _installed_accelerator_of(server_binary)
                    engine_accelerator = _installed_accelerator_of(getattr(engine, "binary", None))
                    device, offload = _placement(*_running())
                elif old_state is not None and (
                    _weights_on_card(old_state.offload_flags) or _cuda_resident(old_state)
                ):
                    # The first reading counted the old model's weights as used.
                    device, offload = _placement(*_running())
                # The old abort says nothing about a new checkpoint.
                self._cpu_backend_forced = False
                server: Optional[SdCppServer] = None
                vram_cap: Optional[str] = None
                if mode == "server":
                    assert server_binary is not None
                    # An install may have swept this path during the download.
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
                            with install_stops_when(cancel_event.is_set):
                                mode, server_binary, engine = (
                                    "oneshot",
                                    None,
                                    self._resolve_engine(),
                                )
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
                            # Publish inside the claim, or an unload in the gap would miss the server.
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
                    # A started server stays published until _state takes it, or installs overwrite the live binary.
                    started_ok = False
                    offload = _with_mmap_when_ram_short(
                        offload,
                        files,
                        server_binary,
                        device,
                        cancel_event,
                        fam.name,
                        _ordinal(),
                        automatic_memory,
                    )
                    try:
                        server_offload = _offload_with_device_pin_impl(
                            offload, server_binary, _pin_ordinal(), *_split_arg()
                        )
                        # Read after the old server stopped, so its weights are not counted as used.
                        vram_cap = _vram_cap(server_binary, server_offload)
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
                            extra_args = ["--max-vram", vram_cap] if vram_cap else None,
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
                            with install_stops_when(cancel_event.is_set):
                                fallback = self._resolve_engine()
                            usable = fallback.version() is not None
                        except SdCppCancelled:
                            raise
                        except Exception:  # noqa: BLE001
                            usable = False
                        if not usable or fallback is None:
                            raise start_exc
                        engine = fallback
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
                    # Recording the replacement would make later checks agree with it.
                    raise RuntimeError(
                        "The stable-diffusion.cpp binary was replaced by an install for a "
                        "different accelerator while this model was loading. Try the load again."
                    )
                if mode == "oneshot":
                    _refuse_off_torch_build_mismatch(off_torch, getattr(engine, "binary", None))
                    offload = _with_mmap_when_ram_short(
                        offload,
                        files,
                        getattr(engine, "binary", None),
                        device,
                        cancel_event,
                        fam.name,
                        _ordinal(),
                        automatic_memory,
                    )
                committed_offload_flags = tuple(
                    _offload_with_device_pin_impl(
                        offload,
                        server_binary if mode == "server" else getattr(engine, "binary", None),
                        _pin_ordinal(),
                        *_split_arg(),
                    )
                )
                if mode == "oneshot":
                    vram_cap = _vram_cap(getattr(engine, "binary", None), committed_offload_flags)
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
                if selected_ordinal != gpu_ordinal:
                    from core.inference.gpu_residency import note_picture_card
                    note_picture_card(selected_ordinal, cancel_event)
                state = _SdState(
                    repo_id = repo_id,
                    display_repo_id = display_repo_id,
                    base_repo = grid_base if sample_sigmas else base,
                    family = family_for_checkpoint(
                        fam, gguf_filename, repo_id, display_repo_id, base
                    ),
                    device = device,
                    files = files,
                    vae_format = fam.sd_cpp_vae_format,
                    native_speed = native_speed,
                    offload_flags = committed_offload_flags,
                    vram_fraction = vram_fraction,
                    vram_cap = vram_cap,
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
                        {
                            "family_override": _family_override_resolved(family_override, fam),
                            **unused_record(
                                {"speed_mode": speed_mode, **(requested or {})}, IMAGE_SPEEDS
                            ),
                        }
                    ),
                    gguf_filename = gguf_filename,
                    flux2_inner_dim = inner_dim,
                    # One-shot re-resolves sd-cli per image, with nothing else to verify it.
                    sd_accelerator = engine_accelerator if mode == "oneshot" else None,
                    # Never on an off-torch card: parent-visible ids are torch's.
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
                    processor_notice = (
                        self._processor_notice(_running()[1]) if off_torch is None else None
                    ),
                    engine_build = (self._engine_build(_running()[1]) if off_torch is None else None),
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
                        self._committed_loading_card = self._loading_card
                        self._loading = None
                        if on_load_ready is not None:
                            on_load_ready(fam)
                    # _tree_in_use still sees a started server through _state or the pending stop.
                    if self._pending_server is started:
                        self._pending_server = None
                if orphan is not None:
                    self._stop_reserved(orphan)
                if superseded:
                    return
                page_read_ahead.loaded("images")
                logger.info(
                    "sd_cpp.loaded: repo=%s gguf=%s device=%s mode=%s speed=%s offload_flags=%s%s",
                    state.repo_id,
                    state.gguf_filename,
                    f"{state.device} ({state.off_torch_device}, outside torch)"
                    if state.off_torch_device
                    else state.device,
                    state.mode,
                    state.native_speed,
                    without_device_backend_flags(state.offload_flags) or "none",
                    f" max_vram={state.vram_cap}" if state.vram_cap else "",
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
                from .gpu_arbiter import DIFFUSION, restore_media_need, restore_owner_account
                from hub.services.models.account_access import restore_resident_metadata

                restore_owner_account(DIFFUSION)
                restore_media_need(DIFFUSION)
                restore_resident_metadata("diffusion")
            # Redact filesystem paths before this reaches /images/load-progress.
            from utils.native_path_leases import redact_native_paths

            with self._lock:
                if self._load_token == _load_token and self._loading is not None:
                    self._loading.error = redact_native_paths(str(exc))
        finally:
            if started is not None:
                with self._lock:
                    if self._pending_server is started:
                        self._pending_server = None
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
        """Must plan for the engine the load will pick, or it stages unused files."""
        if not gguf_filename:
            raise ValueError(
                "gguf_filename is required: the native engine loads single-file GGUF checkpoints only."
            )
        fam = detect_family_for_pick(repo_id, gguf_filename, family_override)
        if fam is None or not family_sd_cpp_supported(fam):
            raise ValueError(f"'{repo_id}' has no native sd.cpp asset mapping.")
        _assert_pick_is_not_speech(repo_id, gguf_filename, hf_token)

        specs = self._asset_specs(
            repo_id,
            gguf_filename,
            fam,
            self._flux2_inner_dim(repo_id, gguf_filename, fam, hf_token),
        )
        by_repo = self._assets_by_repo(specs)

        # Stage from the fetch repo: some asset repos are gated.
        fetch_repo = _fetch_repo_map(specs, hf_token)
        # Two upstreams can share a fetch repo; reassigning drops one.
        merged: dict[str, list[str]] = {}
        for repo, names in by_repo.items():
            into = merged.setdefault(fetch_repo[repo], [])
            into.extend(n for n in names if n not in into)
        by_repo = merged
        if base_repo:
            explicit = resolve_base_repo(fam, base_repo)
            variants = {b.lower() for b in getattr(fam, "named_variant_bases", ()) or ()}
            grid_base = explicit if explicit.lower() in variants else None
        else:
            grid_base = named_variant_base(fam, repo_id, gguf_filename)
        if fam.name in _SAMPLE_SIGMAS_FAMILIES and grid_base:
            names = by_repo.setdefault(_grid_fetch_repo(grid_base, hf_token), [])
            if "model_index.json" not in names:
                names.append("model_index.json")
        fetch_repo_id = fetch_repo.get(repo_id, repo_id)
        # Preflighting the upstream id would refuse picks the ungated mirror rescues.
        self._preflight_companion_repos(by_repo, fetch_repo_id, hf_token)
        sizes = self._plan_file_sizes(by_repo, hf_token)
        entries: list[dict[str, Any]] = []
        total = 0
        from core.inference.diffusion import DiffusionBackend

        part_of = {
            (fetch_repo[repo], filename): _PLAN_PARTS.get(kind, "text_encoder")
            for repo, filename, kind in specs
        }
        for repo, names in by_repo.items():
            total += int(sum(sizes.get((repo, n), 0) for n in names))
            # A stale live-root copy can shadow a good one.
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
                    "files": list(names),
                    "bytes": int(sum(sizes.get((repo, n), 0) for n in missing)),
                    "gguf_filename": gguf_filename if repo == fetch_repo_id else None,
                    "checkpoint": repo == fetch_repo_id and gguf_filename in missing,
                    "missing_parts": sorted({part_of.get((repo, n), "") for n in missing} - {""}),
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
        by_repo: dict[str, list[str]] = {}
        for repo, filename, kind in specs:
            if kind == "diffusion_model":
                try:
                    if Path(repo).expanduser().exists():
                        continue
                except (OSError, RuntimeError, ValueError):
                    pass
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
        if local_files_only:
            return
        from core.inference.diffusion import _assert_base_repo_accessible
        for repo, names in by_repo.items():
            if repo != repo_id and names:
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
        allow_network: bool = True,
    ) -> None:
        """Runs before the GPU is taken, so a refusal never evicts the resident chat model."""
        if fam is None or not gguf_filename:
            return
        specs = self._asset_specs(
            repo_id,
            gguf_filename,
            fam,
            self._flux2_inner_dim(
                repo_id, gguf_filename, fam, hf_token, allow_network = allow_network
            ),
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
        """A missing size only understates progress; must not fail the plan."""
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
        """Offline, an uncached encoder is swapped for a cached other precision so plan and load agree."""
        specs: list[tuple[str, str, str]] = [(repo_id, gguf_filename, "diffusion_model")]
        if fam.sd_cpp_vae:
            specs.append((fam.sd_cpp_vae[0], fam.sd_cpp_vae[1], "vae"))
        offline = local_only
        if not offline:
            from utils.utils import hf_env_offline
            offline = hf_env_offline()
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
        total = 0
        inflight: dict[tuple[str, str], tuple[str, int]] = {}
        try:
            from huggingface_hub import HfApi
            from core.inference.diffusion import _sibling_blob_key

            api = HfApi(token = hf_token)
            # A gated vendor id answers anonymous users with nothing.
            fetch_repo = _fetch_repo_map(assets, hf_token)
            for repo, fn, kind in assets:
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
        try:
            from core.inference.diffusion import DiffusionBackend
            return DiffusionBackend._incomplete_blob_sizes(repos)
        except Exception:  # noqa: BLE001 -- progress is best-effort
            return {}

    @classmethod
    def _inflight_bytes(cls, loading: "_SdLoading") -> int:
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
                # Resume appends to ``<key>.incomplete``, so all its bytes count.
                if name != f"{key}.incomplete":
                    size = max(0, size - baseline.get(path, 0))
                by_key[(repo, key)] = max(
                    by_key.get((repo, key), 0), min(size, wanted[(repo, key)])
                )
        # The blob can be whole on disk before the download call returns.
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
        """cancel_event belongs to this load so a replacement load cannot un-cancel it."""
        from utils.hf_xet_fallback import hf_hub_download_with_xet_fallback

        cancel = cancel_event if cancel_event is not None else self._cancel_event
        paths: dict[str, str] = {}
        # ``paths`` keeps only the last shard of a kind.
        shard_paths: dict[str, str] = {}
        # As in download_plan, so the load uses the staged repo.
        fetch_repo = _fetch_repo_map(assets, hf_token)
        assets = [(fetch_repo[repo], fn, kind) for repo, fn, kind in assets]

        def _fetch_one(repo: str, fn: str, kind: str, event: threading.Event) -> Optional[str]:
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
                    # An encoder whose default precision changed may be cached as an older quant.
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
                        # The hub error omits the repo and file, and this string is the UI toast.
                        if not local_files_only:
                            raise
                        if kind == "llm_vision" and vision_optional:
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
                    self._loading.inflight_files.pop((repo, fn), None)
                    try:
                        self._loading.downloaded_bytes += os.path.getsize(path)
                    except OSError:
                        pass
            return path

        from core.inference.diffusion_download_pool import download_workers, run_downloads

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
        # A landed file's partial vanishes just before its full size is added.
        downloaded = max(downloaded, loading.reported_bytes)
        loading.reported_bytes = downloaded
        expected = loading.expected_bytes
        if expected > 0 and downloaded >= expected * 0.999:
            return _progress("finalizing", min(downloaded, expected), expected, 1.0)
        fraction = min(downloaded / expected, 1.0) if expected > 0 else 0.0
        return _progress("downloading", downloaded, expected, fraction)

    def loading_repo_ids(self) -> tuple[str, ...]:
        with self._lock:
            loading = self._loading
            if loading is None or loading.error is not None:
                return ()
            ids = (loading.repo_id, loading.base_repo, *loading.asset_repos)
            return _with_mirrors(ids)

    def loaded_repo_ids(self) -> tuple[str, ...]:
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
            # Must match _asset_specs; never re-probed, since this runs under _lock.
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

    def loaded_files(self) -> tuple[str, ...]:
        """Files the engine opens again for each picture, for the delete guard."""
        with self._lock:
            state = self._state
        if state is None:
            return ()
        held = (*vars(state.files).values(), *(path for path, _weight in state.load_lora_specs))
        return tuple(str(path) for path in held if path)

    def _native_binary(self, state: _SdState) -> Optional[str]:
        binary = getattr(state.server, "binary", None) if state.server is not None else None
        return binary or getattr(getattr(self, "_engine", None), "binary", None)

    def _native_reference_fidelity(self, state: Optional[_SdState]) -> bool:
        if state is None:
            return False
        binary = self._native_binary(state)
        return bool(binary) and binary_carries_marker(
            binary, _REFERENCE_FIDELITY_MARKER, unreadable = False
        )

    def _native_edit_ready(self, state: Optional[_SdState]) -> bool:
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
        """sd.cpp feeds projector-free references (FLUX.3) through the VAE, so the load's arch gate suffices."""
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
        # Rejected: sd-cli would render batched lists serially.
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
        # load_identity() of the caller's status() read; a different load is refused (#9448).
        expected_load: Optional[LoadIdentity] = None,
        expected_load_loras: Optional[tuple] = None,
        allow_oversized: bool = False,
        hires: Any = None,
        sampler: Optional[str] = None,
        schedule_type: Optional[str] = None,
        live_preview: Optional[bool] = None,
        mask_blur: Optional[int] = None,
        extending: bool = False,
    ) -> dict[str, Any]:
        """Render a native image batch with request-local public sampler/schedule choices.

        Unset choices preserve the loaded model's defaults. Both transports receive the resolved
        native settings without modifying resident state; the result records the public choices.
        """
        import tempfile

        from PIL import Image

        from core.inference import diffusion_lora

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
                f"(it renders serially); {_diffusers_way_out('batched generation')}, "
                "or use batch_size for a serial native batch."
            )
        if controlnet is not None and controlnet[3] in (None, 0, 0.0):
            controlnet = None
        if controlnet is not None:
            raise ValueError(
                "ControlNet is not yet supported on the native sd.cpp engine; "
                f"{_diffusers_way_out('ControlNet conditioning')}."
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
                server_gone = (
                    state.mode == "server"
                    and state.server is not None
                    and not state.server.is_alive()
                )
                if server_gone and not self._starts_again(state):
                    self._state = None
                    self._retire_replicas_locked()
                    raise RuntimeError(DIFFUSION_NOT_LOADED_MSG)
                # A replacement load can commit while this waits (#9448).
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
                sampling_method, scheduler, resolved_schedule = resolve_sd_cpp_sampling(
                    sampler, schedule_type
                )
                redraw: Optional[_NativeRedraw] = None
                if getattr(state.server, "watches_room", False) is True:
                    state.server.order = _order_size(
                        width,
                        height,
                        batch_size,
                        kind = (workflow, mask_image is not None, extending, live_preview),
                        redraw = init_image if redrawing else None,
                        references = [
                            *([init_image] if conditioned else []),
                            *(reference_images or []),
                        ],
                        scale = max(1.0, float(upscale or 1)) * (hires.scale if hires else 1.0),
                        loras = loras,
                    )
                if server_gone:
                    state = self._restart_after_stop(state, cancel)
                elif self._other_programs_changed(state):
                    state = self._restart_after_stop(state, cancel)
                if sampling_method is None:
                    sampling_method = state.sampling_method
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
                        device = state.device,
                        source_sized = edit_only
                        and not getattr(state.family, "edit_output_size", False),
                        reference = workflow == "reference",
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
                    if extending and redraw.mask is not None:
                        if mask_blur is None:
                            redraw = replace(redraw, mask_blur = _extend_blur(redraw.kept_mask))
                        reference = _extend_reference(state.family, redraw)
                        if reference is not None:
                            ref_pngs = [reference]
                            redraw = replace(redraw, follow_tone = mask_blur is None)
                    if diffusion_bg_compile.auxiliary():
                        # The Detailer feathers its crops itself.
                        redraw = replace(redraw, kept = None)
                    width, height = redraw.size
                    # These levels follow the model's own schedule, so another chosen schedule replaces them.
                    if (
                        redraw.workflow == "upscale"
                        and not state.sample_sigmas
                        and scheduler in (None, "discrete")
                    ):
                        shift = _request_flow_shift(state, width, height)
                        redraw = replace(
                            redraw, sigmas = _upscale_sigmas(shift, steps, redraw.strength)
                        )
                    sampled = (
                        len(redraw.sigmas) - 1
                        if redraw.sigmas
                        else _redraw_steps(steps, redraw.strength)
                    )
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
                    # sd.cpp reports base and Hires schedules with separate denominators.
                    self._gen = _batch_gen((int(steps), int(hires_plan.refine_steps)), batch_size)
                from core.inference.flux3_prompt_upsampler import make_room_for_render

                drawn = hires_plan.target if hires_plan is not None else (width, height)
                make_room_for_render(int(drawn[0]) * int(drawn[1]), cancel)
                if seed is None:
                    seed = int.from_bytes(os.urandom(6), "big") & ((1 << 53) - 1)
                else:
                    seed = int(seed)
                cfg_scale, flux_guidance = _map_guidance(state.family, guidance)
                if cfg_scale <= 1.0:
                    negative_prompt = None
                elif negative_prompt is None:
                    from core.inference.diffusion import _default_negative_prompt
                    ran = workflow if conditioned else redraw.workflow if redraw else "txt2img"
                    negative_prompt = _default_negative_prompt(
                        state, workflow = "hires" if hires_plan is not None else ran
                    )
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
                        "model_kind": "gguf",
                        "gguf_filename": state.gguf_filename,
                        "transformer_quant": None,
                        "text_encoder_quant": None,
                        "memory_mode": None,
                        "offload_policy": "active" if _reports_offload(state) else "none",
                        "speed_mode": state.native_speed,
                        "cpu_offload": _reports_offload(state),
                        "workflow": (
                            workflow if conditioned else redraw.workflow if redraw else "txt2img"
                        ),
                        "reference_resolution": None,
                        "localized_edit": getattr(localized_edit, "mode", None)
                        if conditioned
                        else None,
                        "sampler": sampler or "default",
                        "schedule_type": resolved_schedule,
                    }

                text = _qwen_nfc_prompt(state, prompt)
                if redraw is not None and ref_pngs:
                    from core.inference.diffusion_flux3_redraw import extend_prompt_around
                    text = extend_prompt_around(text)
                negative = _qwen_nfc_prompt(state, negative_prompt)
                layers = _layer_count(state.family) or None
                finished = finished_images.current()
                # Layered renders and server batches kept whole get no per-image handover.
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
                            sampling_method = sampling_method,
                            scheduler = scheduler,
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
                            sampling_method = sampling_method,
                            scheduler = scheduler,
                            on_images = hand_over if finished is not None else None,
                        )
                except RuntimeError as exc:
                    if not cancel.is_set() and DIFFUSION_CANCELLED_MSG not in str(exc):
                        # On the server path `self._engine` is None.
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

    # Only __wrapped__, so inspect.signature reads _generate_impl's parameters.
    @functools.wraps(_generate_impl, assigned = ())
    def generate(self, **kwargs: Any) -> dict[str, Any]:
        pool = getattr(self, "_replicas", None)
        if pool is None or pool.closed:
            return self._generate_impl(**kwargs)
        return self._generate_on_replicas(pool, kwargs)

    @holds_inference
    def _generate_on_replicas(self, pool: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
        return pool.run_batch(kwargs)

    def _start_replica(self, pool: Any, lane: Any, mmap: bool) -> "_SdCppReplicaLane":
        state = pool.state
        binary = state.server.binary
        server = SdCppServer(binary)
        if not pool.publish_server(lane, server):
            raise SdCppCancelled("the load was unloaded before the replica started")
        env = dict(state.child_env)
        env["CUDA_VISIBLE_DEVICES"] = sd_cpp_replicas.cuda_mask_entry(lane.ordinal)
        offload = list(without_device_backend_flags(state.offload_flags))
        vram_cap = _image_vram_cap(
            binary, state.device, [lane.ordinal], offload, state.vram_fraction
        )
        extra_args = ["--mmap"] if mmap and "--mmap" not in state.offload_flags else []
        if vram_cap:
            extra_args += ["--max-vram", vram_cap]
        server.start(
            state.files,
            vae_format = state.vae_format,
            # No --backend pin: inside the mask the card is the child's only device.
            offload = offload,
            native_speed = state.native_speed,
            threads = state.threads,
            env = env,
            extra_args = extra_args or None,
            **_family_start_kwargs(state.family),
        )
        lane_state = replace(
            state,
            server = server,
            selected_card = selected_card_identity(lane.ordinal),
            physical_gpu_id = _split_physical_gpu_id(lane.ordinal),
            multi_gpu = None,
            split_physical_gpu_id = None,
            vram_cap = vram_cap,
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
        sampling_method: Optional[str] = None,
        scheduler: Optional[str] = None,
        live_preview: Optional[bool] = None,
        redraw: Optional[_NativeRedraw] = None,
        on_images: Optional[Callable[[list, list[int]], None]] = None,
    ) -> tuple[list, list[int]]:
        """The sdcpp API ignores LoRA tags in prompts, so LoRAs go in the structured lora field."""
        import io
        import os
        import shutil

        from PIL import Image

        from core.inference import diffusion_lora, sd_cpp_torch_vae
        from core.inference.sd_cpp_multigpu import file_mib

        assert state.server is not None
        total = max(1, int(batch_size))
        # The server returns the final latent and torch decodes it (CPU-only FLUX.2 renders).
        out_w, out_h = hires_plan.target if hires_plan is not None else (int(width), int(height))
        torch_vae = {"on": sd_cpp_torch_vae.applies(state, layers = layers)}
        if torch_vae["on"] and not sd_cpp_torch_vae.fits_host_ram(
            out_w, out_h, file_mib(state.files.diffusion_model)
        ):
            # Short of RAM, a retained decoder would take page cache from the model files.
            sd_cpp_torch_vae.release()
            torch_vae["on"] = False

        from core.inference.diffusion_preview import preview_wanted

        show_preview = (
            preview_wanted(live_preview) and not layers and _server_previews(state.server)
        )
        preview_kwargs = {"on_preview": self._on_preview} if show_preview else {}

        def _torch_decoder_ready() -> bool:
            # Check the header before asking for a latent, so a bad file costs no re-render.
            try:
                sd_cpp_torch_vae.check(state.files.vae)
                sd_cpp_torch_vae.preload(state.files.vae)
                return True
            except Exception as exc:  # noqa: BLE001 -- sd.cpp's own decode is the fallback
                torch_vae["on"] = False
                sd_cpp_torch_vae.note_fallback(f"{type(exc).__name__}: {exc}")
                return False

        def _render(server: Any, payload: dict, timeout: float) -> list:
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
                    # Only latents this client cannot use fall back; a failed render re-raises.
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

        # sd.cpp's image seed is signed int64.
        base_seed = int(seed) & ((1 << 63) - 1)
        images: list = []
        seeds: list[int] = []
        redraw_fields = redraw.request_fields(int(steps)) if redraw is not None else {}
        redraw_sigmas = redraw.sigmas if redraw is not None else None
        # Extend's reference is half its canvas: the tile of that canvas is large enough for it.
        photo_refs = bool(ref_pngs) and redraw is None

        lora_payload: Optional[list[dict]] = None
        lora_stages: list[Path] = []

        def _stage_loras(server: Any) -> Optional[list[dict]]:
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
                flux2_inner_dim = state.flux2_inner_dim,
            )
            return [
                {"path": f"{stage.name}/{Path(m.path).name}", "multiplier": float(m.weight)}
                for m in materialized
            ]

        deadline = time.monotonic() + NATIVE_GENERATION_TIMEOUT_S
        # One same-build respawn per request; a second device loss may move this load to CPU.
        device_respawned = False
        device_losses = 0
        vram_restarted = False
        chat_unloaded = False
        hires_payload: Optional[dict] = None
        hires_staged: list[Path] = []

        def _stage_hires(server: Any) -> Optional[dict]:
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
                # Re-asked per image: a decode may drop the model, or a restart may offload it.
                single = on_images is not None and _batch_one_by_one(state)
                count = min(1 if single else _MAX_SERVER_BATCH, total - offset)
                chunk_seed = (base_seed + offset) & ((1 << 63) - 1)
                payload = build_img_gen_request(
                    prompt = prompt,
                    negative_prompt = negative_prompt or None,
                    width = int(width),
                    height = int(height),
                    steps = len(redraw_sigmas) - 1 if redraw_sigmas else int(steps),
                    seed = chunk_seed,
                    batch_count = count,
                    sample_method = sampling_method
                    if sampling_method is not None
                    else state.sampling_method,
                    scheduler = scheduler if scheduler is not None else _request_scheduler(state),
                    flow_shift = _request_flow_shift(state, int(width), int(height)),
                    custom_sigmas = (
                        sd_cpp_sample_sigmas(state.sample_sigmas, int(steps))
                        if state.sample_sigmas and scheduler is None
                        else redraw_sigmas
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
                    ref_image_args = _request_ref_image_args(
                        state, ref_pngs, width, height, redrawing = redraw is not None
                    ),
                    vae_tile = _vae_tile(state, state.server, out_w, out_h, photo_refs),
                    preview = SERVER_PREVIEW_MODE if show_preview else None,
                    **redraw_fields,
                )
                if "vae_tiling_params" in payload and self._cpu_backend_forced:
                    del payload["vae_tiling_params"]
                try:
                    rendered = _render(state.server, payload, max(deadline - time.monotonic(), 1.0))
                except RuntimeError as first_exc:
                    exc = first_exc
                    while True:
                        moved_to_cpu = False
                        slower = True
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
                                steps_only = (
                                    state if self._mid_steps() else _steps_only_on_card(state)
                                )
                                server = self._respawn_server_after_device_loss(
                                    steps_only, str(exc), cancel
                                )
                                device_respawned = server is not None
                                slower = server is None or steps_only is not state
                                if server is not None and steps_only is not state:
                                    state = steps_only
                                    set_request_vae_tile(
                                        payload,
                                        _vae_tile(state, server, out_w, out_h, photo_refs),
                                    )
                        if server is None:
                            server, in_ram = self._restart_server_off_card(state, str(exc), cancel)
                            if server is not None:
                                state = replace(state, offload_flags = in_ram)
                        if server is None:
                            server = self._restart_server_without_shared_gpu_cap(
                                state, str(exc), cancel
                            )
                            if server is not None:
                                state = replace(
                                    state,
                                    vram_cap = None,
                                    limit_to_room = server.limit_to_room,
                                )
                        if server is None and not vram_restarted:
                            server, vram_budget = self._restart_server_with_vram_headroom(
                                state, str(exc), cancel
                            )
                            vram_restarted = server is not None
                        # Marked first: a status poll during the unload would drop a load whose server died.
                        if server is None and not chat_unloaded and self._begin_replacement(state):
                            try:
                                chat_unloaded = self._chat_made_room(str(exc), cancel)
                                if chat_unloaded:
                                    state = replace(state, vram_budget = None)
                                    server = self._respawn_server(state, cancel)
                                    slower = False
                            finally:
                                if server is None:
                                    self._end_replacement(state.server)
                        if server is None:
                            exc = _with_low_vram_budget_hint(state, exc)
                            raise self._with_restart_hint(state, exc)
                        old_server = state.server
                        state = replace(state, server = server)
                        if vram_budget is not None:
                            state = replace(state, vram_budget = vram_budget)
                        if moved_to_cpu:
                            state = replace(
                                state,
                                device = "cpu",
                                offload_flags = tuple(
                                    without_device_backend_flags(
                                        _weights_off_card(state).offload_flags
                                    )
                                ),
                                physical_gpu_id = None,
                                multi_gpu = None,
                                split_physical_gpu_id = None,
                            )
                        if self._cpu_backend_forced:
                            payload.pop("vae_tiling_params", None)
                        self._hand_over_replacement(state, server, old_server, slower = slower)
                        # The old server's stop removed the staged adapters.
                        if lora_payload is not None:
                            lora_payload = _stage_loras(server)
                            if lora_payload is None:
                                raise RuntimeError(
                                    "The replacement native server has no LoRA directory for the selected LoRAs."
                                )
                            payload["lora"] = list(lora_payload)
                        if hires_plan is not None:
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
                expected = count * ((layers + 1) if layers else 1)
                if not cancel.is_set() and len(rendered) != expected:
                    raise RuntimeError(
                        f"sd-server returned {len(rendered)} of {expected} requested images in the batch."
                    )
                kept = _keep_layers(rendered, layers or 0)
                kept = [_native_output_image(state.family, im) for im in kept]
                images.extend(kept if redraw is None else (redraw.finish(im) for im in kept))
                # sd.cpp advances the seed per generation, not per layer.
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
        """Call before stopping the server so status() does not reap the load; False: an unload took it."""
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
        slower: bool = True,
    ) -> None:
        """Moves the pending server into _state; if the old one is gone, stops it and cancels."""
        with self._lock:
            if self._pending_server is server:
                self._pending_server = None
            if self._replacing_server is old_server:
                self._replacing_server = None
            published = self._state is not None and self._state.server is old_server
            if published:
                self._state = state
                # Replicas on the old placement would repeat its failure; after a Stop nothing failed.
                if not same_placement:
                    slower = slower or self._replicas is not None
                    self._retire_replicas_locked()
            else:
                self._reserve_stop()
        if not published:
            self._stop_reserved(server)
            raise SdCppCancelled("sd-server generation was cancelled.")
        if slower and not same_placement:
            media_load_ids.forget_key("diffusion")

    def _start_replacement(
        self, state: _SdState, server: SdCppServer, cancel: threading.Event, **start_kwargs: Any
    ) -> Optional[SdCppServer]:
        """The start blocks under _generate_lock, so a watcher stops the pending server on cancel."""
        done = threading.Event()

        def _watch() -> None:
            while not done.is_set():
                if cancel.wait(0.25):
                    server.stop()
                    return

        watcher = threading.Thread(target = _watch, name = "sd-server-replacement-cancel", daemon = True)
        watcher.start()
        failed = False
        server.limit_to_room = state.limit_to_room
        server.order = getattr(state.server, "order", None)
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
        return server

    def _respawn_server_after_device_loss(
        self, state: _SdState, error_text: str, cancel: threading.Event
    ) -> Optional[SdCppServer]:
        """VK_ERROR_DEVICE_LOST needs a new device, which the running server never creates."""
        if not output_shows_vulkan_device_lost(error_text):
            return None
        logger.warning(
            "sd-server lost its Vulkan device; restarting it on the same build. Details: %s",
            error_text[:300],
        )
        return self._respawn_server(state, cancel)

    def _respawn_server(self, state: _SdState, cancel: threading.Event) -> Optional[SdCppServer]:
        if state.server is None or cancel.is_set() or not self._begin_replacement(state):
            return None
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

    def _restart_server_off_card(
        self, state: _SdState, error_text: str, cancel: threading.Event
    ) -> tuple[Optional[SdCppServer], tuple[str, ...]]:
        """The card filled up after the load, or this picture needs more: the weights go back to RAM."""
        in_ram = _weights_off_card(state)
        if in_ram is state or not _card_ran_out(error_text):
            return None, ()
        if self._cpu_backend_forced or state.server is None or cancel.is_set():
            return None, ()
        if not self._begin_replacement(state):
            return None, ()
        logger.warning(
            "sd-server ran out of graphics memory with the model kept on the card; restarting it with the model in "
            "RAM. Details: %s",
            error_text[:300],
        )
        state.server.stop()
        server = SdCppServer(state.server.binary)
        with self._lock:
            self._pending_server = server
        offload = _with_mmap_when_ram_short(
            in_ram.offload_flags,
            state.files,
            server.binary,
            state.device,
            cancel,
            getattr(state.family, "name", None),
        )
        started = self._start_replacement(
            state,
            server,
            cancel,
            vae_format = state.vae_format,
            offload = offload,
            native_speed = state.native_speed,
            threads = state.threads,
            env = state.spawn_env(),
            extra_args = state.vram_budget_args(),
        )
        return started, offload

    def _restart_server_without_shared_gpu_cap(
        self, state: _SdState, error_text: str, cancel: threading.Event
    ) -> Optional[SdCppServer]:
        if self._cpu_backend_forced or state.server is None or cancel.is_set():
            return None
        uncapped = _without_shared_gpu_cap(state, error_text)
        if uncapped is None or not self._begin_replacement(state):
            return None
        state.server.stop()
        server = SdCppServer(state.server.binary)
        with self._lock:
            self._pending_server = server
        return self._start_replacement(
            uncapped,
            server,
            cancel,
            vae_format = state.vae_format,
            offload = state.offload_flags,
            native_speed = state.native_speed,
            threads = state.threads,
            env = state.spawn_env(),
            extra_args = uncapped.vram_budget_args(),
        )

    def _chat_made_room(self, error_text: str, cancel: threading.Event) -> bool:
        if not _card_ran_out(error_text) or cancel.is_set():
            return False
        from core.inference.gpu_residency import unload_chat_for_picture

        if not unload_chat_for_picture(cancel):
            return False
        logger.warning(
            "The picture ran out of graphics memory beside a chat model; the chat model was unloaded and the picture "
            "starts again. Details: %s",
            error_text[:300],
        )
        return True

    def _ended_for_job(self, state: _SdState) -> bool:
        """Studio ended the server to stop a render: load stays, next request restarts it."""
        return getattr(state.server, "ended_for_job", False) is True

    def _starts_again(self, state: _SdState) -> bool:
        return self._ended_for_job(state) or not state.crash_restarted

    def _with_restart_hint(self, state: _SdState, exc: Exception) -> Exception:
        if isinstance(exc, SdCppCancelled) or state.server.is_alive():
            return exc
        if self._ended_for_job(state) or not self._starts_again(state):
            return exc
        return RuntimeError(f"{exc} {sd_cpp_args_mod.ENGINE_RESTARTS_HINT}")

    def _other_programs_changed(self, state: _SdState) -> bool:
        if state.mode != "server" or self._cpu_backend_forced or self._replicas is not None:
            return False
        changed = getattr(state.server, "room_changed", None)
        return changed is not None and changed() is True

    def _restart_after_stop(self, state: _SdState, cancel: threading.Event) -> _SdState:
        if self._begin_replacement(state):
            old_server = state.server
            if self._ended_for_job(state):
                logger.info("sd-server was ended to stop a render; starting it again")
            elif not old_server.is_alive():
                logger.warning(
                    "sd-server stopped unexpectedly; starting it again once for this load"
                )
                old_server.stop()
                state = replace(state, crash_restarted = True)
            else:
                logger.info(
                    "Other programs left too little or more room on the graphics card; starting sd-server again"
                )
                old_server.stop()
            server = SdCppServer(old_server.binary)
            with self._lock:
                self._pending_server = server
            extra_args = state.vram_budget_args()
            if self._cpu_backend_forced:
                offload = _cpu_backend_offload(
                    _weights_off_card(state).offload_flags,
                    state.files,
                    old_server.binary,
                    getattr(state.family, "name", None),
                )
                extra_args = list(CPU_BACKEND_FLAGS)
            else:
                offload = _with_mmap_when_ram_short(
                    state.offload_flags,
                    state.files,
                    old_server.binary,
                    state.device,
                    cancel,
                    getattr(state.family, "name", None),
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
        """Reuses the first --max-vram budget: a restart under contention would plan too little."""
        if not sd_cpp_args_mod.is_vram_refusal_text(error_text):
            return None, None
        if state.device == "cpu" or self._cpu_backend_forced:
            return None, None
        if state.server is None or cancel.is_set():
            return None, None
        binary = state.server.binary
        # A two-card split already has per-device budgets; older builds reject the flag.
        if "--max-vram" in state.offload_flags or "--max-vram" not in sd_cpp_graph_cut_options(
            binary
        ):
            return None, None
        planned = dict(getattr(state.server, "planned_free_vram_mib", None) or {})
        budget = state.vram_budget or sd_cpp_args_mod.image_vram_retry_budget(
            planned,
            _backend_devices(state.offload_flags),
            cap = state.vram_cap,
        )
        if budget is None or ("=" in budget and not _layer_split_supported(binary)):
            return None, None
        if not self._begin_replacement(state):
            return None, None
        logger.warning(
            "sd-server refused the render for VRAM; restarting it with --max-vram %s (at most half the free VRAM this "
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
        """ggml Metal aborts on an unsupported op with no per-op CPU fallback; --backend cpu moves the compute."""
        if after_device_loss:
            if not _device_loss_cpu_fallback_applies(state):
                return None
        elif not is_ggml_unsupported_op_abort(error_text):
            return None
        if self._cpu_backend_forced or state.device == "cpu":
            return None
        if state.server is None or cancel.is_set():
            return None
        server_binary = find_sd_server_binary()
        if not server_binary:
            return None
        # First Mac rung: only the text encoder moves to the CPU; a repeat abort uses the CPU backend.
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
            # Drop the device pin: sd.cpp joins --backend values and diffusion=CUDA0 outranks the cpu default.
            offload = _cpu_backend_offload(
                _weights_off_card(state).offload_flags,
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
        sampling_method: Optional[str] = None,
        scheduler: Optional[str] = None,
        on_images: Optional[Callable[[list, list[int]], None]] = None,
    ) -> tuple[list, list[int]]:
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
        # Preset sigmas would override an explicitly requested schedule.
        if state.sample_sigmas and scheduler is None:
            sigmas = sd_cpp_sample_sigmas(state.sample_sigmas, int(steps))
            extra_args += ["--sigmas", ",".join(repr(float(x)) for x in sigmas)]
        extra_sample_args = _request_extra_sample_args(state)
        if extra_sample_args:
            extra_args += ["--extra-sample-args", extra_sample_args]
        ref_image_args = _request_ref_image_args(state, ref_pngs, width, height)
        if ref_image_args:
            extra_args += ["--ref-image-args", ref_image_args]

        def _offload_args(state: _SdState) -> Optional[list[str]]:
            tile = _vae_tile(state, engine, int(width), int(height), bool(ref_pngs))
            return [
                *sd_cpp_args_mod.with_vae_tile(state.offload_flags, tile),
                *state.vram_budget_args(),
            ] or None

        images = []
        seeds: list[int] = []
        with tempfile.TemporaryDirectory(prefix = "sdcpp_gen_") as tmpdir:
            eff_prompt = prompt
            lora_dir: Optional[str] = None
            if lora_resolved:
                materialized = diffusion_lora.materialize_native_dir(
                    lora_resolved,
                    Path(tmpdir) / "loras",
                    family = getattr(state.family, "name", None),
                    kept = state.lora_copies,
                    flux2_inner_dim = state.flux2_inner_dim,
                )
                eff_prompt = diffusion_lora.inject_prompt_tags(prompt, materialized)
                lora_dir = str(Path(tmpdir) / "loras")
            else:
                state.lora_copies.begin(())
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
                    sampling_method = sampling_method
                    if sampling_method is not None
                    else state.sampling_method,
                    scheduler = scheduler if scheduler is not None else _request_scheduler(state),
                    batch_count = 1,
                    lora_dir = lora_dir,
                    lora_apply_mode = "auto" if lora_dir else None,
                    ref_images = tuple(ref_paths),
                    qwen_image_layers = layers,
                    rng = getattr(state.family, "sd_cpp_rng", None),
                )
                # Hold installs off while sd-cli runs; injected engines may have no binary.
                with _tree_reader(getattr(engine, "binary", None), cancel):
                    # An install may have moved sd-cli: a batch releases the claim between images.
                    engine = self._resolve_engine()
                    # Device and offload policy was chosen for the old accelerator.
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
                        offload = _offload_args(state),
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
                        in_ram = _weights_off_card(state)
                        uncapped = (
                            None if cancel.is_set() else _without_shared_gpu_cap(state, str(exc))
                        )
                        if uncapped is not None:
                            with self._lock:
                                if self._state is state:
                                    self._state = uncapped
                            state = uncapped
                            oneshot = functools.partial(oneshot, offload = _offload_args(state))
                            try:
                                oneshot()
                            except RuntimeError as again:
                                if not self._chat_made_room(str(again), cancel):
                                    raise
                                oneshot()
                        elif (
                            in_ram is not state and _card_ran_out(str(exc)) and not cancel.is_set()
                        ):
                            logger.warning(
                                "sd-cli ran out of graphics memory with the model kept on the card; retrying with "
                                "the model in RAM. Details: %s",
                                str(exc)[:300],
                            )
                            in_ram = replace(
                                in_ram,
                                offload_flags = _with_mmap_when_ram_short(
                                    in_ram.offload_flags,
                                    state.files,
                                    getattr(engine, "binary", None),
                                    state.device,
                                    cancel,
                                    getattr(state.family, "name", None),
                                ),
                            )
                            with self._lock:
                                if self._state is state:
                                    self._state = in_ram
                            media_load_ids.forget_key("diffusion")
                            state = in_ram
                            oneshot = functools.partial(oneshot, offload = _offload_args(state))
                            try:
                                oneshot()
                            except RuntimeError as again:
                                if not self._chat_made_room(str(again), cancel):
                                    raise
                                oneshot()
                        elif self._chat_made_room(str(exc), cancel):
                            oneshot()
                        elif not (
                            is_ggml_unsupported_op_abort(str(exc))
                            and "--clip-on-cpu" not in state.offload_flags
                            and state.device != "cpu"
                            and not cancel.is_set()
                            and sd_cpp_args_mod.latch_metal_te_on_cpu()
                        ):
                            raise _with_low_vram_budget_hint(state, exc)
                        else:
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
        # Bracketed log lines count other things.
        if line.startswith("["):
            return
        for a, b in _STEP_RE.findall(line):
            a, b = int(a), int(b)
            if gen.passes:
                i = gen.pass_index
                nxt = (i + 1) % len(gen.passes)
                # Next pass begins when this one ends, not when its last line repeats.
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

    def _mid_steps(self) -> bool:
        """False between passes too: the card decodes or reads a prompt there."""
        gen = self._gen
        if gen is None:
            return False
        steps = gen.passes[gen.pass_index] if gen.passes else gen.total_steps
        return 0 < gen.step - gen.pass_offset < steps

    def generate_progress(self) -> dict[str, Any]:
        pool = getattr(self, "_replicas", None)
        split = pool.split_progress() if pool is not None else None
        if split is not None and split[1] > 0:
            step, steps, since, preview = split
            return {
                "active": True,
                "step": step,
                "total_steps": steps,
                "fraction": min(step / steps, 1.0),
                "eta_seconds": _estimate_eta(steps, step, since, time.time()),
                **preview,
            }
        gen = self._gen
        if gen is None or gen.total_steps <= 0:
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
        """Reserves stops under _lock, so the tree never reads idle while one runs."""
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

    @_invalidates_gpu_memory("sd.cpp unload")
    def unload(
        self,
        *,
        expected_account: Optional[str] = None,
        only_if: Optional[Callable[[], bool]] = None,
    ) -> Optional[dict[str, Any]]:
        with self._lock:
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
            # Under lock: begin_load rebinds this event.
            self._cancel_event.set()
            if self._active_generate_cancel is not None:
                self._active_generate_cancel.set()
            state = self._state
            self._state = None
            self._replacing_server = None
            self._load_token += 1
            self._loading = None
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
        # Outside the lock: terminate can take seconds.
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
        """Return native load/progress state and the image controls available on a live load."""
        state = self._state
        if (
            state is not None
            and state.mode == "server"
            and state.server is not None
            and state.server is not self._replacing_server
            and not state.server.is_alive()
            and not self._starts_again(state)
        ):
            with self._lock:
                # Re-checked under lock: a generation stopping it for replacement marks it first.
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
        from core.inference.diffusion_conditioning import conditioning_capabilities, cpu_start_size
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
        conditioning = conditioning_capabilities(state.family, workflows, state.device)
        # No reference detail natively: sd.cpp sizes inputs to the output area.
        conditioning["reference_resolutions"] = []
        full_fidelity = self._native_reference_fidelity(state)
        conditioning["alpha"] = full_fidelity
        notes: list[str] = []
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
            notes.append(
                "For transparent output on the native engine, raise Guidance above 1 (upstream uses 6)."
            )
        conditioning["notes"] = notes
        from core.inference.diffusion import _default_negative_prompt, file_generation_defaults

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
            "default_size": cpu_start_size(state.family.name, state.device),
            "processor_notice": state.processor_notice,
            "engine_build": state.engine_build,
            "dtype": "gguf",
            "model_kind": "gguf",
            "gguf_filename": state.gguf_filename,
            "gguf_variant": extract_quant_token(state.gguf_filename)
            if state.gguf_filename
            else None,
            "cpu_offload": _reports_offload(state),
            "offload_policy": "active" if _reports_offload(state) else "none",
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
            **file_generation_defaults(state),
            "engine": "sd_cpp",
            "samplers": sd_cpp_sampler_options(),
            "supports_lora": lora_reason is None,
            "lora_unavailable_reason": lora_reason,
            "load_lora_specs": format_load_lora_specs(state.load_lora_specs),
            "supports_controlnet": False,
            "supports_negative_prompt": state.family.name not in _EMBEDDED_GUIDANCE_FAMILIES,
            "negative_prompt_min_guidance": _negative_prompt_guidance_threshold(state.family),
            "default_negative_prompt": _default_negative_prompt(state),
            "default_negative_prompt_workflows": list(
                state.family.default_negative_prompt_workflows
            ),
            "supports_guidance": True,
            "supports_live_preview": bool(
                state.server is not None
                and not _layer_count(state.family)
                and _server_previews(state.server, cached = True)
            ),
            "prompt_hint": state.family.prompt_hint,
            "native_mode": state.mode,
            "parses_prompt_attention": self.parses_prompt_attention,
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
        pool = getattr(self, "_replicas", None)
        if pool is None or pool.closed:
            return {}
        return {"replicas": pool.describe()}


class _SdCppReplicaLane(SdCppDiffusionBackend):
    """Never restarts itself: a failure retires it and the pool sends the request to another server."""

    def __init__(self, state: _SdState) -> None:
        super().__init__()
        self._state = state

    def _starts_again(self, state: _SdState) -> bool:
        return False

    def _restart_server_on_cpu_backend(self, *_args: Any, **_kwargs: Any) -> Optional[SdCppServer]:
        return None

    def _respawn_server_after_device_loss(
        self, *_args: Any, **_kwargs: Any
    ) -> Optional[SdCppServer]:
        return None

    def _restart_server_without_shared_gpu_cap(
        self, *_args: Any, **_kwargs: Any
    ) -> Optional[SdCppServer]:
        return None

    def _other_programs_changed(self, state: _SdState) -> bool:
        return False

    def _chat_made_room(self, *_args: Any, **_kwargs: Any) -> bool:
        return False

    def _restart_server_off_card(
        self, *_args: Any, **_kwargs: Any
    ) -> tuple[Optional[SdCppServer], tuple[str, ...]]:
        return None, ()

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


def _diffusers_way_out(feature: str) -> str:
    from .torch_free import torch_absent
    if torch_absent():
        return f"{feature} needs PyTorch, which this install does not have: upgrade to the full install"
    return f"run on a GPU (diffusers) for {feature}"


def _install_allowed() -> bool:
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
        with _sd_cpp_backend_lock:
            if _sd_cpp_backend is None:
                _sd_cpp_backend = SdCppDiffusionBackend()
    return _sd_cpp_backend


def generation_in_flight() -> bool:
    backend = _sd_cpp_backend
    if backend is None:
        return False
    pool = getattr(backend, "_replicas", None)
    return (
        backend._gen is not None
        or any(getattr(b, "_gen", None) is not None for b in backend._replica_backends())
        or bool(pool is not None and pool.has_waiting())
    )
