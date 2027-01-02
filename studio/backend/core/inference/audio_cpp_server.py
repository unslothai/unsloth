# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import http.client
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, BinaryIO, Optional

from core.inference import audio_cpp_full_runtime
from core.inference.audio_cpp_models import AudioCppModel
from core.inference.audio_cpp_failures import classify_audio_cpp_failure, failure_of
from core.inference.audio_device import card_instead_of_integrated_gpu
from core.inference.audio_errors import sanitize_runtime_tail
from loggers import get_logger
from utils import binary_scan, gpu_stop
from utils.prebuilt.child_env import isolate_home, scrub_env
from utils.rocm_blas_env import strip_torch_blas_env
from utils.scan_memo import memoized
from utils.prebuilt.runtime_libs import dedupe_existing_dirs
from utils.process_lifetime import (
    adopt_pid,
    child_popen_kwargs,
    forget_pid,
    is_process_shutting_down,
    spawn_on_lifetime_thread,
)
from utils.windows_power import full_speed_without_window

logger = get_logger(__name__)

BINARY_NAME = "audiocpp_server.exe" if sys.platform == "win32" else "audiocpp_server"
INSTALL_RECORD = "UNSLOTH_AUDIO_CPP_PREBUILT_INFO.json"

_SERVER_START_TIMEOUT_SECONDS = 600.0
_PROBE_TIMEOUT_SECONDS = 2.0
_SINK_CHUNK_BYTES = 1 << 20
_ERROR_BODY_BYTES = 64 * 1024
# CUDA graph replay hangs these transducers mid-request.
_NO_CUDA_GRAPH_FAMILIES = frozenset({"nemotron_asr", "parakeet_tdt"})
_GPU_HOST_THREADS = 8
# audiocpp_server defaults to 1 compute thread; past ~16, ggml's barriers cost more than they add.
_CPU_MAX_THREADS = 16


class AudioCppUnavailableError(RuntimeError):
    def __init__(
        self,
        message: str,
        failure = None,
    ) -> None:
        super().__init__(message)
        if failure is not None:
            self.audio_cpp_failure = failure


class AudioCppRuntimeTooOldError(AudioCppUnavailableError):
    """The installed runtime is older than the GGUFs a download would fetch."""


class AudioCppStartCancelledError(RuntimeError):
    """A start was cancelled (training pre-empted it, or Unsloth is shutting down)."""


class AudioCppRequestCancelledError(RuntimeError):
    """The caller's cancel event fired while a request was in flight."""


class AudioCppRequestError(RuntimeError):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"The audio runtime returned HTTP {status}: {detail}")
        self.status = status
        self.detail = detail


def managed_audio_cpp_dir() -> Path:
    legacy = Path.home() / ".unsloth" / "audio.cpp"
    try:
        from utils.paths.storage_roots import studio_root, unsloth_home

        master = unsloth_home()
        if master is not None:
            return master / "audio.cpp"
        resolved = studio_root()
        legacy_studio = Path.home() / ".unsloth" / "studio"
        try:
            is_legacy = resolved.resolve() == legacy_studio.resolve()
        except (OSError, ValueError):
            is_legacy = resolved == legacy_studio
        return legacy if is_legacy else (resolved / "audio.cpp")
    except (ImportError, OSError, ValueError):
        override = (
            os.environ.get("UNSLOTH_STUDIO_HOME") or os.environ.get("STUDIO_HOME") or ""
        ).strip()
        if override:
            return Path(override).expanduser() / "audio.cpp"
        return legacy


def _is_runnable(p: Path) -> bool:
    try:
        return p.is_file() and (sys.platform == "win32" or os.access(p, os.X_OK))
    except OSError:
        return False


def _layout_candidates(d: Path) -> list[Path]:
    recorded: list[Path] = []
    try:
        with open(d / INSTALL_RECORD, "r", encoding = "utf-8") as f:
            relpath = json.load(f).get("server_relpath")
        if isinstance(relpath, str) and relpath and ".." not in Path(relpath).parts:
            recorded.append(d / relpath)
    except (OSError, ValueError, AttributeError):
        pass
    return [
        *recorded,
        d / BINARY_NAME,
        d / "bin" / BINARY_NAME,
        d / "build" / "bin" / BINARY_NAME,
        d / "build" / "bin" / "Release" / BINARY_NAME,
    ]


def find_audio_cpp_server_binary() -> Optional[str]:
    return memoized(("audio_cpp_server_binary",), _find_audio_cpp_server_binary)


def _find_audio_cpp_server_binary() -> Optional[str]:
    env_path = os.environ.get("AUDIOCPP_SERVER_PATH")
    if env_path and _is_runnable(Path(env_path)):
        return str(Path(env_path))
    custom_dir = os.environ.get("UNSLOTH_AUDIO_CPP_PATH")
    if custom_dir:
        for p in _layout_candidates(Path(custom_dir)):
            if _is_runnable(p):
                return str(p)
    for p in _layout_candidates(managed_audio_cpp_dir()):
        if _is_runnable(p):
            return str(p)
    return shutil.which(BINARY_NAME)


def read_install_record(binary: str) -> dict:
    path = Path(binary).resolve()
    for parent in list(path.parents)[:4]:
        record = parent / INSTALL_RECORD
        try:
            with open(record, "r", encoding = "utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            continue
    return {}


# First release that checks model_specs/ before a GGUF's embedded spec and reads the renamed options.
SPEC_FIRST_RUNTIME = (0, 9, 2)


def runtime_release_key(binary: Optional[str] = None) -> Optional[tuple[int, int, int]]:
    """Reads only the install record, so it is safe on hot paths."""
    try:
        binary = binary if binary is not None else find_audio_cpp_server_binary()
        if not binary:
            return None
        from utils.audio_cpp_freshness import parse_release_version

        key = parse_release_version(
            memoized(
                ("audio_cpp_release_tag", binary),
                lambda: read_install_record(binary).get("release_tag"),
            )
        )
    except Exception:  # noqa: BLE001 - an unknown runtime is not an old one
        return None
    return tuple(key[:3]) if key else None


def is_available() -> bool:
    return find_audio_cpp_server_binary() is not None


def ensure_binary() -> str:
    binary = find_audio_cpp_server_binary()
    if binary is None:
        raise AudioCppUnavailableError(
            "The audio runtime is not installed. Run `unsloth studio update` to install it."
        )
    return binary


_ESPEAK_DATA_NAMES = ("espeak-ng-data.bin", "espeak-ng-data.gguf", "espeak-ng-data")


def binary_has_espeak(binary: Optional[str]) -> bool:
    """Upstream bundles lack eSpeak-ng data, which Kokoro, Piper, KittenTTS and Inflect need."""
    if not binary:
        return False
    # Check the data files, not the install record: the data may have been removed.
    bin_dir = Path(binary).parent
    return any((bin_dir / name).exists() for name in _ESPEAK_DATA_NAMES)


UPDATE_IN_PROGRESS = threading.Event()


def stale_runtime_download_problem(
    model: AudioCppModel,
    binary: Optional[str] = None,
    *,
    hub_cache: Optional[Path] = None,
    assume_fetched: bool = False,
) -> Optional[str]:
    """Hub audio GGUFs track the newest runtime, so an older one could load a fresh download wrongly."""
    release = runtime_release_key(binary)
    if release is None or release >= SPEC_FIRST_RUNTIME or model.local_path:
        return None
    from core.inference.audio_cpp_files import missing_files

    try:
        missing = [] if assume_fetched else missing_files(model, hub_cache = hub_cache)
        if not assume_fetched and not any(path.lower().endswith(".gguf") for path, _ in missing):
            return None
    except Exception:  # noqa: BLE001 - an unreadable cache is the download's to report
        return None
    return (
        f"{model.display_name} needs a newer audio runtime before its files can be downloaded. "
        "Update the audio runtime from the update banner, or run `unsloth studio update`."
    )


def model_runtime_problem(model: AudioCppModel, binary: Optional[str] = None) -> Optional[str]:
    if UPDATE_IN_PROGRESS.is_set():
        return "The audio runtime is being updated. Try again in a moment."
    if model.unsupported:
        return model.unsupported
    binary = binary if binary is not None else find_audio_cpp_server_binary()
    if binary is None:
        return "The audio runtime is not installed. Run `unsloth studio update` to install it."
    if model.needs_espeak and not binary_has_espeak(binary):
        return (
            f"{model.display_name} needs an audio runtime built with eSpeak-ng, and the installed one "
            "has none. Run `unsloth studio update` to install the Unsloth audio runtime."
        )
    problem = stale_runtime_download_problem(model, binary)
    if problem:
        return problem
    from core.inference.audio_cpp_files import served_path_problem

    try:
        return served_path_problem(model)
    except Exception:  # noqa: BLE001 - an unreadable cache setting is materialize's to report
        return None


def _gpu_vendors() -> Optional[set[str]]:
    try:
        from utils.llama_cpp_path_settings import (
            _amd_mask_hides_all,
            _mask_hides_all,
            host_gpu_vendors,
        )

        vendors = host_gpu_vendors()
        # Windows detection only sees driver DLLs, so apply the visibility masks here too.
        if vendors is not None:
            if _mask_hides_all("CUDA_VISIBLE_DEVICES"):
                vendors = vendors - {"nvidia"}
            if _amd_mask_hides_all():
                vendors = vendors - {"amd"}
        return vendors
    except Exception:  # noqa: BLE001 - an unknown host keeps the build's backend
        return None


def _reachable(backend: str) -> str:
    vendor = {"cuda": "nvidia", "hip": "amd"}.get(backend)
    if vendor is None:
        return backend
    vendors = _gpu_vendors()
    return "cpu" if vendors is not None and vendor not in vendors else backend


def select_backend(binary: str, force_cpu: bool) -> str:
    if force_cpu:
        return "cpu"
    override = (os.environ.get("UNSLOTH_AUDIO_CPP_BACKEND") or "").strip().lower()
    if override:
        return override
    recorded = str(read_install_record(binary).get("backend") or "").strip().lower()
    if recorded in ("cpu", "cuda", "vulkan", "metal", "hip"):
        return _reachable(recorded)
    built = compiled_backends(binary)
    if sys.platform == "darwin":
        return "metal" if built is None or "metal" in built else "cpu"
    from utils.hardware.nvidia import _nvidia_smi_executable

    smi = shutil.which("nvidia-smi") or shutil.which(_nvidia_smi_executable())
    if smi and (built is None or "cuda" in built):
        return _reachable("cuda")
    if built and "vulkan" in built:
        return "vulkan"
    return "cpu"


_compiled_cache: dict[tuple, Optional[frozenset[str]]] = {}


def compiled_backends(binary: str) -> Optional[frozenset[str]]:
    key = binary_scan.file_identity(binary)
    if key is None:
        return None
    if key in _compiled_cache:
        return _compiled_cache[key]
    found: Optional[frozenset[str]] = None
    try:
        proc = subprocess.run(
            [binary, "--version"],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 15,
            env = child_env(binary),
            check = False,
        )
        out = proc.stdout or ""
        for line in out.splitlines():
            name, _, value = line.partition(":")
            if name.strip().lower() == "backends":
                found = frozenset(b.strip().lower() for b in value.split(",") if b.strip()) or None
                break
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 and found is None:
        return None
    _compiled_cache[key] = found
    return found


# Matches --list-devices rows; the row index is what the server config's "device" selects.
_VULKAN_DEVICE_ROW = re.compile(r'^Vulkan:(\d+)\s+"([^"]*)"\s+\[(\w+)\]', re.MULTILINE)
_AMD_DEVICE_NAME = re.compile(r"\b(?:amd|radeon)\b", re.IGNORECASE)
# Datacenter and older driver names drop the vendor ("Tesla T4", "Quadro RTX 8000").
_NVIDIA_DEVICE_NAME = re.compile(r"\b(?:nvidia|geforce|quadro|tesla|titan|rtx)\b", re.IGNORECASE)


_vulkan_rows_cache: dict[tuple, list[tuple[int, str, str]]] = {}
# A broken driver can take the full timeout, and the picker asks once per task.
_FAILED_LIST_SECONDS = 60.0
_vulkan_failed_lists: dict[tuple, tuple[float, list[tuple[int, str, str]]]] = {}


def _vulkan_device_rows(binary: str, retry: bool = True) -> list[tuple[int, str, str]]:
    key = binary_scan.file_identity(binary)
    if key is None:
        return []
    if key in _vulkan_rows_cache:
        return _vulkan_rows_cache[key]
    failed = _vulkan_failed_lists.get(key)
    if not retry and failed and time.monotonic() - failed[0] < _FAILED_LIST_SECONDS:
        return failed[1]
    try:
        proc = subprocess.run(
            [binary, "--list-devices"],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 30,
            env = child_env(binary),
            check = False,
        )
    except (OSError, subprocess.SubprocessError):
        _vulkan_failed_lists[key] = (time.monotonic(), [])
        return []
    rows = [
        (int(i), name, kind.upper())
        for i, name, kind in _VULKAN_DEVICE_ROW.findall(proc.stdout or "")
    ]
    if proc.returncode == 0:
        _vulkan_rows_cache[key] = rows
    else:
        _vulkan_failed_lists[key] = (time.monotonic(), rows)
    return rows


def vulkan_device(binary: str, launch: bool = True) -> Optional[int]:
    if (os.environ.get("GGML_VK_VISIBLE_DEVICES") or "").strip():
        return None
    try:
        from utils.llama_cpp_path_settings import host_gpu_vendors

        # Masks hide a card from CUDA or HIP, not from Vulkan; Windows only answers reachable.
        vendors = host_gpu_vendors(reachable = False)
        if vendors is None:
            vendors = host_gpu_vendors()
    except Exception:  # noqa: BLE001 - unknown host: the device list decides
        vendors = None
    if vendors is not None and vendors <= {"nvidia"}:
        return None
    rows = _vulkan_device_rows(binary, retry = launch)
    # Discrete only: a Ryzen iGPU beside an NVIDIA card must not take voice.
    amd = [i for i, name, kind in rows if kind == "GPU" and _AMD_DEVICE_NAME.search(name)]
    nvidia = [i for i, name, kind in rows if _NVIDIA_DEVICE_NAME.search(name)]
    if amd and nvidia:
        return amd[0]
    if launch and vendors is not None and "amd" in vendors and nvidia:
        logger.warning("audio.cpp Vulkan lists no discrete AMD GPU on this NVIDIA + AMD host")
    return card_instead_of_integrated_gpu(
        (i, kind == "IGPU") for i, _, kind in rows if kind in ("GPU", "IGPU")
    )


_INTEL_DEVICE_NAME = re.compile(r"\b(?:intel|arc)\b", re.IGNORECASE)
_BACKEND_VENDORS = {"cuda": "nvidia", "hip": "amd", "rocm": "amd", "sycl": "intel"}


def _vulkan_vendor(binary: str) -> Optional[str]:
    rows = _vulkan_device_rows(binary, retry = False)
    if not rows:
        return None
    device = vulkan_device(binary, launch = False)
    name = next((name for i, name, _ in rows if i == device), rows[0][1])
    for vendor, pattern in (
        ("amd", _AMD_DEVICE_NAME),
        ("nvidia", _NVIDIA_DEVICE_NAME),
        ("intel", _INTEL_DEVICE_NAME),
    ):
        if pattern.search(name):
            return vendor
    return None


def runs_off_torch_gpu() -> bool:
    """True when the server uses another vendor's card than torch, whose free memory then says nothing (#28972)."""
    import utils.hardware as hardware

    device = hardware.get_device()
    if device == hardware.DeviceType.CUDA:
        torch_vendor = "amd" if hardware.IS_ROCM else "nvidia"
    elif device == hardware.DeviceType.XPU:
        torch_vendor = "intel"
    else:
        return False
    binary = find_audio_cpp_server_binary()
    if not binary:
        return False
    backend = select_backend(binary, False)
    vendor = _vulkan_vendor(binary) if backend == "vulkan" else _BACKEND_VENDORS.get(backend)
    return vendor is not None and vendor != torch_vendor


def runs_on_picked_card() -> bool:
    binary = find_audio_cpp_server_binary()
    return (
        bool(binary)
        and select_backend(binary, False) == "vulkan"
        and vulkan_device(binary, launch = False) is not None
    )


def runtime_runs_on_cpu() -> bool:
    binary = find_audio_cpp_server_binary()
    if not binary:
        return False
    backend = select_backend(binary, False)
    if backend != "vulkan" or (os.environ.get("UNSLOTH_AUDIO_CPP_BACKEND") or "").strip():
        return backend == "cpu"
    # A failed listing proves nothing.
    return not _vulkan_device_rows(binary, retry = False) and (
        binary_scan.file_identity(binary) in _vulkan_rows_cache
    )


def child_env(binary: str) -> dict[str, str]:
    binary = str(Path(binary).resolve())
    env = scrub_env(os.environ)
    strip_torch_blas_env(env)
    # Per user: eSpeak extracts data here, so a shared path would let another account plant it.
    isolate_home(env, str(_child_home_dir()))
    bin_dir = str(Path(binary).parent)
    runtime_dirs: list[str] = []
    if read_install_record(binary).get("backend") == "cuda" or not read_install_record(binary):
        # No-cudart CUDA bundles use torch's CUDA runtime dirs, after the bundle dir so co-located DLLs win
        try:
            from utils.prebuilt.runtime_libs import python_runtime_dirs
            runtime_dirs = python_runtime_dirs()
        except Exception:  # noqa: BLE001 - no torch runtime to offer
            runtime_dirs = []
    if sys.platform == "win32":
        var = "PATH"
    elif sys.platform == "darwin":
        var, runtime_dirs = "DYLD_LIBRARY_PATH", []
    else:
        var = "LD_LIBRARY_PATH"
    existing = [p for p in env.get(var, "").split(os.pathsep) if p]
    env[var] = os.pathsep.join(dedupe_existing_dirs([bin_dir, *runtime_dirs, *existing]))
    return env


# The oldest compute capability the CUDA package has code for, as in install_audio_cpp_prebuilt.py.
_CUDA_MIN_CAPABILITY = (7, 5)


def _leave_out_old_cards(env: dict[str, str]) -> None:
    """The server takes the first card, which can be a GTX 10 beside an RTX one."""
    from utils.hardware import nvidia
    if kept := nvidia.cards_with_capability(_CUDA_MIN_CAPABILITY):
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in kept)


# eSpeak-ng's data dir buffer is 160 bytes on POSIX, 230 on Windows; audio.cpp adds ~65.
_MAX_CHILD_HOME_LEN = 150 if sys.platform == "win32" else 85


def _child_home_dir() -> Path:
    try:
        from utils.paths.storage_roots import studio_root
        home = studio_root() / "cache" / "audiocpp-home"
        if len(str(home)) <= _MAX_CHILD_HOME_LEN:
            home.mkdir(parents = True, exist_ok = True)
            return home
    except Exception:  # noqa: BLE001 - an unusable studio root falls back to the temp dir
        pass
    user = str(os.getuid()) if hasattr(os, "getuid") else (os.environ.get("USERNAME") or "user")
    home = Path(tempfile.gettempdir()) / f"unsloth-audiocpp-home-{user}"
    home.mkdir(mode = 0o700, parents = True, exist_ok = True)
    if hasattr(os, "getuid"):
        info = home.stat()
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise AudioCppUnavailableError(
                f"{home} is not a private directory of this user; remove it and retry."
            )
    return home


def _cpu_threads() -> Optional[int]:
    try:
        value = int(os.environ.get("UNSLOTH_CPU_THREADS") or 0)
    except ValueError:
        return None
    return value if value > 0 else None


def _cpu_backend_threads() -> int:
    try:
        from core.inference.sd_cpp_backend import _default_threads
        threads = _default_threads()
    except Exception:  # noqa: BLE001 - topology unreadable: half the logical CPUs
        threads = (os.cpu_count() or 2) // 2
    return max(1, min(threads, _CPU_MAX_THREADS))


# The port is reserved, released, then bound by the server; another process can bind it in between.
_START_ATTEMPTS = 3
# SIGILL: -4 from Popen, 132 from a shell; Windows' 0xC000001D, unsigned or signed.
_ILLEGAL_INSTRUCTION = frozenset((-4, 132, 0xC000001D, 0xC000001D - (1 << 32)))


def _missing_instructions_message() -> str:
    if platform.machine().lower() in ("x86_64", "amd64", "x64"):
        return (
            "This computer's processor is too old for the audio runtime: it lacks instructions the "
            "runtime uses (AVX2, in Intel processors since 2013). The model file is fine, and chat "
            "models are not affected."
        )
    return "The audio runtime uses instructions this computer's processor lacks."


# The same pattern as lemonade_server._PORT_TAKEN (a test keeps the two equal).
_PORT_TAKEN = re.compile(
    r"address already in use|eaddrinuse|only one usage of each socket address|errno 98\b|errno 48\b"
    r"|(?:winerror|errno|error)\s*:?\s*100(?:48|13)\b",
    re.IGNORECASE,
)


class _LostPortError(Exception):
    def __init__(self, port: int, failure: AudioCppUnavailableError):
        super().__init__(f"port {port} was taken")
        self.port = port
        self.failure = failure


def _reserve_free_port() -> tuple[socket.socket, int]:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", 0))
    return s, s.getsockname()[1]


def _abort_connection(connection: http.client.HTTPConnection) -> None:
    try:
        if connection.sock is not None:
            connection.sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    try:
        connection.close()
    except Exception:  # noqa: BLE001 - best effort
        pass


class _SlimRuntimeFailedError(Exception):
    def __init__(
        self,
        failure: AudioCppUnavailableError,
        refused: bool = False,
    ) -> None:
        super().__init__(str(failure))
        self.failure = failure
        self.refused = refused


class AudioCppServer:
    """Not thread-safe; owners serialise."""

    def __init__(
        self,
        process: subprocess.Popen,
        port: int,
        model: AudioCppModel,
        model_id: str,
        backend: str,
        config_dir: Path,
        binary: str = "",
    ) -> None:
        self.process = process
        self.port = port
        self.model = model
        self.model_id = model_id
        self.backend = backend
        self._config_dir = config_dir
        self.binary = binary
        self.model_path = ""
        self._restart: dict = {}
        self._stopped = False

    @classmethod
    def start(
        cls,
        model: AudioCppModel,
        model_path: str,
        *,
        force_cpu: bool = False,
        gpu_index: Optional[int] = None,
        cancel_event: Optional[threading.Event] = None,
        on_process: Optional[Any] = None,
    ) -> "AudioCppServer":
        """on_process gets the Popen once created: training can preempt and terminate a start."""
        binary = ensure_binary()
        problem = model_runtime_problem(model, binary)
        if problem:
            raise AudioCppUnavailableError(problem)
        options = dict(
            force_cpu = force_cpu,
            gpu_index = gpu_index,
            cancel_event = cancel_event,
            on_process = on_process,
        )
        if audio_cpp_full_runtime.needs_full(binary, model):
            binary = audio_cpp_full_runtime.full_binary(binary, cancel_event)
        try:
            return cls._start_on(binary, model, model_path, **options)
        except _SlimRuntimeFailedError as slim:
            try:
                full = audio_cpp_full_runtime.full_binary(binary, cancel_event)
            except AudioCppUnavailableError:
                # Not refused, only failed: its own error says more than a failed download.
                if slim.refused:
                    raise
                raise slim.failure from None
            server = cls._start_on(full, model, model_path, **options)
            audio_cpp_full_runtime.remember(binary, model)
            return server

    @classmethod
    def _start_on(
        cls,
        binary: str,
        model: AudioCppModel,
        model_path: str,
        *,
        force_cpu: bool,
        gpu_index: Optional[int] = None,
        cancel_event: Optional[threading.Event],
        on_process: Optional[Any],
        model_id: Optional[str] = None,
    ) -> "AudioCppServer":
        # A CPU-only package aborts the server on a GPU backend.
        backend = select_backend(binary, force_cpu or getattr(model, "cpu_only", False))
        model_id = model_id or f"studio-{uuid.uuid4().hex[:12]}"
        entry: dict[str, Any] = {
            "id": model_id,
            "family": model.family,
            "path": model_path,
            "task": model.server_task,
            "mode": "offline",
        }
        entry.update(model.model_options)
        device = (
            gpu_index
            if backend == "vulkan" and gpu_index is not None and not force_cpu
            else (vulkan_device(binary) if backend == "vulkan" else None)
        )
        child_gpu_index = (
            gpu_index if backend != "vulkan" and gpu_index is not None and not force_cpu else None
        )
        for attempt in range(1, _START_ATTEMPTS + 1):
            try:
                return cls._start_once(
                    model,
                    model_id,
                    backend,
                    binary,
                    entry,
                    cancel_event,
                    on_process,
                    device,
                    child_gpu_index,
                )
            except _LostPortError as lost:
                if (
                    attempt == _START_ATTEMPTS
                    or is_process_shutting_down()
                    or (cancel_event is not None and cancel_event.is_set())
                ):
                    raise lost.failure from None
                logger.warning(
                    "audiocpp_server lost port %s to another process; retrying on a new one.",
                    lost.port,
                )
        raise AssertionError("unreachable: the last attempt returns or raises")

    @classmethod
    def _start_once(
        cls,
        model: AudioCppModel,
        model_id: str,
        backend: str,
        binary: str,
        entry: dict[str, Any],
        cancel_event: Optional[threading.Event],
        on_process: Optional[Any],
        device: Optional[int] = None,
        gpu_index: Optional[int] = None,
    ) -> "AudioCppServer":
        config_dir = Path(tempfile.mkdtemp(prefix = "unsloth-audiocpp-"))
        reservation, port = _reserve_free_port()
        config = {
            "host": "127.0.0.1",
            "port": port,
            "backend": backend,
            "lazy_load": False,
            "max_loaded_models": 1,
            # Music generation can take minutes; the owner bounds its own wait and cancels.
            "busy_timeout_ms": 0,
            "models": [entry],
        }
        if device is not None:
            config["device"] = device
        config_path = config_dir / "server.json"
        config_path.write_text(json.dumps(config), encoding = "utf-8")
        log_path = config_dir / "server.log"
        command = [binary, "--config", str(config_path), "--no-ui"]
        threads = _cpu_threads()
        if threads is None and backend == "cpu":
            threads = _cpu_backend_threads()
        elif threads is None:
            threads = min(os.cpu_count() or 1, _GPU_HOST_THREADS)
        if threads:
            command += ["--threads", str(threads)]
        logger.info(
            "Starting audiocpp_server (%s, %s) for %s on 127.0.0.1:%s",
            model.family,
            backend if device is None else f"{backend}{device}",
            model.id,
            port,
        )
        if is_process_shutting_down():
            reservation.close()
            shutil.rmtree(config_dir, ignore_errors = True)
            raise AudioCppStartCancelledError(
                "Unsloth is shutting down; not starting audiocpp_server."
            )
        env = child_env(binary)
        if gpu_index is not None:
            from core.inference.audio_device import mask_accelerators_for_gpu_audio
            mask_accelerators_for_gpu_audio(env, gpu_index)
        elif backend == "cuda":
            _leave_out_old_cards(env)
        if model.family in _NO_CUDA_GRAPH_FAMILIES:
            env.setdefault("GGML_CUDA_DISABLE_GRAPHS", "1")
        if backend == "vulkan" and audio_cpp_full_runtime.is_slim(binary):
            # llama.cpp's Vulkan library else translates its shaders in each start: Kokoro's first request took 4 s, not
            # 1.1 (Radeon 8060S). Imported here: the audio worker needs that large module for nothing else.
            from core.inference.llama_cpp import keep_vulkan_kernels
            keep_vulkan_kernels(env, binary)
        # Released as late as possible: the server binds the port moments after this close.
        reservation.close()
        try:
            with open(log_path, "wb") as log:
                process = spawn_on_lifetime_thread(
                    lambda: subprocess.Popen(
                        command,
                        stdout = log,
                        stderr = subprocess.STDOUT,
                        stdin = subprocess.DEVNULL,
                        env = env,
                        cwd = str(config_dir),
                        **child_popen_kwargs(),
                    )
                )
        except OSError as exc:
            shutil.rmtree(config_dir, ignore_errors = True)
            failure = AudioCppUnavailableError(f"The audio runtime could not be started: {exc}")
            if audio_cpp_full_runtime.is_slim(binary):
                raise _SlimRuntimeFailedError(failure) from exc
            raise failure from exc
        full_speed_without_window(process)
        adopt_pid(process.pid)
        if on_process is not None:
            on_process(process)
        server = cls(process, port, model, model_id, backend, config_dir, binary)
        server.model_path = entry["path"]
        server._restart = dict(model_path = entry["path"], force_cpu = backend == "cpu")
        try:
            if is_process_shutting_down():
                raise AudioCppStartCancelledError(
                    "Unsloth is shutting down; not starting audiocpp_server."
                )
            server._wait_until_ready(cancel_event)
        except AudioCppUnavailableError as exc:
            # Only an exit that names the collision; read before stop() removes the log.
            lost = not server.alive() and bool(_PORT_TAKEN.search(server.log_tail()))
            slim_failed = not lost and server._slim_failed(failure = failure_of(exc), starting = True)
            refused = slim_failed and audio_cpp_full_runtime.refused(server.log_tail())
            server.stop()
            if lost:
                raise _LostPortError(port, exc) from exc
            if slim_failed:
                raise _SlimRuntimeFailedError(exc, refused) from exc
            raise
        except BaseException:
            server.stop()
            raise
        return server

    def log_tail(self, limit: int = 2000) -> str:
        try:
            data = (self._config_dir / "server.log").read_bytes()
        except OSError:
            return ""
        tail = data[-limit:]
        if len(data) > limit:
            # The cut can split a path or token, so drop the partial first line or word.
            parts = tail.split(b"\n", 1) if b"\n" in tail else tail.split(None, 1)
            tail = parts[1] if len(parts) == 2 else b""
        return tail.decode("utf-8", "replace").strip()

    def alive(self) -> bool:
        return self.process.poll() is None

    def _slim_failed(
        self,
        text: str = "",
        failure = None,
        starting: bool = False,
    ) -> bool:
        if not audio_cpp_full_runtime.is_slim(self.binary):
            return False
        if not text:
            try:
                # The connection of a crashing server closes a moment before the process is gone.
                self.process.wait(timeout = 2)
            except subprocess.TimeoutExpired:
                return False
            text = self.log_tail()
        failure = failure or classify_audio_cpp_failure(
            text, backend = self.backend, model = self.model
        )
        return audio_cpp_full_runtime.slim_failed(
            self.binary, text, self.process.poll(), failure, starting = starting
        )

    def _move_to_full_package(self, cancel_event: Optional[threading.Event]) -> None:
        slim = self.binary
        # Before the stop: without the full package, a slim server that refused one request serves the others.
        full = audio_cpp_full_runtime.full_binary(slim, cancel_event)
        if self._stopped:
            raise AudioCppUnavailableError("The audio runtime stopped while serving the request.")
        self._stop_process()
        server = self._start_on(
            full,
            self.model,
            model_id = self.model_id,
            cancel_event = cancel_event,
            on_process = None,
            **self._restart,
        )
        if self._stopped:
            # Unloaded meanwhile: nobody would ever stop the new process.
            server.stop()
            raise AudioCppUnavailableError("The audio runtime stopped while serving the request.")
        self.process, self.port, self.backend = server.process, server.port, server.backend
        self._config_dir, self.binary = server._config_dir, server.binary
        audio_cpp_full_runtime.remember(slim, self.model)

    def _wait_until_ready(self, cancel_event: Optional[threading.Event]) -> None:
        deadline = time.monotonic() + _SERVER_START_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            if cancel_event is not None and cancel_event.is_set():
                raise AudioCppStartCancelledError("Audio model loading was cancelled.")
            if not self.alive():
                tail = self.log_tail()
                logger.warning("audiocpp_server exited during startup: %s", tail)
                last = f" Last output: {sanitize_runtime_tail(tail)}" if tail else ""
                # The raw tail is classified; only the sanitized one is shown.
                failure = classify_audio_cpp_failure(tail, backend = self.backend, model = self.model)
                if failure is not None and failure.code == "gpu_unavailable":
                    raise AudioCppUnavailableError(
                        f"The audio runtime could not start on the {self.backend.upper()} backend "
                        "because no usable GPU is visible. Choose CPU for the audio device in "
                        "Unsloth Studio, or set UNSLOTH_AUDIO_CPP_BACKEND=cpu." + last,
                        failure,
                    )
                if self.process.poll() in _ILLEGAL_INSTRUCTION:
                    raise AudioCppUnavailableError(_missing_instructions_message() + last, failure)
                raise AudioCppUnavailableError(
                    "The audio runtime exited before becoming ready; the model file may be "
                    "incomplete or unsupported by this build." + last,
                    failure,
                )
            if self._probe():
                return
            time.sleep(0.25)
        raise AudioCppUnavailableError("The audio runtime did not start in time.")

    def _get_json(self, path: str) -> Optional[dict]:
        # http.client, not urllib: urlopen routes loopback through an ambient HTTP_PROXY.
        connection = http.client.HTTPConnection(
            "127.0.0.1", self.port, timeout = _PROBE_TIMEOUT_SECONDS
        )
        try:
            connection.request("GET", path)
            with connection.getresponse() as response:
                return json.loads(response.read(65536).decode("utf-8"))
        except Exception:
            return None
        finally:
            connection.close()

    def _probe(self) -> bool:
        """Checks this launch's model id, since another server may have taken the port."""
        health = self._get_json("/health")
        if not isinstance(health, dict) or health.get("status") != "ok":
            return False
        models = self._get_json("/v1/models")
        if not self.alive() or not isinstance(models, dict):
            return False
        ids = {str(m.get("id")) for m in models.get("data") or [] if isinstance(m, dict)}
        return self.model_id in ids

    def request(
        self,
        method: str,
        path: str,
        *,
        cancel_event: Optional[threading.Event] = None,
        sink: Optional[BinaryIO] = None,
        **kwargs,
    ) -> tuple[int, str, bytes]:
        """A sink takes 2xx bodies (returned as b''); separation answers run to hundreds of MB."""
        kwargs.update(cancel_event = cancel_event, sink = sink)
        try:
            answer = self._request_once(method, path, **kwargs)
            if answer[0] < 400 or not self._slim_failed(_error_detail(answer[2])):
                return answer
        except AudioCppUnavailableError as exc:
            if not self._slim_failed(failure = failure_of(exc)):
                raise
        if sink is not None:
            sink.seek(0)
            sink.truncate()
        self._move_to_full_package(cancel_event)
        return self._request_once(method, path, **kwargs)

    def _request_once(
        self,
        method: str,
        path: str,
        *,
        body: bytes = b"",
        content_type: str = "application/json",
        timeout: float = 3600.0,
        cancel_event: Optional[threading.Event] = None,
        sink: Optional[BinaryIO] = None,
    ) -> tuple[int, str, bytes]:
        if cancel_event is not None and cancel_event.is_set():
            raise AudioCppRequestCancelledError("Request cancelled.")
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout = timeout)
        done = threading.Event()
        outcome: dict = {}
        pid = getattr(getattr(self, "process", None), "pid", None)
        gpu_stop.begin_work(pid)

        def round_trip() -> None:
            try:
                connection.request(method, path, body = body, headers = {"Content-Type": content_type})
                with connection.getresponse() as response:
                    if sink is None:
                        payload = response.read()
                    elif 200 <= response.status < 300:
                        while True:
                            if cancel_event is not None and cancel_event.is_set():
                                raise AudioCppRequestCancelledError("Request cancelled.")
                            block = response.read(_SINK_CHUNK_BYTES)
                            if not block:
                                break
                            sink.write(block)
                        payload = b""
                    else:
                        payload = response.read(_ERROR_BODY_BYTES)
                    outcome["result"] = (
                        response.status,
                        response.getheader("Content-Type") or "",
                        payload,
                    )
            except BaseException as exc:  # noqa: BLE001 - re-raised on the caller's thread
                outcome["error"] = exc
            finally:
                done.set()

        try:
            if cancel_event is None:
                round_trip()
            else:
                # Windows does not wake a blocked recv on shutdown from another thread.
                threading.Thread(target = round_trip, daemon = True).start()
                while not done.wait(0.1):
                    if cancel_event.is_set():
                        _abort_connection(connection)
                        raise AudioCppRequestCancelledError("Request cancelled.")
            if "error" in outcome:
                raise outcome["error"]
            gpu_stop.end_work(pid)
            return outcome["result"]
        except AudioCppRequestCancelledError:
            raise
        except Exception as exc:
            if cancel_event is not None and cancel_event.is_set():
                raise AudioCppRequestCancelledError("Request cancelled.") from exc
            if not self.alive():
                tail = self.log_tail()
                raise AudioCppUnavailableError(
                    "The audio runtime stopped while serving the request."
                    + (f" Last output: {sanitize_runtime_tail(tail)}" if tail else ""),
                    classify_audio_cpp_failure(
                        tail, backend = self.backend, model = self.model, serving = True
                    ),
                ) from exc
            raise AudioCppUnavailableError(f"The audio runtime did not answer: {exc}") from exc
        finally:
            done.set()
            connection.close()

    def post_json(self, path: str, payload: dict, **kwargs) -> tuple[str, bytes]:
        status, ctype, data = self.request(
            "POST", path, body = json.dumps(payload).encode("utf-8"), **kwargs
        )
        if not 200 <= status < 300:
            raise AudioCppRequestError(status, _error_detail(data))
        return ctype, data

    def post_json_to_file(self, path: str, payload: dict, dest: Path, **kwargs) -> str:
        with open(dest, "wb") as sink:
            status, ctype, data = self.request(
                "POST", path, body = json.dumps(payload).encode("utf-8"), sink = sink, **kwargs
            )
        if not 200 <= status < 300:
            raise AudioCppRequestError(status, _error_detail(data))
        return ctype

    def stop(self) -> None:
        self._stopped = True
        self._stop_process()

    def _stop_process(self) -> None:
        process = self.process
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout = 10)
            except subprocess.TimeoutExpired:
                process.kill()
                # A killed server can sit in GPU teardown well past 10 s.
                try:
                    process.wait(timeout = 120)
                except subprocess.TimeoutExpired:
                    logger.warning(
                        "audio.cpp: server pid %s still exiting after SIGKILL", process.pid
                    )
                    shutil.rmtree(self._config_dir, ignore_errors = True)
                    return
        forget_pid(process.pid)
        gpu_stop.wake_card_if_it_worked(process.pid)
        shutil.rmtree(self._config_dir, ignore_errors = True)


def _error_detail(data: bytes) -> str:
    text = data[:2000].decode("utf-8", "replace").strip()
    try:
        parsed = json.loads(text)
    except ValueError:
        return text or "no detail"
    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or err)
        if err:
            return str(err)
    return text
