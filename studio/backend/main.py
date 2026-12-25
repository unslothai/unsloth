# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
import sys
import threading
import time
from pathlib import Path as _Path
import asyncio
from dataclasses import asdict

from contextvars import ContextVar
from typing import Any, Optional

os.environ["PYTHONWARNINGS"] = "ignore"

# PCI_BUS_ID before any CUDA context so torch indices match nvidia-smi; setdefault lets override win.
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

# Same ROCm AOTriton opt-in as unsloth/__init__.py, for a backend that defers importing torch;
# spawned workers inherit it. `setdefault` preserves an explicit override, including "0".
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

# Desktop GUI env drops AMD HSA_OVERRIDE_GFX_VERSION and USE_CK, which HSA reads at first GPU use.
_backend_dir = str(_Path(__file__).parent)
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)
try:
    from utils.desktop_shell_env import import_rocm_env_from_login_shell as _import_rocm_env
    _import_rocm_env()
except Exception:
    pass

# Must run before torch is imported (Inductor reads the env var on import).
try:
    from utils.inductor_pool_env import default_quiesce_env as _default_quiesce_env
    _default_quiesce_env()
except Exception:
    pass

# Triton-only flash-attn (RDNA3/4) imports only with its backend switch; set before any flash_attn import.
try:
    from utils.rocm_flash_attn import default_triton_amd_env as _default_triton_amd_env
    _default_triton_amd_env()
except Exception:
    pass

# Windows ROCm: PAL_DISABLE_SDMA=1 before HIP initialises (rocm-systems#12571 stale copy after an event record).
try:
    from utils.rocm_pal_env import (
        apply_windows_rocm_pal_defaults as _apply_windows_rocm_pal_defaults,
    )
    _apply_windows_rocm_pal_defaults()
except Exception:
    pass

# Windows ROCm: AMD_SERIALIZE_COPY=3 before HIP initialises (one seed rendered different images call to call).
try:
    from utils.rocm_pal_env import (
        apply_windows_rocm_copy_serialize_default as _apply_windows_rocm_copy_serialize_default,
    )
    _apply_windows_rocm_copy_serialize_default()
except Exception:
    pass

# Ryzen AI PCs with little RAM under Windows: HIP gives freed memory back; before HIP initialises.
try:
    from utils.rocm_pal_env import (
        apply_windows_rocm_small_ram_default as _apply_windows_rocm_small_ram_default,
    )
    _apply_windows_rocm_small_ram_default()
except Exception:
    pass

# Ryzen AI under Linux: before HIP initialises, so that copies stay right when the PC is short of memory.
try:
    from utils.rocm_pal_env import (
        apply_linux_shared_ram_copy_default as _apply_linux_shared_ram_copy_default,
    )
    if _apply_linux_shared_ram_copy_default():
        print(
            "Unsloth: GPU_PINNED_MIN_XFER_SIZE=4194304, so that ROCm does not pin ordinary memory for copies on "
            "this chip, which shares the RAM (UNSLOTH_ROCM_PIN_COPIES=1 keeps ROCm's default).",
            file = sys.stderr,
        )
except Exception:
    pass

# normalize allocator booleans before torch parses them; spawned workers inherit the environment.
from utils.allocator_conf import normalize_allocator_conf as _normalize_allocator_conf

for _name, _old, _new in _normalize_allocator_conf():
    print(
        f"Unsloth: {_name}={_old!r} has noncanonical boolean casing, which PyTorch rejects; "
        f"using {_new!r}.",
        file = sys.stderr,
    )

# Windows terminals default to the active system code page. Reconfigure stdout/stderr
# before the startup banner so non-ASCII output cannot crash the backend process.
if sys.platform == "win32":
    for _win_stream in (sys.stdout, sys.stderr):
        if _win_stream is not None and hasattr(_win_stream, "reconfigure"):
            try:
                _win_stream.reconfigure(encoding = "utf-8", errors = "replace")
            except Exception:
                pass
    del _win_stream

    # Before torch and bitsandbytes load their DLLs.
    from utils.subprocess_compat import (
        survive_refused_windows_libraries,
        turn_windows_loader_error_boxes_off,
    )

    turn_windows_loader_error_boxes_off()
    survive_refused_windows_libraries()

    from utils.mcp_without_pywin32 import let_mcp_run_without_pywin32

    let_mcp_run_without_pywin32()

_SYSTEM_GPU_CACHE_TTL_SECONDS = 10.0
_system_gpu_cache_lock = threading.Lock()
_system_gpu_cache: Optional[tuple[float, tuple[dict[str, Any], dict[str, Any]]]] = None
_system_gpu_probe_s = 0.0

_CPU_PERCENT_MIN_WINDOW_S = 1.0
_cpu_percent_lock = threading.Lock()
_cpu_percent_reading: Optional[tuple[float, Optional[float]]] = None
_cpu_times_sample: Optional[tuple[float, float]] = None


def _cpu_busy_and_total() -> tuple[float, float]:
    import psutil

    times = psutil.cpu_times()
    # Linux counts guest time inside user and nice.
    total = sum(times) - getattr(times, "guest", 0.0) - getattr(times, "guest_nice", 0.0)
    return total - times.idle - getattr(times, "iowait", 0.0), total


def _prime_cpu_percent() -> None:
    global _cpu_percent_reading, _cpu_times_sample
    try:
        sample = _cpu_busy_and_total()
    except Exception:
        return
    with _cpu_percent_lock:
        _cpu_times_sample = sample
        _cpu_percent_reading = (time.monotonic(), None)


def _cpu_usage_percent() -> float:
    """Not psutil.cpu_percent(None): its baseline is per thread, so a pool worker's first call reads 0."""
    global _cpu_percent_reading, _cpu_times_sample

    with _cpu_percent_lock:
        now = time.monotonic()
        reading = _cpu_percent_reading
        if (
            reading is not None
            and reading[1] is not None
            and now - reading[0] < _CPU_PERCENT_MIN_WINDOW_S
        ):
            return reading[1]
        busy, total = _cpu_busy_and_total()
        previous = _cpu_times_sample
        last = reading[1] if reading is not None and reading[1] is not None else 0.0
        if previous is None or total <= previous[1]:
            value = last
        else:
            share = (busy - previous[0]) / (total - previous[1]) * 100
            value = round(max(0.0, min(100.0, share)), 1)
        _cpu_times_sample = (busy, total)
        _cpu_percent_reading = (now, value)
        return value


_prime_cpu_percent()


def _swap_usage_gb() -> dict[str, float]:
    try:
        import psutil
        swap = psutil.swap_memory()
        return {
            "swap_total_gb": round(swap.total / 1024**3, 2),
            "swap_used_gb": round(swap.used / 1024**3, 2),
        }
    except Exception as e:
        logger.debug(f"Failed to read swap usage: {e}")
        return {}


_PACKAGE_VERSIONS_TTL_S = 60.0
_package_versions_cache: Optional[tuple] = None


def _ml_package_versions(read: Any, not_found: type) -> dict:
    global _package_versions_cache
    now = time.monotonic()
    cached = _package_versions_cache
    if cached is not None and cached[1] is read and now - cached[0] < _PACKAGE_VERSIONS_TTL_S:
        return dict(cached[2])
    packages = {}
    for pkg in ("torch", "transformers", "mlx_lm", "mlx_vlm"):
        try:
            packages[pkg] = read(pkg)
        except not_found:
            pass
        except Exception as e:
            logger.debug(f"Failed to read {pkg} version: {e}")
    _package_versions_cache = (now, read, packages)
    return dict(packages)


# Off Linux psutil scans every process to find children; reuse the set briefly.
_DESCENDANTS_TTL_S = 5.0
_descendants_cache: dict = {}


def _cached_descendants(process: Any) -> list:
    import psutil

    if not isinstance(process, psutil.Process):
        return process.children(recursive = True)
    now = time.monotonic()
    cached = _descendants_cache.get(process.pid)
    if cached is not None and now - cached[0] < _DESCENDANTS_TTL_S:
        return cached[1]
    children = process.children(recursive = True)
    _descendants_cache.clear()
    _descendants_cache[process.pid] = (now, children)
    return children


def _process_tree_rss_mb(process: Any) -> int:
    """RSS of this process and its children (llama-server, the training worker), best effort."""
    import psutil

    total = process.memory_info().rss
    children = None
    pid = getattr(process, "pid", None)
    if isinstance(pid, int):
        from utils.process_tree import linux_descendant_pids

        # Linux walks the tree itself; psutil's recursive children() reads every process on the host.
        descendants = linux_descendant_pids(pid)
        if descendants is not None:
            children = []
            for child_pid in descendants:
                try:
                    children.append(psutil.Process(child_pid))
                except psutil.Error:
                    continue
    if children is None:
        try:
            children = _cached_descendants(process)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            children = []
    for child in children:
        try:
            total += child.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return round(total / 1024**2)


# Python 3.8+ ignores PATH for DLLs; add ROCm bin dirs via os.add_dll_directory() before torch.
if sys.platform == "win32":
    # Module scope: the handle removes the search-path entry when garbage collected.
    _ROCM_DLL_HANDLES: list = []

    def _add_rocm_dll_dirs() -> None:
        candidates = []
        for _var in ("HIP_PATH", "ROCM_PATH"):
            _val = os.environ.get(_var)
            if _val:
                candidates.append(os.path.join(_val, "bin"))
        # 2. AMD installer: C:\Program Files\AMD\ROCm\<ver>\bin, newest first.
        _default_root = os.path.join(
            os.environ.get("ProgramFiles", r"C:\Program Files"), "AMD", "ROCm"
        )

        def _ver_key(name: str) -> tuple:
            # Numeric tuple key so "10.0" sorts after "7.0"; non-numeric chunks fall back to string
            parts = []
            for chunk in name.split("."):
                try:
                    parts.append((0, int(chunk)))
                except ValueError:
                    parts.append((1, chunk))
            return tuple(parts)

        try:
            if os.path.isdir(_default_root):
                for _ver in sorted(os.listdir(_default_root), key = _ver_key, reverse = True):
                    _bin = os.path.join(_default_root, _ver, "bin")
                    if os.path.isdir(_bin):
                        candidates.append(_bin)
        except OSError:
            pass
        for _d in candidates:
            if os.path.isdir(_d):
                try:
                    _ROCM_DLL_HANDLES.append(os.add_dll_directory(_d))
                except (OSError, AttributeError):
                    pass

    _add_rocm_dll_dirs()
    del _add_rocm_dll_dirs

    # bnb never reads its hipinfo.exe arch; the venv copy is unsigned (Smart App Control blocks it).
    import logging as _logging

    _logging.getLogger("bitsandbytes.cuda_specs").addFilter(
        lambda _r: _r.funcName != "get_rocm_gpu_arch"
    )

    # bitsandbytes derives the DLL name from torch.version.hip but the wheel ships rocm72.dll.
    if (
        "BNB_ROCM_VERSION" not in os.environ
        or os.environ.get("UNSLOTH_BNB_ROCM_VERSION_SOURCE") == "sitecustomize"
    ):
        import glob as _glob
        import logging as _logging

        _bnb_rocm_ver = None
        _found_rocm_bnb = False
        try:
            import importlib.util as _ilu
            _bnb_spec = _ilu.find_spec("bitsandbytes")
            # submodule_search_locations (not spec.origin) handles editable installs
            if _bnb_spec and _bnb_spec.submodule_search_locations:
                import re as _re_bnb

                _all_vers_main: list[str] = []
                for _pkg_dir in _bnb_spec.submodule_search_locations:
                    for _dll in _glob.glob(os.path.join(_pkg_dir, "libbitsandbytes_rocm*.dll")):
                        _found_rocm_bnb = True
                        _km = _re_bnb.search(
                            r"libbitsandbytes_rocm(\d+)\.dll", os.path.basename(_dll)
                        )
                        if _km:
                            _all_vers_main.append(_km.group(1))
                if _all_vers_main:
                    _bnb_rocm_ver = max(_all_vers_main, key = lambda v: int(v))
        except Exception as _e:
            _logging.getLogger(__name__).warning(
                "Windows ROCm: BNB DLL detection failed (%s); leaving BNB_ROCM_VERSION as is",
                _e,
            )
        # Only when a ROCm bnb DLL exists: a HIP SDK on CUDA/CPU must not force ROCm.
        if _found_rocm_bnb:
            _bnb_rocm_ver_final = _bnb_rocm_ver or os.environ.get("BNB_ROCM_VERSION") or "72"
            os.environ["BNB_ROCM_VERSION"] = _bnb_rocm_ver_final
            os.environ["UNSLOTH_BNB_ROCM_VERSION_SOURCE"] = "detected"
            _logging.getLogger(__name__).info(
                "Windows ROCm: set BNB_ROCM_VERSION=%s (from installed BNB wheel)",
                _bnb_rocm_ver_final,
            )

    # Setting BNB_ROCM_VERSION makes bitsandbytes log a benign override notice; drop that record only.
    if os.environ.get("BNB_ROCM_VERSION"):
        import logging as _logging
        _logging.getLogger("bitsandbytes.cextension").addFilter(
            lambda _r: "environment variable detected" not in _r.getMessage()
        )

# WSL gfx1151 needs HSA_ENABLE_DXG_DETECTION=1 before torch touches the GPU.
elif sys.platform.startswith("linux") and "HSA_ENABLE_DXG_DETECTION" not in os.environ:
    try:
        if os.path.exists("/dev/dxg") and any(
            os.path.exists(os.path.join(_p, "librocdxg.so"))
            for _p in ("/opt/rocm/lib", "/opt/rocm/lib64")
        ):
            os.environ["HSA_ENABLE_DXG_DETECTION"] = "1"
            import logging as _logging
            _logging.getLogger(__name__).info(
                "WSL ROCm: set HSA_ENABLE_DXG_DETECTION=1 (librocdxg bridge present)"
            )
    except Exception:
        pass

# Backend dir on sys.path so _platform_compat imports under `uvicorn main:app`.
_backend_dir = str(_Path(__file__).parent)
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

# OS trust store before any connection: TLS-inspecting proxies break certifi.
from utils.native_tls import activate_native_tls
from utils.happy_eyeballs import activate_happy_eyeballs

activate_native_tls()
activate_happy_eyeballs()

# accelerate's meta init patches torch process-wide; Studio builds skeletons from several threads at once.
from utils.meta_init import install_on_import as _install_thread_safe_meta_init

_install_thread_safe_meta_init()

# `uvicorn main:app` bypasses run.py; seed thread caps here too.
from utils.cpu_threads import configure_cpu_threads

try:
    configure_cpu_threads()
except ValueError as exc:
    _raw = os.environ.get("UNSLOTH_CPU_THREADS")
    raise SystemExit(f"Error: Invalid UNSLOTH_CPU_THREADS value {_raw!r}: {exc}") from None

# Conda Python: seed platform._sys_version_cache (cpython#102396).
import _platform_compat  # noqa: F401

# uvicorn main:app bypasses run.py; must precede unsloth-zoo import (import-time binding).
from utils.paths.storage_roots import studio_root as _studio_root

# unsloth_zoo.compiler reads UNSLOTH_COMPILE_LOCATION at import time.
from utils.paths.storage_roots import setup_cache_env as _setup_cache_env

try:
    _setup_cache_env()
except Exception:  # noqa: BLE001
    pass

try:
    _LEGACY_STUDIO_ROOT = (_Path.home() / ".unsloth" / "studio").resolve()
except (OSError, ValueError):
    _LEGACY_STUDIO_ROOT = _Path.home() / ".unsloth" / "studio"
try:
    _STUDIO_ROOT_RESOLVED = _studio_root().resolve()
except (OSError, ValueError):
    _STUDIO_ROOT_RESOLVED = _studio_root()
from utils.paths.storage_roots import unsloth_home as _unsloth_home

_MASTER_ROOT = _unsloth_home()
# A master root at the legacy path still owns runtimes, so equality alone must not skip the export.
if _STUDIO_ROOT_RESOLVED != _LEGACY_STUDIO_ROOT or _MASTER_ROOT is not None:
    if not os.environ.get("UNSLOTH_STUDIO_HOME"):
        os.environ["UNSLOTH_STUDIO_HOME"] = str(_STUDIO_ROOT_RESOLVED)
    # Same as run.py; mark the master root, not studio/, or the bundled path looks like an override.
    _MANAGED_ROOT = _MASTER_ROOT or _STUDIO_ROOT_RESOLVED
    _MANAGED_LLAMA_CPP_PATH = _MANAGED_ROOT / "llama.cpp"
    if not os.environ.get("UNSLOTH_LLAMA_CPP_PATH"):
        os.environ["UNSLOTH_LLAMA_CPP_PATH"] = str(_MANAGED_LLAMA_CPP_PATH)
    # A launcher may pre-export the install path, so classify by canonical value to keep it editable.
    from utils.llama_cpp_path_settings import mark_managed_llama_cpp_path

    mark_managed_llama_cpp_path(_MANAGED_LLAMA_CPP_PATH)

# huggingface_hub reads HF_ENDPOINT itself, at import, unnormalised and unvalidated.
from utils.hub_settings import apply_hub_settings as _apply_hub_settings

_apply_hub_settings()
del _apply_hub_settings

from utils.security.hub_data_files import install as _guard_hub_data_files

_guard_hub_data_files()
del _guard_hub_data_files

from utils.security.dataset_media import install as _guard_dataset_media

_guard_dataset_media()
del _guard_dataset_media

# The studio bundles unsloth_zoo; declare unsloth present (as `import unsloth` does) so its
# lazy submodule imports and the DiffusionGemma runner don't trip the install guard.
os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
# Studio decides training / export / chat-only from its own hardware detection, so keep
# `import unsloth` refusing on a GPU-less host here instead of loading the CPU training backend.
# A training worker on a host Studio trains on CPU opts back in (core/training/worker.py).
os.environ.setdefault("UNSLOTH_DISABLE_CPU_FALLBACK", "1")

# Must not import unsloth here (pulls torch/GPU); before transformers reads sentencepiece.
from utils.sentencepiece_guard import disable_sentencepiece_on_windows as _no_sentencepiece

_no_sentencepiece()
del _no_sentencepiece

import functools
import hashlib
import mimetypes
import re as _re
import shutil
import stat as _stat
import warnings
from contextlib import asynccontextmanager
from email.utils import parsedate
from importlib.metadata import PackageNotFoundError, version as package_version
from urllib.parse import urlparse


_STUDIO_INSTALL_ID_RE = _re.compile(r"^[0-9a-f]{64}$")


def _read_studio_install_id() -> str:
    """Per-install opaque id at $STUDIO_HOME/share/studio_install_id. Returns "" when absent or not a 64-char
    lowercase-hex token; a launcher with a baked id rejects "", so it restores a missing id before starting
    Studio. Carries no install-path info (matters when Unsloth runs -H 0.0.0.0)."""
    try:
        token = (
            (_STUDIO_ROOT_RESOLVED / "share" / "studio_install_id")
            .read_text(encoding = "utf-8")
            .strip()
        )
    except (OSError, ValueError):
        return ""
    return token if _STUDIO_INSTALL_ID_RE.fullmatch(token) else ""


_STUDIO_ROOT_ID_CACHE: str = _read_studio_install_id()


def _studio_root_id() -> str:
    """Same-install discriminator for /api/health (cached at import). Empty when no installer token is
    present."""
    return _STUDIO_ROOT_ID_CACHE


# Some Windows installs map .js to text/plain; fix before StaticFiles.
if sys.platform == "win32":
    mimetypes.add_type("application/javascript", ".js")
    mimetypes.add_type("text/css", ".css")

if os.getenv("ENVIRONMENT_TYPE", "production") == "production":
    warnings.filterwarnings("ignore")

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.staticfiles import NotModifiedResponse
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from starlette.middleware.gzip import GZipMiddleware
from pathlib import Path
from datetime import datetime

from routes import (
    auth_router,
    chat_export_router,
    chat_history_router,
    data_recipe_router,
    datasets_router,
    export_router,
    external_import_router,
    inference_router,
    inference_studio_router,
    mcp_servers_router,
    mcp_servers_public_router,
    openai_fine_tuning_router,
    skills_router,
    computer_use_router,
    models_router,
    providers_router,
    openai_codex_auth_router,
    rag_router,
    research_runs_router,
    chat_generation_runs_router,
    training_history_router,
    training_router,
    video_router,
    video_openai_router,
    youtube_router,
)
import routes.browser as _browser_routes
from routes.llama import router as llama_router
from routes.engines import router as engines_router
from routes.llama_compat import is_engine_probe_path, router as llama_compat_router
from routes.unsloth_instance import router as unsloth_instance_router
from routes.whisper import router as whisper_router
from routes.video_restyle import router as video_restyle_router
from routes.npu import router as npu_router
from routes.system_live import router as system_live_router
from routes.preview import router as preview_router
from routes.editor_preview import (
    FRAME_UPLOAD_PATH,
    MAX_FRAME as EDITOR_PREVIEW_MAX_FRAME,
    adapter_upload_allowed,
    router as editor_preview_router,
)
from hub.routes import (
    inventory_router as hub_inventory_router,
    datasets_router as hub_datasets_router,
    token_router as hub_token_router,
)
from picker.routes import templates_router as picker_templates_router
from hub.schemas.downloads import TransportCapabilities
from hub.utils.download_registry import (
    get_download_transport_capabilities,
    reap_orphan_workers as reap_hub_orphan_workers,
    terminate_active_downloads as terminate_hub_downloads,
)
from routes.settings import router as settings_router
from routes.claude_desktop import router as claude_desktop_router
from routes.sandbox_capability import router as sandbox_capability_router
from routes.systemone import MCP_PATH as DECISIONS_MCP_PATH, RequireStudioAuth
from routes.systemone import router as systemone_router
from routes.prompts import router as prompts_router
from routes.scheduled_tasks import router as scheduled_tasks_router
from routes.characters import chats_router as character_chats_router
from routes.characters import personas_router
from routes.characters import router as characters_router
from routes.library import router as library_router
from routes.profile_stats import router as profile_stats_router
from auth import policy as auth_policy, storage
from auth.authentication import authenticated_via_api_key, get_current_subject
from hub.utils.host_paths import redact_inventory_host_paths
from utils.hardware import (
    start_background_detection,
    get_device,
    DeviceType,
    get_backend_visible_gpu_info,
)
import utils.hardware.hardware as _hw_module

from utils.torch_warmup import (
    DISABLE_ENV_VAR,
    background_media_import,
    gate_torch_stack_import,
    join_background_warm,
    prewarm_diffusers_if_image_models_exist,
    prewarm_quant_probe_if_image_models_exist,
    reset_background_warm,
    start_background_warm,
    warm_status,
)
from utils.cache_cleanup import (
    clear_compiled_cache_unless_shared as _clear_compiled_cache_unless_shared,
)
from utils.lifespan_shutdown import run_lifespan_shutdown
from utils.native_path_leases import native_path_leases_supported

from utils.client_ip import client_ip
from utils.hf_endpoint import (
    DEFAULTS_BY_HEALTH_KEY as _HF_ENDPOINT_DEFAULTS,
    endpoint_is_reachable_by as _endpoint_is_reachable_by,
    browser_hf_endpoint,
    csp_asset_sources,
    csp_connect_sources,
    get_hf_datasets_server,
)
from hub import endpoint_proxy as _hub_endpoint_proxy
from hub.modelscope.router import (
    BROWSER_PREFIX as _MODELSCOPE_BROWSER_PREFIX,
    build_router as _build_modelscope_router,
)
from utils.hub_settings import active_source as _active_hub_source
from utils.update_status import (
    get_studio_install_source_status,
    get_studio_update_status,
)
from utils.release_notes import get_release_notes, is_supported_version_query
from utils.studio_version import get_studio_version
from utils.api_errors import install_api_error_handlers


def get_unsloth_version() -> str:
    try:
        return package_version("unsloth")
    except PackageNotFoundError:
        pass

    # Version literal moved to _version.py; scan both for a half-updated tree.
    root = _Path(__file__).resolve().parents[2] / "unsloth"
    for version_file in (root / "_version.py", root / "models" / "_utils.py"):
        try:
            for line in version_file.read_text(encoding = "utf-8").splitlines():
                if line.startswith("__version__ = "):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
        except (OSError, UnicodeDecodeError):
            continue
    return "dev"


UNSLOTH_VERSION = get_unsloth_version()
STUDIO_VERSION = get_studio_version()


def _load_desktop_owner() -> dict[str, str] | None:
    token = os.environ.pop("UNSLOTH_STUDIO_DESKTOP_OWNER_TOKEN", "")
    kind = os.environ.pop("UNSLOTH_STUDIO_DESKTOP_OWNER_KIND", "")
    if kind != "tauri" or not token:
        return None
    return {
        "kind": "tauri",
        "token_sha256": hashlib.sha256(token.encode("utf-8")).hexdigest(),
    }


_DESKTOP_OWNER = _load_desktop_owner()

# Desktop runs the backend locally, so stdio MCP is safe; a tunnel can suspend this default.
if _DESKTOP_OWNER:
    from utils.host_policy import apply_stdio_mcp_loopback_default as _apply_desktop_stdio_default
    _apply_desktop_stdio_default("127.0.0.1")
    del _apply_desktop_stdio_default


def _desktop_owner() -> dict[str, str] | None:
    return _DESKTOP_OWNER


def _start_helper_precache_if_enabled() -> None:
    """Start optional Helper LLM GGUF pre-cache only after explicit opt-in."""
    try:
        from utils.helper_precache_settings import should_preload_helper_on_startup
        if not should_preload_helper_on_startup():
            return
    except Exception:
        return

    import threading

    def _precache():
        try:
            from utils.datasets.llm_assist import precache_helper_gguf
            precache_helper_gguf()
        except Exception:
            pass  # non-critical

    threading.Thread(target = _precache, daemon = True, name = "helper-gguf-precache").start()


def _run_llama_cpp_startup_probes(app: FastAPI) -> None:
    """Run llama.cpp probes off the startup path; GitHub freshness checks and macOS Gatekeeper stall
    them."""
    try:
        from core.inference.llama_cpp import LlamaCppBackend
        from utils.llama_cpp_freshness import (
            check_prebuilt_freshness,
            format_stale_warning,
        )

        _bin = LlamaCppBackend._find_llama_server_binary()
        _caps = LlamaCppBackend.probe_server_capabilities(_bin)
        app.state.llama_cpp_capabilities = _caps
        # Warm the --version cache read by the first GGUF load.
        if _caps.get("found"):
            try:
                LlamaCppBackend.probe_build_number(_bin)
            except Exception as _build_exc:
                import structlog as _structlog
                _structlog.get_logger(__name__).debug(
                    "llama.cpp build probe failed: %s", _build_exc
                )
        _freshness = check_prebuilt_freshness(_bin)
        app.state.llama_cpp_freshness = _freshness

        import structlog as _structlog

        _log = _structlog.get_logger(__name__)
        if (
            _caps.get("found")
            and not _caps.get("supports_mtp")
            and not _caps.get("mtp_probe_inconclusive")
        ):
            _msg = (
                "Unsloth optimized llama.cpp prebuilt lacks MTP support "
                "(--spec-type mtp/draft-mtp). Run `unsloth studio update`. "
                "MTP GGUFs will load without speculative decoding."
            )
            _log.warning(_msg)
            print(f"WARNING: {_msg}", flush = True)
        if _freshness.get("stale"):
            _msg = format_stale_warning(_freshness)
            _log.warning(_msg)
            print(f"WARNING: {_msg}", flush = True)
    except Exception as _probe_exc:
        import structlog as _structlog
        _structlog.get_logger(__name__).debug("llama.cpp startup probes failed: %s", _probe_exc)


def _start_llama_cpp_probes_if_enabled(app: FastAPI) -> None:
    """Run the llama.cpp startup probes on a daemon thread, off the startup critical path. Skipped entirely
    when update checks are disabled, so a fully offline boot makes no background network calls."""
    if os.environ.get("UNSLOTH_DISABLE_UPDATE_CHECK") == "1":
        return

    from utils.audio_cpp_update import start_model_specs_backfill

    start_model_specs_backfill()
    threading.Thread(
        target = _run_llama_cpp_startup_probes,
        args = (app,),
        daemon = True,
        name = "llama-cpp-startup-probe",
    ).start()


# Torch warm start gate: set by the first response, and at shutdown so a parked warm reaches its epoch check.
_first_response_sent = threading.Event()


# Snapshot once per lifespan: saving the setting changes the next launch only.
_startup_ml_warmup_features: frozenset[str] = frozenset()
_hardware_detection_requested = False


def _ml_warmup_enabled(feature: Optional[str] = None) -> bool:
    if os.environ.get(DISABLE_ENV_VAR) == "1":
        return False
    return (
        bool(_startup_ml_warmup_features)
        if feature is None
        else feature in _startup_ml_warmup_features
    )


def _hardware_detection_deferred() -> bool:
    return not (_ml_warmup_enabled("hardware") or _hardware_detection_requested)


_post_warm_thread: Optional[threading.Thread] = None
_post_warm_lock = threading.Lock()
# Bumped every start/stop so a worker parked in join_background_warm() cannot act after shutdown.
_post_warm_generation = 0


def _post_warm_current_generation() -> int:
    with _post_warm_lock:
        return _post_warm_generation


def _start_post_warm_thread() -> bool:
    """Start a worker even if an old one is parked in the warm join, else a restart is left with none."""
    global _post_warm_thread, _post_warm_generation
    with _post_warm_lock:
        _post_warm_generation += 1
        mine = _post_warm_generation
        thread = threading.Thread(
            target = _post_warm_background_work,
            args = (mine,),
            daemon = True,
            name = f"post-warm-{mine}",
        )
        _post_warm_thread = thread
    thread.start()
    return True


def _stop_post_warm_thread() -> None:
    """Retire whatever worker is current; never wait for it. Joining would hold shutdown for the rest of the ML
    stack import, the stall this path exists to avoid; bumping the generation suffices, since the worker
    re-reads it after its join."""
    global _post_warm_generation
    with _post_warm_lock:
        _post_warm_generation += 1


def _post_warm_retired(generation: Optional[int]) -> bool:
    """True when this post-warm worker's lifespan has ended (logs once when it has). The remaining work imports
    optional platform or RAG scheduling modules, so none of it may start for a stopped lifespan."""
    if generation is None or _post_warm_current_generation() == generation:
        return False
    import structlog as _structlog

    _structlog.get_logger(__name__).info(
        "post-warm work %s stood down: its lifespan ended while the ML stack was still loading",
        generation,
    )
    return True


def _start_linked_folder_auto_sync(generation: Optional[int]) -> None:
    # A real lifespan worker carries a generation; direct calls without one are tests.
    if generation is None:
        return
    try:
        from core.rag.folder_sync import start_auto_sync
        from storage.studio_db import get_chat_project
        start_auto_sync(
            admission_lock = _post_warm_lock,
            admit = lambda: _post_warm_generation == generation,
            project_exists = lambda project_id: get_chat_project(project_id) is not None,
        )
    except Exception as exc:
        import structlog as _structlog
        _structlog.get_logger(__name__).warning(
            "linked-folder auto-sync failed at startup: %s", exc
        )


def _post_warm_background_work(generation: Optional[int] = None) -> None:
    """Runs repair and linked-folder work after the warm join, keeping the MLX probe off the login path."""
    join_background_warm()

    # Shutdown can land during the join above; recheck before every action.
    if _post_warm_retired(generation):
        return

    # Repair waits for hardware; Apple Silicon cold starts must not import mlx_lm/transformers.
    def repair_mlx() -> None:
        try:
            from utils.mlx_repair import start_mlx_autorepair_if_needed
            if _post_warm_retired(generation):
                return
            start_mlx_autorepair_if_needed()
        except Exception as exc:
            import structlog as _structlog
            _structlog.get_logger(__name__).warning("mlx autorepair skipped: %s", exc)

    if _ml_warmup_enabled("hardware") or _hw_module.DETECTION_COMPLETE.is_set():
        repair_mlx()
    elif _hw_module.is_apple_silicon() and generation is not None:

        def repair_after_detection() -> None:
            while not _post_warm_retired(generation):
                if _hw_module.DETECTION_COMPLETE.wait(0.5):
                    repair_mlx()
                    return

        threading.Thread(
            target = repair_after_detection, name = "mlx-repair-on-demand", daemon = True
        ).start()

    if _post_warm_retired(generation):
        return
    # Off the polled path: /api/system must not import torchao itself.
    if _ml_warmup_enabled("media") and "torch" in sys.modules:
        # Inside the media import window: skipped once a load claimed it; /api/system resolves both later.
        with background_media_import() as _window_open:
            if _window_open:
                try:
                    _refresh_dense_quant_capability()
                except Exception as _dq_exc:  # noqa: BLE001 -- a picker label must never break the warm
                    import structlog as _structlog
                    _structlog.get_logger(__name__).debug(
                        "dense quant capability skipped: %s", _dq_exc
                    )
                try:
                    _refresh_quantised_streaming_capability()
                except Exception as _qs_exc:  # noqa: BLE001 -- a picker tier must never break the warm
                    import structlog as _structlog
                    _structlog.get_logger(__name__).debug(
                        "quantised streaming capability skipped: %s", _qs_exc
                    )

    if _post_warm_retired(generation):
        return
    _start_linked_folder_auto_sync(generation)

    try:
        from core import chat_originals
        from core.inference import temporary_media
        from core.training.account_jobs import startup_reconciliation_accounts
        from utils.account_context import run_as

        for account in startup_reconciliation_accounts():
            if _post_warm_retired(generation):
                return
            run_as(account, chat_originals.sweep, True)
            run_as(account, temporary_media.sweep)
    except Exception:  # noqa: BLE001
        pass

    # Last: optional latency work, only with image/video models.
    if _post_warm_retired(generation):
        return
    if _ml_warmup_enabled("media"):
        try:
            # The allocating smoke test has its own selection, separate from library imports.
            prewarm_diffusers_if_image_models_exist(warm_quantization = False)
        except Exception as _prewarm_exc:  # noqa: BLE001 -- latency work must never end the worker
            import structlog as _structlog
            _structlog.get_logger(__name__).debug("diffusers prewarm skipped: %s", _prewarm_exc)

    if _post_warm_retired(generation):
        return
    if _ml_warmup_enabled("quantization"):
        prewarm_quant_probe_if_image_models_exist()


def clear_compiled_cache_unless_shared(app: FastAPI) -> None:
    """Clear the compiled cache unless a sibling backend of this install is live. The decision lives in
    cache_cleanup, next to the paths it clears and the lock that serializes it against a sibling's startup;
    run_server puts the probe on app.state because main.py must not import run.py back."""
    _clear_compiled_cache_unless_shared(getattr(app.state, "live_sibling_backend", None))


def banner_autofill_available(app_state, environ) -> bool:
    """Read the launch's api_only flag, not UNSLOTH_API_ONLY, which outlives a re-launched run_server()."""
    if getattr(app_state, "suppress_bootstrap_injection", False):
        return False
    api_only = getattr(app_state, "api_only", None)
    if api_only is None:
        api_only = environ.get("UNSLOTH_API_ONLY") == "1"
    # Desktop-owned: the console gets the path, never the password (desktop logs land in bug reports).
    return not api_only or _desktop_owner() is not None


def bootstrap_banner_lines(
    username: str, bootstrap_path, password: Optional[str], *, autofill_available: bool
) -> "list[str]":
    """Omit the password from the banner when autofill fills the login form; logs reach bug reports."""
    lines = ["=" * 60, "DEFAULT ADMIN ACCOUNT CREATED", f"    username: {username}"]
    if autofill_available or not password:
        lines.append(f"    password saved to: {bootstrap_path}")
    else:
        lines.append(f"    password: {password}")
        lines.append(f"    also saved to: {bootstrap_path}")
    lines.append("    Open the Unsloth UI to sign in and change it.")
    lines.append("=" * 60)
    return lines


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: seed defaults, run maintenance and selected warmups. Shutdown: clean up compiled cache."""

    import time as _time

    global _startup_ml_warmup_features, _hardware_detection_requested
    # Before anything below opens studio.db.
    from storage.db_repair import repair_if_damaged
    from utils.paths import studio_db_path

    repair_if_damaged(studio_db_path())

    from utils.ml_warmup_settings import get_startup_ml_warmup_features

    _startup_ml_warmup_features = get_startup_ml_warmup_features()
    _hardware_detection_requested = False
    _lifespan_started = _time.perf_counter()
    import structlog as _structlog

    _lifespan_log = _structlog.get_logger(__name__)
    # Started first so keygen overlaps the steps below.
    from core.inference.key_exchange import start_key_pair

    _install_key_pair = start_key_pair()
    clear_compiled_cache_unless_shared(app)

    # Without a catch-all the engine paths answer 405, read as 'exists'.
    if not getattr(app.state, "frontend_mounted", False):
        try:
            from routes.llama_compat import add_get_denials
            add_get_denials(app)
        except Exception:  # noqa: BLE001 -- never block startup over a discovery route
            _lifespan_log.warning("could not install API-only probe denials", exc_info = True)

    # Migrate the legacy sandbox at startup, not on first request: cross-filesystem copies take minutes.
    try:
        from core.inference.tools import (
            migrate_legacy_sandbox_in_background,
            start_sandbox_recovery,
        )
        migrate_legacy_sandbox_in_background()
        # Recover killed-run deletions at startup; they otherwise wait for a Python or terminal call.
        start_sandbox_recovery()
    except Exception:  # noqa: BLE001
        pass

    def _prune_open_staging_in_background() -> None:
        try:
            from utils.paths.path_utils import prune_open_staging
            prune_open_staging()
        except Exception:  # noqa: BLE001
            _lifespan_log.warning("could not prune open-staging", exc_info = True)

    # Off the startup path: the cache can sit on a slow mount, and a tool launched first runs the same cleanup.
    threading.Thread(
        target = _prune_open_staging_in_background, name = "open-staging-prune", daemon = True
    ).start()

    # Warm the OS sandbox probe so the "off" gate has an answer.
    try:
        from core.inference.os_sandbox import start_tool_isolation_warmup
        start_tool_isolation_warmup()
    except Exception:  # noqa: BLE001 -- the first tool call probes instead
        _lifespan_log.warning("could not start the sandbox warm-up", exc_info = True)

    # Windows AMD driver with the ROCm/TheRock#7221 idle-eviction bug: one log line, plus gpu.driver_warning.
    try:
        from utils.hardware.hardware import start_amd_driver_check
        start_amd_driver_check()
    except Exception:  # noqa: BLE001 -- a warning, never a startup failure
        _lifespan_log.debug("could not start the AMD driver check", exc_info = True)

    try:
        from hub.services.models.account_access import adopt_unnamed_public_proofs
        from utils.hub_settings import operator_hf_endpoint
        adopt_unnamed_public_proofs(operator_hf_endpoint())
    except Exception:  # noqa: BLE001 -- unnamed proofs are then only ignored
        _lifespan_log.warning("could not name recorded public-repo proofs", exc_info = True)

    # Remove stale .venv_overlay from old versions; switching now uses .venv_t5/.
    overlay_dir = Path(__file__).resolve().parent.parent.parent / ".venv_overlay"
    if overlay_dir.is_dir():
        shutil.rmtree(overlay_dir, ignore_errors = True)

    from storage import rag_db

    rag_db.start_wal_keepers()

    # Before the first writer, so startup's own connections stop checkpointing too.
    try:
        from storage.studio_db import open_wal_keeper
        open_wal_keeper()
    except Exception as exc:
        _lifespan_log.warning("studio.db WAL keeper failed at startup: %s", exc)
    # Same for auth.db, before account reconciliation and admin seeding open it.
    try:
        storage.open_wal_keeper()
    except Exception as exc:
        _lifespan_log.warning("auth.db WAL keeper failed at startup: %s", exc)

    from utils.account_context import OWNER as _owner_account, run_as as _run_as

    try:
        from core.training.account_jobs import startup_reconciliation_accounts
        _reconcile_accounts = startup_reconciliation_accounts()
    except Exception as exc:
        _lifespan_log.warning("could not enumerate accounts to reconcile: %s", exc)
        _reconcile_accounts = [_owner_account]

    for _account in _reconcile_accounts:
        if not _account.is_owner:
            repair_if_damaged(_run_as(_account, studio_db_path))
        try:
            from storage.studio_db import cleanup_orphaned_runs
            _run_as(_account, cleanup_orphaned_runs)
        except Exception as exc:
            _lifespan_log.warning("cleanup_orphaned_runs failed at startup: %s", exc)

        try:
            from storage.chat_generation_runs_db import reconcile_orphaned_runs
            reconciled_chat_runs = _run_as(_account, reconcile_orphaned_runs)
            if reconciled_chat_runs:
                _lifespan_log.warning(
                    "Marked %s interrupted chat generation run(s) failed after restart.",
                    reconciled_chat_runs,
                )
        except Exception as exc:
            _lifespan_log.warning("chat generation orphan reconciliation failed: %s", exc)

        # Each account has its own rag.db, so its stuck ingestion jobs are only visible from inside it.
        try:
            from storage.rag_db import reconcile_orphaned_ingestion_jobs
            _run_as(_account, reconcile_orphaned_ingestion_jobs)
        except Exception as exc:
            _lifespan_log.warning("reconcile_orphaned_ingestion_jobs failed at startup: %s", exc)

    try:
        from hub.services.models.local_inventory import register_launch_scan_folders
        _run_as(_owner_account, register_launch_scan_folders)
    except Exception as exc:
        _lifespan_log.warning("--models-dir registration failed at startup: %s", exc)

    try:
        # Boot settles only orphaned runs; wedged runs are swept on a timer after lease expiry.
        from core.inference.chat_generation_runs import start_lease_sweeper
        start_lease_sweeper(app)
    except Exception as exc:
        _lifespan_log.warning("chat generation lease sweeper failed to start: %s", exc)

    # Stops the runs whose owner asked for them to end with the tab, once no tab follows them.
    from state import unattended_runs as _unattended_runs

    _unattended_runs.start()

    reap_hub_orphan_workers()
    try:
        from hub.utils.download_manifest import migrate_ordinary_v2_manifests_for_downgrade
        migrated_manifests = migrate_ordinary_v2_manifests_for_downgrade()
        if migrated_manifests:
            _lifespan_log.info(
                "Migrated %s Hub download manifest(s) for downgrade compatibility.",
                migrated_manifests,
            )
    except Exception as exc:
        _lifespan_log.warning("Hub manifest compatibility migration failed: %s", exc)

    # llama.cpp probes go async: inline, macOS Gatekeeper could delay startup by tens of seconds.
    app.state.llama_cpp_capabilities = None
    app.state.llama_cpp_freshness = None
    _start_llama_cpp_probes_if_enabled(app)

    # Embeddings stay cold until ingestion or retrieval actually requests vectors.
    _start_helper_precache_if_enabled()

    from core.inference.audio_inputs import start_sweeper as _start_audio_input_sweeper

    _start_audio_input_sweeper()

    from core.research_runs import ResearchSupervisor

    app.state.research_supervisor = ResearchSupervisor(app)
    app.state.research_supervisor.start()
    try:
        # The supervisor resumes runs that asked to stop with their tab; their watches died with the old process.
        from routes.research_runs import rearm_unattended_research_runs
        rearm_unattended_research_runs(app)
    except Exception as exc:
        _lifespan_log.warning("re-arming unattended research runs failed: %s", exc)

    from core.inference import pc_restart_guard

    pc_restart_guard.start()

    from core.scheduled_tasks.scheduler import ScheduledTaskScheduler

    app.state.scheduled_task_scheduler = ScheduledTaskScheduler(app)
    app.state.scheduled_task_scheduler.start()

    from core.inference.chat_generation_runs import ChatGenerationSupervisor

    app.state.chat_generation_supervisor = ChatGenerationSupervisor(app)

    # Idle auto-unload loop (no-op unless the OpenAI auto-unload TTL is set).
    from core.inference.llama_keepwarm import idle_unload_loop, sweep_slot_save_dir

    sweep_slot_save_dir()
    from core.inference.sd_cpp_lora_copies import sweep_leftovers

    sweep_leftovers()
    app.state.idle_unload_task = asyncio.create_task(idle_unload_loop())

    from core.external_import.sync import sync_loop as external_import_sync_loop

    app.state.external_import_sync_task = asyncio.create_task(external_import_sync_loop())

    # Initialize RSA key pair for API key encryption (external providers).
    _install_key_pair()

    # Stall thread-dump watchdog (#9712), only with UNSLOTH_STUDIO_STALL_WATCHDOG=1.
    from utils.stall_watchdog import stand_down_for_the_warm, start_stall_watchdog

    _startup_warm_expected = _ml_warmup_enabled()
    start_stall_watchdog(
        asyncio.get_running_loop(),
        suppress = lambda: stand_down_for_the_warm(warm_expected = _startup_warm_expected),
    )

    _lifespan_log.info(
        "lifespan pre-auth setup completed in %.1fms",
        (_time.perf_counter() - _lifespan_started) * 1000,
    )

    # Never capture the bootstrap password when a public URL serves the default credential.
    _suppress_bootstrap = getattr(app.state, "suppress_bootstrap_injection", False)
    _created = storage.ensure_default_admin()
    app.state.bootstrap_password = None if _suppress_bootstrap else storage.get_bootstrap_password()
    # Read by desktop-login, which cannot import this module.
    app.state.desktop_owned = _desktop_owner() is not None
    # A tunnel launch runs the pre-bind gate first and that gate seeds the account, so
    # _created is False there and the whole banner would be skipped on exactly the launch
    # that needs it. requires_password_change: the gate may also have taken a new password
    # at its prompt, which retires the bootstrap one.
    if (_created or storage.admin_created_this_process()) and storage.requires_password_change(
        storage.DEFAULT_ADMIN_USERNAME
    ):
        bootstrap_path = storage.DB_PATH.parent / ".bootstrap_password"
        _autofill = banner_autofill_available(app.state, os.environ)
        print(
            "\n"
            + "\n".join(
                bootstrap_banner_lines(
                    storage.DEFAULT_ADMIN_USERNAME,
                    bootstrap_path,
                    storage.get_bootstrap_password(),
                    autofill_available = _autofill,
                )
            )
            + "\n"
        )

    def _claude_desktop(step: str, *args) -> None:
        try:
            from routes import claude_desktop
            getattr(claude_desktop, step)(*args)
        except Exception as exc:
            _lifespan_log.warning("Claude Desktop %s failed: %s", step, exc)

    threading.Thread(
        target = _claude_desktop,
        args = ("recover", getattr(app.state, "server_port", None)),
        name = "claude-desktop-recover",
        daemon = True,
    ).start()

    # Last, so it never contends for the GIL before the socket binds; its stages wait for the first response.
    _first_response_sent.clear()
    if _ml_warmup_enabled():
        start_background_warm(gate = _first_response_sent, features = _startup_ml_warmup_features)
    _start_post_warm_thread()

    _lifespan_log.info(
        "lifespan startup completed in %.1fms",
        (_time.perf_counter() - _lifespan_started) * 1000,
    )
    # Persist only authenticated third-party usage; the monitor stays storage-agnostic until startup.
    from core.inference.api_monitor import api_monitor as _api_monitor
    from storage.api_usage_db import (
        acquire_api_usage_writer as _acquire_api_usage_writer,
        enqueue_api_usage as _enqueue_api_usage,
        release_api_usage_writer as _release_api_usage_writer,
    )

    _api_usage_writer_lease = _acquire_api_usage_writer()
    _api_usage_callback_lease = _api_monitor.acquire_terminal_callback(_enqueue_api_usage)
    yield

    # Remove only this callback; a live sibling keeps the writer, and the last owner drains off-loop.
    _api_monitor.release_terminal_callback(_api_usage_callback_lease)

    # Before any shutdown await: a warm finishing during one would still read the lifespan as current.
    _stop_post_warm_thread()

    # Before teardown blocks the loop, or shutdown dumps as a stall.
    from utils.stall_watchdog import stop_stall_watchdog

    stop_stall_watchdog()

    # Retire the warm at shutdown entry too, or startup imports continue during shutdown awaits.
    _invalidate_detection = getattr(_hw_module, "invalidate_detection", None)
    if _invalidate_detection is not None:
        _invalidate_detection()
    _first_response_sent.set()

    await asyncio.to_thread(_claude_desktop, "shutdown")

    await asyncio.to_thread(_release_api_usage_writer, _api_usage_writer_lease)

    from core.inference.openai_codex_auth import shutdown_flows

    await shutdown_flows()
    from core.inference.mcp_connectors import shutdown_flows as shutdown_mcp_sign_ins

    await shutdown_mcp_sign_ins()
    try:
        from core.rag.folder_sync import stop_auto_sync
        stop_auto_sync()
    except Exception as exc:
        _lifespan_log.warning("linked-folder auto-sync failed at shutdown: %s", exc)

    for _task_name in ("idle_unload_task", "external_import_sync_task"):
        _idle_task = getattr(app.state, _task_name, None)
        if _idle_task is not None:
            _idle_task.cancel()
            try:
                await _idle_task
            except asyncio.CancelledError:
                pass

    from state import unattended_runs as _unattended_runs

    await _unattended_runs.stop()

    _research_supervisor = getattr(app.state, "research_supervisor", None)
    if _research_supervisor is not None:
        await _research_supervisor.stop()

    _scheduled_task_scheduler = getattr(app.state, "scheduled_task_scheduler", None)
    if _scheduled_task_scheduler is not None:
        await _scheduled_task_scheduler.stop()

    _chat_generation_supervisor = getattr(app.state, "chat_generation_supervisor", None)
    if _chat_generation_supervisor is not None:
        await _chat_generation_supervisor.stop()

    from core.inference.llama_http import aclose as _close_llama_http

    await _close_llama_http()

    from core.systemone.laya_runtime import shutdown as shutdown_decisions

    await asyncio.to_thread(shutdown_decisions)

    try:
        from core.inference.tool_tasks import stop_all as _stop_tool_tasks
        await asyncio.to_thread(_stop_tool_tasks)
    except Exception as exc:
        logger.warning("stopping background tool tasks failed at shutdown: %s", exc)

    await run_lifespan_shutdown(
        terminate_hub_downloads,
        lambda: clear_compiled_cache_unless_shared(app),
        _hw_module,
    )
    # Shutdown cleared the state this warm produced, so release the one-per-process latch.
    reset_background_warm()

    # Last, so every other shutdown step has had its final write first.
    from storage.studio_db import close_wal_keeper

    close_wal_keeper()
    rag_db.close_wal_keeper()
    try:
        storage.close_wal_keeper()
    except Exception as exc:
        _lifespan_log.warning("auth.db WAL keeper failed to close: %s", exc)


app = FastAPI(
    title = "Unsloth UI Backend",
    version = UNSLOTH_VERSION,
    description = "Backend API for Unsloth UI - Training and Model Management",
    lifespan = lifespan,
    # Docs UIs re-registered on vendored assets: the CDN copies would run on the token origin.
    docs_url = None,
    redoc_url = None,
    swagger_ui_oauth2_redirect_url = None,
    # Served below instead, with the schema built off the event loop (#9712).
    openapi_url = None,
)
app.openapi_url = "/openapi.json"
app.state.secure = os.environ.get("UNSLOTH_SECURE") == "1"

from utils.lazy_asgi_app import LazyLifespanApp, combine_lifespans  # noqa: E402


def _build_decisions_mcp_app():
    from routes.systemone import decisions_mcp
    return decisions_mcp.http_app(path = "/", stateless_http = True, json_response = True)


def _decisions_on_at_startup() -> bool:
    from utils import systemone_settings
    return systemone_settings.get_enabled()


# Built lazily since fastmcp is slow to import; mounted ahead of /mcp, which would swallow it.
_decisions_mcp_app = LazyLifespanApp(
    _build_decisions_mcp_app, wanted_at_startup = _decisions_on_at_startup
)
app.router.lifespan_context = combine_lifespans(lifespan, _decisions_mcp_app.lifespan)
app.mount(DECISIONS_MCP_PATH, RequireStudioAuth(_decisions_mcp_app))

# Always mounted; the gate answers 404 until the owner turns agent access on.
from studio_mcp.gate import StudioMcpGate  # noqa: E402
from utils.mcp_access import is_mcp_enabled  # noqa: E402


def _build_studio_mcp_app():
    from mcp_server import create_studio_mcp
    return create_studio_mcp().http_app(path = "/", stateless_http = True)


_studio_mcp_app = LazyLifespanApp(_build_studio_mcp_app, wanted_at_startup = is_mcp_enabled)
app.router.lifespan_context = combine_lifespans(
    app.router.lifespan_context, _studio_mcp_app.lifespan
)
app.mount("/mcp", StudioMcpGate(_studio_mcp_app))
from core.inference.studio_tools_mcp import ChatRootPathMiddleware, remember_studio_app  # noqa: E402

remember_studio_app(app)
app.add_middleware(ChatRootPathMiddleware)

from loggers.config import LogConfig
from loggers.handlers import LoggingMiddleware

logger = LogConfig.setup_logging(
    service_name = "unsloth-studio-backend",
    env = os.getenv("ENVIRONMENT_TYPE", "production"),
)

app.add_middleware(LoggingMiddleware)

from core.inference.diffusion_gc_settle import HeapSettleMiddleware  # noqa: E402

app.add_middleware(HeapSettleMiddleware)

from utils.first_response_gate import FirstResponseGateMiddleware  # noqa: E402

app.add_middleware(FirstResponseGateMiddleware, event = _first_response_sent)

if os.environ.get("UNSLOTH_STUDIO_MCP_TOKEN", "").strip():
    logger.warning(
        "UNSLOTH_STUDIO_MCP_TOKEN is no longer used and /mcp refuses it. "
        "Agents connect with an Unsloth Studio API key (sk-unsloth-…) from Settings > API."
    )


class ResearchPortMiddleware:
    """Capture the bound port without replacing the ASGI receive channel."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            request_app = scope.get("app")
            supervisor = getattr(getattr(request_app, "state", None), "research_supervisor", None)
            if supervisor is not None:
                supervisor.note_server_address(scope.get("server"))
        await self.app(scope, receive, send)


app.add_middleware(ResearchPortMiddleware)


# img/media-src allow any https (HF model cards, as tauri.conf.json); others stay same-origin+HF.
from starlette.datastructures import MutableHeaders  # noqa: E402


_CSP_SCRIPT_NONCE_HEADER = "x-internal-script-nonce"
_ARTIFACT_PREVIEW_FRAME_PATH = "/api/inference/artifact-preview-frame"
# Framed shells: their own CSP frame-ancestors governs embedding, so no X-Frame-Options DENY.
_FRAME_SHELL_PATHS = frozenset(
    {
        _ARTIFACT_PREVIEW_FRAME_PATH,
        "/api/inference/mcp-app-frame",
        _browser_routes.BROWSER_FRAME_PATH,
        _browser_routes.BROWSER_PRINT_PATH,
    }
)
_DOCS_FONT_CSS = "https://fonts.googleapis.com"
_DOCS_FONT_FILES = "https://fonts.gstatic.com"
_DOCS_PATHS = frozenset({"/docs", "/docs/oauth2-redirect", "/redoc"})
_DOCS_ASSETS_URL = "/docs-assets"
_DOCS_ASSETS_DIR = Path(__file__).parent / "assets" / "docs_ui"


# /content is Colab's working directory -- more reliable than env vars.
import importlib.util as _importlib_util

_IS_COLAB = os.path.isdir("/content") and (
    bool(os.environ.get("COLAB_BACKEND_URL"))
    or bool(os.environ.get("COLAB_JUPYTER_IP"))
    or _importlib_util.find_spec("google.colab") is not None
)


def _reportable_hf_endpoints(request) -> dict:
    """Omit loopback and private endpoints from remote browsers, which would reach their own host or LAN."""
    from utils.hub_settings import saved_only_endpoints

    # The owner-only settings route guards a saved endpoint; the browser reaches it through the relay.
    hidden = saved_only_endpoints()
    reported = {}
    for key, value in (
        ("hf_endpoint", browser_hf_endpoint()),
        ("hf_datasets_server", get_hf_datasets_server()),
    ):
        if value not in hidden and _endpoint_is_reachable_by(value, client_ip(request)):
            reported[key] = value
        else:
            reported[key] = _HF_ENDPOINT_DEFAULTS[key]
    return reported


def _modelscope_page_links() -> dict:
    from utils.hub_settings import MODELSCOPE

    if _active_hub_source() != MODELSCOPE:
        return {}
    from hub.modelscope.upstream import page_links

    return {"modelscope_pages": page_links()}


_CSP_CACHE: dict = {}


def _build_csp(script_nonce: "str | None" = None, *, docs: bool = False) -> str:
    """Nonce-free policies are memoized on every input the build reads (env, saved-only set, Colab)."""
    if script_nonce:
        return _build_csp_uncached(script_nonce, docs = docs)
    key = _csp_key(docs)
    policy = _CSP_CACHE.get(key)
    if policy is None:
        policy = _build_csp_uncached(None, docs = docs)
        # A settings save in a worker thread can land mid-build; keep only a policy built from the key's inputs.
        if _csp_key(docs) == key:
            if len(_CSP_CACHE) >= 64:
                _CSP_CACHE.clear()
            _CSP_CACHE[key] = policy
    return policy


def _csp_key(docs: bool) -> tuple:
    from utils.hub_settings import SOURCE_ENV, saved_only_endpoints
    environ = os.environ
    return (
        docs,
        _IS_COLAB,
        environ.get("HF_ENDPOINT"),
        environ.get("HF_DATASETS_SERVER"),
        environ.get(SOURCE_ENV),
        saved_only_endpoints(),
    )


def _build_csp_uncached(script_nonce: "str | None" = None, *, docs: bool = False) -> str:
    script_src = "script-src 'self'"
    style_src = "style-src 'self' 'unsafe-inline'"
    worker_src = "worker-src 'self'"
    font_src = "font-src 'self' data:"
    if docs:
        # script-src deliberately untouched: docs bundles are same-origin and init runs off the nonce.
        style_src += f" {_DOCS_FONT_CSS}"
        font_src += f" {_DOCS_FONT_FILES}"
        worker_src += " blob:"
    if script_nonce:
        script_src += f" 'nonce-{script_nonce}'"
    # Colab frames span multi-level subdomains and null origins; sandboxed single user.
    frame_ancestors = "*" if _IS_COLAB else "'none'"

    # Mirror must be in connect-src; origins only since a path source matches exactly.
    hf_connect_src = " ".join(
        dict.fromkeys(
            (
                "https://huggingface.co",
                "https://datasets-server.huggingface.co",
                *csp_connect_sources(),
            )
        )
    )
    asset_sources = csp_asset_sources()
    hf_asset_src = (" " + " ".join(asset_sources)) if asset_sources else ""

    # Colab kernel scaffolding needs *.prod.colab.dev and *.googleusercontent.com; scripts keep a nonce.
    if _IS_COLAB:
        script_src += " https://*.prod.colab.dev https://*.googleusercontent.com"
        connect_src = (
            f"'self' blob: data: {hf_connect_src} "
            "https://*.prod.colab.dev wss://*.prod.colab.dev "
            "https://*.googleusercontent.com wss://*.googleusercontent.com"
        )
    else:
        connect_src = f"'self' {hf_connect_src}"

    return (
        "default-src 'self'; "
        f"img-src 'self' data: blob: https:{hf_asset_src}; "
        f"media-src 'self' data: blob: https:{hf_asset_src}; "
        f"connect-src {connect_src}; "
        f"{style_src}; "
        f"{script_src}; "
        f"{worker_src}; "
        f"{font_src}; "
        "frame-src 'self'; "
        f"frame-ancestors {frame_ancestors}; "
        "form-action 'self'; "
        "base-uri 'self'"
    )


# Any of these means the response already says how a browser may cache or revalidate it.
_CACHE_POLICY_HEADERS = ("cache-control", "expires", "etag", "last-modified")


class SecurityHeadersMiddleware:
    """Set baseline security headers; splice per-response inline-script nonces into CSP. Pure ASGI (not
    BaseHTTPMiddleware) so streaming responses are not wrapped in an anyio stream."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                # ASGI headers are an iterable; coerce to a list so MutableHeaders can mutate in place.
                raw = message.setdefault("headers", [])
                if not isinstance(raw, list):
                    raw = list(raw)
                    message["headers"] = raw
                headers = MutableHeaders(raw = raw)
                # Strip the internal nonce hand-off header so it never reaches the client
                nonce = headers.get(_CSP_SCRIPT_NONCE_HEADER)
                if nonce is not None:
                    del headers[_CSP_SCRIPT_NONCE_HEADER]
                headers.setdefault(
                    "Content-Security-Policy",
                    _build_csp(nonce, docs = path in _DOCS_PATHS),
                )
                # Omit X-Frame-Options in Colab: DENY would block serve_kernel_port_as_iframe regardless of CSP.
                if not _IS_COLAB and path not in _FRAME_SHELL_PATHS:
                    headers.setdefault("X-Frame-Options", "DENY")
                headers.setdefault("X-Content-Type-Options", "nosniff")
                headers.setdefault("Referrer-Policy", "no-referrer")
                headers.setdefault(
                    "Permissions-Policy",
                    "camera=(), microphone=(self), geolocation=()",
                )
                # Without no-store Chromium/WebView2 disk-cache every poll (~200 KB per 2 s idle).
                if path.startswith("/api/") and not any(
                    name in headers for name in _CACHE_POLICY_HEADERS
                ):
                    headers["Cache-Control"] = "no-store"
                headers["server"] = "unsloth-studio"
            await send(message)

        await self.app(scope, receive, send_wrapper)


app.add_middleware(SecurityHeadersMiddleware)


# Docs served from this origin: CDN scripts could read tokens in localStorage.
import secrets as _secrets_for_docs  # noqa: E402
from fastapi.openapi.docs import (  # noqa: E402
    get_redoc_html,
    get_swagger_ui_html,
    get_swagger_ui_oauth2_redirect_html,
)

# fastapi is unpinned: match the tag robustly so a reflowed template does not 500.
_SWAGGER_INIT_TAG = _re.compile(r"<script>(?=\s*const ui = SwaggerUIBundle)")
_OAUTH2_REDIRECT_TAG = _re.compile(r"<script>")


def _nonced_docs_response(html: str, *, tag: "_re.Pattern[str]") -> HTMLResponse:
    """Hand the page's own inline script a nonce; injected script never gets one."""
    nonce = _secrets_for_docs.token_urlsafe(16)
    nonced, replaced = tag.subn(f'<script nonce="{nonce}">', html, count = 1)
    if not replaced:
        # Upstream retemplated the page: fail loudly rather than serve a blank one.
        raise RuntimeError(f"docs template changed, inline script tag not found: {tag.pattern!r}")
    return HTMLResponse(nonced, headers = {_CSP_SCRIPT_NONCE_HEADER: nonce})


# Schema built on the event loop stalls requests (#9712); built once in a worker thread.
_openapi_build_lock = threading.Lock()
_build_openapi_schema = app.openapi


def _openapi_once() -> dict:
    with _openapi_build_lock:
        return _build_openapi_schema()


app.openapi = _openapi_once


# Rendered once per schema object, off the loop: a rebuilt schema (openapi_schema reset) is a new object.
_openapi_body_cache: dict = {}


def _openapi_body(root_path: str) -> bytes:
    schema = app.openapi()
    key = (root_path, app.root_path_in_servers)
    cached = _openapi_body_cache.get(key)
    if cached is not None and cached[0] is schema:
        return cached[1]
    served = schema
    # As FastAPI's built-in route: name the prefix a path-stripping proxy hides.
    if root_path and app.root_path_in_servers:
        if root_path not in {server.get("url") for server in schema.get("servers", [])}:
            served = {**schema, "servers": [{"url": root_path}, *schema.get("servers", [])]}
    body = JSONResponse(served).body
    if len(_openapi_body_cache) >= 8:
        _openapi_body_cache.clear()
    _openapi_body_cache[key] = (schema, body)
    return body


@app.get(app.openapi_url, include_in_schema = False)
async def openapi_json(request: Request):
    root_path = request.scope.get("root_path", "").rstrip("/")
    body = await asyncio.to_thread(_openapi_body, root_path)
    return Response(content = body, media_type = JSONResponse.media_type)


if _DOCS_ASSETS_DIR.is_dir():
    app.mount(
        _DOCS_ASSETS_URL,
        StaticFiles(directory = _DOCS_ASSETS_DIR),
        name = "docs-assets",
    )

    def _docs_url(request: Request, path: str) -> str:
        """Prefix with the mount point, as FastAPI's own docs routes do. Behind a path-stripping proxy (or
        `uvicorn --root-path`) the browser sees the prefix the server never does, so an unprefixed URL
        escapes the mapping and 404s."""
        return f"{request.scope.get('root_path', '').rstrip('/')}{path}"

    @app.get("/docs", include_in_schema = False)
    async def swagger_ui_html(request: Request):
        assets = _docs_url(request, _DOCS_ASSETS_URL)
        html = get_swagger_ui_html(
            openapi_url = _docs_url(request, app.openapi_url),
            title = f"{app.title} - Swagger UI",
            oauth2_redirect_url = _docs_url(request, "/docs/oauth2-redirect"),
            swagger_js_url = f"{assets}/swagger-ui-bundle.js",
            swagger_css_url = f"{assets}/swagger-ui.css",
            swagger_favicon_url = f"{assets}/favicon-32x32.png",
        ).body.decode()
        return _nonced_docs_response(html, tag = _SWAGGER_INIT_TAG)

    @app.get("/docs/oauth2-redirect", include_in_schema = False)
    async def swagger_ui_redirect():
        # This page is nothing but an inline script, so it needs the nonce too.
        html = get_swagger_ui_oauth2_redirect_html().body.decode()
        return _nonced_docs_response(html, tag = _OAUTH2_REDIRECT_TAG)

    @app.get("/redoc", include_in_schema = False)
    async def redoc_html(request: Request):
        assets = _docs_url(request, _DOCS_ASSETS_URL)
        # ReDoc's bundle carries no inline init, so this one needs no nonce.
        return HTMLResponse(
            get_redoc_html(
                openapi_url = _docs_url(request, app.openapi_url),
                title = f"{app.title} - ReDoc",
                redoc_js_url = f"{assets}/redoc.standalone.js",
                redoc_favicon_url = f"{assets}/favicon-32x32.png",
            ).body.decode()
        )


# Cap request bodies on protected POSTs; upload routes get explicit multipart headroom.
import json as _json_for_413  # noqa: E402
from utils.upload_limits import (  # noqa: E402
    STT_AUDIO_JSON_MAX_BYTES,
    STT_AUDIO_RAW_MAX_BYTES,
    LIBRARY_UPLOAD_MAX_BYTES,
    SANDBOX_UPLOAD_MAX_BYTES,
    UNSTRUCTURED_RECIPE_UPLOAD_MAX_BYTES,
    VIDEO_INPUT_REFERENCE_JSON_MAX_BYTES,
    VIDEO_INPUT_REFERENCE_MAX_BYTES,
    VIDEO_RESTYLE_UPLOAD_MAX_BYTES,
    audio_input_max_bytes,
    default_request_body_limit_bytes,
    upload_request_limit_bytes,
)
from utils.preauth_body import (  # noqa: E402
    PREAUTH_BODY_MAX_BYTES,
    caller_may_send_large_body_async,
)

_BODY_PROTECTED_PREFIXES = (
    # /v1 POSTs buffer JSON bodies, so cap the whole prefix; multipart routes are exact passthroughs.
    "/v1",
    "/p/",
    "/api/inference",
    "/api/picker",
    "/api/data-recipe",
    "/api/datasets",
    "/api/hub",
    "/api/chat",
    "/api/settings",
    "/api/train",
    "/api/export",
    "/api/library",
    "/api/browser",
    # Unauthenticated (login, refresh): every route takes a few hundred bytes of JSON.
    "/api/auth",
    "/mcp",
    # llama-server passthrough POSTs; keyless inference scope admits them.
    "/tokenize",
    "/detokenize",
    # Bodies read before auth: unlisted prefixes let unauthenticated clients stream unbounded.
    "/",
)
_DATASET_UPLOAD_PASSTHROUGH_PREFIXES = (
    "/api/datasets/upload",
    "/api/hub/datasets/upload",
)
# OpenAI-compatible fine-tuning upload: the same dataset upload and cap, matched by EXACT path.
_OPENAI_FILES_UPLOAD_PATH = "/v1/files"
_DATA_RECIPE_UNSTRUCTURED_UPLOAD_PASSTHROUGH_PREFIX = (
    "/api/data-recipe/seed/upload-unstructured-file"
)
# Diffusion dataset upload enforces its own cap like /api/datasets/upload; match this EXACT path.
_DIFFUSION_DATASET_UPLOAD_PATH = "/api/train/diffusion/dataset"
_STT_MULTIPART_UPLOAD_PATHS = (
    "/v1/audio/transcriptions",
    "/api/inference/audio/transcriptions",
    "/v1/audio/translations",
    "/api/inference/audio/translations",
)
_VIDEO_MULTIPART_UPLOAD_PATHS = (
    "/v1/videos",
    "/api/inference/videos",
)
_LIBRARY_UPLOAD_PATH = "/api/library/uploads"
_VIDEO_RESTYLE_UPLOAD_PATHS = (
    "/api/inference/video/restyle",
    "/api/inference/video/restyle/preview",
)
# RAG document uploads (knowledge base, thread, project, extract-text): multipart, capped by RAG_MAX_UPLOAD_BYTES in the route and
# spooled by FastAPI, so they pass through on Content-Length instead of being held in memory here.
_RAG_DOCUMENT_UPLOAD_RE = _re.compile(
    r"^/api/rag/(?:(?:knowledge-bases|threads|projects)/[^/]+/documents|extract-text)/?$"
)
# One file into a chat's sandbox folder (multipart, capped by the route), on both mounts of the router.
_SANDBOX_UPLOAD_RE = _re.compile(r"^/(?:api/inference|v1)/sandbox/[^/]+/upload/?$")
_UPLOAD_PASSTHROUGH_RE = _re.compile(
    f"(?:{_RAG_DOCUMENT_UPLOAD_RE.pattern})|(?:{_SANDBOX_UPLOAD_RE.pattern})"
)
# Streamed to disk and capped by the route itself; buffering here would hold 200 MiB in memory.
_AUDIO_INPUT_UPLOAD_PATHS = ("/api/inference/audio/inputs", "/v1/audio/inputs")
_BODY_UPLOAD_PASSTHROUGH_PREFIXES = (
    *_DATASET_UPLOAD_PASSTHROUGH_PREFIXES,
    _DATA_RECIPE_UNSTRUCTURED_UPLOAD_PASSTHROUGH_PREFIX,
)
# Matched by EXACT path (multipart uploads only), so sibling JSON sub-routes keep the normal cap.
_BODY_UPLOAD_PASSTHROUGH_EXACT_PATHS = (
    _DIFFUSION_DATASET_UPLOAD_PATH,
    *_AUDIO_INPUT_UPLOAD_PATHS,
    *_STT_MULTIPART_UPLOAD_PATHS,
    *_VIDEO_MULTIPART_UPLOAD_PATHS,
    _LIBRARY_UPLOAD_PATH,
    *_VIDEO_RESTYLE_UPLOAD_PATHS,
    _OPENAI_FILES_UPLOAD_PATH,
)
# Runs before auth, so only small bounded uploads may omit Content-Length; others keep 411.
_CHUNKED_UPLOAD_EXACT_PATHS = _VIDEO_MULTIPART_UPLOAD_PATHS


def _get_upload_passthrough_request_max_bytes(path: str) -> int:
    if path.startswith(_DATA_RECIPE_UNSTRUCTURED_UPLOAD_PASSTHROUGH_PREFIX):
        return upload_request_limit_bytes(UNSTRUCTURED_RECIPE_UPLOAD_MAX_BYTES)
    if path.rstrip("/") in _STT_MULTIPART_UPLOAD_PATHS:
        return upload_request_limit_bytes(STT_AUDIO_RAW_MAX_BYTES)
    if path.rstrip("/") in _VIDEO_MULTIPART_UPLOAD_PATHS:
        return max(
            upload_request_limit_bytes(VIDEO_INPUT_REFERENCE_MAX_BYTES),
            VIDEO_INPUT_REFERENCE_JSON_MAX_BYTES,
        )
    if path.rstrip("/") == _LIBRARY_UPLOAD_PATH:
        return upload_request_limit_bytes(LIBRARY_UPLOAD_MAX_BYTES)
    if path.rstrip("/") in _VIDEO_RESTYLE_UPLOAD_PATHS:
        return upload_request_limit_bytes(VIDEO_RESTYLE_UPLOAD_MAX_BYTES)
    if path.rstrip("/") in _AUDIO_INPUT_UPLOAD_PATHS:
        # None means no cap, as the route treats it.
        cap = audio_input_max_bytes()
        return sys.maxsize if cap is None else cap
    if _SANDBOX_UPLOAD_RE.match(path):
        return upload_request_limit_bytes(SANDBOX_UPLOAD_MAX_BYTES)
    if _RAG_DOCUMENT_UPLOAD_RE.match(path):
        from core.rag import config as _rag_config

        # RAG_MAX_UPLOAD_BYTES=0 means no cap, as the route treats it.
        if _rag_config.MAX_UPLOAD_BYTES <= 0:
            return sys.maxsize
        return upload_request_limit_bytes(_rag_config.MAX_UPLOAD_BYTES)
    # The trailing-slash variant reaches this middleware BEFORE the router's redirect_slashes
    # 307, so it must resolve to the same cap. JSON sub-routes keep extra path components.
    if path.startswith(_DATASET_UPLOAD_PASSTHROUGH_PREFIXES) or path.rstrip("/") in (
        _DIFFUSION_DATASET_UPLOAD_PATH,
        _OPENAI_FILES_UPLOAD_PATH,
    ):
        return upload_request_limit_bytes()
    return default_request_body_limit_bytes()


def _get_request_body_max_bytes(path: str) -> int:
    if FRAME_UPLOAD_PATH.fullmatch(path):
        return EDITOR_PREVIEW_MAX_FRAME
    if path.startswith("/api/inference/audio/transcribe/raw"):
        return STT_AUDIO_RAW_MAX_BYTES
    if path.startswith("/api/inference/audio/transcribe"):
        return STT_AUDIO_JSON_MAX_BYTES
    # multipart headroom over the raw stt cap for the openai transcription/translation routes
    if path.rstrip("/") in _STT_MULTIPART_UPLOAD_PATHS:
        return upload_request_limit_bytes(STT_AUDIO_RAW_MAX_BYTES)
    if path.rstrip("/") in _VIDEO_MULTIPART_UPLOAD_PATHS:
        return max(
            upload_request_limit_bytes(VIDEO_INPUT_REFERENCE_MAX_BYTES),
            VIDEO_INPUT_REFERENCE_JSON_MAX_BYTES,
        )
    return default_request_body_limit_bytes()


async def _send_411(send) -> None:
    payload = _json_for_413.dumps(
        {"detail": "Content-Length required for upload requests."},
    ).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": 411,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(payload)).encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": payload, "more_body": False})


async def _send_401(send) -> None:
    # Same 401 and detail as the route's own auth check, so the frontend refreshes its session.
    payload = _json_for_413.dumps({"detail": "Invalid or expired token"}).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": 401,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(payload)).encode("ascii")),
                (b"www-authenticate", b"Bearer"),
            ],
        }
    )
    await send({"type": "http.response.body", "body": payload, "more_body": False})


async def _send_413(send, total_bytes: int, max_bytes: int) -> None:
    payload = _json_for_413.dumps(
        {"detail": (f"Request body too large ({total_bytes:,} bytes; max {max_bytes:,}).")},
    ).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": 413,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(payload)).encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": payload, "more_body": False})


_ZSTD_BODY_PATH = "/v1/systemone"
_ZSTD_MIN_DECODED_BYTES = 8 * 1024 * 1024
_ZSTD_MAX_RATIO = 64
_ZSTD_MAX_FRAMES = 1024


# Decoding runs before the route's auth check, so an unauthenticated ~8 MiB frame can inflate to the full body
# cap: one decode at a time per event loop keeps concurrent bombs from multiplying that.
_ZSTD_DECODE_GATES: dict = {}


def _zstd_decode_gate() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    gate = _ZSTD_DECODE_GATES.get(loop)
    if gate is None:
        for stale in [k for k in _ZSTD_DECODE_GATES if k.is_closed()]:
            _ZSTD_DECODE_GATES.pop(stale, None)
        gate = _ZSTD_DECODE_GATES[loop] = asyncio.Semaphore(1)
    return gate


def _zstd_decode(zstd, data: bytes, limit: int) -> Optional[bytes]:
    view = memoryview(data)
    frames = []
    total = 0
    pos = 0
    while True:
        if len(frames) == _ZSTD_MAX_FRAMES:
            raise zstd.ZstdError("too many zstd frames")
        # Slice by get_frame_size, not unused_data: that copies the rest per frame (quadratic).
        end = pos + zstd.get_frame_size(view[pos:])
        decompressor = zstd.ZstdDecompressor()
        frame = decompressor.decompress(view[pos:end], max_length = limit + 1 - total)
        total += len(frame)
        if total > limit:
            return None
        if not decompressor.eof:
            raise zstd.ZstdError("truncated zstd frame")
        frames.append(frame)
        pos = end
        if pos == len(data):
            return b"".join(frames)


class MaxBodyMiddleware:
    """Reject oversized bodies on protected POST/PUT/PATCH; raw ASGI so chunked uploads cannot bypass the cap."""

    def __init__(
        self,
        app,
        max_bytes_getter,
        protected_prefixes: tuple,
        request_max_bytes_getter = None,
        upload_passthrough_prefixes: tuple = (),
        upload_passthrough_max_bytes_getter = None,
        upload_passthrough_exact_paths: tuple = (),
        chunked_upload_exact_paths: tuple = (),
        upload_passthrough_pattern = None,
        preauth_max_bytes = None,
        large_body_caller_check = None,
    ):
        self.app = app
        # Over this many bytes the caller must hold a credential the route would accept (an async
        # (scope, path) -> bool), checked before the body is read past it. None turns it off.
        self.preauth_max_bytes = preauth_max_bytes
        self.large_body_caller_check = large_body_caller_check
        self.max_bytes_getter = max_bytes_getter
        self.protected_prefixes = protected_prefixes
        self.request_max_bytes_getter = request_max_bytes_getter
        self.upload_passthrough_prefixes = upload_passthrough_prefixes
        self.upload_passthrough_max_bytes_getter = upload_passthrough_max_bytes_getter
        # Exact path, not prefix: sibling JSON sub-routes must keep the normal (small) body cap.
        self.upload_passthrough_exact_paths = upload_passthrough_exact_paths
        # The subset of those allowed to omit Content-Length; the rest still get a 411.
        self.chunked_upload_exact_paths = chunked_upload_exact_paths
        # Uploads whose path carries an id (RAG documents), matched by a compiled pattern.
        self.upload_passthrough_pattern = upload_passthrough_pattern

    def _is_upload_passthrough(self, path: str) -> bool:
        # Exact paths also match their trailing-slash variant (this runs before redirect_slashes).
        return (
            path.rstrip("/") in self.upload_passthrough_exact_paths
            or any(path.startswith(p) for p in self.upload_passthrough_prefixes)
            or (
                self.upload_passthrough_pattern is not None
                and self.upload_passthrough_pattern.match(path) is not None
            )
        )

    def _upload_passthrough_max_bytes(self, path: str) -> int:
        if self.upload_passthrough_max_bytes_getter is None:
            return int(self.max_bytes_getter())
        try:
            return int(self.upload_passthrough_max_bytes_getter(path))
        except TypeError:
            try:
                return int(self.upload_passthrough_max_bytes_getter())
            except Exception:
                return int(self.max_bytes_getter())
        except Exception:
            return int(self.max_bytes_getter())

    async def _large_body_refused(self, scope, path: str, size: int) -> bool:
        if self.large_body_caller_check is None or self.preauth_max_bytes is None:
            return False
        if size <= self.preauth_max_bytes:
            return False
        return not await self.large_body_caller_check(scope, path)

    def _request_max_bytes(self, path: str) -> int:
        if self.request_max_bytes_getter is None:
            return int(self.max_bytes_getter())
        try:
            return int(self.request_max_bytes_getter(path))
        except Exception:
            return int(self.max_bytes_getter())

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        method = scope.get("method", "").upper()
        path = scope.get("path", "")
        # Under `--root-path /x`, uvicorn keeps the prefix in `path`; match on the route path the router sees.
        root_path = scope.get("root_path") or ""
        if root_path and path.startswith(root_path):
            path = path[len(root_path) :] or "/"
        # DELETE too: several routes take a JSON body on DELETE (delete-cached, bulk thread delete).
        if method not in ("POST", "PUT", "PATCH", "DELETE") or not any(
            path.startswith(p) for p in self.protected_prefixes
        ):
            await self.app(scope, receive, send)
            return

        max_bytes = self._request_max_bytes(path)
        declared = None
        for name, value in scope.get("headers", []):
            if name == b"content-length":
                try:
                    declared = int(value.decode("latin-1"))
                except (ValueError, UnicodeDecodeError):
                    declared = None
                break
        # RFC 9112 6.3: Transfer-Encoding overrides Content-Length, and h11 keeps both headers, so a
        # small declared length would otherwise skip the streamed size and credential checks.
        if any(name == b"transfer-encoding" for name, _ in scope.get("headers", [])):
            declared = None

        if method != "DELETE" and self._is_upload_passthrough(path):
            upload_max_bytes = self._upload_passthrough_max_bytes(path)
            if declared is not None:
                if declared > upload_max_bytes:
                    await _send_413(send, declared, upload_max_bytes)
                    return
                if await self._large_body_refused(scope, path, declared):
                    await _send_401(send)
                    return
                await self.app(scope, receive, send)
                return
            if path.rstrip("/") not in self.chunked_upload_exact_paths:
                await _send_411(send)
                return
            max_bytes = upload_max_bytes

        if declared is not None and declared > max_bytes:
            await _send_413(send, declared, max_bytes)
            return
        caller_checked = False
        if declared is not None and await self._large_body_refused(scope, path, declared):
            await _send_401(send)
            return
        # Only a declared size over the limit ran the credential check above.
        if (
            declared is not None
            and self.preauth_max_bytes is not None
            and declared > self.preauth_max_bytes
        ):
            caller_checked = True

        chunks: list = []
        total = 0
        while True:
            msg = await receive()
            mtype = msg.get("type")
            if mtype == "http.disconnect":
                return
            if mtype != "http.request":
                # Mid-stream unexpected frame: forwarding would corrupt downstream
                return
            body = msg.get("body", b"") or b""
            if body:
                total += len(body)
                if total > max_bytes:
                    await _send_413(send, total, max_bytes)
                    return
                if (
                    not caller_checked
                    and self.preauth_max_bytes is not None
                    and total > self.preauth_max_bytes
                ):
                    caller_checked = True
                    if await self._large_body_refused(scope, path, total):
                        await _send_401(send)
                        return
                chunks.append(body)
            if not msg.get("more_body", False):
                break

        body = b"".join(chunks)
        headers = scope.get("headers", [])
        if (
            path.rstrip("/") == _ZSTD_BODY_PATH
            and dict(headers).get(b"content-encoding", b"").strip().lower() == b"zstd"
        ):
            try:
                from compression import zstd  # novermin
            except ImportError:
                try:
                    from backports import zstd
                except ImportError:
                    await JSONResponse(
                        {
                            "detail": "zstd request bodies need Python 3.14 or the backports.zstd package."
                        },
                        status_code = 415,
                    )(scope, receive, send)
                    return
            limit = min(max_bytes, max(_ZSTD_MIN_DECODED_BYTES, len(body) * _ZSTD_MAX_RATIO))
            # A small compressed body skipped the credential check above; bound what it decodes to.
            if (
                not caller_checked
                and self.preauth_max_bytes is not None
                and await self._large_body_refused(scope, path, limit)
            ):
                limit = self.preauth_max_bytes
            try:
                async with _zstd_decode_gate():
                    body = await asyncio.to_thread(_zstd_decode, zstd, body, limit)
            except zstd.ZstdError:
                await JSONResponse({"detail": "Request body is not valid zstd."}, status_code = 400)(
                    scope, receive, send
                )
                return
            if body is None:
                await JSONResponse(
                    {"detail": f"Decoded zstd request body is larger than {limit:,} bytes."},
                    status_code = 413,
                )(scope, receive, send)
                return
            scope = dict(
                scope,
                headers = [
                    (name, value)
                    for name, value in headers
                    if name not in (b"content-encoding", b"content-length")
                ]
                + [(b"content-length", str(len(body)).encode("ascii"))],
            )

        replayed = {"sent": False}

        async def replay_receive():
            if not replayed["sent"]:
                replayed["sent"] = True
                return {
                    "type": "http.request",
                    "body": body,
                    "more_body": False,
                }
            # After replay, fall through so http.disconnect still propagates.
            return await receive()

        await self.app(scope, replay_receive, send)


# Added before MaxBodyMiddleware so it runs inside it: the body it reads is already capped.
from utils.model_aliases import ModelAliasMiddleware  # noqa: E402

app.add_middleware(ModelAliasMiddleware)

# Idle auto-unload request tracker; added before MaxBodyMiddleware so only fully received requests count.
from core.inference.llama_keepwarm import LlamaKeepWarmMiddleware  # noqa: E402

app.add_middleware(LlamaKeepWarmMiddleware)


async def _large_body_caller_allowed(scope, path: str) -> bool:
    frame_upload = FRAME_UPLOAD_PATH.fullmatch(path)
    if frame_upload is not None and scope["method"] == "POST":
        # This route accepts the paired adapter's credential instead of a Studio login.
        return adapter_upload_allowed(Request(scope), *frame_upload.groups())
    return await caller_may_send_large_body_async(scope, path)


app.add_middleware(
    MaxBodyMiddleware,
    max_bytes_getter = default_request_body_limit_bytes,
    protected_prefixes = _BODY_PROTECTED_PREFIXES,
    request_max_bytes_getter = _get_request_body_max_bytes,
    upload_passthrough_prefixes = _BODY_UPLOAD_PASSTHROUGH_PREFIXES,
    upload_passthrough_max_bytes_getter = _get_upload_passthrough_request_max_bytes,
    upload_passthrough_exact_paths = _BODY_UPLOAD_PASSTHROUGH_EXACT_PATHS,
    chunked_upload_exact_paths = _CHUNKED_UPLOAD_EXACT_PATHS,
    upload_passthrough_pattern = _UPLOAD_PASSTHROUGH_RE,
    preauth_max_bytes = PREAUTH_BODY_MAX_BYTES,
    large_body_caller_check = _large_body_caller_allowed,
)


from starlette.responses import RedirectResponse as _RedirectResponse  # noqa: E402


@app.get("/recipes", include_in_schema = False)
@app.get("/recipes/{rest:path}", include_in_schema = False)
async def _recipes_redirect(rest: str = ""):
    target = "/data-recipes" + (("/" + rest) if rest else "")
    return _RedirectResponse(url = target, status_code = 308)


from utils.host_policy import (
    cors_origin_regex_for_mode,
    cors_origins_for_mode,
)  # noqa: E402
from utils import cors_settings as _cors_settings  # noqa: E402
from starlette.datastructures import Headers as _CorsHeaders  # noqa: E402


_cors_request_host: ContextVar[Optional[str]] = ContextVar("cors_request_host", default = None)


class RemoteAccessCORSMiddleware(CORSMiddleware):
    """Admit the published Cloudflare origin, on top of the startup allowlist."""

    def __init__(self, cors_app, *, remote_access_state, **kwargs):
        self.remote_access_state = remote_access_state
        self._policy_load_lock = asyncio.Lock()
        super().__init__(cors_app, **kwargs)

    async def __call__(self, scope, receive, send):
        token = None
        if scope["type"] == "http":
            headers = _CorsHeaders(scope = scope)
            origin = headers.get("origin")
            if (
                origin
                and _cors_settings.needs_policy_read()
                and not self._allowed_at_launch_or_tunnel(origin)
                and _cors_settings.normalize_origin(origin) is not None
            ):
                async with self._policy_load_lock:
                    if _cors_settings.needs_policy_read():
                        await asyncio.to_thread(_cors_settings.saved_settings)
            token = _cors_request_host.set(headers.get("host"))
        try:
            await super().__call__(scope, receive, send)
        finally:
            if token is not None:
                _cors_request_host.reset(token)

    def _allowed_at_launch_or_tunnel(self, origin: str) -> bool:
        # The tunnel admits ONE origin; api-only stays locked to the Tauri app.
        published = getattr(self.remote_access_state, "cloudflare_url", None)
        if published:
            tunnel_origin = _origin_of(published)
            if tunnel_origin is not None and tunnel_origin == _origin_of(origin):
                return True
        return super().is_allowed_origin(origin)

    def is_allowed_origin(self, origin: str) -> bool:
        if self._allowed_at_launch_or_tunnel(origin):
            return True
        if _cors_settings.origin_allowed(origin):
            return True
        _cors_settings.note_blocked(origin, request_host = _cors_request_host.get())
        return False


_cors_origins = cors_origins_for_mode(
    api_only = os.environ.get("UNSLOTH_API_ONLY") == "1",
    secure = os.environ.get("UNSLOTH_SECURE") == "1",
)
_cors_origin_regex = cors_origin_regex_for_mode(
    api_only = os.environ.get("UNSLOTH_API_ONLY") == "1",
    secure = os.environ.get("UNSLOTH_SECURE") == "1",
)

app.state.cors_restricted = "*" not in _cors_origins

app.add_middleware(
    RemoteAccessCORSMiddleware,
    remote_access_state = app.state,
    allow_origins = _cors_origins,
    allow_origin_regex = _cors_origin_regex,
    allow_credentials = True,
    allow_methods = ["*"],
    allow_headers = ["*"],
    # allow_headers is the REQUEST side; a response header is unreadable to JS unless
    # exposed, and Studio is cross-origin from tauri://localhost and tunnels.
    expose_headers = [
        "X-Unsloth-Conflict-Kind",
        "X-Unsloth-Chat-Revision",
        "X-Unsloth-Refusal",
        "x-typesafe-request-id",
        "X-Unsloth-Monitor-ID",
        "Retry-After",
        *_hub_endpoint_proxy.EXPOSED_HEADERS,
        *_browser_routes.EXPOSED_HEADERS,
    ],
    # Short preflight cache: a cached preflight outlives a stopped tunnel.
    max_age = 60,
)

from utils.keyless_api_access import KeylessToolPolicyMiddleware  # noqa: E402

app.add_middleware(KeylessToolPolicyMiddleware)

from state.tool_policy import DirectLocalToolsMiddleware  # noqa: E402

app.add_middleware(DirectLocalToolsMiddleware)

from utils.remote_access_settings import RemoteAccessStopResponseMiddleware  # noqa: E402

app.add_middleware(RemoteAccessStopResponseMiddleware)

from auth.x_api_key import XApiKeyMiddleware  # noqa: E402

# Added last so it is outermost: every Authorization reader below sees the rewritten header.
app.add_middleware(XApiKeyMiddleware)

app.include_router(auth_router, prefix = "/api/auth", tags = ["auth"])
app.include_router(
    __import__("routes.accounts", fromlist = ["router"]).router,
    prefix = "/api/accounts",
    tags = ["accounts"],
)
app.include_router(training_router, prefix = "/api/train", tags = ["training"])
app.include_router(models_router, prefix = "/api/models", tags = ["models"])
app.include_router(chat_history_router, prefix = "/api/chat", tags = ["chat"])
app.include_router(chat_export_router, prefix = "/api/chat-export", tags = ["chat"])
app.include_router(research_runs_router, prefix = "/api/chat/research-runs", tags = ["research-runs"])
app.include_router(
    chat_generation_runs_router,
    prefix = "/api/inference/chat-runs",
    tags = ["inference"],
)
app.include_router(
    __import__("routes.tool_tasks", fromlist = ["router"]).router,
    prefix = "/api/inference/tool-tasks",
    tags = ["inference"],
)
app.include_router(inference_router, prefix = "/api/inference", tags = ["inference"])
# Unsloth-only inference endpoints (cancel, etc.) are not on the /v1 OpenAI-compat prefix.
app.include_router(inference_studio_router, prefix = "/api/inference", tags = ["inference"])

# Unsloth-only text-to-video endpoints; not exposed on the /v1 OpenAI-compat prefix.
app.include_router(video_router, prefix = "/api/inference", tags = ["inference"])
app.include_router(video_openai_router, prefix = "/api/inference", tags = ["inference"])
app.include_router(video_restyle_router, prefix = "/api/inference", tags = ["inference"])
app.include_router(video_openai_router, prefix = "/v1", tags = ["openai-compat"])

app.include_router(inference_router, prefix = "/v1", tags = ["openai-compat"])
app.include_router(openai_fine_tuning_router, prefix = "/v1", tags = ["openai-compat"])
app.include_router(systemone_router, prefix = "/v1", tags = ["systemone"])
# Must register before the SPA catch-all or /props and /version return index.html.
app.include_router(llama_compat_router, tags = ["openai-compat"])
# Must come before the SPA catch-all (#20442).
app.include_router(unsloth_instance_router, prefix = "/v1/unsloth", tags = ["openai-compat"])
app.include_router(preview_router, prefix = "/p", tags = ["preview"])
app.include_router(providers_router, prefix = "/api/providers", tags = ["providers"])

app.include_router(openai_codex_auth_router, prefix = "/api/providers", tags = ["providers"])

app.include_router(settings_router, prefix = "/api/settings", tags = ["settings"])
app.include_router(claude_desktop_router, prefix = "/api/settings/claude-desktop", tags = ["settings"])
app.include_router(sandbox_capability_router, prefix = "/api/sandbox", tags = ["sandbox"])
app.include_router(mcp_servers_router, prefix = "/api/mcp/servers", tags = ["mcp"])
app.include_router(mcp_servers_public_router, prefix = "/api/mcp/servers", tags = ["mcp"])
app.include_router(editor_preview_router, prefix = "/api/editor-preview", tags = ["editor-preview"])
app.include_router(skills_router, prefix = "/api/skills", tags = ["skills"])
app.include_router(computer_use_router, prefix = "/api/computer-use", tags = ["computer-use"])
app.include_router(prompts_router, prefix = "/api/prompts", tags = ["prompts"])
app.include_router(scheduled_tasks_router, prefix = "/api/scheduled-tasks", tags = ["scheduled-tasks"])
# Before characters_router, whose /{character_id} would otherwise match "personas" and "chats".
app.include_router(personas_router, prefix = "/api/characters/personas", tags = ["characters"])
app.include_router(character_chats_router, prefix = "/api/characters/chats", tags = ["characters"])
app.include_router(characters_router, prefix = "/api/characters", tags = ["characters"])
app.include_router(library_router, prefix = "/api/library", tags = ["library"])
app.include_router(profile_stats_router, prefix = "/api/profile", tags = ["profile"])
app.include_router(datasets_router, prefix = "/api/datasets", tags = ["datasets"])
app.include_router(data_recipe_router, prefix = "/api/data-recipe", tags = ["data-recipe"])
app.include_router(llama_router, prefix = "/api/llama", tags = ["llama"])
app.include_router(engines_router, prefix = "/api/engines", tags = ["engines"])
app.include_router(whisper_router, prefix = "/api/whisper", tags = ["whisper"])
app.include_router(npu_router, prefix = "/api/npu", tags = ["npu"])
app.include_router(system_live_router, prefix = "/api/system", tags = ["system"])
app.include_router(export_router, prefix = "/api/export", tags = ["export"])
app.include_router(external_import_router, prefix = "/api/import", tags = ["import"])
app.include_router(rag_router, prefix = "/api/rag", tags = ["rag"])
app.include_router(training_history_router, prefix = "/api/train", tags = ["training-history"])
app.include_router(hub_inventory_router, prefix = "/api/hub", tags = ["hub"])
app.include_router(hub_datasets_router, prefix = "/api/hub/datasets", tags = ["hub"])
app.include_router(picker_templates_router, prefix = "/api/picker", tags = ["picker"])
app.include_router(hub_token_router, prefix = "/api/hub", tags = ["hub"])
app.include_router(
    _build_modelscope_router(browser = True),
    prefix = _MODELSCOPE_BROWSER_PREFIX,
    include_in_schema = False,
)
for _prefix, _upstream, _pages in (
    (_hub_endpoint_proxy.HUB_PREFIX, browser_hf_endpoint, True),
    (_hub_endpoint_proxy.DATASETS_SERVER_PREFIX, get_hf_datasets_server, False),
):
    app.include_router(
        _hub_endpoint_proxy.build_router(_prefix, _upstream, anonymous_pages = _pages),
        prefix = _prefix,
        tags = ["hub"],
    )
app.include_router(youtube_router, prefix = "/api/youtube", tags = ["youtube"])
app.include_router(_browser_routes.router, prefix = "/api/browser", tags = ["browser"])

# Re-wrap /v1/* client errors into OpenAI/Anthropic envelopes; non-/v1 keeps {"detail": ...}.
install_api_error_handlers(app)

# preflight/backend.rs probes with a non-retried 2s timeout; 1.5s measured a 1.742s worst case.
_HEALTH_DETECT_BUDGET_S = 1.0


async def _await_hardware_detection(budget: float) -> bool:
    """Poll instead of awaiting a thread: a timed-out to_thread keeps its executor slot for the import."""
    if _hardware_detection_deferred():
        return _hw_module.DETECTION_COMPLETE.is_set() and _hw_module.DEVICE is not None
    # Check event AND DEVICE: shutdown clears DEVICE before the event.
    if _hw_module.DETECTION_COMPLETE.is_set() and _hw_module.DEVICE is not None:
        return True
    start_background_detection()
    loop = asyncio.get_running_loop()
    deadline = loop.time() + budget
    while not (_hw_module.DETECTION_COMPLETE.is_set() and _hw_module.DEVICE is not None):
        if loop.time() >= deadline:
            return False
        await asyncio.sleep(0.02)
    return True


def _hardware_snapshot() -> Optional[tuple[bool, Optional[str], Optional[str], bool]]:
    """Seqlock read so a half-finished re-detect is never returned; config/env.ts caches the first reply.
    Returns (chat_only, reason, detail, device is MLX)."""
    for _ in range(3):
        if not _hw_module.DETECTION_COMPLETE.is_set():
            return None
        generation = _hw_module.DETECTION_GENERATION
        device = _hw_module.DEVICE
        chat_only = bool(_hw_module.CHAT_ONLY)
        # Refreshed verdict, reason and detail from one pass (they can change after startup).
        try:
            reason, detail = _hw_module.current_chat_only_verdict()
        except Exception:
            reason = getattr(_hw_module, "CHAT_ONLY_REASON", None)
            detail = getattr(_hw_module, "CHAT_ONLY_DETAIL", None)
        if (
            device is not None
            and _hw_module.DETECTION_COMPLETE.is_set()
            and _hw_module.DETECTION_GENERATION == generation
        ):
            return chat_only, reason, detail, device == _hw_module.DeviceType.MLX
    return None


# Covers the gap until start_mlx_autorepair_if_needed() runs; the warm is _torch_warm_in_progress().
_MLX_PRESTART_GRACE_AFTER_WARM_S = 30.0
# Absolute backstop: a warm parked forever inside an import never reports stopped.
_MLX_PRESTART_CEILING_S = 900.0

_MLX_PRESTART_LOCK = threading.Lock()
# (generation, first hold, first-seen-stopped); grace starts when stop is first seen.
_mlx_prestart_hold: Optional[tuple[int, float, Optional[float]]] = None

# Indirected so tests can drive the windows without sleeping through them.
_mlx_prestart_clock = time.monotonic


def _mlx_prestart_hold_ok(generation: int) -> bool:
    """True while a self-heal that has not started yet may still hold a verdict back."""
    global _mlx_prestart_hold
    now = _mlx_prestart_clock()
    warming = _torch_warm_in_progress()
    with _MLX_PRESTART_LOCK:
        held = _mlx_prestart_hold
        if held is None or held[0] != generation:
            _mlx_prestart_hold = (generation, now, None if warming else now)
            return True
        _, first, stopped_seen = held
        if now - first >= _MLX_PRESTART_CEILING_S:
            return False
        if warming:
            # Warm is still (or again) running, so any earlier stopped reading was a lull, not the end.
            _mlx_prestart_hold = (generation, first, None)
            return True
        if stopped_seen is None:
            # First stopped reading starts the grace, so polling gaps cannot spend it before the warm ends.
            stopped_seen = now
            _mlx_prestart_hold = (generation, first, stopped_seen)
        return now - stopped_seen < _MLX_PRESTART_GRACE_AFTER_WARM_S


def _superseded_by_mlx_repair(snapshot: Optional[tuple[bool, Optional[str]]]) -> bool:
    """True when an MLX self-heal will replace the settled verdict; /api/liveness must not see it."""
    if snapshot is None:
        return False
    if not _hw_module.verdict_pending_mlx_repair(snapshot[0], snapshot[1]):
        return False
    try:
        from utils.mlx_repair import mlx_repair_started

        # Read after the predicate, so a repair claiming the latch in between stays held.
        if mlx_repair_started():
            return True
    except Exception as exc:
        logger.debug("MLX repair start check failed, holding on the pre-start window: %s", exc)
    return _mlx_prestart_hold_ok(_hw_module.DETECTION_GENERATION)


def _torch_warm_in_progress() -> bool:
    """True while warm stages run, through the datasets import; hardware_detecting ends after stage 0."""
    status = warm_status()
    return bool(status["started"] and not status["finished"] and status["alive"])


# generation_in_flight() modules: engines cover renders; routes.inference covers image persistence.
_MEDIA_BACKEND_MODULES = (
    "core.inference.video",
    "core.inference.video_restyle",
    "core.inference.diffusion",
    "core.inference.sd_cpp_backend",
    "core.inference.mlx_diffusion_backend",
    "routes.inference",
)


def _media_generation_active() -> bool:
    """Check imported media backends without importing, constructing, or locking them."""
    for module_name in _MEDIA_BACKEND_MODULES:
        module = sys.modules.get(module_name)
        if module is None:
            continue
        try:
            if module.generation_in_flight():
                return True
        except Exception:
            continue
    return False


def _inference_active() -> bool:
    """True while a generation is in flight, so the watchdog spares a busy but stalled backend. Failures report not busy."""
    try:
        from state import active_generations
        if active_generations.count() > 0:
            return True
    except Exception:
        pass
    return _media_generation_active()


@app.get("/api/liveness")
async def liveness_check():
    """Cheap process liveness for desktop port validation."""
    alive = {
        "status": "alive",
        "service": "Unsloth UI Backend",
        "desktop_protocol_version": 1,
        # Lockstep with DESKTOP_MANAGEABILITY_VERSION in studio/src-tauri/src/preflight/version.rs and desktop-capabilities.
        "desktop_manageability_version": 2,
        "supports_desktop_auth": True,
        "supports_desktop_backend_ownership": True,
        "studio_root_id": _studio_root_id(),
        **({"desktop_owner": owner} if (owner := _desktop_owner()) else {}),
    }
    # Watchdog holds startup grace on torch_warm_in_progress, not hardware_detecting: later stages also hold the GIL after detection settles.
    if _torch_warm_in_progress():
        alive["torch_warm_in_progress"] = True
    # Watchdog widens its failure budget on this marker under heavy load, rather than ending a stream still producing tokens.
    if _inference_active():
        alive["inference_active"] = True
    if _hardware_snapshot() is None:
        alive["hardware_detecting"] = True
        if _hardware_detection_deferred():
            # With the warm off nothing detects; mark hardware_detection_deferred or the watchdog waits in vain.
            alive["hardware_detection_deferred"] = True
    return alive


async def _desktop_shell_subject(request: Request) -> Optional[str]:
    """Owner subject for a request carrying the desktop secret, None without one: on a multi-account install desktop-login mints no session, so the shell proves ownership with the secret itself."""
    secret = request.headers.get("x-desktop-secret")
    if secret is None:
        return None
    from starlette.concurrency import run_in_threadpool

    if await run_in_threadpool(storage.validate_desktop_secret, secret) is None:
        raise HTTPException(status_code = 401, detail = "Desktop authentication failed")
    return storage.DEFAULT_ADMIN_USERNAME


async def _health_subject(request: Request) -> Optional[str]:
    subject = await _desktop_shell_subject(request)
    auth = request.headers.get("authorization", "")
    bearer = auth.split(" ", 1)[1] if auth.lower().startswith("bearer ") else None
    if subject is None:
        try:
            from auth.authentication import credentials_for_token
            from auth.authentication import get_current_subject as _gcs

            creds = await credentials_for_token(request, bearer)
            if creds is None:
                return None
            # Must await: a bare coroutine is truthy and would skip the auth check
            subject = await _gcs(creds)
        except HTTPException:
            return None
        except Exception:
            return None
    return subject


@app.get("/api/health")
async def health_check(request: Request, detect_hardware: bool = False):
    """Liveness plus launcher capability bits; host fingerprint gated on authentication.

    Unauthenticated callers get non-sensitive fields (service, studio_root_id,
    chat_only, desktop_*, native_path_leases_supported) to re-adopt a sibling
    backend and gate UI before a token exists. version / studio_version /
    device_type require authentication, including a valid desktop secret.
    """
    global _hardware_detection_requested
    subject = None
    if detect_hardware:
        subject = await _health_subject(request)
        if not subject:
            raise HTTPException(status_code = 401, detail = "Authentication required")
        _hardware_detection_requested = True
    await _await_hardware_detection(_HEALTH_DETECT_BUDGET_S)
    # Snapshot, not a bare global read: a forced re-detect can start at any moment.
    snapshot = _hardware_snapshot()
    # Hold a chat-only verdict the MLX self-heal will overturn, or the Mac greys out Train under a tooltip the reinstall makes wrong.
    mlx_repairing = _superseded_by_mlx_repair(snapshot)
    if mlx_repairing:
        snapshot = None
    base = {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "service": "Unsloth UI Backend",
        # Literal True when there is no snapshot, not a CHAT_ONLY read: a pass in flight sets it False before a CPU fallback.
        "chat_only": snapshot[0] if snapshot is not None else True,
        "desktop_protocol_version": 1,
        # Lockstep: see the note in /api/liveness above.
        "desktop_manageability_version": 2,
        "supports_desktop_auth": True,
        "supports_desktop_backend_ownership": True,
        # Opaque per-install id; launchers reject sibling Unsloth instances on the same port.
        "studio_root_id": _studio_root_id(),
        "native_path_leases_supported": native_path_leases_supported(),
        # Unauthenticated on purpose: an endpoint URL is not a host fingerprint.
        **_reportable_hf_endpoints(request),
        "hub_source": _active_hub_source(),
        **_modelscope_page_links(),
        "hub_proxy": _hub_endpoint_proxy.relay_path(
            _hub_endpoint_proxy.HUB_PREFIX,
            browser_hf_endpoint(),
            _HF_ENDPOINT_DEFAULTS["hf_endpoint"],
        ),
        "datasets_server_proxy": _hub_endpoint_proxy.relay_path(
            _hub_endpoint_proxy.DATASETS_SERVER_PREFIX,
            get_hf_datasets_server(),
            _HF_ENDPOINT_DEFAULTS["hf_datasets_server"],
        ),
        **({"desktop_owner": owner} if (owner := _desktop_owner()) else {}),
    }
    # Lockstep with /api/liveness: older launchers fall back to this route, so the warm marker must be set here too.
    if _torch_warm_in_progress():
        base["torch_warm_in_progress"] = True
    # Match /api/liveness: the fallback route needs the busy marker or older backends lose the budget.
    if _inference_active():
        base["inference_active"] = True
    if snapshot is None:
        # chat_only above is the pre-detection default, not a measurement; clients should re-read.
        base["hardware_detecting"] = True
        # Not when a repair is pending, since it settles the verdict; deferred would mean never.
        if _hardware_detection_deferred() and not mlx_repairing:
            # Nothing is detecting until a hardware-dependent operation runs; say so instead of making clients poll.
            base["hardware_detection_deferred"] = True
    if subject is None:
        subject = await _health_subject(request)
    if not subject:
        return base

    # Re-read: the bearer check awaits, so a forced re-detect can land in between.
    snapshot = _hardware_snapshot()
    if _superseded_by_mlx_repair(snapshot):
        mlx_repairing = True
        snapshot = None

    platform_map = {"darwin": "mac", "win32": "windows", "linux": "linux"}
    device_type = platform_map.get(sys.platform, sys.platform)
    # Separate from device_type: Intel Macs spill to system RAM; Apple Silicon has one pool.
    from state.tool_policy import tool_calls_paused
    from utils.hardware import is_apple_silicon
    from utils.paths.file_manager import file_manager_kind

    authed = {
        **base,
        "version": UNSLOTH_VERSION,
        "studio_version": STUDIO_VERSION,
        # API-screen fields (authed-only; they fingerprint how the host is exposed).
        "cloudflare_url": getattr(request.app.state, "cloudflare_url", None),
        "server_url": getattr(request.app.state, "server_url", None),
        "secure": bool(getattr(request.app.state, "secure", False)),
        "tool_calls_paused": await asyncio.to_thread(tool_calls_paused),
    }
    if snapshot is not None:
        # Why chat_only is set; fingerprints the host, so keep it authed. One snapshot for all three.
        authed["chat_only"] = snapshot[0]
        authed["chat_only_reason"] = snapshot[1]
        # Developer mode's CPU video opt-in, so the sidebar can keep the Video row navigable on a
        # CPU-only host that opted in. Read only on that host: everywhere else it cannot matter.
        authed["video_cpu_opt_in"] = False
        if snapshot[0] and snapshot[1] == "no_gpu":
            try:
                from utils.video_cpu_settings import video_cpu_enabled
                authed["video_cpu_opt_in"] = bool(video_cpu_enabled())
            except Exception:
                pass
        # chat_only stays set: chat stays GGUF-only and Export and Video keep their own verdicts.
        authed["cpu_training"] = bool(snapshot[0]) and _hw_module.trains_on_cpu(snapshot[1])
        # Not the reason: no_torch covers a Chat only Mac with and without a working MLX stack.
        authed["mlx_inference"] = snapshot[3]
        # What specifically blocked that reason, when detection recorded one. Only the MLX gate does today, and only
        # because it is all-or-nothing: without it the greyed-out Train row can only say "run `unsloth studio
        # update`". From the snapshot, so it cannot come from a different detection pass than the reason beside it.
        authed["chat_only_detail"] = snapshot[2]
        # Why the repair cannot enable Train: a closed AMD device node (#14067), or a --no-torch Mac the MLX wheels skip.
        try:
            authed["chat_only_hint"] = (
                _hw_module.chat_only_permission_hint(snapshot[1], snapshot[2])
                if snapshot[0]
                else None
            )
        except Exception:
            authed["chat_only_hint"] = None
        authed["device_type"] = device_type
        authed["apple_silicon"] = is_apple_silicon()
        authed["file_manager"] = file_manager_kind()
        # base predates the bearer await; never ship "detecting" beside a measurement.
        authed.pop("hardware_detecting", None)
        # Same for the deferred marker: the client reads it first and would keep the old reason.
        authed.pop("hardware_detection_deferred", None)
        # torch_warm_in_progress deliberately survives: the desktop watchdog needs it.
    else:
        # Mark provisional and omit device_type, or a client reads it as measured, stores reason null, and stops the recovery poll.
        authed["hardware_detecting"] = True
        if mlx_repairing:
            # base predates the repair, so drop a now-contradicting deferred marker; the repair settles it.
            authed.pop("hardware_detection_deferred", None)
        elif authed.get("hardware_detection_deferred"):
            # Nothing will detect until asked, so the host platform cannot wait for a verdict.
            authed["device_type"] = device_type
            authed["apple_silicon"] = is_apple_silicon()
            authed["file_manager"] = file_manager_kind()
    return authed


@app.get("/api/studio/install-source")
def studio_install_source(_current_subject: str = Depends(get_current_subject)):
    """Return source-aware install metadata without remote update checks."""
    return get_studio_install_source_status(UNSLOTH_VERSION)


@app.get("/api/studio/update-status")
def studio_update_status(_current_subject: str = Depends(get_current_subject)):
    """Return source-aware manual update status for browser-served Unsloth."""
    return get_studio_update_status(UNSLOTH_VERSION)


@app.get("/api/studio/release-notes")
def studio_release_notes(
    version: str = Query(..., max_length = 64),
    refresh: bool = Query(False),
    _current_subject: str = Depends(get_current_subject),
):
    """Return the newest release's notes. `version` is echoed, not looked up."""
    if not is_supported_version_query(version):
        raise HTTPException(status_code = 422, detail = "Invalid version.")
    return get_release_notes(version, refresh = refresh)


@app.get(
    "/api/studio/download-transport-capabilities",
    response_model = TransportCapabilities,
)
def studio_download_transport_capabilities(
    probe: bool = False, _current_subject: str = Depends(get_current_subject)
):
    # Sync def, so FastAPI runs this in the threadpool and an opted-in probe cannot block the loop.
    from utils.download_speed_limit import (
        DownloadSpeedLimitUnavailableError,
        get_download_speed_limit_mbps,
    )

    caps = asdict(get_download_transport_capabilities(probe = probe))
    try:
        speed_limited = get_download_speed_limit_mbps() is not None
    except DownloadSpeedLimitUnavailableError:
        speed_limited = True  # unknown policy: preflight as limited, the start itself refuses
    return {**caps, "speed_limited": speed_limited}


@app.post(
    "/api/shutdown",
    dependencies = [Depends(get_current_subject), Depends(auth_policy.require_owner)],
)
async def shutdown_server(request: Request, current_subject: str = Depends(get_current_subject)):
    """Gracefully shut down the Unsloth Studio server.

    Called by the frontend quit dialog so users can stop the server from the UI
    without the CLI or killing the process manually.
    """

    return _schedule_shutdown(request)


@app.post("/api/desktop/shutdown")
async def desktop_shutdown_server(request: Request):
    """The desktop shell's quit path, authenticated by its secret."""
    if await _desktop_shell_subject(request) is None:
        raise HTTPException(status_code = 401, detail = "Desktop authentication failed")
    return _schedule_shutdown(request)


_shutdown_thread_lock = threading.Lock()


def _schedule_shutdown(request: Request) -> dict:
    async def _delayed_shutdown():
        await asyncio.sleep(0.2)  # Let the HTTP response return first
        trigger = getattr(request.app.state, "trigger_shutdown", None)
        if trigger is not None:
            # Own thread: uvicorn can close port; main awaits _shutdown_event; one per trigger.
            with _shutdown_thread_lock:
                state = request.app.state
                if getattr(state, "_shutdown_trigger", None) is not trigger:
                    state._shutdown_trigger = trigger
                    state._shutdown_thread = threading.Thread(
                        target = trigger, name = "studio-shutdown"
                    )
                    state._shutdown_thread.start()
        else:
            # Fallback when not launched via run_server() (e.g. direct uvicorn)
            import signal
            import os
            os.kill(os.getpid(), signal.SIGTERM)

    request.app.state._shutdown_task = asyncio.create_task(_delayed_shutdown())
    return {"status": "shutting_down"}


def _flag_rocm_gpus_without_llama_kernels(devices: list) -> None:
    """Flags ROCm rows the llama.cpp prebuilt has no kernels for (the GGUF load's own gate); fails open."""
    try:
        from core.inference.llama_cpp import LlamaCppBackend

        archs = LlamaCppBackend._installed_llama_gfx_archs()
        if archs is None:
            return
        arch_by_id = LlamaCppBackend._rocm_arch_by_physical_id()
    except Exception as e:
        logger.debug(f"Could not read llama.cpp GPU arch coverage: {e}")
        return
    for dev in devices:
        if dev.get("index_kind") != "physical":
            continue
        arch = arch_by_id.get(dev.get("index"))
        if arch and arch not in archs:
            dev["no_llama_kernels"] = True


_SYSTEM_GPU_MIN_AGE_SECONDS = 1.0
# Slow probes (about 1.5 s on Windows ROCm) space fast polls out.
_SYSTEM_GPU_PROBE_SPACING = 4.0


def _system_gpu_max_age_s(requested: Optional[float]) -> float:
    if requested is None or not isinstance(requested, (int, float)) or requested != requested:
        return _SYSTEM_GPU_CACHE_TTL_SECONDS
    return min(_SYSTEM_GPU_CACHE_TTL_SECONDS, max(_SYSTEM_GPU_MIN_AGE_SECONDS, float(requested)))


_gguf_pin_support_cache: Optional[tuple[float, tuple[bool, bool]]] = None


def _gguf_pin_support(logger, refresh: bool = False) -> tuple[bool, bool]:
    """(llama.cpp uses Vulkan, gpu_ids can be pinned)."""
    global _gguf_pin_support_cache
    now = time.monotonic()
    cached = _gguf_pin_support_cache
    if not refresh and cached is not None and now - cached[0] < _SYSTEM_GPU_CACHE_TTL_SECONDS:
        return cached[1]
    try:
        from core.inference.llama_cpp import LlamaCppBackend
        from utils.hardware import DeviceType, get_device

        llama_uses_vulkan = LlamaCppBackend._is_vulkan_backend()
        if llama_uses_vulkan:
            # Vulkan ordinals live in another namespace; a failed probe must not expose torch indices.
            gpu_ids_supported = False
        else:
            # XPU pins are unsafe across Level Zero FLAT/COMPOSITE; CPU-only llama.cpp cannot pin.
            gpu_ids_supported = (
                get_device() != DeviceType.XPU and not LlamaCppBackend._backend_lacks_gpu_lib()
            )
    except Exception as e:
        logger.debug(f"Could not resolve gpu_ids support: {e}")
        return False, True
    _gguf_pin_support_cache = (now, (llama_uses_vulkan, gpu_ids_supported))
    return llama_uses_vulkan, gpu_ids_supported


def _get_cached_system_gpu_info(
    logger,
    *,
    refresh_memory: bool = False,
    max_age_s: float = _SYSTEM_GPU_CACHE_TTL_SECONDS,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return training and inference GPU info with bounded live-probe churn."""
    import contextlib
    import time
    from utils.hardware import (
        LIVE_GPU_TELEMETRY_KEYS,
        amd_driver_warning_report,
        get_apple_metal_inference_gpu_info,
        get_backend_visible_gpu_info,
        get_cross_vendor_inference_gpu_info,
        get_mixed_vulkan_inference_gpu_info,
        mark_displayed_vulkan_devices,
        get_visible_gpu_utilization,
        get_vulkan_inference_gpu_info,
        gpu_query,
    )

    global _system_gpu_cache, _system_gpu_probe_s
    with _system_gpu_cache_lock:
        now = time.monotonic()
        max_age_s = min(
            _SYSTEM_GPU_CACHE_TTL_SECONDS,
            max(max_age_s, _SYSTEM_GPU_PROBE_SPACING * _system_gpu_probe_s),
        )
        within_window = (
            not refresh_memory
            and _system_gpu_cache is not None
            and now - _system_gpu_cache[0] < _SYSTEM_GPU_CACHE_TTL_SECONDS
        )
        if not refresh_memory and _system_gpu_cache is not None:
            cached_at, cached_gpu_info = _system_gpu_cache
            if now - cached_at < max_age_s:
                return cached_gpu_info

        try:
            visibility_info = get_backend_visible_gpu_info() or {"available": False, "devices": []}
        except Exception as e:
            logger.debug(f"Failed to get GPU visibility info: {e}")
            visibility_info = {"available": False, "devices": []}

        try:
            # Already behind a 10 s cache: no stale-while-revalidate on top.
            with (
                contextlib.nullcontext() if refresh_memory else gpu_query.display_reads(max_stale = 0)
            ):
                utilization_info = get_visible_gpu_utilization() or {"devices": []}
        except Exception as e:
            logger.debug(f"Failed to get GPU utilization info: {e}")
            utilization_info = {"devices": []}

        # Device indices are backend-specific: never overlay CUDA/ROCm onto Vulkan ordinals.
        visibility_backend = visibility_info.get("backend")
        utilization_backend = utilization_info.get("backend")
        metrics_match = (
            not visibility_backend
            or not utilization_backend
            or visibility_backend == utilization_backend
        )
        util_devices = (
            {d.get("index"): d for d in utilization_info.get("devices", [])}
            if metrics_match
            else {}
        )
        enriched_devices = []

        for dev in visibility_info.get("devices", []):
            idx = dev.get("index")
            util = util_devices.get(idx, {})

            total_vram = util.get("vram_total_gb") or dev.get("memory_total_gb") or 0
            # Keep None (usage unknown, e.g. Windows ROCm perf counter) so the UI shows unknown, not 0.
            used_vram = util.get("vram_used_gb", dev.get("vram_used_gb"))
            reported_free_vram = util.get("vram_free_gb", dev.get("vram_free_gb"))

            enriched_dev = dict(dev)
            enriched_dev["vram_used_gb"] = used_vram
            # Apple unified memory: free is not total minus used, so a reported free value wins over recomputing it.
            enriched_dev["vram_free_gb"] = (
                reported_free_vram
                if reported_free_vram is not None
                else round(total_vram - used_vram, 2)
                if total_vram and used_vram is not None
                else None
            )
            enriched_dev["vram_utilization_pct"] = util.get(
                "vram_utilization_pct", dev.get("vram_utilization_pct")
            )
            enriched_dev.update({k: util[k] for k in LIVE_GPU_TELEMETRY_KEYS if k in util})
            enriched_devices.append(enriched_dev)

        # Both sides must describe the same cards or the percentage inflates (#7452).
        aggregate_basis_matches = metrics_match and {
            d.get("index") for d in utilization_info.get("devices", [])
        } == {d.get("index") for d in enriched_devices}

        llama_uses_vulkan, gpu_ids_supported = _gguf_pin_support(logger, refresh = not within_window)
        if not llama_uses_vulkan and visibility_backend == "rocm":
            _flag_rocm_gpus_without_llama_kernels(enriched_devices)
        # physical_devices and mismatch hold GPUs the OS sees but PyTorch cannot open; devices is usable.
        gpu_info = {
            **visibility_info,
            "available": visibility_info.get("available", False),
            "devices": enriched_devices,
            "backend": visibility_info.get("backend"),
            "gguf_gpu_ids_supported": gpu_ids_supported,
            # Host-level used VRAM when no counter is attributable to one card; Windows ROCm sets it, else None.
            "vram_used_gb_aggregate": utilization_info.get("vram_used_gb_aggregate")
            if aggregate_basis_matches
            else None,
            **amd_driver_warning_report(),
        }

        # Forced Vulkan may list other GPUs on train hosts; if its probe fails, keep the unavailable shape.
        if visibility_info.get("backend") == "vulkan":
            gpu_info["gguf_gpu_ids_supported"] = bool(enriched_devices)
            inference_gpu_info = gpu_info
        else:
            with (
                contextlib.nullcontext() if refresh_memory else gpu_query.display_reads(max_stale = 0)
            ):
                vulkan_info = get_vulkan_inference_gpu_info()
            cross_vendor_info = (
                get_cross_vendor_inference_gpu_info() if vulkan_info is None else None
            )
            if vulkan_info is not None:
                inference_gpu_info = {
                    **vulkan_info,
                    # Pinnable only once the probe enumerated devices: without ordinals there is nothing to offer.
                    "gguf_gpu_ids_supported": bool(vulkan_info.get("devices")),
                }
                try:
                    # The Live monitor bills a Vulkan model's buffers to the displayed cards they sit on.
                    mark_displayed_vulkan_devices(gpu_info, inference_gpu_info)
                except Exception as e:
                    logger.debug(f"Could not match Vulkan devices to the displayed GPUs: {e}")
            elif cross_vendor_info is not None:
                # SMI row numbers are pin ids only without torch (#22649).
                inference_gpu_info = {
                    **cross_vendor_info,
                    "gguf_gpu_ids_supported": cross_vendor_info.get("gguf_gpu_ids_supported")
                    is True,
                }
            else:
                inference_gpu_info = get_apple_metal_inference_gpu_info() or gpu_info
            if vulkan_info is None:
                # A CUDA + Vulkan llama.cpp also runs on the cards only Vulkan reaches (#15444).
                with (
                    contextlib.nullcontext()
                    if refresh_memory
                    else gpu_query.display_reads(max_stale = 0)
                ):
                    mixed_info = get_mixed_vulkan_inference_gpu_info(inference_gpu_info)
                if mixed_info is not None:
                    inference_gpu_info = mixed_info

        combined_info = (gpu_info, inference_gpu_info)
        _system_gpu_cache = (time.monotonic(), combined_info)
        _system_gpu_probe_s = _system_gpu_cache[0] - now
        return combined_info


def _dedicated_inference_gpu_count(probe: bool = True) -> Optional[int]:
    """Dedicated cards a chat or speech model can load on, for the Keep multiple models loaded default.
    Without ``probe``, None until the inventory has been read. An uncertain card is not counted: too low keeps Off."""
    import logging

    # Any age: loads read this, and a stale count beats re-running nvidia-smi under the cache lock.
    cached = _system_gpu_cache
    if cached is None and not probe:
        return None
    torch_info, llama_info = (
        cached[1] if cached else _get_cached_system_gpu_info(logging.getLogger(__name__))
    )

    def dedicated(info: dict, no_kernels: str) -> int:
        # XPU rows do not say which device is integrated.
        if info.get("backend") == "xpu":
            return 0
        return sum(
            not (
                dev.get("shared_memory")
                or dev.get("unified_memory")
                or dev.get("type_known") is False
                or dev.get(no_kernels)
            )
            for dev in info.get("devices") or []
        )

    count = dedicated(llama_info, "no_llama_kernels")
    # A CUDA and a ROCm list never share a card. Any other pair can, so llama.cpp's list stands alone.
    if {torch_info.get("backend"), llama_info.get("backend")} == {"cuda", "rocm"}:
        count += dedicated(torch_info, "no_torch_kernels")
    return count


def _register_multi_model_gpu_count() -> None:
    from utils.multi_model_settings import set_gpu_count_provider
    set_gpu_count_provider(_dedicated_inference_gpu_count)


_register_multi_model_gpu_count()


def _probe_dense_quant_supported() -> bool:
    """Imports the ML stack; callers are the post-warm worker or a request with both modules loaded. Never memoised: the answer sharpens."""
    try:
        from core.inference.diffusion_device import resolve_diffusion_device_target
        from core.inference.diffusion_transformer_quant import dense_quant_host_capable

        import torch

        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if count <= 1:
            return bool(dense_quant_host_capable(resolve_diffusion_device_target()))
        # No device scope: cudaSetDevice pins a primary context on every card (CUDA 12).
        for ordinal in range(count):
            if not dense_quant_host_capable(resolve_diffusion_device_target(ordinal = ordinal)):
                return False
        return True
    except Exception:  # noqa: BLE001 -- a capability probe must never fail a status request
        return False


def _probe_dense_quant_schemes() -> list[str]:
    """Cached auto-ladder schemes for polled /api/system: the uncached helper spawns smoke probes."""
    try:
        from core.inference.diffusion_device import resolve_diffusion_device_target
        from core.inference.diffusion_transformer_quant import auto_scheme_candidates_cached

        import torch

        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if count <= 1:
            return list(auto_scheme_candidates_cached(resolve_diffusion_device_target()))
        common: Optional[list[str]] = None
        for ordinal in range(count):
            schemes = list(
                auto_scheme_candidates_cached(resolve_diffusion_device_target(ordinal = ordinal))
            )
            common = schemes if common is None else [s for s in common if s in schemes]
        return common or []
    except Exception:  # noqa: BLE001 -- a capability probe must never fail a status request
        return []


def _probe_slow_media_rows() -> dict[str, bool]:
    """Model-list rows whose speed label differs from the list's own rule, where every visible card agrees."""
    try:
        from core.inference.diffusion_device import resolve_diffusion_device_target
        from core.inference.media_row_speed import slow_media_rows

        import torch

        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if count <= 1:
            return slow_media_rows(resolve_diffusion_device_target())
        cards = [
            slow_media_rows(resolve_diffusion_device_target(ordinal = ordinal))
            for ordinal in range(count)
        ]
        return {
            repo: slow
            for repo, slow in cards[0].items()
            if all(card.get(repo) is slow for card in cards)
        }
    except Exception:  # noqa: BLE001 -- a capability probe must never fail a status request
        return {}


def _probe_media_cards() -> dict[str, dict]:
    try:
        from core.inference.diffusion_device import (
            physical_gpu_id_for_ordinal,
            resolve_diffusion_device_target,
        )
        from core.inference.diffusion_transformer_quant import (
            auto_scheme_candidates_cached,
            dense_quant_host_capable,
        )
        from core.inference.media_row_speed import slow_media_rows

        import torch

        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        cards: dict[str, dict] = {}
        for ordinal in range(count if count > 1 else 0):
            index = physical_gpu_id_for_ordinal(ordinal)
            if index is None:
                return {}
            target = resolve_diffusion_device_target(ordinal = ordinal)
            dense = bool(dense_quant_host_capable(target))
            cards[str(index)] = {
                "dense_quant_supported": dense,
                "dense_quant_schemes": list(auto_scheme_candidates_cached(target)) if dense else [],
                "slow_media_rows": slow_media_rows(target),
            }
        first = next(iter(cards.values()), None)
        return cards if any(card != first for card in cards.values()) else {}
    except Exception:  # noqa: BLE001 -- a capability probe must never fail a status request
        return {}


# Resolved off the polled path; None until the post-warm worker or a request holding ML answers.
_dense_quant_capability: Optional[bool] = None
_dense_quant_scheme_ladder: list[str] = []
_slow_media_rows: dict[str, bool] = {}
_media_cards: dict[str, dict] = {}


def _refresh_dense_quant_capability() -> bool:
    """Resolve the dense-quant bit and cache it. Imports torch and torchao; never call from a route
    that has not already got them."""
    global _dense_quant_capability, _dense_quant_scheme_ladder, _slow_media_rows, _media_cards
    _dense_quant_capability = _probe_dense_quant_supported()
    _dense_quant_scheme_ladder = _probe_dense_quant_schemes() if _dense_quant_capability else []
    _slow_media_rows = _probe_slow_media_rows()  # not the dense bit's: Radeon has no dense quant
    _media_cards = _probe_media_cards()
    return _dense_quant_capability


_DENSE_QUANT_REPROBE_S = 5.0
_dense_quant_probed_at: Optional[float] = None


def _dense_quant_supported() -> bool:
    """Reads only already-loaded state: importing torch or torchao on this polled route stalls the GIL."""
    global _dense_quant_probed_at
    if "torch" in sys.modules and "torchao" in sys.modules:
        now = time.monotonic()
        if (
            _dense_quant_capability is None
            or _dense_quant_probed_at is None
            or now - _dense_quant_probed_at >= _DENSE_QUANT_REPROBE_S
        ):
            _dense_quant_probed_at = now
            return _refresh_dense_quant_capability()
    return bool(_dense_quant_capability)


# Torchao weight streaming (diffusers >= 0.40); None until resolved, so no streamed tier is offered.
_quantised_streaming_capability: Optional[bool] = None


def _refresh_quantised_streaming_capability() -> bool:
    """Resolve and cache the streaming bit. Imports diffusers; never call from the polled route."""
    global _quantised_streaming_capability
    from core.inference.video import h3_streamed_int8_supported

    _quantised_streaming_capability = _probe_quantised_streaming(h3_streamed_int8_supported)
    return _quantised_streaming_capability


def _probe_quantised_streaming(supported: Any) -> bool:
    """Every visible CUDA card must qualify: a load may be pinned to any of them, and one that
    resolves to float16 keeps bf16 (the same intersection as ``_probe_dense_quant_schemes``)."""
    try:
        import torch

        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if count <= 1:
            return bool(supported())
        from core.inference.diffusion_device import resolve_diffusion_device_target

        return all(
            bool(supported(resolve_diffusion_device_target(ordinal = ordinal)))
            for ordinal in range(count)
        )
    except Exception:  # noqa: BLE001 -- an unanswerable probe hides the tier
        return False


def _media_stack_ready(*more: str) -> bool:
    return all(
        (module := sys.modules.get(name)) is not None
        and not getattr(getattr(module, "__spec__", None), "_initializing", False)
        for name in (
            "torch",
            "diffusers",
            "diffusers.hooks",
            "diffusers.hooks.group_offloading",
            *more,
        )
    )


def _quantised_streaming() -> bool:
    """Waits for the media stack to finish initialising. Does not need core.inference.video."""
    if _quantised_streaming_capability is None and _media_stack_ready("torchao"):
        try:
            return _refresh_quantised_streaming_capability()
        except Exception:  # noqa: BLE001
            return False
    return bool(_quantised_streaming_capability)


_media_probe_failed = False


def _media_capabilities_pending() -> bool:
    return not _media_probe_failed and (
        _dense_quant_capability is None or _quantised_streaming_capability is None
    )


def _nvidia_backend() -> bool:
    """CUDA, not ROCm. Torch-free once the hardware is detected."""
    try:
        from utils.hardware import get_device
        from utils.hardware.hardware import _backend_label
        return _backend_label(get_device()) == "cuda"
    except Exception:  # noqa: BLE001 -- a picker hint must never break the polled route
        return False


def _diffusers_offload_tiers(gpu_info = None) -> dict:
    """Extra picker fit tiers per curated Diffusers repo (lower-cased id), in the picker's GiB units.
    Torch-free; the picker unions them with the catalog's own tiers, so they can only widen."""
    nvidia = _nvidia_backend()
    found: dict = {}
    devices = (gpu_info or {}).get("devices") or []
    names = [str(d.get("name") or "") for d in devices]
    pool_gib = sum(d.get("memory_total_gb") or 0 for d in devices)
    # Each on its own: a picker hint must never break the polled route, nor take the other one along.
    try:
        from core.inference.video_minimax_h3 import h3_diffusers_fit_tiers
        tiers = h3_diffusers_fit_tiers(
            nvidia = nvidia, laptop = any("laptop" in name.lower() for name in names)
        )
        if tiers:
            found["minimaxai/minimax-h3"] = tiers
    except Exception:  # noqa: BLE001
        pass
    try:
        from core.inference.media_fit_rows import measured_fit_tiers
        found.update(measured_fit_tiers(nvidia = nvidia))
    except Exception:  # noqa: BLE001
        pass
    try:
        from core.inference.media_fit_rows import shared_memory_fit_tiers
        for repo, rows in shared_memory_fit_tiers(names, pool_gib).items():
            found[repo] = [*found.get(repo, ()), *rows]
    except Exception:  # noqa: BLE001
        pass
    return found


def _nvfp4_diffusion_enabled() -> bool:
    """Whether image and video generation may offer NVFP4 (``UNSLOTH_NVFP4_DIFFUSION``)."""
    try:
        from core.inference.diffusion_nvfp4_flag import nvfp4_diffusion_enabled
        return nvfp4_diffusion_enabled()
    except Exception:  # noqa: BLE001 -- a capability read must never fail a status request
        return False


def _checkpoint_quant_formats() -> list[str]:
    """FP8 / NVFP4 checkpoint formats the Hub's Recommended filter may list. Torch-free.

    Only on a CUDA backend: nvidia-smi still sees the cards under a CPU-only torch or a
    CUDA_VISIBLE_DEVICES mask that hides them all, and neither can load these checkpoints."""
    try:
        from utils.hardware import get_device
        from utils.hardware.hardware import _backend_label
        from utils.hardware.nvidia import get_checkpoint_quant_formats

        if _backend_label(get_device()) != "cuda":
            return _engine_checkpoint_formats()
        return [*get_checkpoint_quant_formats(), *_engine_checkpoint_formats()]
    except Exception:  # noqa: BLE001 -- a capability read must never fail a status request
        return []


def _lora_precision_support(probe: bool = True) -> Optional[dict]:
    """Core's verdict per LoRA precision choice on a CUDA / ROCm GPU; None while pending (the UI polls), {} when
    there is nothing to gate. The probe imports torch and Unsloth in a child: ``probe`` False only reads its answer."""
    try:
        from utils.hardware import hardware

        if not hardware.DETECTION_COMPLETE.is_set():
            return None
        if hardware.DEVICE != hardware.DeviceType.CUDA:
            return {}
        from core.training.low_precision import lora_precision_support

        return lora_precision_support(start = probe)
    except Exception:  # noqa: BLE001 -- a capability read must never fail a status request
        return {}


def _int8_full_finetuning() -> bool:
    """Whether Full Finetuning may offer full_finetuning_precision 'int8'. Torch-free: an NVIDIA (not ROCm)
    backend, every card compute capability 8.0+, and a Core that ships the int8 training kernels."""
    try:
        from core.training.low_precision import core_has_int8_full_finetuning
        from utils.hardware import get_device
        from utils.hardware.hardware import _backend_label
        from utils.hardware.nvidia import int8_full_finetuning_hardware

        return (
            _backend_label(get_device()) == "cuda"
            and int8_full_finetuning_hardware()
            and core_has_int8_full_finetuning()
        )
    except Exception:  # noqa: BLE001 -- a capability read must never fail a status request
        return False


def _engine_checkpoint_formats() -> list[str]:
    """Checkpoint formats only a managed engine loads here (EXL3), so the Hub lists those models."""
    try:
        from core.inference.engine_install import support_reason
        from core.inference.engine_specs import managed_server_engines
        return sorted(
            {
                model_format
                for name, engine in managed_server_engines().items()
                if support_reason(name, wait = False) is None
                for model_format in engine.formats
                if model_format not in ("gguf", "safetensors")
            }
        )
    except Exception:  # noqa: BLE001
        return []


def _checkpoint_quant_dequant_only(formats: list[str]) -> list[str]:
    """Formats in ``formats`` that load but run dequantized here. Torch-free."""
    try:
        from utils.hardware.nvidia import get_checkpoint_quant_dequant_only
        return get_checkpoint_quant_dequant_only(formats)
    except Exception:  # noqa: BLE001 -- a capability read must never fail a status request
        return []


def _repair_recommendation() -> Optional[dict]:
    """Torch-free; None unless Windows CUDA or Apple Silicon MPS runs a torch older than the managed one."""
    try:
        from utils.hardware.windows_repair import windows_repair_recommendation
        recommendation = windows_repair_recommendation()
    except Exception:  # noqa: BLE001 -- a capability read must never fail a status request
        recommendation = None
    if recommendation is not None:
        return recommendation
    try:
        from utils.hardware.mac_repair import mac_repair_recommendation
        return mac_repair_recommendation()
    except Exception:  # noqa: BLE001
        return None


def _dense_quant_schemes() -> list[str]:
    """The scheme ladder for ``/api/system``, a pure read of already-resolved state: the polled route
    must never import torch, and the entry beside it refreshed both in one pass."""
    return list(_dense_quant_scheme_ladder)


@app.get("/api/system")
def get_system_info(
    current_subject: str = Depends(get_current_subject),
    refresh_memory: bool = False,
    gpu_max_age: Optional[float] = None,
    probe_media: bool = False,
    probe_lora_precision: bool = True,
):
    """Get system information.

    Auth-gated: the response (platform, Python/GPU, memory, ML packages) can
    fingerprint a host, which matters in -H 0.0.0.0 / Colab / Tauri-relayed
    setups where remote callers can reach /api/system.
    """
    global _media_probe_failed
    import platform
    import psutil
    import os
    import time
    import logging
    from utils.hardware import (
        get_device,
        export_capability,
        video_capability,
        cpu_frequency_mhz,
        npu_load_percent,
    )
    from utils.hardware.hardware import _backend_label

    logger = logging.getLogger(__name__)

    # Media probes run only when the picker asks; polls must not import torchao or diffusers.
    if probe_media:
        # Like an image or video load: the probes import torchao and diffusers, which must not race Dynamo.
        from utils.lean_media_imports import install_lean_media_imports

        install_lean_media_imports()
        gate_torch_stack_import("media capability probe", logger)
        with background_media_import() as window_open:
            # A load keeps this window closed, and without torchao no later poll answers.
            if window_open or (_media_capabilities_pending() and _media_stack_ready()):
                try:
                    _refresh_dense_quant_capability()
                except Exception as exc:
                    logger.debug("dense quant capability unavailable: %s", exc)
                try:
                    _refresh_quantised_streaming_capability()
                    _media_probe_failed = False
                except Exception as exc:
                    _media_probe_failed = True
                    logger.debug("quantised streaming capability unavailable: %s", exc)

    gpu_info, inference_gpu_info = _get_cached_system_gpu_info(
        logger,
        refresh_memory = refresh_memory,
        **({} if gpu_max_age is None else {"max_age_s": _system_gpu_max_age_s(gpu_max_age)}),
    )

    memory = psutil.virtual_memory()
    memory_total = memory.total
    memory_available = memory.available
    memory_percent = memory.percent
    # The picker's RAM tiers compare against available_gb: publish the cgroup-capped view.
    try:
        from utils import host_memory

        _budgets = host_memory.cgroup_memory_budgets()
        _headroom_mib = host_memory.cgroup_headroom_mib(_budgets)
        _limit_mib = host_memory.cgroup_limit_mib(_budgets)
        if _limit_mib is not None:
            memory_total = min(memory_total, _limit_mib * 1024**2)
        if _headroom_mib is not None:
            memory_available = min(memory_available, _headroom_mib * 1024**2)
        if _limit_mib is not None or _headroom_mib is not None:
            memory_available = min(memory_available, memory_total)
            memory_percent = (
                round((memory_total - memory_available) / memory_total * 100, 1)
                if memory_total
                else memory_percent
            )
    except Exception as e:
        logger.debug(f"Failed to read the cgroup memory limit: {e}")

    # What Studio unloads before an image or video load: the media lists judge by free RAM plus this, as the load does.
    from core.inference.gpu_residency import media_load_frees_host_mib

    media_load_frees = min(
        media_load_frees_host_mib() * 1024**2, max(0, memory_total - memory_available)
    )

    swap_gb = _swap_usage_gb()

    # Corrects psutil's 1000x-too-small Apple Silicon M4+ reading (issue #8519).
    cpu_freq_mhz = cpu_frequency_mhz()

    try:
        disk = psutil.disk_usage(os.path.abspath(os.sep))
    except Exception as e:
        logger.debug(f"Failed to get disk usage: {e}")
        disk = None

    from utils.system_disk import cached_models_disk_usage

    models_disk = cached_models_disk_usage()

    try:
        current_process = psutil.Process(os.getpid())
        process_used_mb = round(current_process.memory_info().rss / 1024**2)
    except Exception as e:
        logger.debug(f"Failed to get current process memory: {e}")
        current_process = None
        process_used_mb = 0
    try:
        process_tree_used_mb = (
            _process_tree_rss_mb(current_process) if current_process else process_used_mb
        )
    except Exception as e:
        logger.debug(f"Failed to get process tree memory: {e}")
        process_tree_used_mb = process_used_mb

    try:
        boot_time = psutil.boot_time()
    except Exception as e:
        logger.debug(f"Failed to get boot time: {e}")
        boot_time = None

    # Read versions from metadata so a 3s poll never imports heavy ML libs (or 500s on their import errors).
    from importlib.metadata import PackageNotFoundError, version as pkg_version

    ml_packages = _ml_package_versions(pkg_version, PackageNotFoundError)

    return {
        "memory_refreshed": refresh_memory,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "device_backend": _backend_label(get_device()),
        "cpu_count": psutil.cpu_count(logical = True),
        "uptime_seconds": max(0, round(time.time() - boot_time)) if boot_time else None,
        "cpu": {
            "logical_count": psutil.cpu_count(logical = True),
            "physical_count": psutil.cpu_count(logical = False),
            "usage_percent": _cpu_usage_percent(),
            "frequency_mhz": cpu_freq_mhz,
        },
        "memory": {
            "total_gb": round(memory_total / 1024**3, 2),
            "available_gb": round(memory_available / 1024**3, 2),
            "media_load_frees_gb": round(media_load_frees / 1024**3, 2),
            "percent_used": memory_percent,
            "process_used_mb": process_used_mb,
            "process_tree_used_mb": process_tree_used_mb,
            **swap_gb,
        },
        "disk": {
            "total_gb": round(disk.total / 1e9, 2) if disk else 0,
            "free_gb": round(disk.free / 1e9, 2) if disk else 0,
            "percent_used": disk.percent if disk else 0,
        },
        # Additive: null unless the HF cache sits on another volume (e.g. a symlinked drive).
        "models_disk": models_disk,
        "gpu": gpu_info,
        "inference_gpu": inference_gpu_info,
        "npu_load_percent": npu_load_percent(),
        "ml_packages": ml_packages,
        **export_capability(),
        # Video capability + reason, same shape. Additive: older clients ignore the extra keys.
        **video_capability(),
        # One bit can't tell Ampere (int8 only) from Ada or spot unsupported CUDA cards; the scheme list too.
        "dense_quant_supported": _dense_quant_supported(),
        "dense_quant_schemes": _dense_quant_schemes(),
        # Rows the model lists label by this card's measured speed. Additive key.
        "slow_media_rows": dict(_slow_media_rows),
        "media_cards": dict(_media_cards),
        # The streamed MiniMax-H3 tier needs group offload that swaps torchao weights.
        "quantised_streaming": _quantised_streaming(),
        "media_capabilities_pending": _media_capabilities_pending(),
        # Backend-measured offload tiers the picker unions with the catalog's. Additive key.
        "diffusers_offload_tiers": _diffusers_offload_tiers(gpu_info),
        # Torch-free env read, safe on this polled route.
        "nvfp4_diffusion": _nvfp4_diffusion_enabled(),
        # Prequantized FP8 / NVFP4 LLM checkpoints this host runs natively. Additive key.
        "checkpoint_quant_formats": (_quant_formats := _checkpoint_quant_formats()),
        # FP8 kinds this torch runs dequantized: fp8_rowwise without a row-wise or tensorwise fp8 GEMM. Additive key.
        "checkpoint_quant_dequant_only": _checkpoint_quant_dequant_only(_quant_formats),
        # Full Finetuning may offer the int8 precision (NVIDIA 8.0+ with a Core that has it). Additive key.
        "int8_full_finetuning": _int8_full_finetuning(),
        # On by default: older frontends and API clients send no flag and wait for the verdict here.
        "lora_precision_support": _lora_precision_support(probe_lora_precision),
        "repair_recommendation": _repair_recommendation(),
    }


@app.get("/api/system/disk")
def get_disk_space(
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """Free space where downloads land. One syscall, and nothing else.

    Separate from /api/system because that route enumerates GPUs, reads package metadata and
    samples CPU: fine for a screen the user is looking at, far too much to run on the chance
    that a disk is filling. The low-disk notice asks for THIS instead, and only when a download
    is about to start.

    shutil.disk_usage is statvfs on Linux and macOS and GetDiskFreeSpaceExW on Windows, so this
    is microseconds on every platform Unsloth runs on and needs no directory walk. Note that on
    Windows it reports the quota available to the CALLING user, which is the number that decides
    whether the download fits, so that difference is the correct one.

    Measured at the models root rather than the filesystem root: those are different volumes
    whenever HF_HUB_CACHE, or the Unsloth root, sits on another disk, and the free space that
    matters is the one the bytes are going to.

    Both roots that receive bytes are measured, not just the hub one. HF_XET_CACHE is resolved
    independently of HF_HUB_CACHE and holds the Xet chunks every download now streams through,
    so the two can sit on different volumes and the wrong one has ample room. The TIGHTEST
    reading wins, because the volume that runs out first is the one that stops the download.
    Deduplicated by device, so the ordinary install where both live on one disk still costs a
    single syscall.
    """
    from utils.paths.storage_roots import hf_default_cache_dir, studio_root

    # ACTIVE caches, not defaults: hf_default_cache_dir() ignores HF_HUB_CACHE and Models Folder.
    roots = []
    try:
        from utils.hf_cache_settings import get_hf_cache_paths
        paths = get_hf_cache_paths()
        roots.extend((paths.hub_cache, paths.xet_cache))
    except Exception as exc:  # noqa: BLE001 - a settings read must not cost the reading
        logger.debug(f"Could not resolve the active caches for the disk reading: {exc}")

    def _locate(probe):
        """Missing paths use the parent volume; an unreadable one is not climbed past, since that reports free space for a disk nothing could read."""
        try:
            chain = [probe, *probe.parents]
        except (OSError, ValueError, RuntimeError):
            return None
        for candidate in chain:
            try:
                return candidate, os.stat(candidate).st_dev
            except (FileNotFoundError, NotADirectoryError):
                continue
            except OSError as exc:
                logger.debug(f"Cache root {candidate} could not be read: {exc}")
                return None
        return None

    def _read(candidate):
        """The reading for one already-located directory, or None if it cannot be taken."""
        try:
            usage = shutil.disk_usage(candidate)
        except (OSError, ValueError):
            return None
        return {
            "path": str(candidate),
            # Decimal GB, matching /api/system, so the two agree on screen.
            "total_gb": round(usage.total / 1e9, 2),
            "free_gb": round(usage.free / 1e9, 2),
            "percent_used": (
                round((usage.total - usage.free) / usage.total * 100, 1) if usage.total else 0
            ),
        }

    # Locate and dedupe roots by volume before reading; disk_usage per root is costly on network mounts.
    located = []
    seen = set()
    unreadable = False
    for root in roots:
        found = _locate(root)
        if found is None:
            # Unreadable ACTIVE destination makes the whole answer unknown (Hub and Xet may differ).
            unreadable = True
            continue
        candidate, device = found
        if device in seen:
            continue
        seen.add(device)
        located.append(candidate)

    readings = [] if unreadable else [r for r in map(_read, located) if r is not None]
    if not unreadable and len(readings) != len(located):
        # A root that located but would not report is the same situation.
        unreadable = True
        readings = []

    if unreadable:
        # Nulls, not zeros, and not a fallback volume either: the caller reads this as
        # "could not tell", which neither warns nor blocks a download.
        return {"path": None, "total_gb": None, "free_gb": None, "percent_used": None}

    if not readings:
        # Nothing resolved: fall back to the same places the old reading used.
        for probe in (hf_default_cache_dir(), studio_root(), Path(os.path.abspath(os.sep))):
            found = _locate(probe)
            reading = None if found is None else _read(found[0])
            if reading is not None:
                readings.append(reading)
                break

    if readings:
        tightest = min(readings, key = lambda r: r["free_gb"])
        answer = dict(tightest)
        # Redact for non-owners via INVENTORY redactor; redact_host_paths leaves 'path' alone.
        from utils.account_context import is_owner_context

        return redact_inventory_host_paths(
            answer, via_api_key = via_api_key or not is_owner_context()
        )
    # Nulls, not zeros: diskPressure() reads 0 total as failure and 0 free as full.
    return {"path": None, "total_gb": None, "free_gb": None, "percent_used": None}


@app.get("/api/system/gpu-visibility")
async def get_gpu_visibility(current_subject: str = Depends(get_current_subject)):
    # Off-loop: get_device() blocks on detection while the warm is still importing torch.
    return await asyncio.to_thread(get_backend_visible_gpu_info)


@app.get("/api/system/hardware")
def get_hardware_info(
    include_details: bool = Query(False), current_subject: str = Depends(get_current_subject)
):
    """Return GPU name, total VRAM, and key ML package versions.

    Gated behind auth alongside /api/system -- same fingerprinting concern.
    /api/system/gpu-visibility is also auth-gated.

    ``include_details`` is for About/diagnostics. The default response stays
    cheap for callers that only need the primary GPU summary, like training
    method auto-selection. Sync def (not async): hardware/detail probes can
    shell out, and FastAPI runs sync endpoints in a threadpool.
    """
    from utils.hardware import (
        get_gpu_summary,
        get_package_versions,
        export_capability,
        video_capability,
    )
    from utils.hardware.hardware import _backend_label

    body = {
        "gpu": get_gpu_summary(),
        "device_backend": _backend_label(get_device()),
        "versions": get_package_versions(),
        # Export capability + torch-aware reason; the Export UI grays out with the message.
        **export_capability(),
        # Video capability + reason; the Video page shows the message in place of the generator.
        **video_capability(),
    }
    if include_details:
        from utils.audio_cpp_update import get_installed_audio_cpp_version
        from utils.llama_cpp_update import get_installed_llama_version

        # Sort by visible_ordinal: nvidia-smi returns physical order.
        devices = get_backend_visible_gpu_info().get("devices", [])
        body["gpus"] = [
            {
                "name": d.get("name"),
                "vram_total_gb": d.get("memory_total_gb"),
                # An iGPU's total is mostly borrowed system RAM; the About tab shows only its own carve-out.
                "shared_memory": d.get("shared_memory") is True,
                "unified_memory": d.get("unified_memory") is True,
                "shared_memory_host_backed_gb": d.get("shared_memory_host_backed_gb"),
            }
            for d in sorted(devices, key = lambda d: d.get("visible_ordinal", 0))
        ]
        try:
            from utils.hardware.nvidia import get_row_remap_health

            # Diagnostics only: spawns nvidia-smi, so keep it off the default path.
            body["gpu_health"] = get_row_remap_health() if get_device() == DeviceType.CUDA else None
        except Exception:
            body["gpu_health"] = None
        body["llama_cpp"] = get_installed_llama_version()
        body["audio_cpp"] = get_installed_audio_cpp_version()
    return body


def _strip_crossorigin(html_bytes: bytes) -> bytes:
    """Remove ``crossorigin`` attributes from script/link tags. Vite's default ``crossorigin`` forces
    CORS mode on font loads, which Firefox HTTPS-Only Mode breaks over plain HTTP."""
    html = html_bytes.decode("utf-8")
    html = _re.sub(r'\s+crossorigin(?:="[^"]*")?', "", html)
    return html.encode("utf-8")


def _inject_bootstrap(html_bytes: bytes, app: FastAPI):
    """Inject bootstrap credentials when password change is pending. Returns
    ``(html_bytes, script_nonce_or_None)``; callers forward the nonce via
    ``_CSP_SCRIPT_NONCE_HEADER`` so CSP allows the inline script."""
    import json as _json
    import secrets as _secrets

    if not storage.requires_password_change(storage.DEFAULT_ADMIN_USERNAME):
        return html_bytes, None

    from auth.policy import installation_has_managed_accounts

    # A local browser may belong to any account, including a deactivated one.
    if installation_has_managed_accounts():
        return html_bytes, None

    # The desktop shell never reads it, and any local process can fetch this page from loopback.
    if _desktop_owner() is not None:
        return html_bytes, None

    bootstrap_pw = getattr(app.state, "bootstrap_password", None)
    if not bootstrap_pw:
        return html_bytes, None

    payload = _json.dumps(
        {
            "username": storage.DEFAULT_ADMIN_USERNAME,
            "password": bootstrap_pw,
        }
    )
    nonce = _secrets.token_urlsafe(16)
    tag = f'<script nonce="{nonce}">window.__UNSLOTH_BOOTSTRAP__={payload}</script>'
    html = html_bytes.decode("utf-8")
    html = html.replace("</head>", f"{tag}</head>", 1)
    return html.encode("utf-8"), nonce


# Also used by the /mcp gate, which cannot import main.
from utils.origin_policy import (  # noqa: E402
    canonical_origin as _canonical_origin,
    origin_of as _origin_of,
)


# Shared with the routes that must only answer the person at this computer (Settings > Sandbox).
from utils.client_ip import (  # noqa: E402
    _PROXIED_CLIENT_HEADERS,
    _is_loopback_ip,
    is_direct_local_request as _is_local_bootstrap_request,
)


def _is_same_origin_request(request: Request) -> bool:
    """True when Origin is missing or matches request's scheme://host:port. Missing Origin counts as same-origin
    (top-level GETs omit it); both sides are canonicalised via :func:`_canonical_origin`, and callers must
    emit ``Vary: Origin``."""
    origin = request.headers.get("origin")
    if origin is None:
        # Missing header: top-level same-document GETs omit Origin.
        return True
    # Empty string is not a valid serialised origin (RFC 6454 sec 6.1).
    if not origin:
        return False
    # "null" token (sandboxed iframes, file:// pages) is never same-origin.
    if origin == "null":
        return False
    # urlparse raises ValueError on malformed IPv6 brackets; swallow so it doesn't 500.
    try:
        parsed = urlparse(origin)
    except ValueError:
        return False
    origin_canon = _canonical_origin(parsed.scheme, parsed.netloc)
    if origin_canon is None:
        return False
    try:
        self_canon = _canonical_origin(request.url.scheme, request.url.netloc)
    except ValueError:
        return False
    if self_canon is None:
        return False
    return origin_canon == self_canon


# Colab proxy identified by its own authority; other relays must not read as local.
_COLAB_PROXY_HOST_SUFFIXES = ("colab.googleusercontent.com", ".googleusercontent.com", ".colab.dev")
# The proxy relays only the notebook owner and sets x-forwarded-for; other forwarded headers are foreign.
_COLAB_TOLERATED_PROXY_HEADERS = frozenset({"x-forwarded-for"})


def _host_header_is_colab_proxy(host_header: Optional[str]) -> bool:
    """Whether the Host authority belongs to Colab's own port proxy."""
    if not host_header:
        return False
    host = host_header.strip()
    if host.startswith("["):  # bracketed IPv6 is never a Colab proxy authority
        return False
    if host.count(":") == 1:  # host:port
        host = host.split(":", 1)[0]
    host = host.lower().rstrip(".")
    return host.endswith(_COLAB_PROXY_HOST_SUFFIXES)


def _is_colab_notebook_request(request: Request) -> bool:
    """Allow bootstrap injection through Colab's single-user notebook proxy, and nothing else."""
    for header in _PROXIED_CLIENT_HEADERS:
        if header in _COLAB_TOLERATED_PROXY_HEADERS:
            continue
        if request.headers.get(header) is not None:
            return False
    return _host_header_is_colab_proxy(request.headers.get("host"))


def _should_inject_bootstrap(request: Request) -> bool:
    """Whether to embed the seeded bootstrap password in index.html."""
    if not _is_same_origin_request(request):
        return False
    if _IS_COLAB and _is_colab_notebook_request(request):
        return True
    if not _is_local_bootstrap_request(request):
        return False
    # A loopback port is not an identity: keep the password from another OS user's connection.
    from utils.loopback_peer import peer_is_another_local_user

    return not peer_is_another_local_user(request)


_IMMUTABLE_ASSET_CACHE_CONTROL = "public, max-age=31536000, immutable"


class ImmutableStaticFiles(StaticFiles):
    """Serve Vite's content-hashed assets without browser revalidation."""

    def file_response(
        self,
        full_path,
        stat_result,
        scope,
        status_code = 200,
    ):
        response = super().file_response(full_path, stat_result, scope, status_code)
        response.headers["Cache-Control"] = _IMMUTABLE_ASSET_CACHE_CONTROL
        return response


# Build-root files keep their name across builds: without a policy the browser runs a stale boot script.
_ROOT_SCRIPT_CACHE_CONTROL = "no-cache"
_ROOT_RESOURCE_CACHE_CONTROL = "public, max-age=86400"
_ROOT_CODE_SUFFIXES = frozenset((".js", ".mjs", ".css", ".html"))
_INDEX_ROOT_SCRIPT_SRC = _re.compile(rb'(<script\b[^>]*?\ssrc=")(/(?!/)[^"?#]+)(")', _re.IGNORECASE)


def _root_file_version(stat_result: os.stat_result) -> str:
    # inode + ctime: a same-size copy that restores mtime (cp -p, rsync -a) must still change it.
    return _root_file_version_of(
        stat_result.st_size, stat_result.st_mtime_ns, stat_result.st_ino, stat_result.st_ctime_ns
    )


@functools.lru_cache(maxsize = 256)
def _root_file_version_of(size: int, mtime_ns: int, ino: int, ctime_ns: int) -> str:
    return hashlib.blake2b(
        f"{size}:{mtime_ns}:{ino}:{ctime_ns}".encode(), digest_size = 6
    ).hexdigest()


def _root_file_cache_control(file_path: Path, stat_result: os.stat_result, version) -> str:
    if version is not None and version == _root_file_version(stat_result):
        return _IMMUTABLE_ASSET_CACHE_CONTROL
    if file_path.suffix.lower() in _ROOT_CODE_SUFFIXES:
        return _ROOT_SCRIPT_CACHE_CONTROL
    return _ROOT_RESOURCE_CACHE_CONTROL


def _root_file_not_modified(response_headers, request_headers) -> bool:
    # RFC 9110 13.1.3: If-None-Match decides alone; starlette < 1.0 fell back to If-Modified-Since.
    if_none_match = request_headers.get("if-none-match")
    if if_none_match:
        if if_none_match.strip() == "*":
            return True
        etag = response_headers["etag"]
        return etag in (tag.strip().removeprefix("W/") for tag in if_none_match.split(","))
    since = parsedate(request_headers.get("if-modified-since") or "")
    last_modified = parsedate(response_headers.get("last-modified") or "")
    return since is not None and last_modified is not None and since >= last_modified


def _root_script_locator(build_path: Path):
    """Map an index.html script URL to its file in the build root (not /assets), else None."""
    root = build_path.resolve()

    @functools.lru_cache(maxsize = 64)
    def _locate(url: bytes) -> Optional[str]:
        try:
            target = (build_path / url[1:].decode("utf-8")).resolve()
        except (OSError, UnicodeDecodeError, ValueError):
            return None
        if not target.is_relative_to(root) or target.is_relative_to(root / "assets"):
            return None
        return str(target)

    return _locate


def _version_root_scripts(html_bytes: bytes, locate) -> bytes:
    """Append ``?v=<version>`` to index.html's root-level boot scripts (index.html itself is never cached)."""

    def _versioned(match):
        url = match.group(2)
        target = locate(url)
        if target is None:
            return match.group(0)
        try:
            stat_result = os.stat(target)
        except OSError:
            return match.group(0)
        if not _stat.S_ISREG(stat_result.st_mode):
            return match.group(0)
        version = _root_file_version(stat_result).encode("ascii")
        return match.group(1) + url + b"?v=" + version + match.group(3)

    return _INDEX_ROOT_SCRIPT_SRC.sub(_versioned, html_bytes)


class _AssetGZipMiddleware(GZipMiddleware):
    """Serve range requests uncompressed; gzip + 206 mislabels Content-Range."""

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and any(key == b"range" for key, _ in scope["headers"]):
            await self.app(scope, receive, send)
            return
        await super().__call__(scope, receive, send)


def _is_live_cloudflare_frontend_request(scope, app_state) -> bool:
    cloudflare_url = getattr(app_state, "cloudflare_url", None)
    headers = dict(scope.get("headers", ()))
    if not cloudflare_url or not headers.get(b"cf-connecting-ip"):
        return False
    try:
        expected_host = urlparse(cloudflare_url).hostname
        request_host = urlparse(f"//{headers.get(b'host', b'').decode('latin-1')}").hostname
    except (UnicodeDecodeError, ValueError):
        return False
    return bool(expected_host) and request_host == expected_host


def _is_direct_loopback_frontend_request(scope) -> bool:
    # Loopback is a browser secure context (mic dictation needs it, #10786); same gate as bootstrap injection.
    server = scope.get("server")
    if not server or not _is_loopback_ip(server[0]):
        return False
    return _is_local_bootstrap_request(Request(scope))


def _is_remote_frontend_request(scope, app_state) -> bool:
    """True for a request the desktop backend may answer with its packaged web UI: Cloudflare's own edge, one
    of the sockets the runtime LAN listener bound (both keyed on the connection, not a client header), a
    direct unproxied browser on the loopback listener, or a local reverse proxy for a hostname the user
    allowlisted in ``UNSLOTH_STUDIO_PROXY_HOSTS``."""
    from lan_access import request_on_lan_listener
    from utils.client_ip import request_via_trusted_proxy

    return (
        _is_live_cloudflare_frontend_request(scope, app_state)
        or request_on_lan_listener(scope)
        or _is_direct_loopback_frontend_request(scope)
        or request_via_trusted_proxy(scope)
    )


class _TunnelOnlyFrontend:
    def __init__(self, frontend_app, app_state):
        self.frontend_app = frontend_app
        self.app_state = app_state

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or _is_remote_frontend_request(scope, self.app_state):
            await self.frontend_app(scope, receive, send)
            return
        await Response(status_code = 404)(scope, receive, send)


def _match_assets_before_api_routes(app: FastAPI) -> None:
    """Move the new /assets mount first (after earlier ones); no API route matches /assets/..."""
    from starlette.routing import Mount

    routes = app.router.routes
    if not routes:
        return
    mount = routes[-1]
    if not (isinstance(mount, Mount) and mount.path == "/assets"):
        return
    routes.pop()
    position = 0
    while (
        position < len(routes)
        and isinstance(routes[position], Mount)
        and routes[position].path == "/assets"
    ):
        position += 1
    routes.insert(position, mount)


# Takes over at once, then unregisters: no fetch handler, so requests go straight to the network,
# and no cache or storage is touched (another app's caches are not Studio's to clear).
_RETIRING_SERVICE_WORKER = (
    'self.addEventListener("install", () => self.skipWaiting());\n'
    'self.addEventListener("activate", (event) => event.waitUntil(self.registration.unregister()));\n'
)


def setup_frontend(
    app: FastAPI,
    build_path: Path,
    *,
    tunnel_only: bool = False,
):
    """Mount frontend static files (optional). ``tunnel_only`` restricts the mount to the callers
    `_is_remote_frontend_request` admits."""
    if not build_path.exists():
        return False

    assets_dir = build_path / "assets"
    if assets_dir.exists():
        assets_app = _AssetGZipMiddleware(
            ImmutableStaticFiles(directory = assets_dir),
            minimum_size = 1024,
            compresslevel = 6,
        )
        if tunnel_only:
            assets_app = _TunnelOnlyFrontend(assets_app, app.state)
        app.mount("/assets", assets_app, name = "assets")
        _match_assets_before_api_routes(app)

    locate_root_script = _root_script_locator(build_path)

    def _frontend_request_allowed(request: Request) -> bool:
        return not tunnel_only or _is_remote_frontend_request(request.scope, app.state)

    def _build_index_response(request: Request) -> Response:
        content = (build_path / "index.html").read_bytes()
        content = _strip_crossorigin(content)
        content = _version_root_scripts(content, locate_root_script)
        # Bootstrap pw only to same-origin direct-loopback (or Colab proxy). Vary: Origin.
        if _should_inject_bootstrap(request):
            content, nonce = _inject_bootstrap(content, app)
        else:
            nonce = None
        headers = {
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Vary": "Origin",
        }
        if nonce:
            headers[_CSP_SCRIPT_NONCE_HEADER] = nonce
        return Response(
            content = content,
            media_type = "text/html",
            headers = headers,
        )

    @app.get("/")
    async def serve_root(request: Request):
        if not _frontend_request_allowed(request):
            return Response(status_code = 404)
        return _build_index_response(request)

    @app.get("/{full_path:path}")
    async def serve_frontend(request: Request, full_path: str):
        # Unknown /api and /v1 paths raise a real 404 so the api_errors handlers pick the right envelope.
        if full_path in {"api", "v1"} or full_path.startswith(("api/", "v1/")):
            raise HTTPException(status_code = 404, detail = "API endpoint not found")
        # MCP clients read a 200 app shell as OAuth and log in instead of sending the API key.
        if full_path.startswith(".well-known/oauth-"):
            raise HTTPException(status_code = 404, detail = "Not Found")
        if not _frontend_request_allowed(request):
            return Response(status_code = 404)
        # No asset is this long, and resolving a deep path costs the square of its parts on the event loop.
        if len(full_path) > 1024:
            return Response(status_code = 404)

        from utils.datasets.remote_images import is_network_share

        joined = build_path / full_path
        # Unauthenticated: resolve() on a share path makes Windows sign in to that host (NTLM).
        if is_network_share(full_path) or is_network_share(str(joined)):
            return Response(status_code = 404)
        file_path = joined.resolve()

        if not file_path.is_relative_to(build_path.resolve()):
            return Response(status_code = 403)

        if file_path.is_file():
            stat_result = file_path.stat()
            response = FileResponse(file_path, stat_result = stat_result)
            # Starlette's ETag is size + mtime only, so a cp -p swap would answer 304 forever.
            response.headers["etag"] = f'"{_root_file_version(stat_result)}"'
            if _root_file_not_modified(response.headers, request.headers):
                response = NotModifiedResponse(response.headers)
            response.headers["Cache-Control"] = _root_file_cache_control(
                file_path, stat_result, request.query_params.get("v")
            )
            return response

        # A non-string type is unsupported too; an unhashable value would raise TypeError and escape as a 500 instead of a clean 400.
        if is_engine_probe_path(full_path):
            raise HTTPException(status_code = 404, detail = "API endpoint not found")

        # Studio registers no service worker, so this is the browser updating one another app left on
        # this origin. The app shell fails that update forever and the worker keeps every Studio request.
        if request.headers.get("service-worker") == "script":
            return Response(
                content = _RETIRING_SERVICE_WORKER,
                media_type = "text/javascript",
                headers = {"Cache-Control": "no-store", "Service-Worker-Allowed": "/"},
            )

        # Serve index.html as bytes - avoids Content-Length mismatch
        return _build_index_response(request)

    # The lifespan reads this to decide whether engine paths need their own GET denial.
    app.state.frontend_mounted = True
    return True


# Last, after every module-level route is registered; routes added later stay unguarded.
from utils.route_prefix_guard import install_route_prefix_guards  # noqa: E402

install_route_prefix_guards(app.router.routes)
