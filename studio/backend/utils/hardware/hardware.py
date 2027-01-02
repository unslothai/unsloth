# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import ast
import copy
import functools
import gc
import glob
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
import types
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version as pkg_version
import structlog
from loggers import get_logger
from enum import Enum
from pathlib import Path, PureWindowsPath
from typing import Any, Callable, Collection, Dict, Optional

from . import gpu_sensors
from .torch_facts import torch_agrees_in_a_helper, torch_facts, unloaded_torch

logger = get_logger(__name__)


# nvidia-smi indexes by PCI bus id, so pin CUDA to that order before torch loads.
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

# Unsloth workers can import MLX without unsloth, so mirror its bootstrap.
if platform.system() == "Darwin" and platform.machine() == "arm64":
    os.environ.setdefault("AGX_RELAX_CDM_CTXSTORE_TIMEOUT", "1")


class DeviceType(str, Enum):
    CUDA = "cuda"
    XPU = "xpu"
    MLX = "mlx"
    CPU = "cpu"


DEVICE: Optional[DeviceType] = None
# Why CHAT_ONLY is True; None when training is enabled (on "no_gpu", trains_on_cpu() says whether Train runs on the CPU backend instead). "mlx_unavailable": Apple Silicon with a missing, too old or broken MLX stack, published at once when no mlx is on disk while a present but unusable one waits for the post-warm probe, so a stack that only lost the warm's import race is still overturned; "no_torch": installed --no-torch, GGUF-only by request, which `unsloth studio update` cannot change (off Mac the full install trains on the GPU, or on the CPU backend when there is none); "rosetta": an x86_64 Python on Apple Silicon; "intel_mac"; "no_gpu": CPU-only non-Mac, where Train runs on the CPU backend when PyTorch is installed; "torch_cpu_build" / "torch_cuda_unavailable" (see classify_torch_build()): the host HAS GPUs this PyTorch cannot use, which must not read as "no_gpu", since the fix is repairing the install, not buying a GPU.
CHAT_ONLY: bool = True
CHAT_ONLY_REASON: Optional[str] = None
CHAT_ONLY_DETAIL: Optional[str] = None
_CHAT_ONLY_HINT: Optional[tuple[Optional[str], Optional[str]]] = None
# Why a training run may use the CPU backend (unsloth/_cpu_init.py).
_CPU_TRAINING_REASON: Optional[str] = None
# Vendors behind a mismatch verdict; it stays frozen only while their inventory probes cannot answer.
CHAT_ONLY_MISMATCH_VENDORS: frozenset = frozenset()
IS_ROCM: bool = False

# Unlocked, a reader mid-detection sees "chat only" on a GPU host.
_DETECT_LOCK = threading.RLock()

# Not _DETECT_LOCK, so shutdown never waits on the torch import.
_EPOCH_LOCK = threading.Lock()
DETECTION_EPOCH = 0


def invalidate_detection() -> int:
    global DETECTION_EPOCH
    from . import gpu_query

    gpu_query.invalidate_static("hardware re-detection")
    with _EPOCH_LOCK:
        DETECTION_EPOCH += 1
        return DETECTION_EPOCH


def current_detection_epoch() -> int:
    with _EPOCH_LOCK:
        return DETECTION_EPOCH


# Stops nested get_device() calls from republishing after shutdown.
_OWNING_EPOCH = threading.local()


@contextmanager
def owning_detection_epoch(epoch: Optional[int]):
    previous = getattr(_OWNING_EPOCH, "value", None)
    _OWNING_EPOCH.value = epoch
    try:
        yield
    finally:
        _OWNING_EPOCH.value = previous


_VERDICT_FROM_TORCH_FILES = False
# detect_hardware(), a forced pass, always asks torch itself.
_TORCH_FILES_MAY_ANSWER = False
_confirm_thread: Optional[threading.Thread] = None
_confirm_thread_loads = False
_HELPER_LOCK = threading.Lock()
_HELPER_CONFIRMED_GENERATION: Optional[int] = None


def _torch_answers() -> bool:
    """Loaded or refused, not half imported by another thread."""
    spec = getattr(sys.modules.get("torch"), "__spec__", None)
    if getattr(spec, "_initializing", False):
        return False
    return "torch" in sys.modules or TORCH_IMPORT_ERROR is not None


def _discard_detection_locked() -> None:
    global DEVICE, CHAT_ONLY, CHAT_ONLY_REASON, CHAT_ONLY_DETAIL, IS_ROCM
    global CHAT_ONLY_MISMATCH_VENDORS, _CPU_TRAINING_REASON
    DEVICE = None
    CHAT_ONLY = True
    CHAT_ONLY_REASON = None
    CHAT_ONLY_DETAIL = None
    CHAT_ONLY_MISMATCH_VENDORS = frozenset()
    _CPU_TRAINING_REASON = None
    IS_ROCM = False
    DETECTION_COMPLETE.clear()


# Poll this, not DEVICE, which is assigned mid-detection and can be revised.
DETECTION_COMPLETE = threading.Event()
DETECTION_GENERATION = 0

# Never held across the torch import.
_DETECT_KICK_LOCK = threading.Lock()
_DETECT_THREAD: Optional[threading.Thread] = None


def start_background_detection() -> None:
    """Not asyncio's executor: abandoned polled to_thread calls would exhaust the pool."""
    global _DETECT_THREAD
    if DEVICE is not None:
        return
    with _DETECT_KICK_LOCK:
        if DEVICE is not None:
            return
        if _DETECT_THREAD is not None and _DETECT_THREAD.is_alive():
            return
        # Read the epoch before start(), so a thread scheduled after shutdown loses.
        _DETECT_THREAD = threading.Thread(
            target = ensure_hardware_detected,
            args = (current_detection_epoch(),),
            daemon = True,
            name = "hardware-detect",
        )
        _DETECT_THREAD.start()


def _backend_label(device: DeviceType) -> str:
    if IS_ROCM and device == DeviceType.CUDA:
        return "rocm"
    return device.value


def is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


_ROSETTA: Optional[bool] = None


def _running_under_rosetta() -> bool:
    global _ROSETTA
    if _ROSETTA is None:
        answer = False
        if platform.system() == "Darwin" and platform.machine() == "x86_64":
            try:
                out = subprocess.run(
                    ["sysctl", "-n", "hw.optional.arm64"],
                    capture_output = True,
                    text = True,
                    encoding = "utf-8",
                    errors = "replace",
                    timeout = 2,
                )
                answer = out.returncode == 0 and out.stdout.strip() == "1"
            except Exception:
                answer = False
        _ROSETTA = answer
    return _ROSETTA


# Set when an installed torch fails to import; the CPU fallback then reports a detection failure, not "no GPU".
TORCH_IMPORT_ERROR: Optional[str] = None
_TORCH_IMPORT_FAILED_EPOCH: Optional[int] = None
_TORCH_IMPORT_BLOCK_HINT: Optional[str] = None


def _windows_torch_import_hint(exc: BaseException) -> Optional[str]:
    if platform.system() != "Windows":
        return None
    try:
        from utils.code_integrity import code_integrity_block_reason
    except ImportError:
        return None

    seen: set[int] = set()
    error: Optional[BaseException] = exc
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        reason = code_integrity_block_reason(error)
        if reason is not None:
            path = error.path if isinstance(error, ImportError) else None
            extension = PureWindowsPath(path).name if isinstance(path, str) and path else ""
            location = f" while loading {extension}" if extension else ""
            return (
                f"PyTorch could not start. Windows reported a code integrity error{location} ({reason}). "
                "Check the Code Integrity log in Windows Event Viewer for the affected file."
            )
        error = error.__cause__ or error.__context__
    return None


def _settle_mkl_vector_math(torch: Any) -> None:
    """oneMKL's first vector math call must be single-threaded (pytorch/pytorch#188792, fixed in torch 2.16)."""
    try:
        if torch.backends.mkl.is_available():
            torch.sqrt(torch.ones(1, dtype = torch.float32, device = "cpu"))
    except Exception:
        pass


def _has_torch() -> bool:
    """An OSError reads as no torch, so it does not make every request retry."""
    global TORCH_IMPORT_ERROR, _TORCH_IMPORT_FAILED_EPOCH, _TORCH_IMPORT_BLOCK_HINT
    if (
        TORCH_IMPORT_ERROR is not None
        and _TORCH_IMPORT_FAILED_EPOCH == DETECTION_EPOCH
        and "torch" not in sys.modules
    ):
        return False
    try:
        import torch

        _settle_mkl_vector_math(torch)
        TORCH_IMPORT_ERROR = None
        _TORCH_IMPORT_FAILED_EPOCH = None
        _TORCH_IMPORT_BLOCK_HINT = None
        return True
    except Exception as exc:
        # ImportError can mean a broken torch; only ModuleNotFoundError for torch is absent.
        absent = isinstance(exc, ModuleNotFoundError) and exc.name == "torch"
        TORCH_IMPORT_ERROR = None if absent else repr(exc)
        _TORCH_IMPORT_BLOCK_HINT = None if absent else _windows_torch_import_hint(exc)
        _TORCH_IMPORT_FAILED_EPOCH = None if absent else DETECTION_EPOCH
        if TORCH_IMPORT_ERROR is not None:
            logger.error("torch is installed but failed to import: %r", exc)
        try:
            from utils.torch_warmup import purge_partial_import
        except Exception:
            pass
        else:
            purge_partial_import("torch")
        return False


def _torch_mps_available() -> bool:
    if not _has_torch():
        return False
    try:
        import torch
        mps = getattr(getattr(torch, "backends", None), "mps", None)
        return bool(mps is not None and mps.is_available())
    except Exception:
        return False


def _has_mlx() -> bool:
    try:
        import mlx.core
        return True
    except ImportError:
        return False


# Lets the CPU fallback name blockers without re-running mlx imports, which may hang.
_MLX_BLOCKERS_MEASURED: Optional[list[str]] = None
_NO_TORCH_SETTLED_EPOCH: Optional[int] = None


def _has_usable_mlx_stack() -> bool:
    """Must match utils.mlx_repair's criterion."""
    global _MLX_BLOCKERS_MEASURED
    _MLX_BLOCKERS_MEASURED = None
    try:
        from utils.mlx_repair import mlx_stack_blockers
        blockers = mlx_stack_blockers()
    except Exception as exc:
        logger.debug("MLX stack availability check failed, using bare import: %s", exc)
        return _has_mlx()
    _MLX_BLOCKERS_MEASURED = blockers
    return not blockers


def _mlx_stack_detail() -> Optional[str]:
    global _MLX_BLOCKERS_MEASURED
    blockers = _MLX_BLOCKERS_MEASURED
    # Consumed, so a later verdict never reports a stale measurement.
    _MLX_BLOCKERS_MEASURED = None
    if blockers is None:
        try:
            from utils.mlx_repair import mlx_stack_blockers
            blockers = mlx_stack_blockers()
        except Exception as exc:
            logger.debug("MLX blocker detail unavailable: %s", exc)
            return None
    if not blockers:
        return None
    return "; ".join(blockers[:3])


# Sees GPUs when torch.cuda.is_available() is False (#8473); display-only, never for fit or pinning.
_PHYSICAL_GPU_INVENTORY_TTL_SECONDS = 60.0
_physical_gpu_inventory_lock = threading.Lock()
_physical_gpu_inventory_refresh_lock = threading.Lock()
_physical_gpu_inventory_refreshing = False
# One re-detection request per recovery, or polling starves detection.
_REDETECTION_REQUESTED = False
_physical_gpu_inventory_cache: Optional[tuple[float, Dict[str, Any]]] = None
_physical_gpu_inventory_generation = 0
# classify_torch_build() can block health polls on a wedged driver.
_TORCH_BUILD_SNAPSHOT_TTL_SECONDS = 60.0
_torch_build_snapshot_lock = threading.Lock()
_torch_build_snapshot_refresh_lock = threading.Lock()
_torch_build_snapshot_refreshing = False
_torch_build_snapshot_cache: Optional[tuple[float, Dict[str, Any]]] = None
_UNKNOWN_TORCH_BUILD_SNAPSHOT: Dict[str, Any] = {
    "reason": None,
    "usable": False,
    "unknown": True,
}


def _probe_physical_gpu_inventory() -> Dict[str, Any]:
    """index is vendor-local, not a pin."""
    devices: list[Dict[str, Any]] = []
    sources: list[str] = []
    # Per vendor, so a probe timeout does not read as a vanished GPU.
    unanswered: set = set()

    try:
        from . import nvidia
        result = nvidia.get_physical_gpu_inventory()
    except Exception as e:
        logger.debug("NVIDIA physical inventory probe failed: %s", e)
        unanswered.add("nvidia")
    else:
        # An absent nvidia-smi is an answer.
        if result.get("error") and not result.get("absent"):
            unanswered.add("nvidia")
        nvidia_devices = result.get("devices") or []
        if nvidia_devices:
            devices.extend(nvidia_devices)
            sources.append(result.get("source") or "nvidia-smi")

    if platform.system() == "Windows":
        # The registry outlives hardware, so records only relabel live WMI adapters (as in setup.ps1).
        _live_unset = object()
        _live = _live_unset
        for _vendor, _vendor_id in (
            ("amd", _AMD_PCI_VENDOR_ID),
            ("intel", _INTEL_PCI_VENDOR_ID),
        ):
            try:
                records = _windows_amd_adapter_records_by_luid(_vendor_id, distinguish_failure = True)
            except Exception as e:
                logger.debug("Windows %s adapter inventory probe failed: %s", _vendor, e)
                records = None
            if records is None:
                # A key that could not be read is not "no adapters".
                unanswered.add(_vendor)
                continue
            if not records:
                continue
            if _live is _live_unset:
                _live = _windows_live_adapter_names()
            if _live is None:
                unanswered.add(_vendor)
                continue
            # Consume each match, or one live adapter is claimed by two records.
            _unclaimed = list(_live)
            _corroborated = []
            for luid in sorted(records):
                _match = _claim_live_adapter(records[luid].get("name"), _unclaimed)
                if _match is not None:
                    _unclaimed.pop(_match)
                    _corroborated.append(luid)
            for ordinal, luid in enumerate(_corroborated):
                record = records[luid]
                dedicated = record.get("dedicated_memory_bytes")
                devices.append(
                    {
                        "vendor": _vendor,
                        "index": ordinal,
                        "name": record.get("name"),
                        "memory_total_gb": (round(dedicated / 1024**3, 2) if dedicated else None),
                        **({"gfx": record["gfx"]} if record.get("gfx") else {}),
                        "source": "directx-registry",
                    }
                )
            if _corroborated and "directx-registry" not in sources:
                sources.append("directx-registry")

    # sysfs, since the ROCm userspace install is what is in question (#8473).
    if platform.system() == "Linux":
        try:
            sysfs_devices = _linux_drm_sysfs_records(distinguish_failure = True)
        except Exception as e:
            logger.debug("Linux DRM sysfs inventory probe failed: %s", e)
            sysfs_devices = None
        if sysfs_devices is None:
            sysfs_devices = []
            unanswered.update(("amd", "intel"))
        if sysfs_devices:
            if any(device.get("vendor") == "amd" for device in sysfs_devices):
                # Record gfx so older AMD cards left on CPU torch don't read as broken; all get all, as orderings may differ.
                _gfx = _linux_amd_gfx_candidates() or _linux_kfd_gfx1153_candidates()
                for device in sysfs_devices:
                    if device.get("vendor") != "amd":
                        continue
                    if _gfx:
                        device["gfx_candidates"] = _gfx
                    elif re.search(
                        _LINUX_KRACKAN2_NAME_RE, device.get("name") or "", re.IGNORECASE
                    ):
                        device["gfx_candidates"] = ["gfx1153"]
            devices.extend(sysfs_devices)
            sources.append("sysfs-drm")

    _unanswered = sorted(unanswered - {device.get("vendor") for device in devices})
    return {
        "available": bool(devices),
        "devices": devices,
        "sources": sources,
        "unknown": bool(_unanswered),
        # The cache carries previous devices forward only for vendors named here.
        "unanswered": _unanswered,
    }


def _linux_kfd_gfx1153_candidates() -> list[str]:
    try:
        from utils.hardware.amd import amd_kfd_gpu_gfx_targets
        targets = amd_kfd_gpu_gfx_targets() or []
    except Exception as e:
        logger.debug("KFD gfx target probe failed: %s", e)
        return []
    found = sorted({gfx for gfx in targets if gfx})
    if "gfx1153" not in found:
        return []
    # Installers prefer a readable HSA_OVERRIDE_GFX_VERSION to KFD; mirrors install_python_stack.
    _hsa = (os.environ.get("HSA_OVERRIDE_GFX_VERSION") or "").strip()
    if not (os.environ.get("UNSLOTH_ROCM_GFX_ARCH") or "").strip() and re.fullmatch(
        r"[0-9]+\.[0-9]+\.[0-9]+", _hsa
    ):
        _maj, _min, _step = (int(p) for p in _hsa.split("."))
        if (
            _maj > 0
            and _min <= 9
            and _step <= 15
            and f"gfx{_maj}{_min}{_step:x}" not in _LINUX_UNCOVERED_AMD_GFX
        ):
            return []
    return found


# Cached because rocminfo starts HSA.
_GFX_CANDIDATE_ENV = (
    "ROCR_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
    "HSA_OVERRIDE_GFX_VERSION",
)
_gfx_candidates_cache: Optional[tuple[tuple, list[str], float]] = None
_GFX_EMPTY_TTL_S = 300.0
# In the key so a probe begun before a forced detection is never reused.
_gfx_detect_epoch = 0


def _gfx_candidates_key() -> Optional[tuple]:
    try:
        import shutil

        from . import gpu_query

        if not gpu_query.enabled():
            return None
        static_gen = gpu_query._static_gen
        binaries = (shutil.which("rocminfo"), shutil.which("amd-smi"))
    except Exception:
        return None
    topology = _linux_amd_pci_topology()
    if topology is None:
        # An unreadable walk cannot see a swapped card, so do not cache.
        return None
    return (
        subprocess.run,
        static_gen,
        binaries,
        tuple(os.environ.get(name) for name in _GFX_CANDIDATE_ENV),
        tuple(
            sorted(
                (k, v) for k, v in os.environ.items() if k.startswith("HSA_OVERRIDE_GFX_VERSION_")
            )
        ),
        topology,
        _gfx_detect_epoch,
    )


def _linux_amd_pci_topology(root: str = "/sys/class/drm") -> "tuple | None":
    """() means no DRM class, None means unreadable."""
    try:
        entries = os.listdir(root)
    except FileNotFoundError:
        return ()
    except OSError:
        return None
    found = []
    for entry in entries:
        if not re.fullmatch(r"card\d+", entry):
            continue
        device = os.path.join(root, entry, "device")
        try:
            with open(os.path.join(device, "vendor"), encoding = "utf-8") as fh:
                if fh.read().strip().lower() != "0x1002":
                    continue
            with open(os.path.join(device, "device"), encoding = "utf-8") as fh:
                device_id = fh.read().strip().lower()
        except FileNotFoundError:
            continue
        except OSError:
            return None
        found.append((os.path.basename(os.path.realpath(device)), device_id))
    return tuple(sorted(found))


def _linux_amd_gfx_candidates() -> list[str]:
    global _gfx_candidates_cache
    key = _gfx_candidates_key()
    cached = _gfx_candidates_cache
    if (
        key is not None
        and cached is not None
        and cached[0] == key
        and (cached[1] or time.monotonic() - cached[2] < _GFX_EMPTY_TTL_S)
    ):
        return list(cached[1])
    found, settled = _probe_linux_amd_gfx_candidates()
    if key is not None and settled:
        _gfx_candidates_cache = (key, list(found), time.monotonic())
    return found


def _probe_linux_amd_gfx_candidates() -> tuple[list[str], bool]:
    import shutil

    settled = True
    for command, pattern in (
        (["rocminfo"], r"\bgfx[0-9a-f]+\b"),
        (["amd-smi", "static", "--asic"], r"\bgfx[0-9a-f]+\b"),
    ):
        try:
            result = subprocess.run(
                command,
                capture_output = True,
                text = True,
                encoding = "utf-8",
                errors = "replace",
                timeout = 10,
                check = False,
            )
        except FileNotFoundError:
            # ENOENT also comes from an existing executable that cannot start.
            if shutil.which(command[0]) is not None:
                settled = False
            continue
        except (OSError, subprocess.TimeoutExpired) as e:
            logger.debug("%s could not report a gfx target: %s", command[0], e)
            settled = False
            continue
        found = {match.group(0).lower() for match in re.finditer(pattern, result.stdout or "")}
        if found:
            return sorted(found), settled and result.returncode == 0
        if result.returncode != 0:
            settled = False
    return [], settled


def _hidden_console_kwargs() -> Dict[str, Any]:
    """Lazy: test_e2e_no_torch_sandbox.py runs this module without utils.subprocess_compat."""
    try:
        from utils.subprocess_compat import windows_hidden_subprocess_kwargs
    except Exception:
        return {}
    return windows_hidden_subprocess_kwargs()


def _windows_live_adapter_names() -> Optional[list[str]]:
    """None means the scan failed, not "no adapters"."""
    if platform.system() != "Windows":
        return None
    try:
        ps = (
            # Not SilentlyContinue, which exits 0 with empty output on damaged WMI.
            "$ErrorActionPreference='Stop';"
            "(Get-CimInstance Win32_VideoController"
            ' | Select-Object -ExpandProperty Name) -join "`n"'
        )
        r = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 10,
            **_hidden_console_kwargs(),
        )
    except (OSError, subprocess.SubprocessError) as e:
        logger.debug("Live Windows adapter scan failed: %s", e)
        return None
    if r.returncode != 0:
        return None
    return [line.strip() for line in (r.stdout or "").splitlines() if line.strip()]


def _claim_live_adapter(name: Optional[str], live_names: list[str]) -> Optional[int]:
    candidate = (name or "").strip().lower()
    if not candidate:
        return None
    # Exact first, or a stale "RX 7900 XT" record claims a live "RX 7900 XTX".
    for index, live in enumerate(live_names):
        if live.strip().lower() == candidate:
            return index
    for index, live in enumerate(live_names):
        if _adapter_name_is_live(name, [live]):
            return index
    return None


def _adapter_name_is_live(name: Optional[str], live_names: list[str]) -> bool:
    candidate = (name or "").strip().lower()
    if not candidate:
        return False
    return any(
        candidate in live.lower() or live.lower() in candidate
        for live in live_names
        if live.strip()
    )


# XPU-capable Intel ids (pciids.h); an allowlist since discrete DG1 is unsupported.
_INTEL_XPU_PCI_ID_RANGES = ((0x5690, 0x56C2), (0xE200, 0xE2FF))
# Arc iGPU and Data Center GPU Max exact ids; a range would include Cedar Trail.
_INTEL_XPU_PCI_IDS = frozenset((
    0x7D55, 0x7D51, 0x64A0, 0xB080, 0xB081, 0xB082, 0xB083,  # Core Ultra Arc iGPUs
    0xB084, 0xB085, 0xB086, 0xB087,  # PTL Arc Pro (Mesa iris_pci_ids.h)
    0x0BD0, 0x0BD4, 0x0BD5, 0x0BD6, 0x0BD7, 0x0BD8, 0x0BD9, 0x0BDA, 0x0BDB, 0x0B69, 0x0B6E,  # PVC
))  # fmt: skip
# The Arc iGPUs' device memory is host RAM. Keep literal: installer tests parse _INTEL_XPU_PCI_IDS.
_INTEL_XPU_IGPU_PCI_IDS = frozenset((0x7D55, 0x7D51, 0x64A0, *range(0xB080, 0xB088)))


def _is_intel_xpu_pci_id(device_id: int) -> bool:
    return device_id in _INTEL_XPU_PCI_IDS or any(
        lo <= device_id <= hi for lo, hi in _INTEL_XPU_PCI_ID_RANGES
    )


def _intel_pci_device_is_xpu_class(device_dir: str) -> Optional[bool]:
    try:
        with open(os.path.join(device_dir, "device"), encoding = "utf-8") as fh:
            device_id = int(fh.read().strip(), 16)
    except (OSError, ValueError):
        return None
    return _is_intel_xpu_pci_id(device_id)


def _linux_drm_sysfs_records(*, distinguish_failure: bool = False) -> "list[Dict[str, Any]] | None":
    """VRAM is in bytes; Intel publishes no equivalent. cardN only, to avoid double counts."""
    root = "/sys/class/drm"
    unreadable = False
    try:
        entries = sorted(os.listdir(root))
    except FileNotFoundError:
        return []
    except OSError:
        return None if distinguish_failure else []
    records: list[Dict[str, Any]] = []
    for entry in entries:
        if not re.fullmatch(r"card\d+", entry):
            continue
        device = os.path.join(root, entry, "device")
        try:
            with open(os.path.join(device, "vendor"), encoding = "utf-8") as fh:
                vendor = fh.read().strip().lower()
        except FileNotFoundError:
            continue
        except OSError:
            unreadable = True
            continue
        vendors = {"0x1002": "amd", "0x8086": "intel"}
        if vendor not in vendors:
            continue
        total_gb = None
        try:
            with open(os.path.join(device, "mem_info_vram_total"), encoding = "utf-8") as fh:
                total_bytes = int(fh.read().strip())
            total_gb = round(total_bytes / 1024**3, 2) if total_bytes > 0 else None
        except (OSError, ValueError):
            pass
        record = {
            "vendor": vendors[vendor],
            "index": len(records),
            "name": None,
            "memory_total_gb": total_gb,
            "source": "sysfs-drm",
        }
        if vendors[vendor] == "intel":
            record["xpu_class"] = _intel_pci_device_is_xpu_class(device)
        records.append(record)
    if unreadable and distinguish_failure:
        # A card that could not be read makes the walk partial.
        return None
    return records


_UNKNOWN_PHYSICAL_GPU_INVENTORY: Dict[str, Any] = {
    "available": False,
    "devices": [],
    "sources": [],
    "unknown": True,
    "unanswered": [],
}


def _carry_unanswered_vendors_forward(
    inventory: Dict[str, Any], previous: Optional[Dict[str, Any]]
) -> Dict[str, Any]:
    """Only unanswered vendors carry forward, so removed cards can disappear."""
    stale_vendors = set(inventory.get("unanswered") or ())
    if not stale_vendors or not previous:
        return inventory
    carried = [
        device
        for device in (previous.get("devices") or [])
        if device.get("vendor") in stale_vendors
    ]
    if not carried:
        return inventory
    merged = dict(inventory)
    merged["devices"] = list(inventory.get("devices") or []) + carried
    merged["available"] = True
    merged["sources"] = list(inventory.get("sources") or []) + [
        source
        for source in (previous.get("sources") or [])
        if source not in (inventory.get("sources") or [])
    ]
    return merged


def _run_physical_gpu_inventory_probe() -> Dict[str, Any]:
    global _physical_gpu_inventory_cache, _physical_gpu_inventory_generation
    previous = _physical_gpu_inventory_cache
    try:
        inventory = _probe_physical_gpu_inventory()
    except Exception as e:
        logger.debug("Physical GPU inventory probe failed: %s", e)
        inventory = dict(_UNKNOWN_PHYSICAL_GPU_INVENTORY)
        inventory["unanswered"] = ["amd", "intel", "nvidia"]
    inventory = _carry_unanswered_vendors_forward(
        inventory, previous[1] if previous is not None else None
    )
    if previous is not None and previous[1].get("devices") != inventory.get("devices"):
        _physical_gpu_inventory_generation += 1
    _physical_gpu_inventory_cache = (time.monotonic(), inventory)
    return inventory


def physical_gpu_inventory_generation() -> int:
    from . import gpu_query
    return _physical_gpu_inventory_generation + gpu_query.static_generation()


def get_physical_gpu_inventory(*, block: bool = True) -> Dict[str, Any]:
    """Request paths need block=False: a hung nvidia-smi would stall the event loop."""
    now = time.monotonic()
    cached_entry = _physical_gpu_inventory_cache
    if cached_entry is not None and now - cached_entry[0] < _PHYSICAL_GPU_INVENTORY_TTL_SECONDS:
        return cached_entry[1]
    if not block:
        _schedule_physical_gpu_inventory_refresh()
        return (
            cached_entry[1] if cached_entry is not None else dict(_UNKNOWN_PHYSICAL_GPU_INVENTORY)
        )
    with _physical_gpu_inventory_lock:
        cached_entry = _physical_gpu_inventory_cache
        if (
            cached_entry is not None
            and time.monotonic() - cached_entry[0] < _PHYSICAL_GPU_INVENTORY_TTL_SECONDS
        ):
            return cached_entry[1]
        return _run_physical_gpu_inventory_probe()


def _schedule_single_flight_refresh(
    flag: str, refresh_lock, work_lock, run, thread_name: str, what: str
) -> None:
    """flag names a module global so tests can reset it."""
    with refresh_lock:
        if globals()[flag]:
            return
        globals()[flag] = True

    def _refresh() -> None:
        try:
            with work_lock:
                run()
        except Exception as e:
            logger.debug("Background %s refresh failed: %s", what, e)
        finally:
            with refresh_lock:
                globals()[flag] = False

    try:
        threading.Thread(target = _refresh, name = thread_name, daemon = True).start()
    except Exception as e:
        logger.debug("Could not start the %s refresh thread: %s", what, e)
        with refresh_lock:
            globals()[flag] = False


def _schedule_physical_gpu_inventory_refresh() -> None:
    _schedule_single_flight_refresh(
        "_physical_gpu_inventory_refreshing",
        _physical_gpu_inventory_refresh_lock,
        _physical_gpu_inventory_lock,
        _run_physical_gpu_inventory_probe,
        "gpu-inventory-refresh",
        "inventory",
    )


def _reported_torch_label(published: Optional[str] = None) -> Optional[str]:
    """Never retry a failed torch import just to read its version."""
    if TORCH_IMPORT_ERROR is not None:
        return published or _installed_torch_label_on_disk() or None
    return _torch_version_label() or _installed_torch_label_on_disk() or None


def _torch_version_label() -> Optional[str]:
    try:
        torch = torch_facts()
        return str(torch.__version__)
    except Exception:
        return None


_VISIBILITY_MASK_VENDORS: Dict[str, frozenset] = {
    # HIP honours CUDA_VISIBLE_DEVICES too.
    "CUDA_VISIBLE_DEVICES": frozenset({"nvidia", "amd"}),
    "HIP_VISIBLE_DEVICES": frozenset({"amd"}),
    "ROCR_VISIBLE_DEVICES": frozenset({"amd"}),
    "ZE_AFFINITY_MASK": frozenset({"intel"}),
}


def _ze_affinity_mask() -> Optional[str]:
    """Level Zero treats unset, empty and "default" as all devices visible."""
    value = os.environ.get("ZE_AFFINITY_MASK")
    return None if value in (None, "", "default") else value


def _mask_is_emptied(var: str) -> bool:
    """An empty ZE_AFFINITY_MASK hides nothing."""
    value = _ze_affinity_mask() if var == "ZE_AFFINITY_MASK" else os.environ.get(var)
    return value is not None and value.strip() in ("", "-1")


def _masks_hide_every_accelerator(*, block_inventory: bool = False) -> bool:
    """Masks covering only some cards do not count, or a CPU-only wheel goes unreported."""
    masked = _vendors_masked_off(block_inventory = block_inventory)
    if not masked:
        return False
    try:
        inventory = get_physical_gpu_inventory(block = block_inventory)
    except Exception:
        inventory = dict(_UNKNOWN_PHYSICAL_GPU_INVENTORY)
    devices = inventory.get("devices") or []
    if devices:
        return all(device.get("vendor") in masked for device in devices)
    # A cold non-blocking read is empty and reads as all hidden, so caching callers pass block_inventory=True.
    return True


def _emptied_cuda_mask_hides_amd_on_a_mixed_host() -> bool:
    """Blocks on the inventory. Only a log line, not a mismatch: the mask is deliberate on AMD-only hosts."""
    if not _mask_is_emptied("CUDA_VISIBLE_DEVICES") or "HIP_VISIBLE_DEVICES" in os.environ:
        return False
    if not _torch_reports_a_hip_runtime():
        return False
    try:
        devices = get_physical_gpu_inventory().get("devices") or []
    except Exception:
        return False
    return {"nvidia", "amd"} <= {device.get("vendor") for device in devices}


def _vendors_masked_off(*, block_inventory: bool = False) -> set:
    relevant = _relevant_visibility_masks(block_inventory = block_inventory)
    masked: set = set()
    for var in relevant:
        if _mask_is_emptied(var):
            masked |= _VISIBILITY_MASK_VENDORS.get(var, frozenset())
    # HIP uses only the first one set, as amd._first_visible_amd_gpu_id does.
    amd_mask = next(
        (
            var
            for var in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
            if var in relevant and os.environ.get(var) is not None
        ),
        None,
    )
    if amd_mask is not None and _mask_is_emptied(amd_mask):
        masked.add("amd")
    else:
        masked.discard("amd")
    return masked


def _relevant_visibility_masks(*, block_inventory: bool = False) -> tuple[str, ...]:
    """A mask that cannot take effect here must not silence the mismatch."""
    masks = ["CUDA_VISIBLE_DEVICES"]
    hip_masks = ["HIP_VISIBLE_DEVICES"]
    if sys.platform != "win32":
        hip_masks.append("ROCR_VISIBLE_DEVICES")
    try:
        # block=False: /api/health and /api/liveness reach this.
        devices = get_physical_gpu_inventory(block = block_inventory).get("devices") or []
    except Exception:
        devices = []
    if not devices or any(d.get("vendor") == "amd" for d in devices):
        masks.extend(hip_masks)
    if not devices or any(d.get("vendor") == "intel" for d in devices):
        masks.append("ZE_AFFINITY_MASK")
    return tuple(masks)


def _torch_index_leaf(url: str) -> str:
    """Strip query and fragment (token pins); mirrors the installer's _torch_index_leaf."""
    value = str(url).strip().lower()
    if not value:
        return ""
    path = re.fullmatch(r"([^?#]*)([?#].*)?", value)
    path = path.group(1) if path else value
    return path.rstrip("/").rsplit("/", 1)[-1]


def _stated_torch_index_source() -> str:
    """install.sh ignores UNSLOTH_TORCH_INDEX_FAMILY when the URL is set."""
    url = (os.environ.get("UNSLOTH_TORCH_INDEX_URL") or "").strip()
    if url:
        return url
    return (os.environ.get("UNSLOTH_TORCH_INDEX_FAMILY") or "").strip()


def _installed_without_torch() -> bool:
    try:
        from utils.mlx_repair import _installed_without_torch as recorded
        return recorded()
    except Exception:
        return False


def _a_gpu_build_would_train_here() -> bool:
    """Blocking. An unknown inventory counts, so a GPU host is not reported no_gpu."""
    try:
        inventory = get_physical_gpu_inventory()
        if _devices_that_can_establish_a_mismatch(inventory.get("devices") or []):
            return True
        return bool(inventory.get("unknown"))
    except Exception as e:
        logger.debug("GPU inventory for the no_torch verdict failed: %s", e)
        return True


def _mlx_distribution_installed() -> bool:
    try:
        pkg_version("mlx")
    except PackageNotFoundError:
        return False
    except Exception:
        return True
    return True


def _recorded_install_flavor() -> "tuple[str, bool]":
    try:
        path = os.path.join(sys.prefix, "unsloth_install_manifest.json")
        with open(path, encoding = "utf-8") as fh:
            manifest = json.load(fh)
        recorded = manifest.get("expected_torch_tag")
        pinned = manifest.get("expected_torch_tag_pinned")
    except (OSError, ValueError, AttributeError):
        return "", False
    if not isinstance(recorded, str):
        return "", False
    # A hand-edited "false" string must not read as a pin.
    return recorded.strip().lower(), pinned is True


def _expected_cpu_flavor_was_chosen() -> bool:
    if _torch_index_leaf(_stated_torch_index_source()) == "cpu":
        return True
    # setup.ps1 also records an automatic cpu on GPU-less hosts, so unpinned cpu is no choice.
    recorded, pinned = _recorded_install_flavor()
    if recorded == "cpu" and not pinned:
        # Pre-CUDA-13 Jetsons resolve to cpu unless a GPU index is stated.
        if _stated_torch_index_source():
            return False
        from utils.tegra import tegra_before_cuda13
        return tegra_before_cuda13()
    return recorded == "cpu" and pinned


def classify_torch_build(*, block_inventory: bool = False) -> Optional[str]:
    if _masks_hide_every_accelerator(block_inventory = block_inventory):
        return None
    if _expected_cpu_flavor_was_chosen():
        return None
    torch = unloaded_torch()
    if torch is None and not _has_torch():
        return _classification_from_disk_label()
    try:
        if torch is None:
            import torch

        # Check XPU too, or a recovered Intel host stays torch_cuda_unavailable.
        for _available in (
            getattr(getattr(torch, "cuda", None), "is_available", None),
            getattr(getattr(torch, "xpu", None), "is_available", None),
        ):
            try:
                if callable(_available) and _available():
                    return None
            except Exception:
                continue
        version = str(getattr(torch, "__version__", ""))
        local = version.partition("+")[2].strip().lower()
        cuda_tag = getattr(getattr(torch, "version", None), "cuda", None)
        hip_tag = getattr(getattr(torch, "version", None), "hip", None)
        # An untagged wheel that sets torch.version.xpu is a GPU build whose runtime is down.
        xpu_tag = getattr(getattr(torch, "version", None), "xpu", None)
        if local == "cpu" or local.startswith("cpu."):
            return "torch_cpu_build"
        if not local and cuda_tag is None and hip_tag is None and xpu_tag is None:
            # An untagged wheel with no GPU runtime is CPU-only; conda CUDA builds set version.cuda.
            return "torch_cpu_build"
        return "torch_cuda_unavailable"
    except Exception as e:
        # torch is installed but will not import, so classify from disk.
        logger.debug("torch build classification fell back to the on-disk label: %s", e)
        return _classification_from_disk_label()


def _classification_from_disk_label() -> Optional[str]:
    """An absent torch is not a mismatch."""
    label = _installed_torch_label_on_disk()
    markers = _installed_torch_markers_on_disk()
    if not label and not any(markers.values()):
        return None
    if "+cu" in label or "+rocm" in label or "+xpu" in label:
        return "torch_cuda_unavailable"
    if any(markers.values()):
        return "torch_cuda_unavailable"
    return "torch_cpu_build"


# setup.ps1 autodetects only Intel Arc and Data Center GPU names as XPU.
_XPU_ADAPTER_NAME_RE = re.compile(r"intel.*(arc|data center gpu)", re.IGNORECASE)


def _devices_that_can_establish_a_mismatch(devices: list[Dict[str, Any]]) -> list[Dict[str, Any]]:
    """Intel: XPU expected, Arc/Data Center GPU name, or ID where Linux publishes no name."""
    xpu_expected = _expected_xpu_flavor_was_chosen() or _torch_reports_an_xpu_runtime()
    # Masks apply per vendor: a masked Arc must not hide an unmasked NVIDIA card.
    masked_off = _vendors_masked_off()
    # An expected or installed ROCm torch counts every AMD card, whatever its arch.
    rocm_expected = _expected_rocm_flavor_was_chosen() or _torch_reports_a_hip_runtime()
    keep: list[Dict[str, Any]] = []
    for device in devices:
        if device.get("vendor") in masked_off:
            continue
        if device.get("vendor") == "amd":
            if rocm_expected or _amd_device_can_establish_a_mismatch(device):
                keep.append(device)
            continue
        if device.get("vendor") != "intel":
            keep.append(device)
            continue
        # xpu_class (PCI device ID) stands in for the name rule on nameless Linux records.
        if (
            xpu_expected
            or _XPU_ADAPTER_NAME_RE.search(str(device.get("name") or ""))
            or device.get("xpu_class") is True
        ):
            keep.append(device)
    return keep


# Mirrors install.sh's gfx list plus gfx906; others stay on CPU torch, bar Windows-only ones.
_ROCM_SUPPORTED_GFX = frozenset(
    {
        "gfx906",
        "gfx908",
        "gfx90a",
        "gfx1030",
        "gfx1031",
        "gfx1032",
        "gfx1033",
        "gfx1034",
        "gfx1035",
        "gfx1036",
        "gfx1100",
        "gfx1101",
        "gfx1102",
        "gfx1103",
        "gfx1150",
        "gfx1151",
        "gfx1152",
        "gfx1200",
        "gfx1201",
    }
)


def _linux_kfd_reports_an_amd_gpu() -> bool:
    """NVIDIA's open driver also registers KFD nodes (vendor_id 4318), so confirm AMD."""
    if platform.system() != "Linux":
        return False
    nodes = "/sys/class/kfd/kfd/topology/nodes"
    try:
        entries = os.listdir(nodes)
    except OSError:
        return False
    for entry in entries:
        try:
            with open(os.path.join(nodes, entry, "gpu_id"), encoding = "utf-8") as fh:
                gpu_id = fh.read().strip()
        except (OSError, UnicodeDecodeError):
            continue
        if not gpu_id or gpu_id == "0":
            continue
        try:
            with open(os.path.join(nodes, entry, "properties"), encoding = "utf-8") as fh:
                properties = fh.read()
        except (OSError, UnicodeDecodeError):
            continue
        if re.search(r"\bvendor_id\s+4098\b", properties):
            return True
    return False


def _is_pip_rocm_family_leaf(leaf: str) -> bool:
    """A suffixed rocm leaf is a custom pin, as in install_python_stack."""
    return bool(re.fullmatch(r"rocm\d+(?:\.\d+)?", leaf)) or bool(re.match(r"gfx\d", leaf))


def _expected_rocm_flavor_was_chosen() -> bool:
    if _is_pip_rocm_family_leaf(_torch_index_leaf(_stated_torch_index_source())):
        return True
    return _recorded_install_flavor()[0].startswith("rocm")


def _torch_reports_a_hip_runtime() -> bool:
    if TORCH_IMPORT_ERROR is not None:
        return "+rocm" in _installed_torch_label_on_disk() or bool(
            _installed_torch_markers_on_disk()["hip"]
        )
    try:
        torch = torch_facts()
        if "+rocm" in str(getattr(torch, "__version__", "")).lower():
            return True
        return getattr(getattr(torch, "version", None), "hip", None) is not None
    except Exception:
        return False


def _torch_reports_another_vendors_runtime() -> bool:
    """Reads torch.version, not the label; a stale ROCm flavor cannot speak for the wheel."""
    if TORCH_IMPORT_ERROR is not None:
        # A ROCm build records hip and may record cuda besides.
        if _torch_reports_a_hip_runtime():
            return False
        _markers = _installed_torch_markers_on_disk()
        return bool(_markers["cuda"]) or bool(_markers["xpu"])
    try:
        _version = getattr(torch_facts(), "version", None)
        # A ROCm build can set cuda too, so read hip first.
        if getattr(_version, "hip", None) is not None:
            return False
        return bool(getattr(_version, "cuda", None)) or bool(getattr(_version, "xpu", None))
    except Exception:
        return False


# Mirrors setup.ps1 and install_python_stack name tables; order matters, most specific first.
_GPU_NAME_GFX_TABLE: "list[tuple[str, str]]" = [
    (r"9070|9080|R9700|R9600D", "gfx1201"),
    (r"9060|RX 9050", "gfx1200"),
    (r"8065S|8060S|8050S|8040S|Strix Halo|Ryzen AI Max|AI Max", "gfx1151"),
    (r"890M|880M|Strix Point|HX 37[05]|AI 9 HX|AI 9 36[05]|Z2 Extreme", "gfx1150"),
    (r"820M|Krackan ?(?:Point ?)?2|AI 5 (?:PRO )?330", "gfx1153"),
    (r"860M|840M|Krackan|AI 7 35[05]|AI 5 34[05]|AI 7 PRO 35", "gfx1152"),
    (r"RX 7900|PRO W7900|PRO W7800", "gfx1100"),
    (r"RX 7800|RX 7700(?!S)|PRO W7700|PRO V710", "gfx1101"),
    (
        r"RX 7600|RX 7700S|RX 7650|PRO W7600|PRO W7500|RX 7400|RX 7300|PRO W7400|Steam Machine",
        "gfx1102",
    ),
    (r"780M|760M|740M|Phoenix|Hawk Point|Z1 Extreme", "gfx1103"),
    (r"RX 6750 GRE 10|RX 6800S|RX 6700S|RX 6650|RX 6600|PRO W6600|PRO W6650", "gfx1032"),
    (r"RX 6850|RX 6800M|RX 6750|RX 6700", "gfx1031"),
    (r"RX 6950|RX 6900|RX 6800|PRO W6800|PRO W6900|PRO V620", "gfx1030"),
    (r"6550S|RX 6550|RX 6500|RX 6450|RX 6400|RX 6300|PRO W6400|PRO W6500|PRO W6300", "gfx1034"),
    (r"Radeon Pro V520|Radeon Pro 5600M", "gfx1011"),
    (r"RX 5700|RX 5600|Radeon Pro 5600 XT|Radeon Pro 5700|Radeon Pro W5700", "gfx1010"),
    (r"RX 5500|RX 5300|Radeon Pro W5500|Radeon Pro W5300", "gfx1012"),
]


# Only the Windows multi-arch route ships these (#11755, #11815).
_ROCM_SUPPORTED_GFX_WINDOWS_ONLY = frozenset({"gfx1010", "gfx1011", "gfx1012", "gfx1153"})

# Mirrors install_python_stack._LINUX_UNCOVERED_AMD_GFX.
_LINUX_UNCOVERED_AMD_GFX = _ROCM_SUPPORTED_GFX_WINDOWS_ONLY | {"gfx803", "gfx90c"}

# gfx1153 names overlap the gfx1152 row; Linux installers match them first and keep CPU torch.
_LINUX_KRACKAN2_NAME_RE = r"820M|Krackan ?(?:Point ?)?2|AI 5 (?:PRO )?330"


def _rocm_supported_gfx_here() -> "frozenset[str]":
    if platform.system() == "Windows":
        return _ROCM_SUPPORTED_GFX | _ROCM_SUPPORTED_GFX_WINDOWS_ONLY
    return _ROCM_SUPPORTED_GFX


def _rocm_supported_gfx_from_gpu_name(name: str) -> Optional[str]:
    if not name:
        return None
    _supported = _rocm_supported_gfx_here()
    for pattern, arch in _GPU_NAME_GFX_TABLE:
        if re.search(pattern, name, re.IGNORECASE) and arch in _supported:
            return arch
    return None


def _amd_device_can_establish_a_mismatch(device: Dict[str, Any]) -> bool:
    candidates = [
        str(gfx).lower()
        for gfx in (
            device.get("gfx_candidates") or ([device.get("gfx")] if device.get("gfx") else [])
        )
        if gfx
    ]
    if not candidates:
        # The Windows registry may give no arch, so use the marketing name as setup.ps1 does.
        _named = _rocm_supported_gfx_from_gpu_name(device.get("name") or "")
        if _named:
            return True
        return _linux_kfd_reports_an_amd_gpu()
    return any(gfx in _rocm_supported_gfx_here() for gfx in candidates)


def _expected_xpu_flavor_was_chosen() -> bool:
    if _torch_index_leaf(_stated_torch_index_source()) == "xpu":
        return True
    return _recorded_install_flavor()[0] == "xpu"


def _torch_reports_an_xpu_runtime() -> bool:
    if TORCH_IMPORT_ERROR is not None:
        # Importing again costs a full torch/__init__ against the partial module tree.
        return "+xpu" in _installed_torch_label_on_disk() or bool(
            _installed_torch_markers_on_disk()["xpu"]
        )
    try:
        torch = torch_facts()
        if "+xpu" in str(getattr(torch, "__version__", "")).lower():
            return True
        return getattr(getattr(torch, "version", None), "xpu", None) is not None
    except Exception:
        return False


def _installed_torch_label_on_disk() -> str:
    try:
        spec = importlib.util.find_spec("torch")
    except Exception:
        return ""
    locations = list(getattr(spec, "submodule_search_locations", None) or []) if spec else []
    for location in locations:
        try:
            with open(os.path.join(location, "version.py"), encoding = "utf-8") as fh:
                for line in fh:
                    if line.startswith("__version__"):
                        return line.partition("=")[2].strip().strip("\"'").lower()
        except OSError:
            continue
    return ""


def _installed_torch_markers_on_disk() -> Dict[str, Optional[str]]:
    """Untagged conda/source GPU builds record their runtime only here; parsed, never executed."""
    markers: Dict[str, Optional[str]] = {"cuda": None, "hip": None, "xpu": None}
    try:
        spec = importlib.util.find_spec("torch")
    except Exception:
        return markers
    locations = list(getattr(spec, "submodule_search_locations", None) or []) if spec else []
    for location in locations:
        try:
            with open(os.path.join(location, "version.py"), encoding = "utf-8") as fh:
                source = fh.read()
        except OSError:
            continue
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.Assign):
                names = [n.id for n in node.targets if isinstance(n, ast.Name)]
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                names = [node.target.id]
            else:
                continue
            value = getattr(node, "value", None)
            if not isinstance(value, ast.Constant) or not isinstance(value.value, str):
                continue
            for name in names:
                if name in markers:
                    markers[name] = value.value
        return markers
    return markers


def _run_torch_build_snapshot() -> Dict[str, Any]:
    global _torch_build_snapshot_cache
    snapshot = {
        # Never a request path, so masks can compare against a measured inventory.
        "reason": classify_torch_build(block_inventory = True),
        "usable": _torch_reports_a_usable_accelerator(),
        "unknown": False,
    }
    _torch_build_snapshot_cache = (time.monotonic(), snapshot)
    return snapshot


def torch_build_snapshot(*, block: bool = True) -> Dict[str, Any]:
    """Request paths must pass block=False: a wedged driver can hang the torch probes."""
    now = time.monotonic()
    cached_entry = _torch_build_snapshot_cache
    if cached_entry is not None and now - cached_entry[0] < _TORCH_BUILD_SNAPSHOT_TTL_SECONDS:
        return cached_entry[1]
    if not block:
        _schedule_torch_build_snapshot_refresh()
        return cached_entry[1] if cached_entry is not None else dict(_UNKNOWN_TORCH_BUILD_SNAPSHOT)
    with _torch_build_snapshot_lock:
        cached_entry = _torch_build_snapshot_cache
        if (
            cached_entry is not None
            and time.monotonic() - cached_entry[0] < _TORCH_BUILD_SNAPSHOT_TTL_SECONDS
        ):
            return cached_entry[1]
        return _run_torch_build_snapshot()


def _schedule_torch_build_snapshot_refresh() -> None:
    _schedule_single_flight_refresh(
        "_torch_build_snapshot_refreshing",
        _torch_build_snapshot_refresh_lock,
        _torch_build_snapshot_lock,
        _run_torch_build_snapshot,
        "torch-build-refresh",
        "torch build",
    )


def _seed_torch_build_snapshot(reason: Optional[str]) -> None:
    """Seeded so request paths do not retry the failed torch import."""
    global _torch_build_snapshot_cache
    _torch_build_snapshot_cache = (
        time.monotonic(),
        {"reason": reason, "usable": False, "unknown": False},
    )


def invalidate_torch_build_snapshot() -> None:
    global _torch_build_snapshot_cache
    _torch_build_snapshot_cache = None


def _mismatch_verdict_for_this_host(
    reason: Optional[str] = None,
) -> tuple[Optional[str], Optional[str]]:
    """Blocking: only detection calls this, off the request path."""
    if reason is None:
        reason = torch_build_snapshot()["reason"]
    if reason is None:
        return None, None
    establishing = _devices_that_can_establish_a_mismatch(
        get_physical_gpu_inventory().get("devices") or []
    )
    if not establishing:
        return None, None
    _remember_the_vendors_behind_the_mismatch(establishing)
    detail = _reported_torch_label()
    _record_chat_only_hint(reason, detail)
    remedy = _TORCH_IMPORT_BLOCK_HINT or "Repair the installation to restore GPU support."
    logger.warning(
        "GPUs are present on this host but PyTorch cannot use them (%s%s); "
        "Train/Export disabled (chat-only). %s",
        reason,
        f", installed {detail}" if detail else "",
        remedy,
    )
    return reason, detail


def _torch_gpu_mismatch_report() -> Dict[str, Any]:
    """physical_devices stays outside `devices`, which model fit and the picker treat as usable."""
    # block=False: request path, and torch probes can hang on a wedged driver.
    reason = torch_build_snapshot(block = False)["reason"]
    if reason is None:
        return {}
    # block=False: GET /api/system holds _system_gpu_cache_lock for the whole call.
    inventory = get_physical_gpu_inventory(block = False)
    physical = _devices_that_can_establish_a_mismatch(inventory.get("devices") or [])
    if not physical:
        return {}
    torch_version = _reported_torch_label(CHAT_ONLY_DETAIL)
    # Repair installation cannot add an account to the render group (#14067).
    try:
        node_hint, wheel_targets_amd = _amd_permission_hint_for_mismatch(
            torch_version, {str(d.get("vendor", "")).lower() for d in physical}
        )
    except Exception as exc:
        logger.debug("AMD device node hint failed: %s", exc)
        node_hint, wheel_targets_amd = None, False
    blocked_hint = _TORCH_IMPORT_BLOCK_HINT
    return {
        "physical_devices": physical,
        "mismatch": {
            "reason": reason,
            "torch_version": torch_version,
            "physical_count": len(physical),
            "sources": inventory.get("sources") or [],
            "permission_hint": blocked_hint or node_hint,
            "permission_hint_only": bool(blocked_hint)
            or bool(node_hint and reason == "torch_cuda_unavailable" and wheel_targets_amd),
        },
    }


def verdict_pending_mlx_repair(chat_only: bool, reason: Optional[str]) -> bool:
    """True while the MLX self-heal may still overturn this chat-only verdict."""
    if not chat_only or reason != "mlx_unavailable":
        return False
    if not is_apple_silicon():
        return False
    try:
        from utils.mlx_repair import mlx_repair_in_flight
        return mlx_repair_in_flight()
    except Exception as exc:
        # If the self-heal cannot be queried, settle, or Train and Video spin all session.
        logger.debug("MLX repair progress check failed, treating the verdict as final: %s", exc)
        return False


def mlx_serves_chat_only() -> bool:
    """On a --no-torch Mac, unsloth_zoo's MLX trainer and export cannot run; they import torch."""
    return DEVICE == DeviceType.MLX and bool(CHAT_ONLY) and CHAT_ONLY_REASON == "no_torch"


def chat_only_mac_install() -> bool:
    return is_apple_silicon() and _installed_without_torch()


def verdict_blames_the_mlx_stack() -> bool:
    """Unlocked on purpose: _DETECT_LOCK spans whole detection passes, imports included."""
    return bool(CHAT_ONLY) and CHAT_ONLY_REASON == "mlx_unavailable"


def settle_the_no_torch_verdict(epoch: int) -> bool:
    """`epoch` must predate the measurement, so a probe retired by shutdown publishes nothing."""
    global CHAT_ONLY_REASON, CHAT_ONLY_DETAIL, _NO_TORCH_SETTLED_EPOCH
    with _DETECT_LOCK:
        if epoch != current_detection_epoch():
            return False
        if not CHAT_ONLY or CHAT_ONLY_REASON != "mlx_unavailable":
            return False
        _NO_TORCH_SETTLED_EPOCH = epoch
        CHAT_ONLY_REASON, CHAT_ONLY_DETAIL = "no_torch", None
        return True


def overturn_the_mlx_verdict(epoch: Optional[int] = None) -> bool:
    """`epoch` must predate the measurement."""
    with _DETECT_LOCK:
        if not CHAT_ONLY or CHAT_ONLY_REASON != "mlx_unavailable":
            return False
        with owning_detection_epoch(epoch):
            detect_hardware()
        return DEVICE is not None and DETECTION_COMPLETE.is_set() and not CHAT_ONLY


def _cuda_device_names() -> list:
    from utils.hardware import nvidia

    info = nvidia.cuda_device_info_or_torch()
    if not info:
        raise RuntimeError("the CUDA driver did not list the devices")
    return [device[3] if device is not None else None for device in info]


def _cuda_device0_name() -> str:
    name = _cuda_device_names()[0]
    if name is None:
        raise RuntimeError("CUDA device 0 did not answer the driver query")
    return name


def _print_cuda_device_list(is_rocm: bool) -> None:
    """Indices are CUDA ordinals, matching `nvidia-smi -L` when no mask is set."""
    try:
        torch = torch_facts()
        count = torch.cuda.device_count()
        if count <= 1:
            return
        if is_rocm:
            header = f"ROCm devices ({count}):"
        else:
            order = os.environ.get("CUDA_DEVICE_ORDER", "default")
            header = f"CUDA devices ({count}, CUDA_DEVICE_ORDER={order}):"
        lines = [header]
        names = None
        if not is_rocm:
            try:
                names = _cuda_device_names()
            except Exception as e:
                logger.debug("CUDA device name probe failed: %s", e)
                names = []
        for i in range(count):
            try:
                if names is not None:
                    name = names[i] if i < len(names) and names[i] is not None else "<unavailable>"
                else:
                    name = torch.cuda.get_device_properties(i).name
            except Exception as e:
                logger.debug("CUDA device %d property probe failed: %s", i, e)
                name = "<unavailable>"
            lines.append(f"  [{i}] {name}")
        print("\n".join(lines))
    except Exception:
        return


def detect_hardware() -> DeviceType:
    """XPU precedes CUDA only with a ZE mask, an XPU device, and CUDA unusable or UNSLOTH_FORCE_XPU=1."""
    global DEVICE, CHAT_ONLY, CHAT_ONLY_REASON, CHAT_ONLY_DETAIL, IS_ROCM, DETECTION_GENERATION
    global _CPU_TRAINING_REASON
    with _DETECT_LOCK:
        # A forced pass mutates globals midway, so a set event would publish a half-made verdict.
        was_complete = DETECTION_COMPLETE.is_set()
        # Snapshot the whole verdict: a mid-pass raise would leave it half-written.
        published = (
            DEVICE,
            CHAT_ONLY,
            CHAT_ONLY_REASON,
            CHAT_ONLY_DETAIL,
            IS_ROCM,
            _CPU_TRAINING_REASON,
        )
        # A late MLX self-heal must not adopt the post-shutdown epoch.
        epoch = getattr(_OWNING_EPOCH, "value", None)
        if epoch is None:
            epoch = current_detection_epoch()
        elif current_detection_epoch() != epoch:
            # Retired: continuing would erase the running lifespan's settled verdict.
            return DEVICE
        DETECTION_COMPLETE.clear()
        try:
            device = _detect_hardware_locked()
        except BaseException:
            if current_detection_epoch() != epoch:
                # Shutdown ran mid-pass, so do not restore the verdict it cleared.
                _discard_detection_locked()
                raise
            DEVICE, CHAT_ONLY, CHAT_ONLY_REASON, CHAT_ONLY_DETAIL, IS_ROCM, _CPU_TRAINING_REASON = (
                published
            )
            # Re-set the event: background detection declines once DEVICE is set.
            if was_complete:
                DETECTION_COMPLETE.set()
            raise
        if current_detection_epoch() != epoch:
            _discard_detection_locked()
            return device
        DETECTION_GENERATION += 1
        DETECTION_COMPLETE.set()
        global _REDETECTION_REQUESTED
        _REDETECTION_REQUESTED = False
        return device


def ensure_hardware_detected(epoch: Optional[int] = None) -> DeviceType:
    """Never raises; failure records CPU chat-only. A spawner passes its `epoch`, as shutdown may retire it."""
    global DEVICE, CHAT_ONLY, CHAT_ONLY_REASON, CHAT_ONLY_DETAIL, DETECTION_GENERATION
    global _REDETECTION_REQUESTED, _TORCH_FILES_MAY_ANSWER
    with _DETECT_LOCK:
        if epoch is None:
            # A nested read inside an owning scope belongs to that pass's epoch.
            epoch = getattr(_OWNING_EPOCH, "value", None)
        if epoch is None:
            epoch = current_detection_epoch()
        elif DEVICE is None and current_detection_epoch() != epoch:
            return DEVICE
        produced_here = DEVICE is None or (_VERDICT_FROM_TORCH_FILES and _torch_answers())
        if produced_here:
            # DEVICE and CHAT_ONLY are assigned before probes that can still fall back.
            DETECTION_COMPLETE.clear()
            _TORCH_FILES_MAY_ANSWER = True
            try:
                _detect_hardware_locked()
            except BaseException as exc:  # noqa: BLE001 - degrade, never 500 the health check
                logger.error("Hardware detection failed; falling back to CPU: %r", exc)
                DEVICE = DeviceType.CPU
                CHAT_ONLY = True
                CHAT_ONLY_REASON = "detection_failed"
                CHAT_ONLY_DETAIL = None
            finally:
                _TORCH_FILES_MAY_ANSWER = False
            # Bump only on a real pass: the orchestrator rebuilds curated defaults when this moves.
            DETECTION_GENERATION += 1
        if produced_here and current_detection_epoch() != epoch:
            # Discard only this call's result; a found DEVICE is the new lifespan's verdict.
            _discard_detection_locked()
            return DEVICE
        # Set only here: a non-None DEVICE may be just a candidate.
        DETECTION_COMPLETE.set()
        if produced_here:
            _REDETECTION_REQUESTED = False
        return DEVICE


def _xpu_device_name_or_placeholder(torch) -> str:
    """A failing name probe must not demote a found XPU to CPU."""
    try:
        return torch.xpu.get_device_name(0)
    except Exception as e:
        logger.debug("XPU device 0 name probe failed: %s", e)
        return "<unavailable>"


# RDNA 3/3.5/4 only; gfx1250 is Instinct, so avoid a broad gfx12 prefix.
_MIOPEN_SEARCH_CUTOFF_ARCH_PREFIXES = ("gfx110", "gfx115", "gfx120")


def _configure_rocm_miopen(torch) -> None:
    if "MIOPEN_SEARCH_CUTOFF" in os.environ:
        return
    try:
        count = torch.cuda.device_count()
        # MIOpen's cutoff is process-wide, so every visible GPU must qualify.
        if not count or not all(
            _props_gfx_arch(torch.cuda.get_device_properties(i)).startswith(
                _MIOPEN_SEARCH_CUTOFF_ARCH_PREFIXES
            )
            for i in range(count)
        ):
            return
    except Exception as exc:
        logger.debug("MIOpen search cutoff device probe failed: %s", exc)
        return
    os.environ.setdefault("MIOPEN_SEARCH_CUTOFF", "1")
    logger.info("ROCm RDNA: enabled MIOpen search cutoff (MIOPEN_SEARCH_CUTOFF=1)")


def _detect_hardware_locked() -> DeviceType:
    """Call only with _DETECT_LOCK held."""
    global DEVICE, CHAT_ONLY, CHAT_ONLY_REASON, CHAT_ONLY_DETAIL, IS_ROCM
    global _MLX_BLOCKERS_MEASURED, CHAT_ONLY_MISMATCH_VENDORS, _CPU_TRAINING_REASON
    global _gfx_candidates_cache, _gfx_detect_epoch, _VERDICT_FROM_TORCH_FILES
    CHAT_ONLY = True
    # Bumping the epoch stops an older ROCm probe from publishing.
    _gfx_detect_epoch += 1
    _gfx_candidates_cache = None
    try:
        from . import amd as _amd
        _amd.invalidate_hip_id_map()
    except Exception:
        pass
    CHAT_ONLY_REASON = None
    CHAT_ONLY_DETAIL = None
    CHAT_ONLY_MISMATCH_VENDORS = frozenset()
    _CPU_TRAINING_REASON = None
    _MLX_BLOCKERS_MEASURED = None
    IS_ROCM = False

    # Probe torch once per pass: a failed probe is expensive and a second can disagree.
    torch = unloaded_torch() if _TORCH_FILES_MAY_ANSWER else None
    _VERDICT_FROM_TORCH_FILES = torch is not None
    torch_ok = _VERDICT_FROM_TORCH_FILES or _has_torch()

    if torch_ok:
        if torch is None:
            import torch

        # A bare ZE mask can leak from other Intel tools, so it is not enough to prefer XPU.
        ze_mask = _ze_affinity_mask()
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        cuda_hidden = cvd is not None and cvd.strip() in ("", "-1")
        force_xpu = os.environ.get("UNSLOTH_FORCE_XPU") == "1"
        # Run cuInit off the GIL first: torch's probe holds it for the whole driver init.
        try:
            from utils.cuda_driver_prime import prime_cuda_driver
            if not _VERDICT_FROM_TORCH_FILES:
                prime_cuda_driver(torch)
        except Exception:  # noqa: BLE001 - never fatal (also loaded standalone, without the package)
            pass
        try:
            cuda_unavailable = not torch.cuda.is_available()
        except Exception:
            cuda_unavailable = True

        prefer_xpu = force_xpu or (bool(ze_mask) and (cuda_hidden or cuda_unavailable))
        if prefer_xpu:
            try:
                xpu_ok = hasattr(torch, "xpu") and torch.xpu.is_available()
            except Exception:
                xpu_ok = False
            if xpu_ok:
                # unsloth picks CUDA before XPU, so hide CUDA or workers silently train on it.
                if force_xpu and not cuda_hidden and not cuda_unavailable:
                    from utils.hidden_cuda import hidden_cuda
                    os.environ["CUDA_VISIBLE_DEVICES"] = hidden_cuda()
                DEVICE = DeviceType.XPU
                CHAT_ONLY = False
                CHAT_ONLY_REASON = None
                device_name = _xpu_device_name_or_placeholder(torch)
                if force_xpu and not ze_mask:
                    reason = "UNSLOTH_FORCE_XPU=1"
                elif force_xpu:
                    reason = "UNSLOTH_FORCE_XPU=1 + ZE_AFFINITY_MASK"
                else:
                    reason = "ZE_AFFINITY_MASK hint honoured"
                print(f"Hardware detected: XPU -- {device_name} ({reason})")
                return DEVICE

        # reuse guarded result because another is_available() exception would skip XPU fallback
        if not cuda_unavailable:
            DEVICE = DeviceType.CUDA
            CHAT_ONLY = False
            # AMD SDK wheels omit torch.version.hip; DEVICE stays CUDA on ROCm.
            _hip_ver = getattr(torch.version, "hip", None)
            _is_rocm = _hip_ver is not None or "rocm" in torch.__version__.lower()
            try:
                # get_device_properties would initialise CUDA in the server on NVIDIA.
                device_name = (
                    torch.cuda.get_device_properties(0).name if _is_rocm else _cuda_device0_name()
                )
            except Exception as e:
                # failed CUDA init can make later PyTorch calls segfault, so log the cause
                from utils.allocator_conf import ALLOCATOR_CONF_ENV_VARS

                allocator_conf = {
                    name: os.environ[name] for name in ALLOCATOR_CONF_ENV_VARS if name in os.environ
                }
                logger.error(
                    "CUDA device 0 property probe failed: %r (allocator config: %s)",
                    e,
                    allocator_conf or "unset",
                )
                device_name = "<unavailable>"

            if _is_rocm:
                IS_ROCM = True
                _configure_rocm_miopen(torch)
                _hip_label = _hip_ver or torch.__version__
                print(f"Hardware detected: ROCm (HIP {_hip_label}) -- {device_name}")
            else:
                print(f"Hardware detected: CUDA -- {device_name}")
            _print_cuda_device_list(IS_ROCM)
            return DEVICE

    if torch_ok:
        try:
            xpu_ok = hasattr(torch, "xpu") and torch.xpu.is_available()
        except Exception as e:
            logger.debug("XPU availability probe failed: %s", e)
            xpu_ok = False
        if xpu_ok:
            DEVICE = DeviceType.XPU
            CHAT_ONLY = False
            device_name = _xpu_device_name_or_placeholder(torch)
            print(f"Hardware detected: XPU — {device_name}")
            return DEVICE

    # Require the full MLX stack to match utils.mlx_repair, which repairs partial ones.
    if is_apple_silicon() and _has_usable_mlx_stack():
        DEVICE = DeviceType.MLX
        # platform.processor() returns "i386" on universal2/Rosetta builds even on native arm64.
        chip = platform.machine() or "arm64"
        print(f"Hardware detected: MLX — Apple Silicon ({chip})")
        if _installed_without_torch():
            CHAT_ONLY_REASON = "no_torch"
            logger.info(
                "Apple Silicon installed --no-torch (Chat only); MLX serves chat, Train/Export "
                "are off by request. Reinstall without --no-torch to enable them."
            )
            return DEVICE
        CHAT_ONLY = False
        return DEVICE

    DEVICE = DeviceType.CPU
    if (
        is_apple_silicon()
        and _installed_without_torch()
        and (
            _NO_TORCH_SETTLED_EPOCH == current_detection_epoch()
            or (not _mlx_distribution_installed() and _no_torch_mac_without_mlx_wheels())
        )
    ):
        # A Mac that can install MLX stays mlx_unavailable until the self-heal ran.
        CHAT_ONLY_REASON = "no_torch"
        _MLX_BLOCKERS_MEASURED = None
        logger.info(
            "Apple Silicon installed --no-torch (GGUF-only); Train/Export are off by "
            "request. Reinstall without --no-torch to enable them."
        )
    elif is_apple_silicon():
        # An Apple Silicon CPU fallback means the MLX stack is missing, too old or broken.
        CHAT_ONLY_REASON = "mlx_unavailable"
        CHAT_ONLY_DETAIL = _mlx_stack_detail()
        logger.warning(
            "Apple Silicon detected but the MLX stack is incomplete or too old; "
            "Train/Export disabled (chat-only)%s Run `unsloth studio update` to "
            "restore MLX training.",
            f" ({CHAT_ONLY_DETAIL})." if CHAT_ONLY_DETAIL else ".",
        )
    elif TORCH_IMPORT_ERROR is not None:
        # A broken torch means the host was never measured, so "no_gpu" would lie.
        CHAT_ONLY_REASON = "detection_failed"
        # Classify from disk since import failed; CPU-only choices and masked GPUs are not broken.
        _disk_reason = None
        if not (
            _masks_hide_every_accelerator(block_inventory = True) or _expected_cpu_flavor_was_chosen()
        ):
            _disk_reason = _classification_from_disk_label()
        _seed_torch_build_snapshot(_disk_reason)
        _build_reason, _build_detail = _mismatch_verdict_for_this_host(_disk_reason)
        if _build_reason is not None:
            CHAT_ONLY_REASON, CHAT_ONLY_DETAIL = _build_reason, _build_detail
    elif platform.system() == "Darwin" and _running_under_rosetta():
        # MLX needs a native arm64 Python; "Intel Mac" would be wrong.
        CHAT_ONLY_REASON = "rosetta"
    elif platform.system() == "Darwin":
        CHAT_ONLY_REASON = "intel_mac"
    else:
        # No accelerator in torch is not "no GPU" (e.g. a CPU wheel over cu124, #8473); ask the OS.
        CHAT_ONLY_REASON = "no_gpu"
        if torch_ok:
            # Only "no_gpu" trains on CPU; a GPU torch cannot use still gets its repair message.
            _CPU_TRAINING_REASON = "no_gpu"
            _build_reason, _build_detail = _mismatch_verdict_for_this_host()
            if _build_reason is not None:
                CHAT_ONLY_REASON, CHAT_ONLY_DETAIL = _build_reason, _build_detail
            elif _emptied_cuda_mask_hides_amd_on_a_mixed_host():
                logger.warning(
                    "CUDA_VISIBLE_DEVICES=%r hides the AMD GPU from ROCm torch as well as the "
                    "NVIDIA one: HIP reads it when HIP_VISIBLE_DEVICES is unset. Unset "
                    "CUDA_VISIBLE_DEVICES (or set HIP_VISIBLE_DEVICES=0) before launching. "
                    "To get ROCm torch on an NVIDIA + AMD host without the mask, install "
                    "with UNSLOTH_FORCE_ROCM_TORCH=1.",
                    os.environ.get("CUDA_VISIBLE_DEVICES"),
                )
        elif _installed_without_torch():
            CHAT_ONLY_REASON = "no_torch"
            _CPU_TRAINING_REASON = None if _a_gpu_build_would_train_here() else "no_torch"
            _record_chat_only_hint("no_torch", None)
    print("Hardware detected: CPU training backend (no PyTorch/MLX GPU backend available)")
    return DEVICE


def get_device() -> DeviceType:
    return ensure_hardware_detected()


def torch_was_asked() -> bool:
    return DETECTION_COMPLETE.is_set() and not _VERDICT_FROM_TORCH_FILES


def _torch_confirms_in_a_helper() -> bool:
    global _HELPER_CONFIRMED_GENERATION
    with _HELPER_LOCK:
        generation = DETECTION_GENERATION
        if _HELPER_CONFIRMED_GENERATION != generation:
            facts = unloaded_torch()
            if facts is None or not torch_agrees_in_a_helper(facts):
                return False
            _HELPER_CONFIRMED_GENERATION = generation
        return True


def confirm_torch(load: bool = False) -> None:
    ensure_hardware_detected()
    if _VERDICT_FROM_TORCH_FILES and (load or not _torch_confirms_in_a_helper()):
        _has_torch()
        ensure_hardware_detected()


def confirming_torch() -> bool:
    """Read before the verdict: once a started confirm has finished, the verdict read next is torch's own."""
    return _confirm_thread is not None and _confirm_thread.is_alive()


def confirm_torch_in_background(load: bool = False) -> None:
    global _confirm_thread, _confirm_thread_loads
    if torch_was_asked() or (confirming_torch() and (_confirm_thread_loads or not load)):
        return
    if not load and DEVICE is not None and _HELPER_CONFIRMED_GENERATION == DETECTION_GENERATION:
        return
    _confirm_thread_loads = load
    _confirm_thread = threading.Thread(
        target = confirm_torch, args = (load,), name = "confirm-torch", daemon = True
    )
    _confirm_thread.start()


def _torch_reports_a_usable_accelerator() -> bool:
    try:
        torch = torch_facts()
        for probe in (
            getattr(getattr(torch, "cuda", None), "is_available", None),
            getattr(getattr(torch, "xpu", None), "is_available", None),
        ):
            try:
                if callable(probe) and probe():
                    return True
            except Exception:
                continue
    except Exception:
        return False
    return False


def _request_hardware_redetection() -> None:
    """Request at most one redetection per recovery; never raises. Don't recompute DEVICE on a request thread."""
    global _REDETECTION_REQUESTED
    if _REDETECTION_REQUESTED:
        return
    try:
        _REDETECTION_REQUESTED = True
        # invalidate_detection alone leaves DEVICE set; discard under the lock too, or nothing re-runs.
        invalidate_detection()
        invalidate_torch_build_snapshot()
        with _DETECT_LOCK:
            _discard_detection_locked()
        start_background_detection()
        logger.info(
            "An accelerator became usable after startup; discarded the cached hardware "
            "verdict and started a fresh detection pass."
        )
    except Exception as e:
        _REDETECTION_REQUESTED = False
        logger.debug("Could not request hardware re-detection: %s", e)


def _remember_the_vendors_behind_the_mismatch(devices: list[Dict[str, Any]]) -> None:
    global CHAT_ONLY_MISMATCH_VENDORS
    CHAT_ONLY_MISMATCH_VENDORS = frozenset(
        device.get("vendor") for device in devices if device.get("vendor")
    )


def _uncertainty_could_hide_the_frozen_mismatch(inventory: Dict[str, Any]) -> bool:
    if not CHAT_ONLY_MISMATCH_VENDORS:
        return True
    unanswered = set(inventory.get("unanswered") or ())
    if not unanswered:
        return True
    return bool(unanswered & CHAT_ONLY_MISMATCH_VENDORS)


def trains_on_cpu(reason: Optional[str]) -> bool:
    return reason is not None and reason == _CPU_TRAINING_REASON


def use_cpu_backend_without_a_gpu(*, keep_allow_cpu: bool = False) -> None:
    """For a worker process, after detection and before `import unsloth`."""
    if trains_on_cpu(CHAT_ONLY_REASON):
        # Wins over the inherited UNSLOTH_DISABLE_CPU_FALLBACK=1 and zoo's own CPU refusals.
        os.environ["UNSLOTH_FORCE_CPU"] = "1"
        # The Docker image exports it without a GPU; unsloth then ignores FORCE_CPU and expects CUDA.
        if not keep_allow_cpu:
            os.environ.pop("UNSLOTH_ALLOW_CPU", None)


def a_gpu_is_broken_or_hidden(studio_device: Optional[str]) -> bool:
    """A card Studio itself uses and this worker cannot, one behind an empty mask, or a silent NVIDIA driver."""
    if studio_device not in (None, DeviceType.CPU.value):
        return True
    inventory = get_physical_gpu_inventory()
    hidden = _vendors_masked_off(block_inventory = True)
    if any(device.get("vendor") in hidden for device in inventory.get("devices") or ()):
        return True
    from . import nvidia

    return (
        "nvidia" in (inventory.get("unanswered") or ())
        and not nvidia.linux_has_no_nvidia_pci_device()
    )


def current_chat_only_verdict() -> tuple[Optional[str], Optional[str]]:
    reason, detail = CHAT_ONLY_REASON, CHAT_ONLY_DETAIL
    frozen_but_measurable = reason == "detection_failed" and TORCH_IMPORT_ERROR is not None
    if reason not in ("no_gpu", "torch_cpu_build", "torch_cuda_unavailable"):
        if not frozen_but_measurable:
            return reason, detail
    try:
        snapshot = torch_build_snapshot(block = False)
        if snapshot["unknown"]:
            return reason, detail
        build_reason = snapshot["reason"]
        if build_reason is None and snapshot["usable"]:
            _request_hardware_redetection()
            return reason, detail
        # block=False: health routes reach here, and nvidia-smi can hang for 10 seconds.
        inventory = get_physical_gpu_inventory(block = False)
        establishing = (
            _devices_that_can_establish_a_mismatch(inventory.get("devices") or [])
            if build_reason is not None
            else []
        )
        if establishing:
            # Re-record: the mismatch can move between vendors within one process.
            _remember_the_vendors_behind_the_mismatch(establishing)
            return build_reason, _reported_torch_label(detail)
        if inventory.get("unknown") and _uncertainty_could_hide_the_frozen_mismatch(inventory):
            return reason, detail
    except Exception as e:
        logger.debug("chat-only verdict refresh failed: %s", e)
        return reason, detail
    # A torch that will not import never measured the GPU, so don't report "no_gpu" for it.
    return (reason, detail) if frozen_but_measurable else ("no_gpu", None)


_WHEEL_LABEL_OTHER_VENDOR_RE = re.compile(r"\+[a-z]*(?:cu\d|xpu)")


def _intel_xpu_pin_hint(vendors: "set[str]") -> str:
    if vendors != {"intel"} or platform.system() != "Linux":
        return ""
    blocker = _intel_xpu_auto_route_blocker()
    if not blocker:
        return ""
    return (
        f"The Unsloth installer keeps the CPU build while {blocker} is set: unset it and use "
        "Repair installation in Settings in the desktop app, or re-run the installer with "
        "UNSLOTH_TORCH_INDEX_FAMILY=xpu set."
    )


def _intel_xpu_auto_route_blocker() -> str:
    if os.environ.get("UNSLOTH_DISABLE_XPU_AUTO", "0") == "1":
        return "UNSLOTH_DISABLE_XPU_AUTO"
    if os.environ.get("UNSLOTH_ROCM_GFX_ARCH"):
        return "UNSLOTH_ROCM_GFX_ARCH"
    # Level Zero reads an empty or "default" mask as unset.
    if os.environ.get("ZE_AFFINITY_MASK", "default") not in ("", "default"):
        return "ZE_AFFINITY_MASK"
    names = ("ONEAPI_DEVICE_SELECTOR", "SYCL_DEVICE_FILTER", "SYCL_DEVICE_ALLOWLIST")
    return next((name for name in names if name in os.environ), "")


def _amd_permission_hint_for_mismatch(
    detail: Optional[str], vendors: "Optional[set[str]]" = None
) -> tuple[Optional[str], bool]:
    # A closed AMD node is no torch mismatch (#10466); hybrid hosts record AMD too, so that is no proof.
    if vendors is None:
        vendors = {str(vendor).lower() for vendor in CHAT_ONLY_MISMATCH_VENDORS}
    _label = (detail or "").lower()
    # Intent is the last resort: it outlives the wheel installed over it.
    wheel_targets_amd = (
        "rocm" in _label
        or "hip" in _label
        or _torch_reports_a_hip_runtime()
        or (
            not _WHEEL_LABEL_OTHER_VENDOR_RE.search(_label)
            # An untagged CUDA build names no vendor, so stale intent must not speak for it.
            and not _torch_reports_another_vendors_runtime()
            and _expected_rocm_flavor_was_chosen()
        )
    )
    amd_is_the_target = vendors == {"amd"} or wheel_targets_amd
    node_hint = None
    if "amd" in vendors and amd_is_the_target:
        try:
            from utils.hardware.amd import (
                amd_closed_nodes_block_the_runtime,
                amd_node_permission_hint,
            )
            if amd_closed_nodes_block_the_runtime():
                node_hint = amd_node_permission_hint()
        except Exception:
            node_hint = None
    return node_hint, wheel_targets_amd


# Keep in sync with install_python_stack.py's _MLX_MIN_PYTHON / _MLX_MIN_MACOS_MAJOR.
_MLX_MIN_PYTHON = (3, 10)
_MLX_MIN_MACOS_MAJOR = 14


def _mlx_wheel_blocker() -> Optional[str]:
    """Mirrors install_python_stack._mlx_pins_are_installable; an unreadable macOS reads as too old."""
    try:
        major = int(platform.mac_ver()[0].split(".", 1)[0])
    except (ValueError, IndexError):
        major = 0
    if major < _MLX_MIN_MACOS_MAJOR:
        return f"macOS {_MLX_MIN_MACOS_MAJOR} or later"
    if sys.version_info < _MLX_MIN_PYTHON:
        return f"Python {_MLX_MIN_PYTHON[0]}.{_MLX_MIN_PYTHON[1]} or later"
    return None


def _no_torch_mac_without_mlx_wheels() -> Optional[str]:
    return _mlx_wheel_blocker() if is_apple_silicon() else None


def _no_torch_amd_node_hint() -> Optional[str]:
    devices = _devices_that_can_establish_a_mismatch(
        get_physical_gpu_inventory().get("devices") or []
    )
    vendors = {str(device.get("vendor")).lower() for device in devices}
    # Only NVIDIA routes the installer elsewhere; install.sh skips XPU when AMD is present.
    if "amd" not in vendors or "nvidia" in vendors:
        return None
    from utils.hardware.amd import amd_closed_nodes_block_the_runtime, amd_node_permission_hint

    return amd_node_permission_hint() if amd_closed_nodes_block_the_runtime() else None


def chat_only_permission_hint(reason: Optional[str], detail: Optional[str]) -> Optional[str]:
    if reason == "no_torch":
        blocker = _no_torch_mac_without_mlx_wheels()
        if blocker:
            return f"Training on this Mac needs MLX, which requires {blocker}."
    stored = _CHAT_ONLY_HINT
    return stored[1] if stored is not None and stored[0] == reason else None


def _record_chat_only_hint(reason: Optional[str], detail: Optional[str]) -> None:
    """Detection-time only: the probe stats nodes, which async /api/health must not."""
    global _CHAT_ONLY_HINT
    hint = None
    if reason == "no_torch":
        try:
            hint = _no_torch_amd_node_hint()
        except Exception as exc:
            logger.debug("AMD device node hint for no_torch failed: %s", exc)
    elif reason == "torch_cuda_unavailable":
        try:
            node_hint, wheel_targets_amd = _amd_permission_hint_for_mismatch(detail)
            hint = node_hint if wheel_targets_amd else None
        except Exception as exc:
            logger.debug("AMD device node hint failed: %s", exc)
    if reason in ("torch_cpu_build", "torch_cuda_unavailable"):
        hint = _TORCH_IMPORT_BLOCK_HINT or hint
    _CHAT_ONLY_HINT = (reason, hint)


def _gpu_present_but_unusable_message(
    feature: str, verdict: Optional[tuple[Optional[str], Optional[str]]] = None
) -> Optional[str]:
    # Pass verdict so one response reads it once; two reads can differ across a TTL boundary.
    reason, detail = verdict if verdict is not None else current_chat_only_verdict()
    if reason not in ("torch_cpu_build", "torch_cuda_unavailable"):
        return None
    blocked_hint = _TORCH_IMPORT_BLOCK_HINT
    if blocked_hint:
        return f"This host has a GPU, but {feature} cannot use it. {blocked_hint}"
    installed = f" (installed {detail})" if detail else ""
    node_hint, wheel_targets_amd = _amd_permission_hint_for_mismatch(detail)
    if node_hint and reason == "torch_cuda_unavailable" and wheel_targets_amd:
        return f"This host has a GPU, but {feature} cannot use it. {node_hint}"
    if reason == "torch_cpu_build":
        vendors = {str(vendor).lower() for vendor in CHAT_ONLY_MISMATCH_VENDORS}
        repair = _intel_xpu_pin_hint(vendors) or (
            "Reinstall the GPU build: use Repair installation in Settings in the desktop app, "
            "or re-run the Unsloth installer."
        )
        return (
            f"This host has a GPU, but the installed PyTorch is a CPU-only build{installed}, "
            f"so {feature} cannot use it. {repair}" + (f" {node_hint}" if node_hint else "")
        )
    return (
        f"This host has a GPU, but the installed PyTorch{installed} cannot initialise it, so "
        f"{feature} cannot use it. This is usually a driver or runtime mismatch; reinstalling "
        f"a matching PyTorch build fixes it. Use Repair installation in Settings in the "
        f"desktop app, or re-run the Unsloth installer." + (f" {node_hint}" if node_hint else "")
    )


def export_capability() -> dict:
    """Windows ROCm needs torchao loadable; a training run is not enough to export every format."""
    device = get_device()
    _windows_rocm = sys.platform == "win32" and IS_ROCM
    try:
        from core._torchao_stub import torchao_export_loadable
        torchao_export_supported = torchao_export_loadable()
    except Exception:
        torchao_export_supported = not _windows_rocm
    if device in (DeviceType.CUDA, DeviceType.XPU, DeviceType.MLX) and not mlx_serves_chat_only():
        return {
            "export_supported": True,
            "export_unsupported_reason": None,
            "export_unsupported_message": None,
            "torchao_export_supported": torchao_export_supported,
            "adapter_export_supported": True,
        }
    verdict = current_chat_only_verdict()
    adapter_export_supported = False
    if verdict[0] == "detection_failed":
        reason = "detection_failed"
        message = (
            "Hardware detection failed on this host, so export is disabled. The server log records "
            "the underlying error; restart Unsloth Studio to retry detection."
        )
    elif verdict[0] == "no_torch" and trains_on_cpu("no_torch"):
        reason = "no_accelerator"
        message = (
            "Export requires an NVIDIA, AMD, or Intel GPU, or Apple Silicon (MLX). No supported "
            "accelerator was found on this host."
        )
    elif verdict[0] == "no_torch":
        reason = "no_torch"
        blocker = _no_torch_mac_without_mlx_wheels()
        message = (
            f"Export on this Mac needs MLX, which requires {blocker}."
            if blocker
            else _torch_required_for("Export")
        )
    elif is_apple_silicon():
        reason = "mlx_unavailable"
        message = (
            "Export on Apple Silicon requires the MLX stack, which is unavailable or too old. Run "
            "`unsloth studio update` to restore MLX and enable export."
        )
    elif platform.system() == "Darwin" and _running_under_rosetta():
        reason = "rosetta"
        message = (
            "Unsloth is running under Rosetta (x86_64 Python), so export is disabled. Re-run the installer from a "
            "native arm64 terminal to enable export."
        )
    elif _gpu_present_but_unusable_message("export", verdict) is not None:
        # Before _has_torch(), which reads a broken wheel as absent and re-runs its slow import.
        reason = verdict[0]
        message = _gpu_present_but_unusable_message("export", verdict)
    elif unloaded_torch() is None and not _has_torch():
        reason = "pytorch_not_installed"
        message = (
            "PyTorch is not installed. Model export requires PyTorch with a supported accelerator "
            "(NVIDIA, AMD, or Intel GPU) or Apple Silicon (MLX). Install PyTorch to enable export."
        )
    elif trains_on_cpu(verdict[0]):
        reason = "no_accelerator"
        adapter_export_supported = True
        message = (
            "No GPU was found, so only LoRA adapters export on this host: LoRA Only, or GGUF with the LoRA "
            "adapter target for llama.cpp. Merged and full-model GGUF exports need an NVIDIA, AMD, or Intel GPU, "
            "or Apple Silicon (MLX)."
        )
    else:
        reason = "no_accelerator"
        message = (
            "Export requires an NVIDIA, AMD, or Intel GPU, or Apple Silicon (MLX). No supported "
            "accelerator was found on this host. (PyTorch is installed, but Unsloth cannot export "
            "on CPU only.)"
        )
    return {
        "export_supported": False,
        "export_unsupported_reason": reason,
        "export_unsupported_message": message,
        "torchao_export_supported": torchao_export_supported,
        "adapter_export_supported": adapter_export_supported,
    }


def _video_cpu_opt_in() -> bool:
    try:
        from utils.video_cpu_settings import video_cpu_enabled
        return bool(video_cpu_enabled())
    except Exception as exc:  # noqa: BLE001 -- the gate must answer even when the settings store cannot
        logger.debug("video_capability: CPU opt-in unreadable (%s); treating it as off", exc)
        return False


def _torch_required_for(feature: str) -> str:
    # Lazy: this module is also loaded on its own, without the backend's packages.
    from core.inference.torch_free import torch_required_for
    return torch_required_for(feature)


def video_capability() -> dict:
    cap = _video_capability_verdict()
    applicable = cap["video_unsupported_reason"] == "no_accelerator"
    if applicable and _video_cpu_opt_in():
        return {
            "video_supported": True,
            "video_unsupported_reason": None,
            "video_unsupported_message": None,
            "video_cpu_experimental": True,
            "video_cpu_opt_in_applicable": True,
            "video_native_only": False,
        }
    return {
        "video_native_only": False,
        **cap,
        "video_cpu_experimental": False,
        "video_cpu_opt_in_applicable": applicable,
    }


def _native_video_available() -> bool:
    try:
        from core.inference.video_sd_cpp import host_renders_video
        return bool(host_renders_video())
    except Exception as exc:  # noqa: BLE001 -- the gate must answer even when the engine probe cannot
        logger.debug("video_capability: native engine probe failed (%s)", exc)
        return False


def restyle_capability() -> dict:
    """Whether PyTorch is all Restyle lacks, or why Restyle would not run even with it. Not for polled paths."""
    from core.inference.torch_free import torch_absent

    if not torch_absent():
        # Said outright: the page reads a missing answer as an older server.
        return {"video_restyle_needs_pytorch": False, "video_restyle_refusal": None}
    refusal = None
    try:
        from core.inference.video_restyle_setup import gpu_plan, metal_working_set
        refusal = gpu_plan(working_set = metal_working_set(allow_import = False))["refusal"]
    except Exception as exc:  # noqa: BLE001 -- unknown is not a refusal
        logger.debug("restyle_capability: GPU check failed (%s)", exc)
    return {"video_restyle_needs_pytorch": refusal is None, "video_restyle_refusal": refusal}


def _video_capability_verdict() -> dict:
    if get_device() in (DeviceType.CUDA, DeviceType.XPU):
        return {
            "video_supported": True,
            "video_unsupported_reason": None,
            "video_unsupported_message": None,
        }
    verdict = current_chat_only_verdict()
    if verdict[0] == "detection_failed":
        reason = "detection_failed"
        message = (
            "Hardware detection failed on this host, so video generation is disabled. The server "
            "log records the underlying error; restart Unsloth Studio to retry detection."
        )
    elif is_apple_silicon() or get_device() == DeviceType.MLX:
        if _torch_mps_available():
            return {
                "video_supported": True,
                "video_unsupported_reason": None,
                "video_unsupported_message": None,
            }
        if TORCH_IMPORT_ERROR is not None:
            # A broken torch reads as absent below, which would tell the user to install what they have.
            reason = "detection_failed"
            message = (
                "PyTorch is installed but fails to import on this host, so the video pipelines "
                "cannot start. The server log records the error; reinstall PyTorch to fix it."
            )
        elif not _has_torch():
            reason = "pytorch_not_installed"
            message = (
                _torch_required_for("Video generation")
                if _installed_without_torch()
                else "PyTorch is not installed. Video generation on Apple Silicon requires PyTorch "
                "with Metal (MPS) support. Install PyTorch to enable video generation."
            )
        else:
            reason = "mps_unavailable"
            message = (
                "This PyTorch build exposes no Metal (MPS) device, so the video pipelines have "
                "nowhere to run. Reinstall PyTorch with MPS support to enable video generation."
            )
    elif platform.system() == "Darwin" and _running_under_rosetta():
        reason = "rosetta"
        message = (
            "Unsloth is running under Rosetta (x86_64 Python), which has no Metal (MPS) device for the "
            "video pipelines. Re-run the installer from a native arm64 terminal to enable video generation."
        )
    elif platform.system() == "Darwin":
        reason = "macos_unsupported"
        message = (
            "Video generation requires Apple Silicon. This Intel Mac has no Metal (MPS) device "
            "for the video pipelines to run on."
        )
    elif _gpu_present_but_unusable_message("video generation", verdict) is not None:
        reason = verdict[0]
        message = _gpu_present_but_unusable_message("video generation", verdict)
    elif unloaded_torch() is None and not _has_torch():
        # Keep this reason without torch: "no_accelerator" would let the CPU opt-in admit the host.
        reason = "pytorch_not_installed"
        if verdict[0] == "no_torch" and trains_on_cpu("no_torch"):
            message = (
                "Video generation requires an NVIDIA, AMD or Intel GPU. No supported accelerator "
                "was found on this host."
            )
        elif _installed_without_torch():
            message = _torch_required_for("Video generation")
        else:
            message = (
                "PyTorch is not installed. Video generation requires PyTorch with an NVIDIA, AMD or "
                "Intel GPU. Install PyTorch to enable video generation."
            )
    else:
        reason = "no_accelerator"
        message = (
            "Video generation requires an NVIDIA, AMD or Intel GPU. No supported accelerator was "
            "found on this host. (PyTorch is installed, but the video pipelines are not enabled on "
            "CPU only. The owner can allow experimental CPU video in Settings > General > "
            "Developer mode.)"
        )
    if reason == "pytorch_not_installed" and _native_video_available():
        return {
            "video_supported": True,
            "video_unsupported_reason": None,
            "video_unsupported_message": None,
            "video_native_only": True,
        }
    return {
        "video_supported": False,
        "video_unsupported_reason": reason,
        "video_unsupported_message": message,
    }


_COLLECT_LOCK = threading.RLock()
_COLLECT_WAIT_S = 5.0


def _collect_garbage() -> None:
    """gc.collect() is skipped while another thread collects; retry, bounded to avoid lock deadlock."""
    locked = _COLLECT_LOCK.acquire(timeout = _COLLECT_WAIT_S)
    try:
        for _ in range(400):
            before = gc.get_stats()[2]["collections"]
            gc.collect()
            if gc.get_stats()[2]["collections"] != before:
                return
            time.sleep(0.005)
    finally:
        if locked:
            _COLLECT_LOCK.release()


def clear_gpu_cache():
    from .lost_card import card_lost

    if card_lost():
        return
    _collect_garbage()

    device = get_device()

    if device == DeviceType.CUDA:
        if "torch" not in sys.modules:
            return
        import torch

        # Sync only if memory is reserved, as synchronize creates a permanent context. Unwrapped so faults propagate.
        if torch.cuda.is_available() and any(
            torch.cuda.memory_reserved(i) for i in range(torch.cuda.device_count())
        ):
            # A device sync must not land inside another backend's graph recording.
            sync = torch.cuda.synchronize
            try:
                from core.inference.diffusion_cuda_graph import synchronize_outside_capture as sync
            except Exception:  # noqa: BLE001 - no Studio diffusion backend here: a plain sync
                pass
            sync()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    elif device == DeviceType.XPU:
        try:
            import torch
            if hasattr(torch, "xpu"):
                if hasattr(torch.xpu, "synchronize"):
                    torch.xpu.synchronize()
                if hasattr(torch.xpu, "empty_cache"):
                    torch.xpu.empty_cache()
        except Exception as e:
            logger.debug("Failed to clear XPU cache: %s", e)
    elif device == DeviceType.MLX:
        _clear_mps_cache()
    elif is_apple_silicon():
        # Without MLX, Apple Silicon reports CPU but diffusion still uses MPS.
        _clear_mps_cache()


def _clear_mps_cache() -> None:
    try:
        import torch

        empty_cache = getattr(getattr(torch, "mps", None), "empty_cache", None)
        mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
        # Without a usable Metal device (macOS VM), empty_cache segfaults.
        if callable(empty_cache) and mps_backend is not None and mps_backend.is_available():
            empty_cache()
    except Exception as e:
        logger.debug("Failed to clear MPS cache: %s", e)


def _rocm_visibility_masks_are_stacked() -> bool:
    if sys.platform == "win32" or os.environ.get("ROCR_VISIBLE_DEVICES") is None:
        return False
    return (
        os.environ.get("HIP_VISIBLE_DEVICES") is not None
        or os.environ.get("CUDA_VISIBLE_DEVICES") is not None
    )


def _rocm_device_ordinal_active() -> bool:
    """ROCclr's GPU_DEVICE_ORDINAL renumbers HIP devices, on Windows too."""
    return bool(os.environ.get("GPU_DEVICE_ORDINAL", "").strip())


def _cuda_order_matches_smi() -> bool:
    """CUDA defaults to FASTEST_FIRST while nvidia-smi uses PCI order."""
    if IS_ROCM or os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID":
        return True
    # Count must come from `nvidia-smi -L`: torch counts only visible devices.
    count = get_physical_gpu_count()
    if _physical_gpu_count_from_smi and count <= 1:
        return True
    if not _physical_gpu_count_from_smi:
        logger.debug("Skipping SMI VRAM query: physical GPU count is not SMI-confirmed")
        return False
    logger.debug("Skipping SMI VRAM query: CUDA_DEVICE_ORDER is not PCI_BUS_ID")
    return False


def _mask_names_cuda_ordinals(parent_visible_spec: Dict[str, Any]) -> bool:
    """Under an explicit non-PCI CUDA_DEVICE_ORDER, masked numeric ids are CUDA ordinals, not nvidia-smi rows."""
    if IS_ROCM or not parent_visible_spec.get("numeric_ids"):
        return False
    if parent_visible_spec.get("raw") is None or "CUDA_DEVICE_ORDER" not in os.environ:
        return False
    return not _cuda_order_matches_smi()


_cuda_card_identities: Dict[int, tuple] = {}
_cuda_card_identities_gen: Optional[int] = None


def _cuda_cards_identical(gpu_ids: Optional[list[int]] = None) -> Optional[bool]:
    global _cuda_card_identities, _cuda_card_identities_gen
    if IS_ROCM:
        return None
    from . import gpu_query

    if gpu_ids is not None and _cuda_instance_ids_active():
        return None
    count = get_physical_gpu_count()
    wanted = list(range(count)) if gpu_ids is None else list(gpu_ids)
    if (
        _cuda_card_identities_gen != gpu_query._static_gen
        or not set(wanted) <= set(_cuda_card_identities)
        or len(_cuda_card_identities) < count
    ):
        gen = gpu_query._static_gen
        try:
            from . import nvidia
            identities = nvidia.get_card_identities()
        except Exception:
            return None
        if not identities:
            return None
        _cuda_card_identities, _cuda_card_identities_gen = identities, gen
    if gpu_ids is None:
        # All smi rows, not range(count): a torch-fallback count can miss cards.
        wanted = sorted(_cuda_card_identities)
    rows = [_cuda_card_identities.get(gpu_id) for gpu_id in wanted]
    if not rows or any(row is None for row in rows):
        return None
    if len(set(rows)) != 1:
        return False
    # A MIG card is seen through a slice whose size the physical row does not show.
    mig = _nvidia_mig_gpu_indices_or_none()
    if mig is None:
        return None
    return not (set(wanted) & mig)


def _nvidia_mig_gpu_indices_or_none() -> Optional[set[int]]:
    try:
        from . import nvidia

        instances = nvidia.get_mig_gpu_indices_or_none()
        if instances is None:
            return None
        mode = nvidia.get_mig_mode_gpu_indices_or_none()
        return None if mode is None else instances | mode
    except Exception:
        return None


def _cuda_instance_ids_active() -> bool:
    try:
        return _get_parent_visible_gpu_spec().get("index_kind") == "cuda_device"
    except Exception:
        return False


def _cuda_instance_free_total_mib(ordinal: int) -> tuple[Optional[int], Optional[int]]:
    try:
        from . import mig

        rows = mig.visible_devices(fresh = True)
        if rows is None or not 0 <= int(ordinal) < len(rows):
            return None, None
        row = rows[int(ordinal)]
        total = int(row.get("memory_total_mib") or 0)
        free = int(row.get("memory_free_mib") or 0)
        # A failed refresh keeps identities with zero memory: unknown, not a full card.
        if total <= 0:
            return None, None
        return min(max(free, 0), total), total
    except Exception:
        return None, None


_cuda_ordinal_rows_cache: Dict[tuple, tuple[Optional[list[int]], float]] = {}
_CUDA_ORDINAL_ROWS_RETRY_S = 300.0


def _smi_rows_for_cuda_ordinals(parent_ids: list[int]) -> Optional[Dict[str, Any]]:
    """nvidia-smi utilization for masked CUDA ordinals, joined by PCI bus id; None means the caller uses torch."""
    from . import gpu_query

    key = (
        os.environ.get("CUDA_VISIBLE_DEVICES"),
        os.environ.get("CUDA_DEVICE_ORDER"),
        gpu_query._static_gen,
    )
    hit = _cuda_ordinal_rows_cache.get(key)
    if hit is None or (hit[0] is None and time.monotonic() - hit[1] >= _CUDA_ORDINAL_ROWS_RETRY_S):
        try:
            from . import nvidia
            rows = nvidia.get_cuda_ordinal_smi_rows()
        except Exception:
            rows = None
        # Failures are cached briefly: each attempt spawns a child with a 15 s timeout.
        _cuda_ordinal_rows_cache.clear()
        _cuda_ordinal_rows_cache[key] = (rows, time.monotonic())
    else:
        rows = hit[0]
    if rows is None:
        return None
    if not rows:  # an integrated card: keep the pool-aware torch telemetry
        return None
    if len(rows) != len(parent_ids) or len(set(rows)) != len(rows):
        return None
    result = _smi_query(
        "get_visible_gpu_utilization", sorted(rows), parent_cuda_visible_devices = None
    )
    # nvidia-smi memory is whole-card, so MIG or unknown MIG state falls back to torch.
    mig = _nvidia_mig_gpu_indices_or_none()
    if mig is None or mig & set(rows):
        return None
    by_row = {d.get("index"): d for d in (result or {}).get("devices", [])}
    if not all(row in by_row for row in rows):
        return None
    return {
        "mig_corrected": True,
        "devices": [
            {
                "index": parent_ids[ordinal],
                "vram_total_gb": by_row[row].get("vram_total_gb"),
                "vram_used_gb": by_row[row].get("vram_used_gb"),
            }
            for ordinal, row in enumerate(rows)
        ],
    }


def _amd_smi_ids_for_hip_ids(hip_ids: Optional[list[int]]) -> Optional[list[int]]:
    if hip_ids is None or not hip_ids:
        return hip_ids
    if _rocm_device_ordinal_active():
        logger.debug("Skipping amd-smi VRAM query: GPU_DEVICE_ORDINAL filters HIP devices")
        return None
    if _rocm_visibility_masks_are_stacked():
        logger.debug("Skipping amd-smi VRAM query: ROCr and HIP visibility masks are stacked")
        return None

    from . import amd

    smi_to_hip = amd.get_hip_id_by_gpu_index()
    if smi_to_hip is None:
        if hip_ids == [0] and amd.get_physical_gpu_count() == 1:
            return [0]
        logger.debug("Skipping amd-smi VRAM query: HIP GPU mapping is unavailable")
        return None

    torch_visible_count = _torch_get_physical_gpu_count()
    if torch_visible_count is None or torch_visible_count != len(hip_ids):
        logger.debug("Skipping amd-smi VRAM query: amd-smi and HIP visible counts differ")
        return None
    has_standard_mask = any(
        os.environ.get(name) is not None
        for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
    )
    if not has_standard_mask and len(smi_to_hip) != torch_visible_count:
        logger.debug("Skipping amd-smi VRAM query: amd-smi and HIP inventories differ")
        return None

    hip_to_smi = {hip_id: smi_id for smi_id, hip_id in smi_to_hip.items()}
    if any(hip_id not in hip_to_smi for hip_id in hip_ids):
        logger.debug("Skipping amd-smi VRAM query: HIP GPU mapping is incomplete")
        return None
    return [hip_to_smi[hip_id] for hip_id in hip_ids]


_rocm_amd_smi_count_lock = threading.Lock()
_rocm_amd_smi_count_cache: Optional[tuple[float, Optional[int], Optional[int], Optional[tuple]]] = (
    None
)


def _rocm_amd_smi_physical_count() -> Optional[int]:
    global _rocm_amd_smi_count_cache
    from . import amd

    static_gen = amd._static_generation()
    topology = _linux_amd_pci_topology()
    with _rocm_amd_smi_count_lock:
        cached = _rocm_amd_smi_count_cache
        if (
            cached is None
            or cached[2] != static_gen
            or (topology is not None and cached[3] != topology)
            or (cached[1] is None and time.monotonic() - cached[0] >= amd._HIP_ID_MAP_NONE_TTL_S)
        ):
            cached = _rocm_amd_smi_count_cache = (
                time.monotonic(),
                amd.get_physical_gpu_count(),
                static_gen,
                topology,
            )
    return cached[1]


def _rocm_unmasked_inventory_mismatch(*, check_sysfs: bool = False) -> bool:
    if not IS_ROCM or _rocm_visibility_mask_active():
        return False
    runtime_count = _torch_get_physical_gpu_count()
    if runtime_count is None:
        return False
    if check_sysfs:
        topology = _linux_amd_pci_topology()
        if topology is not None and len(topology) > runtime_count:
            return True
    physical_count = _rocm_amd_smi_physical_count()
    if physical_count is None and platform.system() == "Linux":
        pci_ids = _rocm_kfd_gpu_pci_ids()
        if pci_ids:
            physical_count = len(pci_ids)
    return physical_count is not None and runtime_count != physical_count


def _smi_visible_utilization(parent_visible_spec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """amd-smi filters by its own GPU ids, not HIP's."""
    ids = parent_visible_spec["numeric_ids"]
    smi_ids = _amd_smi_ids_for_hip_ids(ids) if IS_ROCM and ids else None
    if IS_ROCM and ids and smi_ids is None and _rocm_unmasked_inventory_mismatch():
        return None
    result = _smi_query(
        "get_visible_gpu_utilization",
        ids if smi_ids is None else smi_ids,
        parent_cuda_visible_devices = parent_visible_spec["raw"],
    )
    if result is not None and smi_ids is not None and smi_ids != ids:
        hip_by_smi = dict(zip(smi_ids, ids))
        for device in result.get("devices", []):
            device["index"] = hip_by_smi.get(device.get("index"), device.get("index"))
        result["parent_visible_gpu_ids"] = list(ids)
    return result


def _free_in_torch_scope(total_bytes: int, used_gb: float) -> int:
    """Subtract from torch's total: NVIDIA's includes reserved memory torch can't allocate."""
    return min(total_bytes, max(0, total_bytes - round(used_gb * (1024**3))))


def _mlx_device_info(mx: Any) -> Dict[str, Any]:
    """mlx below 0.30.4 has only mx.metal.device_info()."""
    for probe in (
        getattr(mx, "device_info", None),
        getattr(getattr(mx, "metal", None), "device_info", None),
    ):
        if callable(probe):
            try:
                return probe() or {}
            except Exception:
                continue
    return {}


def _metal_recommended_working_set_bytes(*, allow_import: bool = True) -> int:
    """allow_import=False for polled paths: a broken MLX import can park."""
    try:
        if allow_import:
            import mlx.core as mx
        else:
            mx = sys.modules.get("mlx.core")
        if mx is not None and mx.metal.is_available():
            rec = int(_mlx_device_info(mx).get("max_recommended_working_set_size") or 0)
            if rec > 0:
                return rec
    except Exception:
        pass
    try:
        if allow_import:
            import torch
        else:
            torch = sys.modules.get("torch")
        if torch is not None and torch.backends.mps.is_available():
            return max(0, int(torch.mps.recommended_max_memory()))
    except Exception:
        pass
    return _metal_framework_working_set_bytes()


@functools.lru_cache(maxsize = 1)
def _metal_framework_working_set_bytes() -> int:
    rec = 0
    if sys.platform == "darwin":
        try:
            import ctypes

            metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
            objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
            metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
            objc.sel_registerName.restype = ctypes.c_void_p
            objc.sel_registerName.argtypes = [ctypes.c_char_p]
            send = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p)(
                ("objc_msgSend", objc)
            )
            device = metal.MTLCreateSystemDefaultDevice()
            if device:
                rec = int(send(device, objc.sel_registerName(b"recommendedMaxWorkingSetSize")))
        except Exception as e:
            logger.debug("Metal.framework working set read failed: %s", e)
    return rec


def _apple_unified_free_bytes(available_bytes: int, device_info: Any) -> int:
    free = max(0, int(available_bytes or 0))
    try:
        recommended = int(device_info.get("max_recommended_working_set_size") or 0)
    except Exception:
        recommended = 0
    return min(free, recommended) if recommended > 0 else free


def _context_free_cuda_memory_info(
    idx: int,
    total_bytes: int,
    unified: bool = False,
) -> Optional[int]:
    parent_visible_spec = _get_parent_visible_gpu_spec()

    # Unified parts use WDDM counters: vendor CLI and sysfs report only the dedicated carve-out.
    if unified:
        if platform.system() != "Windows" or _rocm_device_ordinal_active():
            return None
        used_bytes = _rocm_windows_unified_used_bytes()
        if used_bytes is None:
            return None
        return _free_in_torch_scope(total_bytes, used_bytes / (1024**3))

    if not IS_ROCM and parent_visible_spec.get("index_kind") == "cuda_device":
        free_mib, total_mib = _cuda_instance_free_total_mib(idx)
        if free_mib is None or total_mib is None:
            return None
        # 10% slack: nvidia-smi totals include the driver-reserved framebuffer (#18732).
        if abs(total_mib * 1024**2 - total_bytes) > max(total_bytes // 10, 1024 * 1024**2):
            return None
        return _free_in_torch_scope(total_bytes, (total_mib - free_mib) / 1024)

    # Prefer vendor CLIs: out of process, so no context stays resident here.
    visible_ids = parent_visible_spec["numeric_ids"]
    if IS_ROCM:
        visible_ids = _amd_smi_ids_for_hip_ids(visible_ids)
    # NVIDIA UUID masks name devices absolutely, so the order check doesn't apply to them.
    may_query = not IS_ROCM if visible_ids is None else _cuda_order_matches_smi()
    result = None
    if may_query:
        result = _smi_query(
            "get_visible_gpu_utilization",
            visible_ids,
            parent_cuda_visible_devices = parent_visible_spec["raw"],
        )
    if result is not None:
        for device in result.get("devices", []):
            if device.get("visible_ordinal") != idx:
                continue
            used_gb = device.get("vram_used_gb")
            driver_total_gb = device.get("vram_total_gb")
            if used_gb is None or driver_total_gb is None:
                break
            driver_total_bytes = round(driver_total_gb * (1024**3))
            # 10% slack for the driver-reserved framebuffer (#18732); partitions differ by GiBs.
            total_tolerance = max(total_bytes // 10, 1024 * 1024**2)
            if abs(driver_total_bytes - total_bytes) > total_tolerance:
                if not IS_ROCM:
                    row = dict(device)
                    _reconcile_cuda_integrated_memory({"devices": [row]}, visible_ids)
                    if row.get("vram_dedicated_gb") is not None:
                        free_gb = device_free_vram_gb(row)
                        return None if free_gb is None else int(free_gb * 1024**3)
                logger.debug("Skipping whole-GPU VRAM telemetry for a partitioned GPU device")
                break
            return _free_in_torch_scope(total_bytes, used_gb)

    if not IS_ROCM:
        return None

    # Probe the full inventory: the resolver rejects partial or masked sets.
    if platform.system() == "Linux":
        numeric_ids = parent_visible_spec.get("numeric_ids")
        if numeric_ids is not None and 0 <= idx < len(numeric_ids):
            mod, _ = _torch_get_device_module()
            probe = []
            if mod is not None:
                try:
                    for ordinal, physical_idx in enumerate(numeric_ids):
                        props = mod.get_device_properties(ordinal)
                        probe.append(
                            {
                                "index": physical_idx,
                                "vram_total_gb": props.total_memory / (1024**3),
                            }
                        )
                except Exception as e:
                    logger.debug("ROCm context-free inventory failed: %s", e)
                    probe = []
            resolved = _rocm_system_wide_vram_by_index(probe)
            entry = resolved.get(numeric_ids[idx])
            if entry is not None:
                used_gb, _sysfs_total_gb = entry
                return _free_in_torch_scope(total_bytes, used_gb)

    # Windows ROCm: GPU_DEVICE_ORDINAL renumbers torch ordinals, so device_ids[idx] would be wrong.
    if platform.system() == "Windows" and not _rocm_device_ordinal_active():
        numeric_ids = parent_visible_spec.get("numeric_ids")
        device_ids = (
            numeric_ids if numeric_ids else list(range(_torch_get_physical_gpu_count() or 0))
        )
        # Require an exact adapter count: extras can overstate free VRAM and cause OOM.
        adapters = _rocm_windows_perf_counter_vram_by_adapter()
        if adapters is None or len(adapters) != len(device_ids):
            return None
        devices, _aggregate = _rocm_windows_per_device_vram(device_ids, adapters)
        for device in devices:
            if device.get("visible_ordinal") != idx:
                continue
            used_gb = device.get("used_gb")
            driver_total_gb = device.get("total_gb")
            if used_gb is None or driver_total_gb is None:
                break
            return _free_in_torch_scope(total_bytes, used_gb)

    return None


def get_gpu_memory_info() -> Dict[str, Any]:
    device = get_device()

    if device == DeviceType.CUDA:
        try:
            if unloaded_torch() is None:
                import torch

                idx = torch.cuda.current_device()
                props = torch.cuda.get_device_properties(idx)
                allocated = torch.cuda.memory_allocated(idx)
                reserved = torch.cuda.memory_reserved(idx)
            else:
                from . import nvidia

                idx = allocated = reserved = 0
                _bus, integrated, total, name = nvidia.get_cuda_device_info()[0]
                props = types.SimpleNamespace(
                    name = name, total_memory = total, is_integrated = integrated
                )
            total = props.total_memory

            # mem_get_info pins a context and, on Windows ROCm, misses other processes, so try telemetry first.
            driver_total_needed = _rocm_props_total_is_carve_out(props)
            free = None
            if driver_total_needed:
                try:
                    free, driver_total = trusted_mem_get_info(idx)
                    # utilization_pct divides by total, so never adopt a zero driver total.
                    if driver_total:
                        total = driver_total
                except Exception as e:
                    logger.debug("mem_get_info probe failed; free VRAM from reserved: %s", e)
                    free = max(0, total - reserved)
                # Only positively unified parts: on discrete cards shared usage would understate free.
                telemetry_free = None
                if _rocm_props_are_positively_unified(props):
                    try:
                        telemetry_free = _context_free_cuda_memory_info(idx, total, unified = True)
                    except Exception as e:
                        logger.debug("context-free free-VRAM probe failed: %s", e)
                if telemetry_free is not None:
                    free = telemetry_free
            else:
                try:
                    free = _context_free_cuda_memory_info(idx, total)
                except Exception as e:
                    logger.debug("context-free free-VRAM probe failed: %s", e)
                try:
                    if free is None:
                        free, _driver_total = trusted_mem_get_info(idx)
                except Exception as e:
                    logger.debug("mem_get_info probe failed; free VRAM from reserved: %s", e)
                    free = max(0, total - reserved)

            return {
                "available": True,
                "backend": _backend_label(device),
                "device": idx,
                "device_name": props.name,
                "total_gb": total / (1024**3),
                "allocated_gb": allocated / (1024**3),
                "reserved_gb": reserved / (1024**3),
                "free_gb": free / (1024**3),
                "utilization_pct": (allocated / total) * 100,
            }
        except Exception as e:
            logger.error(f"Error getting CUDA GPU info: {e}")
            return {
                "available": False,
                "backend": _backend_label(device),
                "error": str(e),
            }

    if device == DeviceType.XPU:
        try:
            import torch

            idx = torch.xpu.current_device()
            props = torch.xpu.get_device_properties(idx)

            total = props.total_memory
            allocated = torch.xpu.memory_allocated(idx)
            reserved = torch.xpu.memory_reserved(idx)

            try:
                from core.inference.diffusion_memory import credit_page_cache
                free, _driver_total = credit_page_cache(
                    *trusted_mem_get_info(idx, module = torch.xpu), f"xpu:{idx}"
                )
            except Exception as e:
                logger.debug("xpu mem_get_info probe failed; free VRAM from reserved: %s", e)
                free = max(0, total - reserved)

            return {
                "available": True,
                "backend": _backend_label(device),
                "device": idx,
                "device_name": props.name,
                "total_gb": total / (1024**3),
                "allocated_gb": allocated / (1024**3),
                "reserved_gb": reserved / (1024**3),
                "free_gb": free / (1024**3),
                "utilization_pct": (allocated / total) * 100,
            }
        except Exception as e:
            logger.error("Error getting XPU GPU info: %s", e)
            return {
                "available": False,
                "backend": _backend_label(device),
                "error": str(e),
            }

    if device == DeviceType.MLX:
        try:
            import mlx.core as mx
            import psutil

            # Unified memory: total = system RAM, GPU used from IORegistry AGX.
            memory = psutil.virtual_memory()
            total = memory.total
            agx = _read_apple_gpu_stats()
            allocated = agx.get("vram_used_bytes", 0) if agx else 0

            info = _mlx_device_info(mx)
            gpu_name = info.get("device_name") or platform.machine() or "arm64"
            free = _apple_unified_free_bytes(getattr(memory, "available", 0), info)

            return {
                "available": True,
                "backend": _backend_label(device),
                "device": 0,
                "device_name": f"Apple Silicon ({gpu_name})",
                "total_gb": total / (1024**3),
                "allocated_gb": allocated / (1024**3),
                "reserved_gb": allocated / (1024**3),
                "free_gb": free / (1024**3),
                "utilization_pct": (allocated / total) * 100 if total else 0,
            }
        except Exception as e:
            logger.error(f"Error getting MLX GPU info: {e}")
            return {
                "available": False,
                "backend": _backend_label(device),
                "error": str(e),
            }

    return {"available": False, "backend": "cpu"}


def log_gpu_memory(context: str):
    memory_info = get_gpu_memory_info()
    if memory_info.get("available"):
        backend = memory_info.get("backend", "unknown").upper()
        device_name = memory_info.get("device_name", "")
        label = f"{backend}" + (f" ({device_name})" if device_name else "")
        logger.info(
            f"GPU Memory [{context}] {label}: "
            f"{memory_info['allocated_gb']:.2f}GB/{memory_info['total_gb']:.2f}GB "
            f"({memory_info['utilization_pct']:.1f}% used, "
            f"{memory_info['free_gb']:.2f}GB free)"
        )
    else:
        logger.info(f"GPU Memory [{context}]: No GPU available (CPU-only)")


def get_gpu_summary() -> Dict[str, Any]:
    mem = get_gpu_memory_info()
    if mem.get("available"):
        return {
            "gpu_name": mem.get("device_name"),
            "vram_total_gb": round(mem.get("total_gb", 0), 2),
            "vram_free_gb": round(mem.get("free_gb", 0), 2),
        }
    return {"gpu_name": None, "vram_total_gb": None, "vram_free_gb": None}


def get_package_versions() -> Dict[str, Optional[str]]:
    packages = ("unsloth", "torch", "transformers", "mlx")
    versions: Dict[str, Optional[str]] = {}

    for name in packages:
        try:
            versions[name] = pkg_version(name)
        except PackageNotFoundError:
            versions[name] = None

    try:
        torch = torch_facts()
        versions["cuda"] = getattr(torch.version, "cuda", None)
        versions["rocm"] = getattr(torch.version, "hip", None)
        # Isolated: a broken Intel runtime must not blank the cuda/rocm versions.
        try:
            if hasattr(torch, "xpu") and torch.xpu.is_available():
                xpu_ver = getattr(torch.version, "xpu", None)
                versions["xpu"] = xpu_ver if xpu_ver is not None else "available"
        except Exception:
            versions["xpu"] = None
    except Exception:
        versions["cuda"] = None
        versions["rocm"] = None
        versions["xpu"] = None

    return versions


def _torch_get_device_module():
    device = get_device()
    try:
        torch = torch_facts()
    except Exception as e:  # noqa: BLE001 - no torch is an answer, not a fault
        logger.debug("torch is not importable: %s", e)
        return None, None

    if device == DeviceType.CUDA:
        return torch.cuda, "cuda"
    if device == DeviceType.XPU and hasattr(torch, "xpu"):
        return torch.xpu, "xpu"
    return None, None


def _torch_get_physical_gpu_count() -> Optional[int]:
    mod, _ = _torch_get_device_module()
    if mod is None:
        return None
    try:
        return mod.device_count()
    except Exception:
        return None


def rocm_windows_free_is_untrusted() -> bool:
    """Windows ROCm free memory counts only this process's allocations (ROCm/librocdxg#57)."""
    if sys.platform != "win32":
        return False
    if IS_ROCM:
        return True
    # Spawned children may skip detect_hardware(); use the imported torch build, never import.
    if DEVICE is not None:
        return False
    mod = sys.modules.get("torch")
    return mod is not None and bool(
        getattr(getattr(mod, "version", None), "hip", None)
        or "rocm" in str(getattr(mod, "__version__", "")).lower()
    )


# Load plans already keep 2 GiB free for the unseen (diffusion_memory.discrete_reserve_mib): 512 MiB of it stay for growth.
_WDDM_OTHERS_COVERED_BYTES = 1536 * 1024 * 1024


def _without_other_programs(
    mod: Any,
    device: Any,
    free_bytes: int,
    total_bytes: int,
    covered_bytes: int = _WDDM_OTHERS_COVERED_BYTES,
) -> int:
    """WDDM CUDA only: free_bytes less what other processes hold beyond the covered part."""
    if IS_ROCM or getattr(mod, "__name__", "torch.cuda") != "torch.cuda":
        return free_bytes
    try:
        props = mod.get_device_properties(mod.current_device() if device is None else device)
        if getattr(props, "is_integrated", False) or getattr(props, "integrated", False):
            return free_bytes
        from .nvidia import wddm_free_bytes

        whole_card = wddm_free_bytes(getattr(props, "uuid", None), total_bytes)
    except Exception as e:
        logger.debug("whole-card free VRAM probe failed: %s", e)
        return free_bytes
    if whole_card is None:
        return free_bytes
    return min(free_bytes, whole_card + covered_bytes)


def other_programs_bytes(device: Any = None) -> int:
    """What trusted_mem_get_info takes off CUDA's free reading for other programs; 0 outside WDDM."""
    import torch

    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    return free_bytes - _without_other_programs(torch.cuda, device, free_bytes, total_bytes)


def linux_staying_bytes(loaded_servers: Callable[[], Collection[int]]) -> Optional[int]:
    """Held on this card by staying programs; None where WDDM answers. Only for a wait, never added back on refusal."""
    from utils.paths.path_utils import _is_wsl

    if not sys.platform.startswith("linux") or _is_wsl():
        return None
    import torch

    from .gpu_holders import staying_bytes

    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return staying_bytes(props, rocm = IS_ROCM, loaded_servers = loaded_servers())


def trusted_mem_get_info(
    device: Any = None,
    *,
    module: Any = None,
    covered_bytes: int = _WDDM_OTHERS_COVERED_BYTES,
) -> tuple[int, int]:
    """Caps ROCm free over-report; blind to other processes on Windows ROCm. ``covered_bytes=0``: no planner reserve."""
    import torch

    mod = module if module is not None else torch.cuda
    free_bytes, total_bytes = mod.mem_get_info() if device is None else mod.mem_get_info(device)
    free_bytes, total_bytes = int(free_bytes), int(total_bytes)
    kernel_free_mib = rocm_linux_kernel_free_mib(device, module = mod, total_bytes = total_bytes)
    if kernel_free_mib is not None:
        free_bytes = min(free_bytes, kernel_free_mib * 1024 * 1024)
    if not rocm_windows_free_is_untrusted():
        return (
            _without_other_programs(mod, device, free_bytes, total_bytes, covered_bytes),
            total_bytes,
        )
    try:
        reserved = int(mod.memory_reserved() if device is None else mod.memory_reserved(device))
    except Exception as e:
        logger.debug("memory_reserved probe failed while capping free VRAM: %s", e)
        return free_bytes, total_bytes
    return min(free_bytes, max(0, total_bytes - reserved)), total_bytes


# clr sets props.integrated from ROCm 6.1.2; HIP versions can't tell it from 6.1.0, so require 6.2.
_HIP_INTEGRATED_FLAG_MIN = (6, 2)


def _hip_runtime_version() -> Optional[tuple[int, int]]:
    try:
        import torch

        raw = getattr(torch.version, "hip", None)
        if raw:
            parts = str(raw).split(".")
            return (int(parts[0]), int(parts[1]))
        # AMD SDK / Radeon wheels leave version.hip unset.
        match = re.search(r"rocm(\d+)\.(\d+)", getattr(torch, "__version__", "") or "")
        return (int(match.group(1)), int(match.group(2))) if match else None
    except Exception as e:
        logger.debug("HIP runtime version probe failed: %s", e)
        return None


# APU-only arches: clr before rocm-6.2.0 and the legacy R0000 ABI never set integrated.
_ROCM_UNNAMED_APU_ARCHES = frozenset(
    {
        "gfx801",
        "gfx810",
        "gfx902",
        "gfx909",
        "gfx90c",
        "gfx1013",
        "gfx1033",
        "gfx1035",
        "gfx1036",
        "gfx1103",
        "gfx1153",
    }
)


def _rocm_props_unified_status(props: Any) -> Optional[bool]:
    try:
        from core.training.worker import _rocm_classify_unified_memory

        classification = _rocm_classify_unified_memory(props)
        arch = str(classification[0] or "")
        return bool(classification[1]) or (
            arch.split(":")[0].strip().lower() in _ROCM_UNNAMED_APU_ARCHES
        )
    except Exception as e:
        logger.debug("ROCm unified-memory classification failed: %s", e)
        return None


def _rocm_props_are_positively_unified(props: Any) -> bool:
    """Use this strict check before adding host-shared memory to a used figure."""
    if not IS_ROCM:
        return False
    return _rocm_props_unified_status(props) is True


def _rocm_props_total_is_carve_out(props: Any) -> bool:
    """total_memory MAY be only the carve-out; adopt the driver total only if LARGER."""
    if not IS_ROCM:
        return False
    if _rocm_props_unified_status(props) is not False:
        return True
    hip_version = _hip_runtime_version()
    return (
        getattr(props, "is_integrated", None) is None
        or hip_version is None
        or hip_version < _HIP_INTEGRATED_FLAG_MIN
    )


def _cuda_props_are_integrated(props: Any, backend: Optional[str] = "cuda") -> bool:
    if IS_ROCM or backend != "cuda":
        return False
    try:
        import torch
        if getattr(torch.version, "hip", None):
            return False
    except Exception as e:  # noqa: BLE001 - no torch to ask: IS_ROCM alone then
        logger.debug("HIP probe failed while classifying an integrated device: %s", e)
    return bool(getattr(props, "is_integrated", False) or getattr(props, "integrated", False))


def _torch_get_device_inventory(device_indices: list[int]) -> list[Dict[str, Any]]:
    """Creates no driver context: mem_get_info would pin ~612 MiB for the life of the process."""
    mod, backend = _torch_get_device_module()
    if mod is None:
        return []

    torch_mod = sys.modules.get("torch")
    if (
        backend == "cuda"
        and not IS_ROCM
        and (torch_mod is None or mod is getattr(torch_mod, "cuda", None))
        and not getattr(getattr(torch_mod, "version", None), "hip", None)
    ):
        from utils.hardware import nvidia

        info = nvidia.cuda_device_info_or_torch(torch_mod)
        nvidia_devices = []
        for ordinal, phys_idx in enumerate(device_indices):
            device = info[ordinal] if info is not None and ordinal < len(info) else None
            if device is None:
                logger.debug("driver inventory probe got no answer for ordinal %d", ordinal)
                continue
            nvidia_devices.append(
                {
                    "index": phys_idx,
                    "visible_ordinal": ordinal,
                    "name": device[3],
                    "total_gb": round(device[2] / (1024**3), 2),
                    "used_gb": None,
                    "shared_memory": False,
                    "shared_memory_host_backed_gb": None,
                    "_rocm_known_unified": False,
                    "_rocm_gfx": "",
                    "_cuda_integrated": bool(device[1]),
                }
            )
        return nvidia_devices

    devices = []
    for ordinal, phys_idx in enumerate(device_indices):
        try:
            props = mod.get_device_properties(ordinal)
            props_total_bytes = int(props.total_memory)
            total_bytes = props_total_bytes
            known_unified = _rocm_props_are_positively_unified(props)
            shared_memory = known_unified and platform.system() == "Windows"
            shared_memory_host_backed_bytes = None
            try:
                if _rocm_props_total_is_carve_out(props) and hasattr(mod, "mem_get_info"):
                    # Only adopt a WIDER total: discrete cards reach here, and a smaller total would hide models.
                    driver_total_bytes = int(mod.mem_get_info(ordinal)[1])
                    shared_memory = known_unified and (
                        driver_total_bytes > int(total_bytes)
                        or (
                            platform.system() == "Windows"
                            and driver_total_bytes == int(total_bytes)
                        )
                    )
                    if shared_memory and driver_total_bytes > props_total_bytes:
                        shared_memory_host_backed_bytes = driver_total_bytes - props_total_bytes
                    total_bytes = max(driver_total_bytes, int(total_bytes))
            except Exception as e:
                logger.debug("ROCm APU driver total failed for ordinal %d: %s", ordinal, e)
            try:
                rocm_gfx = str(getattr(props, "gcnArchName", "") or "")
            except Exception:
                rocm_gfx = ""
            devices.append(
                {
                    "index": phys_idx,
                    "visible_ordinal": ordinal,
                    "name": props.name,
                    "total_gb": round(total_bytes / (1024**3), 2),
                    "used_gb": None,
                    "shared_memory": shared_memory,
                    "shared_memory_host_backed_gb": (
                        round(shared_memory_host_backed_bytes / (1024**3), 2)
                        if shared_memory_host_backed_bytes is not None
                        else None
                    ),
                    "_rocm_known_unified": known_unified,
                    "_rocm_gfx": rocm_gfx,
                    "_cuda_integrated": _cuda_props_are_integrated(props, backend),
                }
            )
        except Exception as e:
            logger.debug("torch inventory probe failed for ordinal %d: %s", ordinal, e)
    return devices


def _torch_get_per_device_info(device_indices: list[int]) -> list[Dict[str, Any]]:
    """Creates a HIP context. used_gb None means unknown (Windows ROCm free == total)."""
    mod, _ = _torch_get_device_module()
    if mod is None:
        return []

    device = get_device()
    if device == DeviceType.CUDA and unloaded_torch() is not None:
        from . import nvidia

        cards = nvidia.get_cuda_device_info() or []
        memory = nvidia.cuda_memory_by_ordinal(len(cards))
        if all(cards[o] for o in memory) and len(memory) >= len(device_indices):
            return [
                {
                    "index": phys_idx,
                    "visible_ordinal": ordinal,
                    "name": cards[ordinal][3],
                    "total_gb": round(total / (1024**3), 2),
                    "used_gb": round((total - free) / (1024**3), 2),
                }
                for ordinal, phys_idx in enumerate(device_indices)
                for free, total in [memory[ordinal]]
            ]
    _win_rocm = rocm_windows_free_is_untrusted()
    cuda_memory: dict[int, tuple[int, int]] = {}
    if device == DeviceType.CUDA and not IS_ROCM and hasattr(mod, "mem_get_info"):
        try:
            from . import nvidia
            cuda_memory = nvidia.cuda_memory_by_ordinal(int(mod.device_count()))
        except Exception as e:
            logger.debug("CUDA memory child failed: %s", e)
    devices = []
    for ordinal, phys_idx in enumerate(device_indices):
        try:
            props = mod.get_device_properties(ordinal)
            total_bytes = props.total_memory
            used_bytes: Optional[int]
            if hasattr(mod, "mem_get_info"):
                try:
                    free_bytes, total_bytes = cuda_memory.get(ordinal) or mod.mem_get_info(ordinal)
                    if device == DeviceType.XPU:
                        from core.inference.diffusion_memory import credit_page_cache
                        free_bytes, total_bytes = credit_page_cache(
                            free_bytes, total_bytes, f"xpu:{ordinal}"
                        )
                    used_bytes = total_bytes - free_bytes
                except Exception as e:
                    if device != DeviceType.XPU:
                        raise
                    # Arc B580 and Lunar Lake can reject free-memory queries; keep the device, usage unknown.
                    logger.debug(
                        "XPU free-memory query failed for ordinal %d: %s",
                        ordinal,
                        e,
                    )
                    used_bytes = None
                else:
                    # free==total is the broken-API sentinel, not an idle GPU.
                    if _win_rocm and free_bytes == total_bytes:
                        used_bytes = None
            elif device == DeviceType.XPU:
                # memory_allocated() is process-local and would mislead placement.
                used_bytes = None
            else:
                used_bytes = mod.memory_allocated(ordinal)
            devices.append(
                {
                    "index": phys_idx,
                    "visible_ordinal": ordinal,
                    "name": props.name,
                    "total_gb": round(total_bytes / (1024**3), 2),
                    "used_gb": (
                        round(used_bytes / (1024**3), 2) if used_bytes is not None else None
                    ),
                }
            )
        except Exception as e:
            logger.debug("torch device query failed for ordinal %d: %s", ordinal, e)
    return devices


# Multi-tile Intel GPUs (Data Center GPU Max): under FLAT each tile is its own device.
_INTEL_MULTI_TILE_PCI_IDS = frozenset((
    0x0BD0, 0x0BD4, 0x0BD5, 0x0BD6, 0x0BD7, 0x0BD8, 0x0BD9, 0x0BDA, 0x0BDB, 0x0B69, 0x0B6E,
))  # fmt: skip


_SYCL_DEVICE_FILTER_VARS = ("ONEAPI_DEVICE_SELECTOR", "SYCL_DEVICE_FILTER", "SYCL_DEVICE_ALLOWLIST")


def _intel_xpu_single_tile_host(root: str = "/sys/class/drm") -> bool:
    """False if unknown; True means every Intel GPU is single-tile (no Data Center GPU Max)."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        entries = sorted(os.listdir(root))
    except OSError:
        return False
    found = False
    for entry in entries:
        if not re.fullmatch(r"card\d+", entry):
            continue
        device = os.path.join(root, entry, "device")
        try:
            with open(os.path.join(device, "vendor"), encoding = "utf-8") as fh:
                if fh.read().strip().lower() != "0x8086":
                    continue
            with open(os.path.join(device, "device"), encoding = "utf-8") as fh:
                device_id = int(fh.read().strip(), 16)
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            return False
        integrated = os.path.realpath(device).endswith(":00:02.0")
        if device_id in _INTEL_MULTI_TILE_PCI_IDS:
            return False
        if not (integrated or _intel_pci_device_is_xpu_class(device)):
            return False
        found = True
    return found


def _xpu_hierarchy_is_composite() -> bool:
    """Under FLAT on a Data Center GPU Max , mask entries address tiles, not root GPUs."""
    hierarchy = (os.environ.get("ZE_FLAT_DEVICE_HIERARCHY") or "").strip().upper()
    if hierarchy == "COMPOSITE":
        return True
    # A SYCL device filter re-indexes torch's devices, so ordinals stop naming roots.
    if any(os.environ.get(var) for var in _SYCL_DEVICE_FILTER_VARS):
        return False
    return hierarchy == "" and _intel_xpu_single_tile_host()


# Mirrors C stoul base 0: sign, then hex, binary (C23), octal or decimal; "08" reads as 0.
_ZE_MASK_ROOT_RE = re.compile(
    r"([+-]?)(?:0[xX]([0-9a-fA-F]+)|0[bB]([01]+)|(0[0-7]*)|([1-9][0-9]*))"
)


def _parse_ze_mask_roots(mask: str, root_count: Optional[int] = None) -> list[int]:
    roots: set = set()
    # stoul's unsigned long is 32-bit on Windows, 64-bit elsewhere.
    ulong_limit = 2**32 if sys.platform == "win32" else 2**64
    for token in (mask or "").split(","):
        # C isspace only: stoul does not skip Unicode whitespace.
        match = _ZE_MASK_ROOT_RE.match(token.strip(" \t\n\v\f\r").split(".", 1)[0])
        if not match:
            continue
        sign, hex_digits, binary, octal, decimal = match.groups()
        digits = hex_digits or binary or octal or decimal
        if len(digits.lstrip("0")) > 64:
            continue
        root = int(digits, 16 if hex_digits else 2 if binary else 8 if octal else 10)
        if root >= ulong_limit:
            continue
        # Negation is unsigned: "-1" wraps past every root.
        if sign == "-":
            root = -root % ulong_limit
        # No host has 2**16 roots, so a wrapped value is out of range even without a bound.
        if root < 2**16:
            roots.add(root)
    return sorted(root for root in roots if root_count is None or root < root_count)


def _intel_root_device_bound() -> Optional[int]:
    """torch.xpu.device_count() can't be this bound: it is already filtered by the mask."""
    if not sys.platform.startswith("linux"):
        return None
    records = _linux_drm_sysfs_records(distinguish_failure = True)
    count = sum(1 for record in records or () if record.get("vendor") == "intel")
    return count or None


def _smi_query(func_name: str, *args, **kwargs) -> Optional[Dict[str, Any]]:
    if IS_ROCM:
        backend_name = "amd-smi"
        try:
            from . import amd as _backend
        except Exception as e:
            logger.warning("%s import failed: %s", backend_name, e)
            return None
    else:
        backend_name = "nvidia-smi"
        try:
            from . import nvidia as _backend
        except Exception as e:
            logger.warning("%s import failed: %s", backend_name, e)
            return None
    try:
        func = getattr(_backend, func_name)
        result = func(*args, **kwargs)
        if isinstance(result, dict) and result.get("available"):
            return result
    except Exception as e:
        logger.warning("%s %s query failed: %s", backend_name, func_name, e)
    return None


_APPLE_GPU_STATS_TTL_S = 1.5
_apple_gpu_stats_lock = threading.Lock()
_apple_gpu_stats_cache: Optional[tuple[float, Dict[str, Any]]] = None


def _read_apple_gpu_stats() -> Dict[str, Any]:
    global _apple_gpu_stats_cache
    try:
        from utils.hardware import gpu_query
        serve_cached = gpu_query.display_cache_allowed()
    except Exception:
        serve_cached = False
    with _apple_gpu_stats_lock:
        cached = _apple_gpu_stats_cache
        if (
            serve_cached
            and cached is not None
            and time.monotonic() - cached[0] < _APPLE_GPU_STATS_TTL_S
        ):
            return dict(cached[1])
        stats = _read_apple_gpu_stats_uncached()
        _apple_gpu_stats_cache = (time.monotonic(), dict(stats)) if stats else None
        return stats


def _read_apple_gpu_stats_uncached() -> Dict[str, Any]:
    try:
        result = subprocess.run(
            ["ioreg", "-r", "-c", "AGXAccelerator"],
            capture_output = True,
            timeout = 2,
        )
        text = result.stdout.decode("utf-8", errors = "replace")
    except Exception:
        return {}

    m = re.search(r'"PerformanceStatistics" = \{([^}]+)\}', text)
    if not m:
        return {}
    stats_str = m.group(1)
    pairs = re.findall(r'"([^"]+)"=(\d+)', stats_str)
    stats = {k: int(v) for k, v in pairs}

    out = {"utilization_pct": stats.get("Device Utilization %", 0)}
    if "In use system memory" in stats:
        out["vram_used_bytes"] = stats["In use system memory"]
    # Still counts what an idle process keeps allocated but no longer resident.
    if "Alloc system memory" in stats:
        out["vram_alloc_bytes"] = stats["Alloc system memory"]
    return out


# psutil <= 7.2.2 misreads M4+ kHz tables as Hz; read via ioreg until psutil#2824 ships.

# Apple clocks are 0.6-4.6 GHz, so a raw Hz entry sits above 1e8 and kHz below.
_CPU_FREQ_UNIT_THRESHOLD = 100_000_000
_MIN_PLAUSIBLE_CPU_MHZ = 500
_MAX_PLAUSIBLE_CPU_MHZ = 20000
# A table peaking below this is a GPU/NPU rail, not a CPU cluster.
_CPU_CLUSTER_MIN_PEAK_MHZ = 2000
_VOLTAGE_STATES_KEY = re.compile(r"^voltage-states\d+-sram$")

_apple_cpu_peak_mhz: Any = "unprobed"
_apple_cpu_peak_lock = threading.Lock()


def _voltage_state_freqs_mhz(blob: bytes) -> list:
    """Entries are 8 bytes: little-endian uint32 frequency, then uint32 voltage."""
    freqs = []
    for offset in range(0, len(blob) - 7, 8):
        raw = int.from_bytes(blob[offset : offset + 4], "little")
        if raw == 0:
            continue
        mhz = raw / 1e6 if raw > _CPU_FREQ_UNIT_THRESHOLD else raw / 1e3
        if _MIN_PLAUSIBLE_CPU_MHZ <= mhz <= _MAX_PLAUSIBLE_CPU_MHZ:
            freqs.append(mhz)
    return freqs


def _peak_cpu_mhz_from_ioreg_entries(entries) -> Optional[float]:
    peaks = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        for key, value in entry.items():
            if not isinstance(value, (bytes, bytearray)) or not _VOLTAGE_STATES_KEY.match(str(key)):
                continue
            freqs = _voltage_state_freqs_mhz(bytes(value))
            # M5 renumbered the indexes, so classify by peak, not by index.
            if freqs and max(freqs) >= _CPU_CLUSTER_MIN_PEAK_MHZ:
                peaks.append(max(freqs))
    return max(peaks) if peaks else None


def _read_apple_cpu_peak_mhz() -> Optional[float]:
    global _apple_cpu_peak_mhz
    if _apple_cpu_peak_mhz != "unprobed":
        return _apple_cpu_peak_mhz

    # Unlocked, a slow failing probe from another thread could poison the cache.
    with _apple_cpu_peak_lock:
        if _apple_cpu_peak_mhz != "unprobed":
            return _apple_cpu_peak_mhz

        peak = None
        try:
            import plistlib

            result = subprocess.run(
                ["ioreg", "-a", "-r", "-c", "AppleARMIODevice", "-d", "1"],
                capture_output = True,
                timeout = 2,
            )
            entries = plistlib.loads(result.stdout) if result.stdout else []
            if isinstance(entries, dict):
                entries = [entries]
            peak = _peak_cpu_mhz_from_ioreg_entries(entries)
        except Exception as e:
            logger.debug("Apple CPU frequency ioreg probe failed: %s", e)

        _apple_cpu_peak_mhz = peak
        return peak


def cpu_frequency_mhz() -> Optional[float]:
    freq = None
    try:
        import psutil
        freq = psutil.cpu_freq()
    except Exception as e:
        logger.debug("Failed to get CPU frequency: %s", e)

    current = getattr(freq, "current", None) if freq else None
    usable = isinstance(current, (int, float)) and current == current and current > 0

    if not is_apple_silicon():
        return round(float(current), 2) if usable else None
    if usable and current >= _MIN_PLAUSIBLE_CPU_MHZ:
        return round(float(current), 2)

    exact = _read_apple_cpu_peak_mhz()
    if exact is not None:
        return round(exact, 2)
    if not usable:
        return None
    return round(float(current) * 1000, 2)


def _rocm_linux_sysfs_gpu_busy_pct() -> Optional[float]:
    if platform.system() != "Linux":
        return None
    try:
        files = glob.glob("/sys/class/drm/card*/device/gpu_busy_percent")
        if not files:
            return None
        values = [int(open(f, encoding = "utf-8").read().strip()) for f in files]
        return round(sum(values) / len(values), 1)
    except Exception:
        return None


def _rocm_linux_sysfs_temp_c() -> Optional[float]:
    if platform.system() != "Linux":
        return None
    try:
        files = glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*/temp1_input")
        if not files:
            return None
        temps = [int(open(f, encoding = "utf-8").read().strip()) / 1000.0 for f in files]
        return round(max(temps), 1)
    except Exception:
        return None


def _rocm_linux_sysfs_power_w() -> Optional[float]:
    if platform.system() != "Linux":
        return None
    try:
        for pattern in (
            "/sys/class/drm/card*/device/hwmon/hwmon*/power1_average",
            "/sys/class/drm/card*/device/hwmon/hwmon*/power1_input",
        ):
            files = glob.glob(pattern)
            if files:
                watts = sum(
                    int(open(f, encoding = "utf-8").read().strip()) / 1_000_000.0 for f in files
                )
                return round(watts, 1)
        return None
    except Exception:
        return None


def _engine_instance_luid(instance_name: str) -> Optional[int]:
    head = instance_name.lower().find("luid_0x")
    if head < 0:
        return None
    return _parse_adapter_luid(instance_name[head:])


_rocm_win_counter_lock = threading.Lock()
# (completed_at, gpu_memory_events generation, spawn seconds, {key: stdout})
_rocm_win_counter_cache: dict[str, tuple[float, int, float, dict[tuple[str, str], str]]] = {}
_ROCM_WIN_COUNTER_SPACING = 4.0
_ROCM_WIN_COUNTER_MAX_AGE_S = 10.0
_ROCM_WIN_COUNTER_EMPTY_RETRY_S = 60.0
# -f formats with the host culture: de-DE prints 12,5, which float() rejects.
_ROCM_WIN_INVARIANT_COOKED = "$_.CookedValue.ToString([cultureinfo]::InvariantCulture)"
_ROCM_WIN_DISPLAY_COUNTERS: dict[tuple[str, str], tuple[str, str, str]] = {
    ("vram", "Dedicated Usage"): (
        "D",
        "\\GPU Adapter Memory(*)\\Dedicated Usage",
        "[int64]$_.CookedValue",
    ),
    ("vram", "Shared Usage"): (
        "S",
        "\\GPU Adapter Memory(*)\\Shared Usage",
        "[int64]$_.CookedValue",
    ),
    ("util", "3D"): (
        "U",
        "\\GPU Engine(*engtype_3D*)\\Utilization Percentage",
        _ROCM_WIN_INVARIANT_COOKED,
    ),
}


def _rocm_windows_combined_counter_ps() -> str:
    paths = ",".join(f"'{path}'" for _, path, _ in _ROCM_WIN_DISPLAY_COUNTERS.values())
    branches = "else".join(
        f"if($p.EndsWith('{path[path.rindex(chr(92)):].lower()}'))"
        f"{{'{tag}|{{0}}|{{1}}' -f $_.InstanceName,{value}}}"
        for tag, path, value in _ROCM_WIN_DISPLAY_COUNTERS.values()
    )
    return (
        f"$s=(Get-Counter -Counter {paths} -ErrorAction SilentlyContinue).CounterSamples;"
        f"if($s){{$s|ForEach-Object{{$p=$_.Path.ToLower();{branches}}}}}"
        "else{'__NONE__'}"
    )


def _rocm_windows_split_combined(stdout: str) -> dict[tuple[str, str], str]:
    by_tag: dict[str, list[str]] = {}
    for line in stdout.splitlines():
        tag, sep, rest = line.strip().partition("|")
        if sep:
            by_tag.setdefault(tag, []).append(rest)
    return {
        key: "\n".join(by_tag[tag]) + "\n"
        for key, (tag, _, _) in _ROCM_WIN_DISPLAY_COUNTERS.items()
        if by_tag.get(tag)
    }


def _rocm_windows_counter_stdout(key: tuple[str, str], ps: str) -> Optional[str]:
    """Display reads may share a cached Get-Counter; failures are never served."""
    try:
        from utils import gpu_memory_events
        from utils.hardware import gpu_query

        use_cache = gpu_query.display_cache_allowed() and key in _ROCM_WIN_DISPLAY_COUNTERS
        ttl = gpu_query.ttl_for(gpu_query.DISPLAY)
    except Exception:
        use_cache = False
    if use_cache and ttl > 0:
        stdout = None
        try:
            with _rocm_win_counter_lock:
                cached = _rocm_win_counter_cache.get("display")
                generation = gpu_memory_events.generation()
                if (
                    cached is None
                    or cached[1] != generation
                    or (
                        time.monotonic() - cached[0]
                        >= (
                            min(
                                _ROCM_WIN_COUNTER_MAX_AGE_S,
                                max(ttl, _ROCM_WIN_COUNTER_SPACING * cached[2]),
                            )
                            if cached[3]
                            else _ROCM_WIN_COUNTER_EMPTY_RETRY_S
                        )
                    )
                ):
                    _rocm_win_counter_cache.pop("display", None)
                    started = time.monotonic()
                    try:
                        combined = _rocm_windows_counter_stdout_uncached(
                            _rocm_windows_combined_counter_ps()
                        )
                    except Exception:
                        combined = None
                    done = time.monotonic()
                    readings = _rocm_windows_split_combined(combined) if combined else {}
                    cached = (done, generation, done - started, readings)
                    _rocm_win_counter_cache["display"] = cached
                if cached is not None:
                    stdout = cached[3].get(key)
        except Exception:
            stdout = None
        if stdout is not None:
            return stdout
    return _rocm_windows_counter_stdout_uncached(ps)


def _rocm_windows_counter_stdout_uncached(ps: str) -> Optional[str]:
    r = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        timeout = 5,
    )
    if r.returncode != 0 or not r.stdout.strip():
        return None
    return r.stdout


def _rocm_windows_engine_counter_ps(instances: str) -> str:
    return (
        f"$s=(Get-Counter '\\GPU Engine({instances})\\Utilization Percentage'"
        " -ErrorAction SilentlyContinue).CounterSamples;"
        "if($s){$s|ForEach-Object{'{0}|{1}' -f $_.InstanceName,"
        f"{_ROCM_WIN_INVARIANT_COOKED}}}}}else{{'__NONE__'}}"
    )


_PDH_FMT_DOUBLE_NOCAP100 = 0x00000200 | 0x00008000
_PDH_FMT_LARGE = 0x00000400
_PDH_MORE_DATA = 0x800007D2
_PDH_NO_DATA = 0x800007D5
_ROCM_WIN_PDH_MIN_INTERVAL_S = 1.0
_rocm_win_pdh_lock = threading.Lock()
# luid -> [query, counter, collected_at, samples]
_rocm_win_pdh_queries: dict[int, list] = {}


@functools.lru_cache(maxsize = 1)
def _rocm_windows_pdh():
    import ctypes
    from ctypes import wintypes

    pdh = ctypes.WinDLL("pdh")
    handle_out = ctypes.POINTER(wintypes.HANDLE)
    pdh.PdhOpenQueryW.argtypes = [wintypes.LPCWSTR, ctypes.c_size_t, handle_out]
    pdh.PdhAddEnglishCounterW.argtypes = [
        wintypes.HANDLE,
        wintypes.LPCWSTR,
        ctypes.c_size_t,
        handle_out,
    ]
    pdh.PdhCollectQueryData.argtypes = [wintypes.HANDLE]
    pdh.PdhCloseQuery.argtypes = [wintypes.HANDLE]
    pdh.PdhGetFormattedCounterArrayW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD),
        ctypes.c_void_p,
    ]
    for name in (
        "PdhOpenQueryW",
        "PdhAddEnglishCounterW",
        "PdhCollectQueryData",
        "PdhCloseQuery",
        "PdhGetFormattedCounterArrayW",
    ):
        getattr(pdh, name).restype = wintypes.DWORD
    return pdh


def _rocm_windows_pdh_samples(pdh, counter) -> list[tuple[str, float]]:
    import ctypes
    from ctypes import wintypes

    class _Value(ctypes.Structure):
        _fields_ = [("CStatus", wintypes.DWORD), ("doubleValue", ctypes.c_double)]

    class _Item(ctypes.Structure):
        _fields_ = [("szName", wintypes.LPWSTR), ("FmtValue", _Value)]

    size, count = wintypes.DWORD(0), wintypes.DWORD(0)
    status = pdh.PdhGetFormattedCounterArrayW(
        counter, _PDH_FMT_DOUBLE_NOCAP100, ctypes.byref(size), ctypes.byref(count), None
    )
    # Empty sample keeps the query; format errors must raise so the NPU can fall back to Get-Counter.
    if status == _PDH_NO_DATA or (status == 0 and count.value == 0):
        return []
    if status != _PDH_MORE_DATA:
        raise OSError("PdhGetFormattedCounterArrayW sizing failed")
    buf = ctypes.create_string_buffer(size.value)
    status = pdh.PdhGetFormattedCounterArrayW(
        counter, _PDH_FMT_DOUBLE_NOCAP100, ctypes.byref(size), ctypes.byref(count), buf
    )
    if status == _PDH_NO_DATA:
        return []
    if status:
        raise OSError("PdhGetFormattedCounterArrayW failed")
    items = ctypes.cast(buf, ctypes.POINTER(_Item))
    # CStatus 0 / 1 means valid / new data.
    return [
        (items[i].szName, items[i].FmtValue.doubleValue)
        for i in range(count.value)
        if items[i].FmtValue.CStatus in (0, 1) and items[i].szName
    ]


# Get-Counter is slow and times out for some users (#18005), and without a reading the planner has no limit.
_WINDOWS_GPU_PDH_ENV = "UNSLOTH_WINDOWS_GPU_PDH"
_ALL_3D_ENGINES = -1


def _windows_gpu_pdh_on() -> bool:
    return os.environ.get(_WINDOWS_GPU_PDH_ENV, "1").strip().lower() not in _OFF


def _windows_gpu_memory_samples(
    *counters: str,
    instance: str = "*",
    counter_set: str = "GPU Adapter Memory",
) -> Optional[list[tuple[str, float]]]:
    """One collection for all ``counters``; [] when any of them has no sample."""
    from ctypes import byref, wintypes

    query = pdh = None
    try:
        pdh = _rocm_windows_pdh()
        handle = wintypes.HANDLE()
        if pdh.PdhOpenQueryW(None, 0, byref(handle)):
            return None
        query = handle
        handles = []
        for counter in counters:
            handles.append(wintypes.HANDLE())
            path = f"\\{counter_set}({instance})\\{counter}"
            if pdh.PdhAddEnglishCounterW(query, path, 0, byref(handles[-1])):
                return None
        if pdh.PdhCollectQueryData(query):
            return None
        samples = [_rocm_windows_pdh_samples(pdh, handle) for handle in handles]
        return sum(samples, []) if all(samples) else []
    except Exception as e:  # noqa: BLE001
        logger.debug("%s counters unreadable in-process: %s", counter_set, e)
        return None
    finally:
        if query is not None:
            try:
                pdh.PdhCloseQuery(query)
            except Exception:  # noqa: BLE001
                pass


def _rocm_windows_adapter_engine_samples(luid: int) -> Optional[list[tuple[str, float]]]:
    """In-process PDH because a standard user's Get-Counter timed out (#18005)."""
    from ctypes import byref, wintypes
    with _rocm_win_pdh_lock:
        entry = _rocm_win_pdh_queries.get(luid)
        try:
            pdh = _rocm_windows_pdh()
            if entry is None:
                query, counter = wintypes.HANDLE(), wintypes.HANDLE()
                if pdh.PdhOpenQueryW(None, 0, byref(query)):
                    return None
                instances = (
                    "*engtype_3D*"
                    if luid == _ALL_3D_ENGINES
                    else f"*luid_0x{luid >> 32:08x}_0x{luid & 0xFFFFFFFF:08x}*"
                )
                path = f"\\GPU Engine({instances})\\Utilization Percentage"
                if pdh.PdhAddEnglishCounterW(
                    query, path, 0, byref(counter)
                ) or pdh.PdhCollectQueryData(query):
                    pdh.PdhCloseQuery(query)
                    return None
                # A rate needs two collects.
                time.sleep(0.25)
                entry = [query, counter, 0.0, None]
                _rocm_win_pdh_queries[luid] = entry
            now = time.monotonic()
            if entry[3] is not None and now - entry[2] < _ROCM_WIN_PDH_MIN_INTERVAL_S:
                return entry[3]
            if pdh.PdhCollectQueryData(entry[0]):
                raise OSError("PdhCollectQueryData failed")
            entry[2], entry[3] = now, _rocm_windows_pdh_samples(pdh, entry[1])
            return entry[3]
        except Exception:
            # Windows reassigns LUIDs on a driver restart, so drop the failed query.
            if entry is not None:
                _rocm_win_pdh_queries.pop(luid, None)
                try:
                    _rocm_windows_pdh().PdhCloseQuery(entry[0])
                except Exception:
                    pass
            return None


def _rocm_windows_adapter_memory_bytes(
    luid: int, names: tuple[str, ...] = ("Dedicated Usage", "Shared Usage")
) -> Optional[int]:
    """Bytes in use by every process, summed over ``names``. Needs every counter: past the carve-out the usage sits in Shared alone."""
    samples = _windows_gpu_memory_samples(
        *names, instance = f"*luid_0x{luid >> 32:08x}_0x{luid & 0xFFFFFFFF:08x}*"
    )
    if not samples or any(value < 0.0 for _name, value in samples):
        return None
    return int(sum(value for _name, value in samples))


def windows_amd_others_bytes(card_bytes: Optional[int] = None) -> Optional[int]:
    """All processes' AMD GPU bytes: Committed, or with card_bytes that card's Dedicated; None unless one matches."""
    records = _windows_amd_adapter_records_by_luid(distinguish_failure = True) or {}
    luids = [
        luid
        for luid, record in records.items()
        if not card_bytes
        or abs(int(record.get("dedicated_memory_bytes") or 0) - card_bytes) <= card_bytes // 10
    ]
    if len(luids) != 1:
        return None
    return _rocm_windows_adapter_memory_bytes(
        luids[0], ("Dedicated Usage",) if card_bytes else ("Total Committed",)
    )


def _windows_modified_ram_bytes() -> Optional[int]:
    import ctypes
    from ctypes import byref, wintypes

    class _Large(ctypes.Structure):
        _fields_ = [("CStatus", wintypes.DWORD), ("largeValue", ctypes.c_longlong)]

    query = pdh = None
    try:
        pdh = _rocm_windows_pdh()
        handle, counter, value = wintypes.HANDLE(), wintypes.HANDLE(), _Large()
        if pdh.PdhOpenQueryW(None, 0, byref(handle)):
            return None
        query = handle
        read = pdh.PdhGetFormattedCounterValue
        read.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p, ctypes.c_void_p]
        read.restype = wintypes.DWORD
        if (
            pdh.PdhAddEnglishCounterW(query, r"\Memory\Modified Page List Bytes", 0, byref(counter))
            or pdh.PdhCollectQueryData(query)
            or read(counter, _PDH_FMT_LARGE, None, byref(value))
            or value.CStatus not in (0, 1)
        ):
            return None
        return max(0, int(value.largeValue))
    except Exception as e:  # noqa: BLE001
        logger.debug("Modified page list unreadable: %s", e)
        return None
    finally:
        if query is not None:
            try:
                pdh.PdhCloseQuery(query)
            except Exception:  # noqa: BLE001
                pass


def windows_amd_idle_bytes(*, in_ram: bool = False) -> int:
    """Idle committed bytes on the only AMD GPU; in_ram: at most those still in RAM. 0 if unreadable."""
    committed = windows_amd_others_bytes()
    if not committed:
        return 0
    luid = next(iter(_windows_amd_adapter_records_by_luid(distinguish_failure = True) or {}), None)
    used = None if luid is None else _rocm_windows_adapter_memory_bytes(luid)
    if used is None:
        return 0
    idle = max(0, committed - used)
    return min(idle, _windows_modified_ram_bytes() or 0) if in_ram else idle


# Guard held back from counter-read room, as an encoder ran out of memory without it (gfx1151).
_ROCM_WIN_APU_GUARD_DIVISOR = 5
# Shared GPU memory is system RAM and commit; this much is left to Windows.
_ROCM_WIN_APU_RAM_FLOOR_BYTES = 8 * 1024**3


def rocm_windows_apu_free_bytes(device: Any = None) -> Optional[int]:
    """Callers may only RAISE the driver's free figure with this."""
    if platform.system() != "Windows" or not IS_ROCM:
        return None
    try:
        import torch
        from utils import host_memory

        ordinal = None if device is None else torch.device(device).index
        if ordinal is None:
            ordinal = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(ordinal)
        if not _rocm_props_are_positively_unified(props):
            return None
        identities = _rocm_windows_hip_adapter_ids([ordinal], [str(props.name)])
        used = _rocm_windows_adapter_memory_bytes(identities[0][0]) if identities else None
        if used is None:
            return None
        total = int(torch.cuda.mem_get_info(ordinal)[1])
        room = total - used - total // _ROCM_WIN_APU_GUARD_DIVISOR
        commit = host_memory.windows_commit_mib()
        for mib in (host_memory.system_available_mib(), commit[0] if commit else None):
            if mib is None:
                return None
            room = min(room, int(mib) * 1024**2 - _ROCM_WIN_APU_RAM_FLOOR_BYTES)
        return max(0, room)
    except Exception as e:  # noqa: BLE001 - the driver's figure stands
        logger.debug("Windows shared-memory GPU room unreadable: %s", e)
        return None


def rocm_windows_apu_card_bytes(
    share: Optional[float], device: Any = None
) -> Optional[tuple[int, int]]:
    """(free, usable size) on shared-memory AMD Windows; None elsewhere, when switched off or on failure."""
    if share is None or platform.system() != "Windows" or not rocm_windows_free_is_untrusted():
        return None
    try:
        import torch
        from utils import host_memory

        ordinal = None if device is None else torch.device(device).index
        if ordinal is None:
            ordinal = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(ordinal)
        if not _rocm_props_are_positively_unified(props):
            return None
        identities = _rocm_windows_hip_adapter_ids([ordinal], [str(props.name)])
        if not identities:
            return None
        luid = identities[0][0]
        record = (_windows_amd_adapter_records_by_luid(distinguish_failure = True) or {}).get(luid)
        shared = int((record or {}).get("shared_memory_bytes") or 0)
        used = _rocm_windows_adapter_memory_bytes(luid)
        if shared <= 0 or used is None:
            return None
        dedicated = int(record.get("dedicated_memory_bytes") or 0)
        usable = min(dedicated + int(shared * share), int(torch.cuda.mem_get_info(ordinal)[1]))
        free = usable - used
        commit = host_memory.windows_commit_mib()
        for mib in (host_memory.system_available_mib(), commit[0] if commit else None):
            if mib is None:
                return None
            free = min(free, int(mib) * 1024**2 + max(0, dedicated - used))
        return max(0, free), usable
    except Exception as e:  # noqa: BLE001 - the driver's figure stands
        logger.debug("Windows shared-memory GPU limit unreadable: %s", e)
        return None


def _rocm_windows_apu_own_bytes(
    device: Any = None, more_than: int = 0
) -> Optional[tuple[int, int]]:
    """(free, size) of firmware-set AMD shared GPU memory on Windows; None if not over more_than or unavailable."""
    if platform.system() != "Windows" or not IS_ROCM:
        return None
    try:
        import torch

        ordinal = None if device is None else torch.device(device).index
        if ordinal is None:
            ordinal = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(ordinal)
        if not _rocm_props_are_positively_unified(props):
            return None
        identities = _rocm_windows_hip_adapter_ids([ordinal], [str(props.name)])
        if not identities:
            return None
        luid = identities[0][0]
        record = (_windows_amd_adapter_records_by_luid(distinguish_failure = True) or {}).get(luid)
        size = int((record or {}).get("dedicated_memory_bytes") or 0)
        used = _rocm_windows_adapter_memory_bytes(luid) if size > more_than else None
        return None if used is None else (max(0, size - used), size)
    except Exception as e:  # noqa: BLE001 - the RAM rule stands
        logger.debug("Windows GPU memory set aside by the firmware unreadable: %s", e)
        return None


def rocm_windows_apu_own_free_bytes(device: Any = None) -> Optional[int]:
    own = _rocm_windows_apu_own_bytes(device)
    return None if own is None else own[0]


def rocm_windows_apu_own_memory(device: Any = None) -> Optional[tuple[int, int]]:
    """Windows ROCm APU (free, size) if own memory exceeds RAM, else None. Plan image/video models within it."""
    if platform.system() != "Windows" or not IS_ROCM:
        return None
    from utils import host_memory

    ram_mib = host_memory.system_total_mib()
    return None if ram_mib is None else _rocm_windows_apu_own_bytes(device, int(ram_mib) * 1024**2)


def _rocm_windows_pdh_prune(live: set[int]) -> None:
    with _rocm_win_pdh_lock:
        # The GPU inventory does not include a separately monitored NPU.
        for luid in [
            luid
            for luid in _rocm_win_pdh_queries
            if luid not in live and luid not in (_npu_luid, _ALL_3D_ENGINES)
        ]:
            entry = _rocm_win_pdh_queries.pop(luid)
            try:
                _rocm_windows_pdh().PdhCloseQuery(entry[0])
            except Exception:
                pass


def _rocm_windows_perf_counter_gpu_util_pct(luid: Optional[int] = None) -> Optional[float]:
    """With luid, any engine type counts: HIP runs on Compute while 3D idles (#18005)."""
    if platform.system() != "Windows":
        return None
    try:
        samples = None
        if luid is None and _windows_gpu_pdh_on():
            samples = _rocm_windows_adapter_engine_samples(_ALL_3D_ENGINES)
        if samples:
            pass
        elif luid is None:
            stdout = _rocm_windows_counter_stdout(
                ("util", "3D"), _rocm_windows_engine_counter_ps("*engtype_3D*")
            )
            if stdout is None:
                return None
            samples = [
                line.strip().rpartition("|")[::2]
                for line in stdout.splitlines()
                if "|" in line and line.strip() != "__NONE__"
            ]
        else:
            samples = _rocm_windows_adapter_engine_samples(luid)
            if samples is None:
                return None
        by_engine: dict[str, float] = {}
        for instance, raw in samples:
            name = instance.strip().lower()
            _, sep, engine_type = name.rpartition("engtype_")
            if not sep or (luid is None and engine_type != "3d"):
                continue
            if luid is not None and _engine_instance_luid(instance.strip()) != luid:
                continue
            try:
                value = float(raw.strip() if isinstance(raw, str) else raw)
            except (ValueError, TypeError):
                continue
            if value != value or value in (float("inf"), float("-inf")) or value < 0:
                continue
            # Processes on one engine add up; the adapter is as busy as its busiest engine.
            engine = re.search(r"_phys_\d+_eng_\d+_", name) if luid is not None else None
            key = engine.group(0) if engine else engine_type
            by_engine[key] = by_engine.get(key, 0.0) + value
        if not by_engine:
            return None
        return round(min(max(by_engine.values()), 100.0), 1)
    except Exception:
        return None


def _rocm_windows_d3dkmt_temperature_c(luid: Optional[int]) -> Optional[float]:
    """KMTQAITYPE_ADAPTERPERFDATA = 62; Temperature is ULONG deci-Celsius at offset 56 of 64."""
    if platform.system() != "Windows" or luid is None:
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class _Luid(ctypes.Structure):
            _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

        class _OpenAdapterFromLuid(ctypes.Structure):
            _fields_ = [("AdapterLuid", _Luid), ("hAdapter", wintypes.UINT)]

        class _QueryAdapterInfo(ctypes.Structure):
            _fields_ = [
                ("hAdapter", wintypes.UINT),
                ("Type", ctypes.c_int),
                ("pPrivateDriverData", ctypes.c_void_p),
                ("PrivateDriverDataSize", wintypes.UINT),
            ]

        gdi = ctypes.WinDLL("gdi32")
        opened = _OpenAdapterFromLuid()
        opened.AdapterLuid.LowPart = luid & 0xFFFFFFFF
        opened.AdapterLuid.HighPart = ctypes.c_int32(luid >> 32).value
        if gdi.D3DKMTOpenAdapterFromLuid(ctypes.byref(opened)) != 0:
            return None
        perf = ctypes.create_string_buffer(64)
        try:
            query = _QueryAdapterInfo(opened.hAdapter, 62, ctypes.cast(perf, ctypes.c_void_p), 64)
            if gdi.D3DKMTQueryAdapterInfo(ctypes.byref(query)) != 0:
                return None
        finally:
            gdi.D3DKMTCloseAdapter(ctypes.byref(wintypes.UINT(opened.hAdapter)))
        raw = int.from_bytes(perf.raw[56:60], "little")
        # 0 means the driver has no sensor.
        return round(raw / 10.0, 1) if 0 < raw <= 1500 else None
    except Exception:
        return None


_NPU_LUID_PS = (
    "$d=Get-PnpDevice -InstanceId 'PCI\\VEN_1022&DEV_17F0*' -PresentOnly"
    " -ErrorAction SilentlyContinue|Select-Object -First 1;"
    "if($d){(Get-PnpDeviceProperty -InstanceId $d.InstanceId"
    " -KeyName '{60b193cb-5276-4d0f-96fc-f173abad3ec6} 2' -ErrorAction SilentlyContinue).Data}"
)
_NPU_LOAD_TTL_S = 3.0
_NPU_LUID_TTL_S = 60.0
_npu_load_lock = threading.Lock()
_npu_hardware: Optional[Dict[str, Any]] = None
_npu_luid: Optional[int] = None
_npu_luid_at = float("-inf")
# (completed_at, spawn seconds, load)
_npu_load_cache: Optional[tuple[float, float, Optional[float]]] = None


def _npu_powershell_samples(luid: int) -> list[tuple[str, float]]:
    ps = (
        f"$s=(Get-Counter '\\GPU Engine(*luid_0x{luid >> 32:08x}_0x{luid & 0xFFFFFFFF:08x}*)"
        "\\Utilization Percentage' -ErrorAction SilentlyContinue).CounterSamples;"
        "if($s){$s|ForEach-Object{'{0}|{1}' -f $_.InstanceName,$_.CookedValue.ToString([cultureinfo]::InvariantCulture)}}else{'__NONE__'}"
    )
    stdout = _rocm_windows_counter_stdout_uncached(ps)
    if stdout is None:
        raise RuntimeError("GPU Engine counters unreadable")
    samples = []
    for line in stdout.splitlines():
        instance, sep, raw = line.strip().rpartition("|")
        if sep:
            try:
                samples.append((instance, float(raw)))
            except ValueError:
                continue
    return samples


def _npu_engine_load(luid: int) -> Optional[float]:
    # None is a query failure; an empty sample needs no second probe.
    samples = _rocm_windows_adapter_engine_samples(luid)
    if samples is None:
        samples = _npu_powershell_samples(luid)
    by_engine: dict[str, float] = {}
    for instance, value in samples:
        if _engine_instance_luid(instance) != luid:
            continue
        engine = re.search(r"_phys_\d+_eng_\d+_", instance)
        if engine is None or value != value or value == float("inf") or value < 0:
            continue
        by_engine[engine.group(0)] = by_engine.get(engine.group(0), 0.0) + value
    return round(min(max(by_engine.values()), 100.0), 1) if by_engine else None


def npu_load_percent() -> Optional[float]:
    global _npu_hardware, _npu_luid, _npu_luid_at, _npu_load_cache
    if platform.system() != "Windows":
        return None
    try:
        with _npu_load_lock:
            if _npu_hardware is None:
                from utils.hardware.npu import detect_amd_npu
                _npu_hardware = detect_amd_npu()
            if not _npu_hardware.get("supported"):
                return None
            now = time.monotonic()
            cached = _npu_load_cache
            if cached is not None and now - cached[0] < max(_NPU_LOAD_TTL_S, 4 * cached[1]):
                return cached[2]
            try:
                if _npu_luid is None and now - _npu_luid_at >= _NPU_LUID_TTL_S:
                    raw = (_rocm_windows_counter_stdout_uncached(_NPU_LUID_PS) or "").strip()
                    _npu_luid = int(raw) if raw.isdigit() and int(raw) else None
                    _npu_luid_at = now
                load = _npu_engine_load(_npu_luid) if _npu_luid is not None else None
            except Exception:
                load = _npu_luid = None
                _npu_luid_at = float("-inf")
            # An idle NPU lists no counters either, so a stale LUID is only rechecked now and then.
            if load is None and now - _npu_luid_at >= _NPU_LUID_TTL_S:
                _npu_luid = None
            done = time.monotonic()
            _npu_load_cache = (done, done - now, load)
            return load
    except Exception:
        return None


def _rocm_linux_sysfs_vram_gb() -> tuple[Optional[float], Optional[float]]:
    if platform.system() != "Linux":
        return None, None
    try:
        used_files = glob.glob("/sys/class/drm/card*/device/mem_info_vram_used")
        total_files = glob.glob("/sys/class/drm/card*/device/mem_info_vram_total")
        if not used_files or not total_files:
            return None, None
        used_bytes = sum(int(open(f, encoding = "utf-8").read().strip()) for f in used_files)
        total_bytes = sum(int(open(f, encoding = "utf-8").read().strip()) for f in total_files)
        if total_bytes == 0:
            return None, None
        return round(used_bytes / (1024**3), 2), round(total_bytes / (1024**3), 2)
    except Exception:
        return None, None


# AMD vendor id; NVIDIA's open driver also registers KFD nodes, which must take no ordinal.
_AMD_PCI_VENDOR_ID = 4098
_INTEL_PCI_VENDOR_ID = 0x8086


def _rocm_kfd_gpu_pci_ids() -> list[str]:
    """KFD GPUs in HIP device order (node id); [] if unreadable (fail closed)."""
    nodes: list[tuple[int, str]] = []
    try:
        node_dirs = glob.glob("/sys/class/kfd/kfd/topology/nodes/*")
    except Exception:
        return []
    for node_dir in node_dirs:
        m = re.fullmatch(r".*/(\d+)", node_dir)
        if m is None:
            continue
        props: dict[str, int] = {}
        try:
            with open(os.path.join(node_dir, "properties"), encoding = "utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) == 2:
                        try:
                            props[parts[0]] = int(parts[1])
                        except ValueError:
                            continue
        except (OSError, UnicodeDecodeError):
            return []  # unreadable node could be a GPU: fail closed, don't shift
        if props.get("simd_count", 0) <= 0:
            continue
        if props.get("vendor_id") != _AMD_PCI_VENDOR_ID:
            continue
        location_id = props.get("location_id")
        if location_id is None:
            return []
        domain = props.get("domain", 0)
        bus = (location_id >> 8) & 0xFF
        devfn = location_id & 0xFF
        bdf = f"{domain:04x}:{bus:02x}:{(devfn >> 3) & 0x1F:02x}.{devfn & 0x7}"
        nodes.append((int(m.group(1)), bdf))
    nodes.sort(key = lambda n: n[0])
    return [bdf for _node_id, bdf in nodes]


def _rocm_linux_amdgpu_cards() -> list[tuple[str, int, str]]:
    """May include cards ROCm hides, so check counts agree before mapping ordinals."""
    if platform.system() != "Linux":
        return []
    amd_cards: list[tuple[str, int, str]] = []
    try:
        for card_path in glob.glob("/sys/class/drm/card*"):
            m = re.fullmatch(r".*/card(\d+)", card_path)
            if m is None:
                continue
            dev_dir = os.path.join(card_path, "device")
            try:
                driver = os.path.basename(os.path.realpath(os.path.join(dev_dir, "driver")))
            except OSError:
                continue
            if driver != "amdgpu":
                continue
            try:
                bdf = os.path.basename(os.path.realpath(dev_dir))
            except OSError:
                bdf = ""
            amd_cards.append((bdf, int(m.group(1)), dev_dir))
    except Exception:
        return []
    amd_cards.sort(key = lambda c: (c[0], c[1]))
    return amd_cards


def _rocm_linux_sysfs_vram_by_pci_gb() -> dict[str, tuple[float, float]]:
    """Keyed by PCI address: a DRM card ordinal can be shifted relative to ROCm's."""
    if platform.system() != "Linux":
        return {}

    try:
        by_pci: dict[str, tuple[float, float]] = {}
        for bdf, _card_no, dev_dir in _rocm_linux_amdgpu_cards():
            if not bdf:
                continue
            try:
                with open(os.path.join(dev_dir, "mem_info_vram_used"), encoding = "utf-8") as f:
                    used_bytes = int(f.read().strip())
                with open(os.path.join(dev_dir, "mem_info_vram_total"), encoding = "utf-8") as f:
                    total_bytes = int(f.read().strip())
            except (OSError, ValueError):
                continue
            if total_bytes <= 0:
                continue
            by_pci[bdf.lower()] = (
                round(used_bytes / (1024**3), 2),
                round(total_bytes / (1024**3), 2),
            )
        return by_pci
    except Exception:
        return {}


def rocm_linux_kernel_free_mib(
    device: Any = None,
    *,
    module: Any = None,
    total_bytes: Optional[int] = None,
) -> Optional[int]:
    if platform.system() != "Linux":
        return None
    try:
        import torch

        if not (getattr(torch.version, "hip", None) or "rocm" in str(torch.__version__).lower()):
            return None
        mod = module if module is not None else torch.cuda
        index = mod.current_device() if device is None else device
        props = mod.get_device_properties(index)
        prefix = f"{int(props.pci_domain_id):04x}:{int(props.pci_bus_id):02x}:{int(props.pci_device_id):02x}."
        torch_total = int(total_bytes or mod.mem_get_info(index)[1])
        for bdf, _card_no, dev_dir in _rocm_linux_amdgpu_cards():
            if not bdf.lower().startswith(prefix):
                continue
            from core.inference.video_minimax_h3 import _sysfs_int, amdgpu_gtt_reading

            pools = ["vram"] + (["gtt"] if _rocm_props_unified_status(props) is True else [])
            totals = {p: _sysfs_int(Path(dev_dir, f"mem_info_{p}_total")) or 0 for p in pools}
            # min keeps the first of equal gaps: VRAM wins a size tie, as in the driver.
            pool = min(pools, key = lambda p: abs(totals[p] - torch_total))
            if not totals[pool] or abs(totals[pool] - torch_total) > 0.1 * torch_total:
                return None
            if pool == "vram":
                used = _sysfs_int(Path(dev_dir, "mem_info_vram_used"))
                return max(0, totals["vram"] - used) // (1024 * 1024)
            gtt_free, gtt_known = amdgpu_gtt_reading(bdf)
            return gtt_free // (1024 * 1024) if gtt_known and gtt_free is not None else None
        return None
    except Exception:
        return None


# Windows ROCm: hipMemGetInfo reports free==total, so read used from per-LUID counters.
_ROCM_WIN_ADAPTER_MIN_BYTES = 64 * 1024 * 1024


def _rocm_windows_perf_counter_vram_by_adapter(
    counter: str = "Dedicated Usage",
) -> Optional[list[tuple[str, float]]]:
    """(instance, used bytes) per LUID-named adapter, or None; only Dedicated Usage is safe for selecting adapters."""
    if platform.system() != "Windows":
        return None
    try:
        samples = _windows_gpu_memory_samples(counter) if _windows_gpu_pdh_on() else None
        if samples:
            return [(name.strip().lower(), used) for name, used in samples if used >= 0] or None
        ps = (
            f"$s=(Get-Counter '\\GPU Adapter Memory(*)\\{counter}'"
            " -ErrorAction SilentlyContinue).CounterSamples;"
            "if($s){$s|ForEach-Object{'{0}|{1}' -f $_.InstanceName,[int64]$_.CookedValue}}"
            "else{'__NONE__'}"
        )
        stdout = _rocm_windows_counter_stdout(("vram", counter), ps)
        if stdout is None:
            return None
        adapters: list[tuple[str, float]] = []
        for line in stdout.splitlines():
            line = line.strip()
            if not line or line == "__NONE__" or "|" not in line:
                continue
            instance, _, raw = line.rpartition("|")
            try:
                used = float(raw.strip())
            except (ValueError, TypeError):
                continue
            if used < 0:
                continue
            adapters.append((instance.strip(), used))
        return adapters or None
    except Exception:
        return None


_WINDOWS_DIRECTX_KEY = r"SOFTWARE\Microsoft\DirectX"


def _parse_adapter_luid(instance_name: str) -> Optional[int]:
    m = re.match(r"luid_0x([0-9a-f]+)_0x([0-9a-f]+)", instance_name.strip(), re.IGNORECASE)
    if m is None:
        return None
    try:
        return (int(m.group(1), 16) << 32) | int(m.group(2), 16)
    except ValueError:
        return None


# hipDeviceProp_tR0600 prefix: name[256], uuid[16], luid[8], node mask[4].
_HIP_PROPS_NAME = slice(0, 256)
_HIP_PROPS_LUID = slice(272, 280)
_HIP_PROPS_NODE_MASK = slice(280, 284)
# HIP writes the whole ~2 KiB struct, so the buffer must be oversized.
_HIP_PROPS_BUFFER_BYTES = 64 * 1024


def _rocm_windows_hip_adapter_ids(
    ordinals: list[int], names: list[str]
) -> Optional[list[tuple[int, int]]]:
    """Windows reassigns LUIDs on reboot or driver restart: compare only within one poll."""
    if platform.system() != "Windows" or not ordinals:
        return None
    try:
        import ctypes

        torch = sys.modules.get("torch")
        major = str(getattr(getattr(torch, "version", None), "hip", "")).split(".", 1)[0]
        kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
        kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
        kernel32.GetModuleHandleW.restype = ctypes.c_void_p
        # Use only a loaded module: LoadLibrary could pull in a different HIP runtime.
        hip = None
        for dll in dict.fromkeys(
            [f"amdhip64_{major}.dll" if major.isdigit() else "", "amdhip64.dll"]
        ):
            handle = kernel32.GetModuleHandleW(dll) if dll else None
            if handle:
                hip = ctypes.WinDLL(dll, handle = handle)
                break
        if hip is None:
            return None
        get_properties = hip.hipGetDevicePropertiesR0600
        get_properties.argtypes = [ctypes.c_void_p, ctypes.c_int]
        get_properties.restype = ctypes.c_int

        identities: list[tuple[int, int]] = []
        for ordinal, name in zip(ordinals, names):
            raw = ctypes.create_string_buffer(_HIP_PROPS_BUFFER_BYTES)
            if get_properties(ctypes.byref(raw), ordinal) != 0:
                return None
            blob = bytes(raw)
            if blob[_HIP_PROPS_NAME].rstrip(b"\x00").decode("utf-8", "replace") != name:
                logger.debug("HIP properties prefix did not read back ordinal %d", ordinal)
                return None
            luid_bytes = blob[_HIP_PROPS_LUID]
            if not any(luid_bytes):
                return None
            identities.append(
                (
                    int.from_bytes(luid_bytes, "little"),
                    int.from_bytes(blob[_HIP_PROPS_NODE_MASK], "little"),
                )
            )
        return identities
    except Exception as e:
        logger.debug("HIP adapter identity probe unavailable: %s", e)
        return None


def _match_adapter_used_by_hip_luid(
    adapters: list[tuple[str, float]], dev_meta: list[Dict[str, Any]]
) -> Optional[tuple[list[Optional[float]], float, list[Optional[int]]]]:
    """Ordinals are visible_ordinal, not list positions."""
    ordinals = [int(meta["visible_ordinal"]) for meta in dev_meta]
    identities = _rocm_windows_hip_adapter_ids(ordinals, [str(meta["name"]) for meta in dev_meta])
    if identities is None:
        return None

    useds_by_luid: dict[int, list[float]] = {}
    physes_by_luid: dict[int, set[int]] = {}
    for instance, used in adapters:
        luid = _parse_adapter_luid(instance)
        phys = re.search(r"_phys_(\d+)", instance, re.IGNORECASE)
        if luid is None or phys is None:
            continue
        index = int(phys.group(1))
        if index in physes_by_luid.setdefault(luid, set()):
            return None
        physes_by_luid[luid].add(index)
        useds_by_luid.setdefault(luid, []).append(used)

    positions_by_luid: dict[int, list[int]] = {}
    nodes_by_luid: dict[int, int] = {}
    for position, (luid, node_mask) in enumerate(identities):
        positions_by_luid.setdefault(luid, []).append(position)
        # A plain adapter reports no mask and is one node.
        nodes_by_luid[luid] = nodes_by_luid.get(luid, 0) + (bin(node_mask).count("1") or 1)

    assigned: list[Optional[float]] = [None] * len(dev_meta)
    whole_adapter: list[Optional[int]] = [None] * len(dev_meta)
    total_used = 0.0
    for luid, positions in positions_by_luid.items():
        useds = useds_by_luid.get(luid, [])
        # Counter count must equal node count, else readings are missing or belong to unowned nodes.
        if len(useds) != nodes_by_luid[luid]:
            return None
        used = float(sum(useds))
        # Bound by carve-out: against a unified APU's pool total no reading is out of range.
        capacity = sum(_adapter_counter_capacity(dev_meta[position]) for position in positions)
        if used > capacity:
            return None
        total_used += used
        if len(positions) == 1:
            assigned[positions[0]] = used
            # Mask bit i is node i; observed phys_N must match it, and a zero mask names nothing.
            named = {i for i in range(32) if identities[positions[0]][1] >> i & 1}
            # ROCm 7.14 on Windows sets mask 1 << physical index, so a single-node adapter is whole.
            physes = physes_by_luid.get(luid, set())
            if not named or named == physes or (nodes_by_luid[luid] == 1 and physes == {0}):
                whole_adapter[positions[0]] = luid
    return assigned, total_used, whole_adapter


_ADAPTER_NAME_NOISE = re.compile(r"\((?:tm|r)\)|[™®]", re.IGNORECASE)


def _normalize_adapter_name(name: str) -> str:
    """DirectX "AMD Radeon(TM) RX 6500 XT" and HIP "AMD Radeon RX6500 XT" differ in trademark marks and spaces."""
    return "".join(_ADAPTER_NAME_NOISE.sub(" ", name).split()).casefold()


def _parse_adapter_family_gfx(family: str) -> str:
    for token in str(family).split(":"):
        token = token.strip().lower()
        if re.fullmatch(r"gfx[0-9a-f]+", token):
            return token
    return ""


def _windows_amd_adapter_records_by_luid(
    vendor_id_filter: int = _AMD_PCI_VENDOR_ID, *, distinguish_failure: bool = False
) -> "dict[int, Dict[str, Any]] | None":
    """All or nothing: an incomplete LUID map looks complete at the join."""
    records = _windows_amd_adapter_records_or_none(vendor_id_filter)
    if records is None and not distinguish_failure:
        return {}
    return records


def _windows_amd_adapter_records_or_none(
    vendor_id_filter: int = _AMD_PCI_VENDOR_ID,
) -> "dict[int, Dict[str, Any]] | None":
    if platform.system() != "Windows":
        return None
    try:
        import winreg
    except ImportError:
        return None
    by_luid: dict[int, Dict[str, Any]] = {}
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _WINDOWS_DIRECTX_KEY) as dx_key:
            for index in range(winreg.QueryInfoKey(dx_key)[0]):
                subkey = winreg.EnumKey(dx_key, index)
                if not (subkey.startswith("{") and subkey.endswith("}")):
                    continue
                with winreg.OpenKey(dx_key, subkey) as adapter_key:
                    vendor_id, _ = winreg.QueryValueEx(adapter_key, "VendorId")
                    if int(vendor_id) != vendor_id_filter:
                        continue
                    luid, _ = winreg.QueryValueEx(adapter_key, "AdapterLuid")
                    description, _ = winreg.QueryValueEx(adapter_key, "Description")
                    try:
                        family, _ = winreg.QueryValueEx(adapter_key, "AdapterFamily")
                    except OSError:
                        family = ""
                    try:
                        driver_version, _ = winreg.QueryValueEx(adapter_key, "DriverVersion")
                    except OSError:
                        driver_version = None
                    dedicated_memory_bytes = 0
                    has_dedicated_memory = False
                    for value_name in ("DedicatedVideoMemory", "DedicatedSystemMemory"):
                        try:
                            value, _ = winreg.QueryValueEx(adapter_key, value_name)
                            value = int(value)
                            if value < 0:
                                raise ValueError(value)
                            dedicated_memory_bytes += value
                            has_dedicated_memory = True
                        except (OSError, TypeError, ValueError):
                            pass
                    try:
                        shared_memory, _ = winreg.QueryValueEx(adapter_key, "SharedSystemMemory")
                        shared_memory = int(shared_memory)
                    except (OSError, TypeError, ValueError):
                        shared_memory = None
                name = str(description).strip()
                if not name:
                    return None
                record = {"name": name}
                gfx = _parse_adapter_family_gfx(str(family))
                if gfx:
                    record["gfx"] = gfx
                if has_dedicated_memory:
                    record["dedicated_memory_bytes"] = dedicated_memory_bytes
                if shared_memory is not None and shared_memory > 0:
                    record["shared_memory_bytes"] = shared_memory
                driver = _parse_windows_driver_version(driver_version)
                if driver is not None:
                    record["driver_version"] = _format_driver_version(driver)
                by_luid[int(luid)] = record
    except Exception as e:
        logger.debug("DirectX adapter registry read declined: %s", e)
        return None
    return by_luid


# ROCm/TheRock#7221: idle RDNA4 eviction freezes multi-GPU Windows; bad from 26.5.1, fixed in 26.9.2.
_AMD_IDLE_EVICT_FIRST_BAD_DRIVER = (32, 0, 31007, 1017)
_AMD_IDLE_EVICT_FIXED_DRIVER = (32, 0, 32015, 2008)
_AMD_IDLE_EVICT_ISSUE_URL = "https://github.com/ROCm/TheRock/issues/7221"
_RDNA4_ADAPTER_NAME = re.compile(r"\bRX\s*90[67]0\b|\bR9[67]00D?\b", re.IGNORECASE)
_amd_driver_check_lock = threading.Lock()
_amd_driver_check_started = False
_amd_driver_notice: Optional[Dict[str, Any]] = None


def _parse_windows_driver_version(value: Any) -> Optional[tuple[int, int, int, int]]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        if not 0 < value < 1 << 64:
            return None
        return tuple((value >> shift) & 0xFFFF for shift in (48, 32, 16, 0))
    m = re.fullmatch(r"\s*(\d+)\.(\d+)\.(\d+)\.(\d+)\s*", str(value or ""))
    return tuple(int(part) for part in m.groups()) if m else None


def _format_driver_version(version: tuple[int, ...]) -> str:
    return ".".join(str(part) for part in version)


def _is_rdna4_adapter(device: Dict[str, Any]) -> bool:
    gfx = str(device.get("gfx") or "").lower()
    if gfx:
        # gfx1250 is Instinct, so not a bare gfx12 prefix.
        return gfx.startswith("gfx120")
    return bool(_RDNA4_ADAPTER_NAME.search(str(device.get("name") or "")))


def amd_driver_idle_evict_notice(devices: list[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    flagged = []
    for device in devices:
        if device.get("vendor") != "amd" or not _is_rdna4_adapter(device):
            continue
        version = _parse_windows_driver_version(device.get("driver_version"))
        if (
            version is not None
            and _AMD_IDLE_EVICT_FIRST_BAD_DRIVER <= version < _AMD_IDLE_EVICT_FIXED_DRIVER
        ):
            flagged.append((device, _format_driver_version(version)))
    if not flagged:
        return None
    driver_version = flagged[0][1]
    return {
        "message": (
            f"AMD driver {driver_version} has a known bug that can freeze Windows when an AMD "
            "GPU sits idle, most often with more than one GPU. Update to Adrenalin 26.9.2 or later."
        ),
        "driver_version": driver_version,
        "devices": [device.get("name") for device, _ in flagged],
        "gpu_count": len(devices),
        "severity": "critical" if len(devices) > 1 else "warning",
        "link": _AMD_IDLE_EVICT_ISSUE_URL,
    }


def _windows_live_amd_driver_versions() -> Optional[list[tuple[str, str]]]:
    """WMI is read live because the DirectX registry keeps records of removed cards."""
    if platform.system() != "Windows":
        return None
    try:
        ps = (
            "$ErrorActionPreference='Stop';"
            "(Get-CimInstance Win32_VideoController"
            " | Where-Object { $_.PNPDeviceID -like 'PCI\\VEN_1002*' }"
            ' | ForEach-Object { $_.Name + "`t" + $_.DriverVersion }) -join "`n"'
        )
        r = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 10,
            **_hidden_console_kwargs(),
        )
    except (OSError, subprocess.SubprocessError) as e:
        logger.debug("Live AMD driver version scan failed: %s", e)
        return None
    if r.returncode != 0:
        return None
    versions = []
    for line in (r.stdout or "").splitlines():
        name, _, version = line.partition("\t")
        if name.strip() and version.strip():
            versions.append((name.strip(), version.strip()))
    return versions


def _check_amd_driver_idle_evict() -> None:
    global _amd_driver_notice
    try:
        records = [{"vendor": "amd", **r} for r in _windows_amd_adapter_records_by_luid().values()]
        if amd_driver_idle_evict_notice(records) is None:
            return
        live = _windows_live_amd_driver_versions()
        if live is None:
            return
        rows = []
        for d in get_physical_gpu_inventory().get("devices") or []:
            if d.get("vendor") == "amd":
                match = _claim_live_adapter(d.get("name"), [name for name, _ in live])
                d = {**d, "driver_version": live.pop(match)[1] if match is not None else None}
            rows.append(d)
        notice = amd_driver_idle_evict_notice(rows)
    except Exception as e:
        logger.debug("AMD driver idle-eviction check failed: %s", e)
        return
    _amd_driver_notice = notice
    if notice is not None:
        logger.warning("%s See %s", notice["message"], notice["link"])


def start_amd_driver_check() -> None:
    global _amd_driver_check_started
    if platform.system() != "Windows":
        return
    with _amd_driver_check_lock:
        if _amd_driver_check_started:
            return
        _amd_driver_check_started = True
    try:
        threading.Thread(
            target = _check_amd_driver_idle_evict, name = "amd-driver-check", daemon = True
        ).start()
    except Exception as e:
        logger.debug("Could not start the AMD driver check: %s", e)


def amd_driver_warning_report() -> Dict[str, Any]:
    notice = _amd_driver_notice
    return {"driver_warning": dict(notice)} if notice else {}


def _windows_rocm_shared_pool_host_gb_by_index(devices: list[Dict[str, Any]]) -> Dict[int, float]:
    if platform.system() != "Windows":
        return {}
    records = list(_windows_amd_adapter_records_by_luid().values())
    shared_positions = [
        position for position, device in enumerate(devices) if device.get("shared_memory")
    ]
    gfx_available = (
        bool(records)
        and all(record.get("gfx") for record in records)
        and all(devices[position].get("_rocm_gfx") for position in shared_positions)
    )
    candidates_by_position: dict[int, set[int]] = {}
    for position in shared_positions:
        device = devices[position]
        device_name = _normalize_adapter_name(str(device.get("name", "")))
        device_gfx = _parse_adapter_family_gfx(str(device.get("_rocm_gfx", "")))
        candidates: set[int] = set()
        for record_position, record in enumerate(records):
            record_name = _normalize_adapter_name(str(record.get("name", "")))
            record_gfx = _parse_adapter_family_gfx(str(record.get("gfx", "")))
            name_matches = bool(device_name) and device_name == record_name
            if name_matches and device_gfx and record_gfx and device_gfx != record_gfx:
                name_matches = False
            gfx_matches = gfx_available and bool(device_gfx) and device_gfx == record_gfx
            if name_matches or gfx_matches:
                candidates.add(record_position)
        if candidates:
            candidates_by_position[position] = candidates

    dedicated_bytes_by_position: dict[int, int] = {}
    remaining_positions = set(candidates_by_position)
    while remaining_positions:
        first = remaining_positions.pop()
        component_positions = {first}
        component_records = set(candidates_by_position[first])
        while True:
            connected = {
                position
                for position in remaining_positions
                if candidates_by_position[position] & component_records
            }
            if not connected:
                break
            remaining_positions -= connected
            component_positions |= connected
            for position in connected:
                component_records |= candidates_by_position[position]
        if len(component_records) < len(component_positions):
            continue
        record_owner: dict[int, int] = {}

        def assign_record(position: int, seen: set[int]) -> bool:
            for record_position in candidates_by_position[position]:
                if record_position not in component_records or record_position in seen:
                    continue
                seen.add(record_position)
                owner = record_owner.get(record_position)
                if owner is None or assign_record(owner, seen):
                    record_owner[record_position] = position
                    return True
            return False

        if not all(assign_record(position, set()) for position in component_positions):
            continue
        try:
            dedicated_values = {
                int(records[record_position]["dedicated_memory_bytes"])
                for record_position in component_records
            }
        except (KeyError, TypeError, ValueError):
            continue
        if len(dedicated_values) != 1:
            continue
        dedicated_bytes = dedicated_values.pop()
        if dedicated_bytes < 0:
            continue
        for position in component_positions:
            dedicated_bytes_by_position[position] = dedicated_bytes

    host_gb_by_index: Dict[int, float] = {}
    for position, dedicated_bytes in dedicated_bytes_by_position.items():
        device = devices[position]
        index = device.get("index")
        total_gb = float(device.get("total_gb") or 0.0)
        dedicated_gb = float(dedicated_bytes) / (1024**3)
        if not isinstance(index, int) or total_gb <= 0 or not (0 <= dedicated_gb <= total_gb):
            continue
        host_gb_by_index[index] = round(total_gb - dedicated_gb, 2)
    return host_gb_by_index


def _adapter_counter_capacity(meta: Dict[str, Any]) -> float:
    """Dedicated Usage fills only the carve-out: rank or bound counters by this, never total_bytes."""
    return float(meta.get("dedicated_bytes", meta["total_bytes"]))


def _attribute_adapter_useds_by_key(
    useds_by_key: dict[str, list[float]],
    positions_by_key: dict[str, list[int]],
    dev_meta: list[Dict[str, Any]],
) -> Optional[tuple[list[Optional[float]], float]]:
    """Devices sharing a key stay unknown but count in the total."""
    assigned: list[Optional[float]] = [None] * len(dev_meta)
    total_used = 0.0
    for key, positions in positions_by_key.items():
        useds = useds_by_key.get(key, [])
        if len(useds) != len(positions):
            return None
        by_capacity = sorted(positions, key = lambda p: -_adapter_counter_capacity(dev_meta[p]))
        for used, position in zip(sorted(useds, reverse = True), by_capacity):
            if used > _adapter_counter_capacity(dev_meta[position]):
                return None
            total_used += used
        if len(positions) == 1:
            assigned[positions[0]] = useds[0]
    return assigned, total_used


def _match_adapter_used_by_luid(
    adapters: list[tuple[str, float]], dev_meta: list[Dict[str, Any]]
) -> Optional[tuple[list[Optional[float]], float]]:
    """The "driver too old" case has no DirectX records."""
    records = _windows_amd_adapter_records_by_luid()
    if not records:
        return None

    useds_by_luid: dict[int, list[float]] = {}
    for instance, used in adapters:
        luid = _parse_adapter_luid(instance)
        if luid is not None and luid in records:
            useds_by_luid.setdefault(luid, []).append(used)

    best: Optional[tuple[list[Optional[float]], float]] = None
    best_resolved = -1

    for field, record_key, device_key in (
        (
            "name",
            lambda record: _normalize_adapter_name(record["name"]),
            lambda meta: _normalize_adapter_name(str(meta.get("name", ""))),
        ),
        (
            "gfx",
            lambda record: record["gfx"],
            lambda meta: _parse_adapter_family_gfx(str(meta.get("gfx", ""))),
        ),
    ):
        if not all(record.get(field) for record in records.values()):
            continue
        useds_by_key: dict[str, list[float]] = {}
        for luid, useds in useds_by_luid.items():
            useds_by_key.setdefault(record_key(records[luid]), []).extend(useds)
        positions_by_key: dict[str, list[int]] = {}
        for position, meta in enumerate(dev_meta):
            positions_by_key.setdefault(device_key(meta), []).append(position)
        if "" in positions_by_key:
            continue
        # Unplaced AMD usage means the key is unreliable and may hand over a hidden card's bytes.
        if set(useds_by_key) - set(positions_by_key):
            continue
        matched = _attribute_adapter_useds_by_key(useds_by_key, positions_by_key, dev_meta)
        if matched is not None:
            # Unresolved same-keyed cards don't end the search (#7452).
            resolved = sum(used is not None for used in matched[0])
            if resolved == len(dev_meta):
                return matched
            if resolved > best_resolved:
                best, best_resolved = matched, resolved
    return best


def _match_adapter_used_to_devices(
    adapter_useds: list[float], device_totals: list[float]
) -> list[Optional[float]]:
    """device_totals must be dedicated, never unified totals."""
    n = len(device_totals)
    if n == 0:
        return []
    useds = sorted(adapter_useds, reverse = True)
    ranked_positions = sorted(range(n), key = lambda i: -device_totals[i])
    ranked_totals = [device_totals[pos] for pos in ranked_positions]
    assigned: list[Optional[float]]
    # Extra counters mean a hidden/display adapter; check this before the noise filter.
    if len(useds) > n:
        non_trivial = [u for u in useds if u >= _ROCM_WIN_ADAPTER_MIN_BYTES]
        if len(non_trivial) != n:
            return [None] * n
        dropped = [u for u in useds if u < _ROCM_WIN_ADAPTER_MIN_BYTES]
        useds = non_trivial
        ranked_useds = [useds[rank] for rank in range(n)]
        # Don't clamp: usage above its ranked capacity belongs to a hidden larger GPU.
        for rank in range(n):
            if ranked_useds[rank] > ranked_totals[rank]:
                return [None] * n
        # Other counters must be EXACTLY zero: a sub-floor one may be the idle visible card.
        if n == 1 and all(u == 0 for u in dropped):
            return [min(ranked_useds[0], device_totals[0])]
        assigned = [None] * n
        for rank, pos in enumerate(ranked_positions):
            if rank + 1 < n and ranked_useds[rank] > ranked_totals[rank + 1]:
                assigned[pos] = min(ranked_useds[rank], device_totals[pos])
        return assigned
    ranked_useds = [useds[rank] if rank < len(useds) else 0.0 for rank in range(n)]
    # Ambiguous if a larger usage also fits the next smaller card, so the two could swap.
    for rank in range(n - 1):
        upper, lower = ranked_useds[rank], ranked_useds[rank + 1]
        if upper > lower and upper <= ranked_totals[rank + 1]:
            return [None] * n
    assigned = [None] * n
    for rank, pos in enumerate(ranked_positions):
        if rank < len(useds):
            assigned[pos] = min(useds[rank], device_totals[pos])
    return assigned


def _rocm_windows_aggregate_used_bytes(
    adapter_useds: list[float], device_totals: list[float]
) -> Optional[float]:
    """device_totals must be dedicated, never unified (#7452)."""
    n = len(device_totals)
    if n == 0 or not adapter_useds:
        return None
    if len(adapter_useds) != n:
        return None
    useds = sorted(adapter_useds, reverse = True)
    ranked_totals = sorted(device_totals, reverse = True)
    for rank in range(n):
        if useds[rank] > ranked_totals[rank]:
            return None
    return float(sum(useds))


def _rocm_windows_unified_used_bytes(
    dedicated: Optional[list[tuple[str, float]]] = None,
) -> Optional[float]:
    """Unified APU: Dedicated Usage saturates at the carve-out, so add Shared Usage."""
    if dedicated is None:
        dedicated = _rocm_windows_perf_counter_vram_by_adapter()
    if not dedicated:
        return None
    candidates = [
        (instance, used) for instance, used in dedicated if used >= _ROCM_WIN_ADAPTER_MIN_BYTES
    ]
    if len(candidates) != 1:
        return None
    instance, dedicated_used = candidates[0]
    shared = _rocm_windows_perf_counter_vram_by_adapter("Shared Usage")
    # A failed Shared query is not zero; overstated free memory causes OOM.
    if shared is None:
        return None
    shared_used = next((used for name, used in shared if name == instance), 0.0)
    # A negative counter is broken and would publish free above total.
    if dedicated_used < 0.0 or shared_used < 0.0:
        return None
    return dedicated_used + shared_used


def _rocm_windows_unified_used_bytes_for_luid(
    luid: int, dedicated: list[tuple[str, float]], total_bytes: float
) -> Optional[float]:
    shared = _rocm_windows_perf_counter_vram_by_adapter("Shared Usage")
    if shared is None:
        return None
    used = 0.0
    for instance, value in (*dedicated, *shared):
        if _parse_adapter_luid(instance) == luid:
            if value < 0.0:
                return None
            used += value
    return max(0.0, min(used, total_bytes))


def _rocm_windows_per_device_vram(
    device_indices: list[int], adapters: Optional[list[tuple[str, float]]] = None
) -> tuple[list[Dict[str, Any]], Optional[float]]:
    if platform.system() != "Windows":
        return [], None
    mod, _ = _torch_get_device_module()
    if mod is None:
        return [], None
    # Use torch properties: mem_get_info reports free==total here, zeroing used.
    dev_meta: list[Dict[str, Any]] = []
    for ordinal, phys_idx in enumerate(device_indices):
        try:
            props = mod.get_device_properties(ordinal)
            total_bytes = int(props.total_memory)
            dedicated_bytes = total_bytes
            # On a unified-memory APU, total_memory can be just the carve-out.
            total_is_pool = False
            # True only if the driver confirmed the total spans the pool, not merely "not widened".
            pool_confirmed = False
            # Probe only positively unified parts: mem_get_info permanently takes ~612 MiB of context.
            unified = False
            try:
                unified = _rocm_props_are_positively_unified(props)
                if unified and hasattr(mod, "mem_get_info"):
                    pool_bytes = int(mod.mem_get_info(ordinal)[1])
                    # >= on purpose: HIP's two totals are one variable in clr, so equality is normal.
                    pool_confirmed = pool_bytes >= total_bytes
                    # Never shrink the total: this path has a used figure, which would exceed 100%.
                    if pool_bytes > total_bytes:
                        logger.debug(
                            "ROCm unified memory: ordinal %d total %.2f -> %.2f GB (driver pool)",
                            ordinal,
                            total_bytes / (1024**3),
                            pool_bytes / (1024**3),
                        )
                        total_bytes = pool_bytes
                        total_is_pool = True
            except Exception as e:
                logger.debug("ROCm APU driver total failed for ordinal %d: %s", ordinal, e)
            dev_meta.append(
                {
                    "index": phys_idx,
                    "visible_ordinal": ordinal,
                    "name": props.name,
                    "total_bytes": total_bytes,
                    "dedicated_bytes": dedicated_bytes,
                    "gfx": str(getattr(props, "gcnArchName", "") or ""),
                    "total_is_pool": total_is_pool,
                    # Whether Shared Usage counts depends on the part being unified, not on widening.
                    "positively_unified": unified,
                    "pool_confirmed": pool_confirmed,
                }
            )
        except Exception as e:
            logger.debug("torch property probe failed for ordinal %d: %s", ordinal, e)
    if not dev_meta:
        return [], None

    if adapters is None:
        adapters = _rocm_windows_perf_counter_vram_by_adapter()
    aggregate_gb: Optional[float] = None
    whole_adapter: list[Optional[int]] = [None] * len(dev_meta)
    by_hip = None
    if adapters:
        by_hip = _match_adapter_used_by_hip_luid(adapters, dev_meta)
        by_identity: Optional[tuple[list[Optional[float]], float]] = None
        if by_hip is not None:
            assigned, aggregate_bytes, whole_adapter = by_hip
            by_identity = (assigned, aggregate_bytes)
        else:
            by_identity = _match_adapter_used_by_luid(adapters, dev_meta)
        if by_identity is not None:
            assigned, aggregate_bytes = by_identity
        else:
            adapter_useds = [used for _, used in adapters]
            totals = [_adapter_counter_capacity(d) for d in dev_meta]
            assigned = _match_adapter_used_to_devices(adapter_useds, totals)
            aggregate_bytes = _rocm_windows_aggregate_used_bytes(adapter_useds, totals)
        if aggregate_bytes is not None:
            aggregate_gb = round(aggregate_bytes / (1024**3), 2)
    else:
        assigned = [None] * len(dev_meta)

    # Engine and temperature reads need only HIP's LUID, even if counters fail (#18005).
    engine_luid = whole_adapter
    if by_hip is None:
        identities = _rocm_windows_hip_adapter_ids(
            [int(meta["visible_ordinal"]) for meta in dev_meta],
            [str(meta["name"]) for meta in dev_meta],
        )
        # A _phys_N above 0 means a linked adapter that HIP shows only partly.
        linked = {
            luid
            for instance, _ in adapters or []
            if (luid := _parse_adapter_luid(instance)) is not None
            and re.search(r"_phys_(?!0(?!\d))\d+", instance, re.IGNORECASE)
        }
        if identities is not None and len({luid for luid, _ in identities}) == len(identities):
            engine_luid = [
                None if node_mask & (node_mask - 1) or luid in linked else luid
                for luid, node_mask in identities
            ]

    # Pool-sized totals need Dedicated+Shared used; Dedicated alone saturates (#9362).
    pool_scoped = [
        m["total_is_pool"] or (m["positively_unified"] and m["pool_confirmed"]) for m in dev_meta
    ]
    if any(pool_scoped):
        only = dev_meta[0] if len(dev_meta) == 1 else None
        # Empty adapters may mean a failed query: don't rerun it. A nonzero sub-floor row may be the visible APU.
        wants_sum = only is not None and pool_scoped[0] and only["positively_unified"]
        placeholders_only = bool(adapters) and all(
            used == 0 for _, used in adapters if used < _ROCM_WIN_ADAPTER_MIN_BYTES
        )
        unified_used = (
            _rocm_windows_unified_used_bytes(adapters) if wants_sum and placeholders_only else None
        )
        if unified_used is not None:
            # This sum bypasses the matcher's clamp; unclamped it could publish negative free.
            unified_used = max(0.0, min(unified_used, float(only["total_bytes"])))
        assigned = [
            (unified_used if scoped else used) for scoped, used in zip(pool_scoped, assigned)
        ]
        if only is None:
            # Beside another GPU only HIP's LUID says which counters are the iGPU's (#8942).
            for position, luid in enumerate(whole_adapter):
                meta = dev_meta[position]
                if pool_scoped[position] and meta["positively_unified"] and luid is not None:
                    assigned[position] = _rocm_windows_unified_used_bytes_for_luid(
                        luid, adapters, float(meta["total_bytes"])
                    )
        if only is not None:
            aggregate_gb = round(unified_used / (1024**3), 2) if unified_used is not None else None
        else:
            aggregate_gb = (
                round(sum(assigned) / (1024**3), 2)
                if all(used is not None for used in assigned)
                else None
            )

    devices: list[Dict[str, Any]] = []
    for meta, used_bytes, luid in zip(dev_meta, assigned, engine_luid):
        total_gb = round(meta["total_bytes"] / (1024**3), 2)
        used_gb = round(used_bytes / (1024**3), 2) if used_bytes is not None else None
        devices.append(
            {
                "index": meta["index"],
                "visible_ordinal": meta["visible_ordinal"],
                "name": meta["name"],
                "used_gb": used_gb,
                "total_gb": total_gb,
                # Internal: filters the engine counters. Never served.
                "luid": luid,
            }
        )
    return devices, aggregate_gb


def _rocm_windows_device_payload_entry(
    device: DeviceType, dev: Dict[str, Any], gpu_util_pct: Optional[float]
) -> Dict[str, Any]:
    total_gb = dev["total_gb"]
    used_gb = dev["used_gb"]
    return {
        "available": True,
        "backend": _backend_label(device),
        "index": dev["index"],
        "visible_ordinal": dev["visible_ordinal"],
        "name": dev.get("name", "Unknown"),
        "gpu_utilization_pct": gpu_util_pct,
        "temperature_c": _rocm_windows_d3dkmt_temperature_c(dev.get("luid")),
        "vram_used_gb": used_gb,
        "vram_total_gb": total_gb,
        "vram_utilization_pct": round((used_gb / total_gb) * 100, 1)
        if total_gb and total_gb > 0 and used_gb is not None
        else None,
        "power_draw_w": None,
        "power_limit_w": None,
        "power_utilization_pct": None,
    }


def _gpu_utilization_payload(
    device: DeviceType, devices: list[Dict[str, Any]], **metadata: Any
) -> Dict[str, Any]:
    backend = _backend_label(device)
    normalized = []
    for ordinal, raw in enumerate(devices):
        dev = dict(raw)
        dev.setdefault("available", True)
        dev.setdefault("backend", backend)
        if dev.get("visible_ordinal") is None:
            dev["visible_ordinal"] = ordinal
        normalized.append(dev)

    normalized.sort(key = lambda dev: dev.get("visible_ordinal", dev.get("index", 0)))
    payload: Dict[str, Any] = {
        "available": bool(normalized),
        "backend": backend,
        "devices": normalized,
    }
    payload.update(metadata)
    if normalized:
        payload.update(normalized[0])
        payload["available"] = True
        payload["backend"] = normalized[0].get("backend", backend)
        payload["devices"] = normalized
    return payload


def get_gpu_utilization() -> Dict[str, Any]:
    device = get_device()

    if device == DeviceType.XPU:
        result = get_visible_gpu_utilization()
        return _gpu_utilization_payload(
            device,
            result.get("devices", []),
            parent_visible_gpu_ids = result.get("parent_visible_gpu_ids", []),
            index_kind = result.get("index_kind"),
        )

    if device == DeviceType.CUDA:
        parent_visible_spec = _get_parent_visible_gpu_spec()
        if not IS_ROCM and parent_visible_spec.get("index_kind") == "cuda_device":
            result = get_visible_gpu_utilization()
            if result.get("index_kind") == "cuda_device":
                return _gpu_utilization_payload(
                    device,
                    result.get("devices", []),
                    parent_visible_gpu_ids = result.get("parent_visible_gpu_ids", []),
                    index_kind = "cuda_device",
                )
        result = _smi_visible_utilization(parent_visible_spec)
        if result is not None and "devices" in result:
            devices = result["devices"]
            numeric_ids = parent_visible_spec.get("numeric_ids")
            if IS_ROCM and numeric_ids is not None:
                _reconcile_rocm_unified_memory(result, numeric_ids)
            elif not IS_ROCM:
                _reconcile_cuda_integrated_memory(result, numeric_ids)

            return _gpu_utilization_payload(
                device,
                devices,
                backend_cuda_visible_devices = result.get("backend_cuda_visible_devices"),
                parent_visible_gpu_ids = result.get("parent_visible_gpu_ids", []),
                index_kind = result.get("index_kind"),
            )

        # Fallback Windows ROCm: per-adapter VRAM, so each visible GPU is shown (#7072).
        if IS_ROCM and platform.system() == "Windows":
            _win_ids = _get_parent_visible_gpu_spec().get("numeric_ids")
            if not _win_ids:
                _win_ids = list(range(_torch_get_physical_gpu_count() or 0))
            _win_devices, _win_aggregate = _rocm_windows_per_device_vram(_win_ids)
            if _win_devices:
                _rocm_windows_pdh_prune(
                    {_wd["luid"] for _wd in _win_devices if _wd.get("luid") is not None}
                )
                # Without a LUID, only a lone GPU may take the host-wide 3D sum.
                return _gpu_utilization_payload(
                    device,
                    [
                        _rocm_windows_device_payload_entry(
                            device,
                            _wd,
                            _rocm_windows_perf_counter_gpu_util_pct(_wd.get("luid"))
                            if _wd.get("luid") is not None or len(_win_devices) == 1
                            else None,
                        )
                        for _wd in _win_devices
                    ],
                    vram_used_gb_aggregate = _win_aggregate,
                )

        if (
            IS_ROCM
            and platform.system() == "Linux"
            and not _rocm_unmasked_inventory_mismatch(check_sysfs = True)
        ):
            _linux_used, _linux_total = _rocm_linux_sysfs_vram_gb()
            if _linux_used is not None and _linux_total is not None:
                _linux_util = _rocm_linux_sysfs_gpu_busy_pct()
                _linux_temp = _rocm_linux_sysfs_temp_c()
                _linux_power = _rocm_linux_sysfs_power_w()
                return _gpu_utilization_payload(
                    device,
                    [
                        {
                            "available": True,
                            "backend": _backend_label(device),
                            "index": 0,
                            "visible_ordinal": 0,
                            "gpu_utilization_pct": _linux_util,
                            "temperature_c": _linux_temp,
                            "vram_used_gb": _linux_used,
                            "vram_total_gb": _linux_total,
                            "vram_utilization_pct": round((_linux_used / _linux_total) * 100, 1)
                            if _linux_total > 0
                            else None,
                            "power_draw_w": _linux_power,
                            "power_limit_w": None,
                            "power_utilization_pct": None,
                        }
                    ],
                )

        _visible_spec = _get_parent_visible_gpu_spec()
        _numeric_ids = _visible_spec.get("numeric_ids") or []
        if not _numeric_ids:
            visible_count = _torch_get_physical_gpu_count() or 0
            _numeric_ids = list(range(visible_count))

        _torch_devices = _torch_get_per_device_info(_numeric_ids)
        if _torch_devices:
            gpu_array = []
            for _td in _torch_devices:
                _total = _td["total_gb"]
                _used = _td["used_gb"]
                gpu_array.append(
                    {
                        "available": True,
                        "backend": _backend_label(device),
                        "index": _td["index"],
                        "name": _td.get("name", "Unknown"),
                        "gpu_utilization_pct": None,
                        "temperature_c": None,
                        "vram_used_gb": _used,
                        "vram_total_gb": _total,
                        "vram_utilization_pct": round((_used / _total) * 100, 1)
                        if _total > 0 and _used is not None
                        else None,
                        "power_draw_w": None,
                        "power_limit_w": None,
                        "power_utilization_pct": None,
                    }
                )
            _split_cuda_rows_without_smi(gpu_array, _numeric_ids)
            return _gpu_utilization_payload(device, gpu_array)

    if device == DeviceType.MLX:
        try:
            import psutil
            agx = _read_apple_gpu_stats()
            total_bytes = psutil.virtual_memory().total
        except Exception as e:
            logger.error(f"Error getting MLX GPU utilization: {e}")
            return {"available": False, "backend": device.value, "devices": [], "error": str(e)}

        allocated_bytes = agx.get("vram_used_bytes", 0) or 0
        vram_used_gb = allocated_bytes / (1024**3)
        total_gb = total_bytes / (1024**3)

        try:
            from core.training import get_training_backend

            tb = get_training_backend()
            tb_progress = getattr(tb, "_progress", None)
            if tb_progress is not None and getattr(tb_progress, "is_training", False):
                tb_peak = getattr(tb_progress, "peak_memory_gb", None)
                if tb_peak is not None and tb_peak > 0:
                    vram_used_gb = float(tb_peak)
        except Exception:
            pass

        from . import apple

        return _gpu_utilization_payload(
            device,
            [
                {
                    "available": True,
                    "backend": device.value,
                    "index": 0,
                    "visible_ordinal": 0,
                    "gpu_utilization_pct": agx.get("utilization_pct") if agx else None,
                    "temperature_c": apple.read_gpu_temperature_c(),
                    "vram_used_gb": round(vram_used_gb, 2),
                    "vram_total_gb": round(total_gb, 2),
                    "vram_utilization_pct": round((vram_used_gb / total_gb) * 100, 1)
                    if total_gb > 0
                    else None,
                    "power_draw_w": apple.read_gpu_power_w(),
                    "power_limit_w": None,
                    "power_utilization_pct": None,
                }
            ],
        )

    mem = get_gpu_memory_info()
    if device != DeviceType.CPU and mem.get("available"):
        return _gpu_utilization_payload(
            device,
            [
                {
                    "available": True,
                    "backend": _backend_label(device),
                    "index": mem.get("device", 0),
                    "visible_ordinal": 0,
                    "gpu_utilization_pct": None,
                    "temperature_c": None,
                    "vram_used_gb": round(mem.get("allocated_gb", 0), 2),
                    "vram_total_gb": round(mem.get("total_gb", 0), 2),
                    "vram_utilization_pct": round(mem.get("utilization_pct", 0), 1),
                    "power_draw_w": None,
                    "power_limit_w": None,
                    "power_utilization_pct": None,
                }
            ],
        )

    return {"available": False, "backend": _backend_label(device), "devices": []}


def _apply_unified_memory_correction(
    device_metrics: Dict[str, Any], torch_info: Dict[str, Any]
) -> None:
    torch_total_gb = torch_info["total_gb"]
    torch_used_gb = torch_info.get("used_gb")
    smi_total_gb = device_metrics.get("vram_total_gb") or 0.0
    # Keep torch's larger total even if used is None, as on Windows ROCm.
    if torch_total_gb > smi_total_gb:
        device_metrics["vram_total_gb"] = torch_total_gb
        if torch_used_gb is not None:
            device_metrics["vram_used_gb"] = torch_used_gb
        _used_for_pct = device_metrics.get("vram_used_gb")
        device_metrics["vram_utilization_pct"] = (
            round((_used_for_pct / torch_total_gb) * 100, 1)
            if torch_total_gb > 0 and _used_for_pct is not None
            else None
        )
        logger.debug(
            "ROCm unified memory: adopted torch mem_get_info total (%.2f GB) over "
            "amd-smi (%.2f GB) for device %s",
            torch_total_gb,
            smi_total_gb,
            torch_info.get("index"),
        )


def _reconcile_rocm_unified_memory(utilization: Dict[str, Any], device_indices: list[int]) -> None:
    """amd-smi shows only the dedicated slice while torch sees the full GTT pool."""
    torch_devices = _torch_get_per_device_info(device_indices)
    if not torch_devices:
        return
    torch_by_index = {td["index"]: td for td in torch_devices}
    for dev in utilization.get("devices", []):
        td = torch_by_index.get(dev.get("index"))
        if td is None:
            continue
        _apply_unified_memory_correction(dev, td)


def _cuda_join_is_unsafe(device_indices: Optional[list[int]]) -> bool:
    """FASTEST_FIRST order can differ from PCI order."""
    if not device_indices:
        return False
    return not _cuda_order_matches_smi()


def _integrated_cuda_inventory(
    device_indices: Optional[list[int]],
) -> tuple[Dict[Any, Dict[str, Any]], str]:
    if device_indices is None:
        ordinals = list(range(_torch_get_physical_gpu_count() or 0))
        if not ordinals:
            return {}, "visible_ordinal"
        return {
            td["visible_ordinal"]: td for td in _torch_get_device_inventory(ordinals)
        }, "visible_ordinal"
    if _cuda_join_is_unsafe(device_indices):
        return {}, "index"
    inventory = _torch_get_device_inventory(
        device_indices if device_indices else list(range(_torch_get_physical_gpu_count() or 0))
    )
    return {td["index"]: td for td in inventory}, "index"


_INTEGRATED_TOTAL_ADOPT_FRACTION = 0.01
_INTEGRATED_TOTAL_ADOPT_FLOOR_GB = 0.0625


def _integrated_total_is_understated(
    cli_total_gb: Optional[float], torch_total_gb: Optional[float]
) -> bool:
    if torch_total_gb is None or torch_total_gb <= 0:
        return False
    if cli_total_gb is None:
        return True
    return torch_total_gb - cli_total_gb > max(
        cli_total_gb * _INTEGRATED_TOTAL_ADOPT_FRACTION, _INTEGRATED_TOTAL_ADOPT_FLOOR_GB
    )


def _integrated_cuda_rows(
    device_indices: Optional[list[int]],
) -> tuple[Dict[Any, Dict[str, Any]], str]:
    inventory, key_field = _integrated_cuda_inventory(device_indices)
    return {k: td for k, td in inventory.items() if td.get("_cuda_integrated")}, key_field


_NVIDIA_PCI_VENDOR_ID = 0x10DE


def _windows_nvidia_adapter() -> tuple[Optional[int], Optional[float]]:
    if platform.system() != "Windows":
        return None, None
    records = _windows_amd_adapter_records_by_luid(_NVIDIA_PCI_VENDOR_ID) or {}
    if len(records) > 1:
        # The registry keeps the LUID of an earlier driver start.
        samples = _windows_gpu_memory_samples("Dedicated Usage") or []
        live = {_parse_adapter_luid(name) for name, _used in samples}
        records = {luid: record for luid, record in records.items() if luid in live}
    if len(records) != 1:
        return None, None
    ((luid, record),) = records.items()
    dedicated = int(record.get("dedicated_memory_bytes") or 0)
    return luid, round(dedicated / (1024**3), 2) if dedicated > 0 else None


def _integrated_dedicated_gb(
    cli_total_gb: Optional[float], pool_total_gb: Optional[float]
) -> Optional[float]:
    """GPU memory that Windows and WSL do not count as RAM (RTX Spark); None elsewhere."""
    if not pool_total_gb:
        return None
    windows = platform.system() == "Windows"
    if not windows:
        from utils.paths.path_utils import _is_wsl
        if not _is_wsl():
            return None
    if windows and cli_total_gb is None:
        cli_total_gb = _windows_nvidia_adapter()[1]
    if not cli_total_gb or not _integrated_total_is_understated(cli_total_gb, pool_total_gb):
        return None
    return cli_total_gb


def _apply_integrated_dedicated_memory(
    dev: Dict[str, Any], dedicated_gb: float, total_gb: float
) -> None:
    card_gb = dev.get("vram_used_gb")
    borrowed_gb = 0.0
    if platform.system() == "Windows":
        luid = _windows_nvidia_adapter()[0]
        if luid is not None:
            borrowed = _rocm_windows_adapter_memory_bytes(luid, ("Shared Usage",))
            if borrowed is not None:
                borrowed_gb = borrowed / (1024**3)
                if card_gb is None:
                    card = _rocm_windows_adapter_memory_bytes(luid, ("Dedicated Usage",))
                    card_gb = None if card is None else card / (1024**3)
    dev["vram_total_gb"] = total_gb
    dev["vram_dedicated_gb"] = dedicated_gb
    if card_gb is None:
        dev["vram_used_gb"] = dev["vram_utilization_pct"] = None
        return
    used_gb = min(card_gb + borrowed_gb, total_gb)
    free_gb = total_gb - used_gb
    ram_gb = _host_memory_available_gb()
    if ram_gb is not None:
        # Free RAM already excludes what the card borrows.
        free_gb = min(free_gb, max(dedicated_gb - card_gb, 0.0) + ram_gb)
    try:
        from utils import host_memory
        commit = host_memory.windows_commit_mib()
    except Exception:  # noqa: BLE001
        commit = None
    if commit is not None:
        # Windows charges every GPU allocation to commit.
        free_gb = min(free_gb, commit[0] / 1024)
    dev["vram_used_gb"] = round(used_gb, 2)
    dev["vram_free_gb"] = round(free_gb, 2)
    dev["vram_utilization_pct"] = round(used_gb / total_gb * 100, 1)


def _split_cuda_rows_without_smi(devices: list[Dict[str, Any]], device_indices: list[int]) -> None:
    if IS_ROCM or platform.system() != "Windows" or get_device() != DeviceType.CUDA:
        return
    try:
        integrated, key_field = _integrated_cuda_rows(device_indices)
    except Exception as e:  # noqa: BLE001
        logger.debug("torch inventory unavailable while splitting an integrated GPU: %s", e)
        return
    for dev in devices:
        td = integrated.get(dev.get(key_field))
        dedicated_gb = None if td is None else _integrated_dedicated_gb(None, td["total_gb"])
        if dedicated_gb is not None:
            dev["vram_used_gb"] = None
            _apply_integrated_dedicated_memory(dev, dedicated_gb, td["total_gb"])


def device_free_vram_gb(device: Dict[str, Any]) -> Optional[float]:
    if device.get("vram_dedicated_gb") is not None:
        return device.get("vram_free_gb")
    total_gb, used_gb = device.get("vram_total_gb"), device.get("vram_used_gb")
    if total_gb is None or used_gb is None:
        return None
    return max(float(total_gb) - float(used_gb), 0.0)


def _host_memory_available_gb() -> Optional[float]:
    try:
        import psutil
        available_gb = psutil.virtual_memory().available / (1024**3)
    except Exception as e:  # noqa: BLE001
        logger.debug("host memory probe failed while sizing an integrated GPU: %s", e)
        return None
    cgroup_gb = _cgroup_available_memory_gb()
    return available_gb if cgroup_gb is None else min(available_gb, cgroup_gb)


def _cgroup_available_memory_gb() -> Optional[float]:
    try:
        from core.inference.llama_cpp import LlamaCppBackend
        mib = LlamaCppBackend._cgroup_available_memory_mib()
        return None if mib is None else mib / 1024.0
    except Exception as e:  # noqa: BLE001 - no readable limit means keep the host reading
        logger.debug("cgroup budget probe failed while sizing an integrated GPU: %s", e)
        return None


def _host_memory_used_gb() -> Optional[float]:
    try:
        import psutil
        vm = psutil.virtual_memory()
        return round((int(vm.total) - int(vm.available)) / (1024**3), 2)
    except Exception as e:  # noqa: BLE001 - a total alone still beats Unknown / 0.00
        logger.debug("host memory probe failed while sizing an integrated GPU: %s", e)
        return None


def _reconcile_cuda_integrated_memory(
    utilization: Dict[str, Any], device_indices: Optional[list[int]]
) -> None:
    devices = utilization.get("devices", [])
    if not devices:
        return
    try:
        integrated, key_field = _integrated_cuda_rows(device_indices)
    except Exception as e:  # noqa: BLE001 - reached on a host that HAS nvidia-smi
        logger.debug("torch inventory unavailable while sizing an integrated GPU: %s", e)
        return
    if not integrated:
        return

    host_used_gb = _host_memory_used_gb()

    for dev in devices:
        td = integrated.get(dev.get(key_field))
        if td is None:
            continue
        total_gb = td["total_gb"]
        # The framebuffer free counter covers only part of a unified pool.
        dev.pop("vram_free_bytes", None)
        cli_total_gb = dev.get("vram_total_gb")
        cli_used_gb = dev.get("vram_used_gb")
        if not _integrated_total_is_understated(cli_total_gb, total_gb):
            continue
        dedicated_gb = _integrated_dedicated_gb(cli_total_gb, total_gb)
        if dedicated_gb is not None:
            _apply_integrated_dedicated_memory(dev, dedicated_gb, total_gb)
            continue
        if platform.system() == "Windows":
            dev["vram_total_gb"] = total_gb
            dev["vram_utilization_pct"] = (
                None if cli_used_gb is None else round(cli_used_gb / total_gb * 100, 1)
            )
            continue
        cli_free_gb = (
            max(cli_total_gb - cli_used_gb, 0.0)
            if cli_total_gb is not None and cli_used_gb is not None
            else None
        )
        dev["vram_total_gb"] = total_gb

        # Both numerators are lower bounds for pool usage, so take the larger.
        numerators = [n for n in (host_used_gb, cli_used_gb) if n is not None]
        if not numerators:
            continue
        pool_used_gb = min(max(numerators), total_gb)
        if host_used_gb is None and cli_free_gb is not None:
            pool_used_gb = max(pool_used_gb, total_gb - cli_free_gb)
        if cli_free_gb is not None:
            # Floor: widening must not leave less free than the CLI reported.
            pool_used_gb = min(pool_used_gb, max(total_gb - cli_free_gb, 0.0))
        # Last, so it beats the floor: containers charge allocations to memory.max.
        cgroup_free_gb = _cgroup_available_memory_gb()
        if cgroup_free_gb is not None:
            pool_used_gb = min(max(pool_used_gb, total_gb - cgroup_free_gb), total_gb)
        dev["vram_used_gb"] = round(pool_used_gb, 2)
        dev["vram_utilization_pct"] = (
            round((pool_used_gb / total_gb) * 100, 1) if total_gb > 0 else None
        )


def _rocm_visibility_mask_active() -> bool:
    for var in (
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
        "GPU_DEVICE_ORDINAL",
    ):
        value = os.environ.get(var)
        if value and value.strip():
            return True
    return False


def _rocm_single_numeric_mask_matches(devices: list[Dict[str, Any]]) -> bool:
    if _rocm_device_ordinal_active() or _rocm_visibility_masks_are_stacked():
        return False

    selected_mask = None
    for var in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        if var in os.environ:
            selected_mask = os.environ[var]
            break
    if selected_mask is None:
        return False
    tokens = [token.strip() for token in selected_mask.split(",") if token.strip()]
    try:
        numeric_ids = [int(token) for token in tokens]
    except ValueError:
        return False
    return len(set(numeric_ids)) == len(numeric_ids) and numeric_ids == [
        dev.get("index") for dev in devices
    ]


def _rocm_linux_pci_by_index(
    devices: list[Dict[str, Any]], *, allow_numeric_mask: bool = False
) -> Dict[int, str]:
    if not devices or platform.system() != "Linux":
        return {}
    pci_by_ordinal = _rocm_kfd_gpu_pci_ids()
    if not pci_by_ordinal:
        return {}
    if len(devices) != len(pci_by_ordinal):
        return {}
    if _rocm_visibility_mask_active():
        unambiguous_single = (
            allow_numeric_mask
            and len(devices) == 1
            and len(pci_by_ordinal) == 1
            and not _rocm_device_ordinal_active()
            and not _rocm_visibility_masks_are_stacked()
        )
        if not unambiguous_single and (
            not allow_numeric_mask or not _rocm_single_numeric_mask_matches(devices)
        ):
            return {}
    return {
        index: pci_by_ordinal[index].lower()
        for index in (dev.get("index") for dev in devices)
        if isinstance(index, int) and 0 <= index < len(pci_by_ordinal)
    }


def _rocm_linux_sysfs_vram_by_index(
    devices: list[Dict[str, Any]], *, allow_numeric_mask: bool = False
) -> Dict[int, tuple[float, float]]:
    pci_by_index = _rocm_linux_pci_by_index(devices, allow_numeric_mask = allow_numeric_mask)
    if not pci_by_index:
        return {}
    vram_by_pci = _rocm_linux_sysfs_vram_by_pci_gb()
    return {index: vram_by_pci[bdf] for index, bdf in pci_by_index.items() if bdf in vram_by_pci}


def _lone_intel_xpu_pci_id(root: str = "/sys/class/drm") -> Optional[str]:
    """None unless exactly one card can be torch's XPU: rows carry no PCI address."""
    try:
        cards = [entry for entry in os.listdir(root) if re.fullmatch(r"card\d+", entry)]
    except OSError:
        return None
    found = []
    for card in cards:
        device = os.path.join(root, card, "device")
        try:
            with open(os.path.join(device, "vendor"), encoding = "utf-8") as fh:
                if fh.read().strip().lower() != "0x8086":
                    continue
        except OSError:
            continue
        if _intel_pci_device_is_xpu_class(device):
            found.append(os.path.basename(os.path.realpath(device)))
    return found[0] if len(found) == 1 else None


def _add_torch_card_sensors(devices: list[Dict[str, Any]], names: list[str]) -> None:
    if not gpu_sensors.wanted():
        return
    try:
        if get_device() == DeviceType.XPU:
            if platform.system() == "Windows":
                gpu_sensors.fill_by_name(devices, names)
            elif len(devices) == 1:
                devices[0].update(gpu_sensors.linux_card(_lone_intel_xpu_pci_id()))
        elif IS_ROCM and devices and devices[0].get("index_kind") == "physical":
            pci_by_index = _rocm_linux_pci_by_index(devices, allow_numeric_mask = True)
            for dev in devices:
                dev.update(gpu_sensors.linux_card(pci_by_index.get(dev["index"])))
    except Exception as e:  # noqa: BLE001 -- a sensor must never cost the memory reading
        logger.debug("GPU sensors unavailable: %s", e)


def _mig_parent_temperatures(rows: list[Dict[str, Any]]) -> Dict[str, float]:
    """Only heat applies to every slice; load and power do not split."""
    if not gpu_sensors.wanted():
        return {}
    from . import nvidia

    wanted = {str(row.get("physical_index")) for row in rows}
    return {
        cells[0]: value
        for cells in nvidia.query_rows("index,temperature.gpu") or ()
        if len(cells) == 2
        and cells[0] in wanted
        and (value := nvidia._parse_smi_value(cells[1])) is not None
    }


def _rocm_system_wide_vram_by_index(
    devices: list[Dict[str, Any]],
) -> Dict[int, tuple[float, float]]:
    raw = _rocm_linux_sysfs_vram_by_index(devices)
    resolved: Dict[int, tuple[float, float]] = {}
    for dev in devices:
        index = dev.get("index")
        entry = raw.get(index)
        if entry is None:
            continue
        used, total = entry
        dev_total = dev.get("vram_total_gb") or 0.0
        # Skip a total mismatch over 10%: a unified-memory APU or partitioned MI300 has a different memory scope.
        if dev_total <= 0 or abs(total - dev_total) > 0.1 * dev_total:
            continue
        resolved[index] = (used, total)
    return resolved


def _rocm_linux_shared_pool_host_gb_by_index(devices: list[Dict[str, Any]]) -> Dict[int, float]:
    raw = _rocm_linux_sysfs_vram_by_index(devices, allow_numeric_mask = True)
    shared: Dict[int, float] = {}
    for dev in devices:
        if not dev.get("_rocm_known_unified"):
            continue
        index = dev.get("index")
        entry = raw.get(index)
        if entry is None:
            continue
        _used, sysfs_total = entry
        torch_total = dev.get("total_gb") or 0.0
        if sysfs_total <= 0:
            continue
        excess = torch_total - sysfs_total
        # Sysfs over torch by >10% is a partition, left unknown.
        if -excess > 0.1 * torch_total:
            continue
        shared[index] = round(excess, 2) if excess > 0.1 * torch_total else 0.0
    return shared


def _apply_system_wide_vram(
    devices: list[Dict[str, Any]], resolved: Dict[int, tuple[float, float]]
) -> None:
    for dev in devices:
        entry = resolved.get(dev.get("index"))
        if entry is None:
            continue
        used, total = entry
        dev["vram_used_gb"] = used
        dev["vram_total_gb"] = total
        dev["vram_utilization_pct"] = round((used / total) * 100, 1) if total > 0 else None


def _overlay_system_wide_vram(devices: list[Dict[str, Any]]) -> None:
    """Overlay system-wide Linux ROCm VRAM in place: torch's figures miss the separate llama-server process (#7072)."""
    _apply_system_wide_vram(devices, _rocm_system_wide_vram_by_index(devices))


# Discrete-only gfx targets (APU sysfs totals are BIOS carve-outs); gfx942 is out: MI300A APU shares it.
_ROCM_DISCRETE_ONLY_ARCHES = frozenset(
    {
        "gfx803",
        "gfx900",
        "gfx906",
        "gfx908",
        "gfx90a",
        "gfx950",
        "gfx1010",
        "gfx1011",
        "gfx1012",
        "gfx1030",
        "gfx1031",
        "gfx1032",
        "gfx1034",
        "gfx1100",
        "gfx1101",
        "gfx1102",
        "gfx1200",
        "gfx1201",
    }
)


_KFD_TOPOLOGY_NODES = "/sys/class/kfd/kfd/topology/nodes"
_DRI_DIR = "/dev/dri"


def _rocm_kfd_render_nodes_openable() -> bool:
    """KFD order matches HIP only when every AMD render node opens."""
    try:
        entries = sorted((int(e), e) for e in os.listdir(_KFD_TOPOLOGY_NODES) if e.isdigit())
    except OSError:
        return False
    for _node, entry in entries:
        try:
            with open(
                os.path.join(_KFD_TOPOLOGY_NODES, entry, "properties"), encoding = "utf-8"
            ) as fh:
                props = fh.read()
        except (OSError, UnicodeDecodeError):
            return False
        simd = re.search(r"\bsimd_count\s+(\d+)\b", props)
        if simd is None or int(simd.group(1)) <= 0:
            continue
        if not re.search(r"\bvendor_id\s+%d\b" % _AMD_PCI_VENDOR_ID, props):
            continue
        minor = re.search(r"\bdrm_render_minor\s+(\d+)\b", props)
        if minor is None or int(minor.group(1)) <= 0:
            return False
        try:
            fd = os.open(
                os.path.join(_DRI_DIR, f"renderD{int(minor.group(1))}"),
                os.O_RDWR | getattr(os, "O_CLOEXEC", 0),
            )
        except OSError:
            return False
        os.close(fd)
    return True


def _rocm_context_free_visible_devices() -> list[Dict[str, Any]]:
    if platform.system() != "Linux" or _rocm_visibility_mask_active():
        return []
    pci_ids = _rocm_kfd_gpu_pci_ids()
    if not pci_ids or len(set(p.lower() for p in pci_ids)) != len(pci_ids):
        return []
    # Partitions can lack an amdgpu device, while partition 0 reports whole-board VRAM.
    if not {p.lower() for p in pci_ids} <= {c[0].lower() for c in _rocm_linux_amdgpu_cards()}:
        return []
    try:
        from . import amd
        targets = amd.amd_kfd_gpu_gfx_targets()
    except Exception as e:
        logger.debug("KFD gfx target read failed: %s", e)
        return []
    if targets is None or len(targets) != len(pci_ids):
        return []
    if not _rocm_kfd_render_nodes_openable():
        return []
    vram_by_pci = _rocm_linux_sysfs_vram_by_pci_gb()
    devices = []
    for ordinal, (bdf, target) in enumerate(zip(pci_ids, targets)):
        entry = vram_by_pci.get(bdf.lower()) if target in _ROCM_DISCRETE_ONLY_ARCHES else None
        used, total = entry if entry is not None else (None, None)
        devices.append(
            {
                "index": ordinal,
                "index_kind": "physical",
                "visible_ordinal": ordinal,
                "gpu_utilization_pct": None,
                "temperature_c": None,
                "vram_used_gb": used,
                "vram_total_gb": total,
                "vram_utilization_pct": round((used / total) * 100, 1)
                if used is not None and total
                else None,
                "power_draw_w": None,
                "power_limit_w": None,
                "power_utilization_pct": None,
            }
        )
    return devices


def get_visible_gpu_utilization(*, no_context: bool = False) -> Dict[str, Any]:
    """no_context never asks torch, so CUDA devices are empty without nvidia-smi."""
    device = get_device()
    if device == DeviceType.CUDA and not IS_ROCM:
        from . import mig
        rows = mig.visible_devices(fresh = True)
        if rows is not None:
            devices = []
            temperatures = _mig_parent_temperatures(rows)
            for ordinal, row in enumerate(rows):
                free = int(row.get("memory_free_mib") or 0)
                total = int(row.get("memory_total_mib") or 0)
                used = max(0, total - free) if total else None
                devices.append(
                    {
                        "index": int(row["index"]),
                        "index_kind": "cuda_device",
                        "visible_ordinal": ordinal,
                        "name": row.get("name"),
                        "uuid": row["uuid"],
                        "gpu_utilization_pct": None,
                        "temperature_c": temperatures.get(str(row.get("physical_index"))),
                        "vram_used_gb": round(used / 1024, 2) if used is not None else None,
                        "vram_total_gb": round(total / 1024, 2) if total else None,
                        "vram_utilization_pct": round(used / total * 100, 1) if total else None,
                        "power_draw_w": None,
                        "power_limit_w": None,
                        "power_utilization_pct": None,
                    }
                )
            return {
                "available": bool(rows),
                "backend": _backend_label(device),
                "parent_visible_gpu_ids": [d["index"] for d in devices],
                "devices": devices,
                "index_kind": "cuda_device",
                "mig_corrected": True,
            }
    if no_context and IS_ROCM and device == DeviceType.CUDA:
        devices = _rocm_context_free_visible_devices()
        return {
            "available": bool(devices),
            "backend": _backend_label(device),
            "parent_visible_gpu_ids": [d["index"] for d in devices],
            "devices": devices,
            "index_kind": "physical" if devices else "relative",
        }

    if device == DeviceType.CUDA:
        parent_visible_spec = _get_parent_visible_gpu_spec()
        result = _smi_visible_utilization(parent_visible_spec)
        if result is not None:
            result["backend"] = _backend_label(device)
            numeric_ids = parent_visible_spec.get("numeric_ids")
            if IS_ROCM and numeric_ids is not None:
                _reconcile_rocm_unified_memory(result, numeric_ids)
            elif not IS_ROCM:
                _reconcile_cuda_integrated_memory(result, numeric_ids)
            return result

        # Windows ROCm: torch reports used==0, so read per-adapter Dedicated Usage (#7072).
        if IS_ROCM and platform.system() == "Windows":
            win_numeric_ids = parent_visible_spec.get("numeric_ids")
            if win_numeric_ids:
                win_ids = win_numeric_ids
                win_index_kind = "physical"
            else:
                win_ids = list(range(_torch_get_physical_gpu_count() or 0))
                win_index_kind = "relative"
            win_devices, win_aggregate = _rocm_windows_per_device_vram(win_ids)
            if win_devices:
                devices = []
                sensors = gpu_sensors.wanted()
                for wd in win_devices:
                    total = wd["total_gb"]
                    used = wd["used_gb"]
                    devices.append(
                        {
                            "index": wd["index"],
                            "index_kind": win_index_kind,
                            "visible_ordinal": wd["visible_ordinal"],
                            "name": wd.get("name"),
                            "gpu_utilization_pct": _rocm_windows_perf_counter_gpu_util_pct(
                                wd.get("luid")
                            )
                            if sensors and (wd.get("luid") is not None or len(win_devices) == 1)
                            else None,
                            "temperature_c": _rocm_windows_d3dkmt_temperature_c(wd.get("luid"))
                            if sensors
                            else None,
                            "vram_used_gb": used,
                            "vram_total_gb": total,
                            "vram_utilization_pct": round((used / total) * 100, 1)
                            if total and total > 0 and used is not None
                            else None,
                            "power_draw_w": None,
                            "power_limit_w": None,
                            "power_utilization_pct": None,
                        }
                    )
                return {
                    "available": True,
                    "backend": _backend_label(device),
                    "parent_visible_gpu_ids": win_numeric_ids or [],
                    "devices": devices,
                    "index_kind": win_index_kind,
                    "vram_used_gb_aggregate": win_aggregate,
                }

    if device in (DeviceType.CUDA, DeviceType.XPU):
        parent_ids = get_parent_visible_gpu_ids()
        # Empty parent_ids means a UUID/MIG mask or no CVD.
        if parent_ids:
            torch_indices = parent_ids
            index_kind = "physical"
        else:
            visible_count = _torch_get_physical_gpu_count() or 0
            torch_indices = list(range(visible_count))
            index_kind = "relative"

        # Linux ROCm: try sysfs first, since asking torch creates a permanent context.
        if IS_ROCM and index_kind == "physical" and platform.system() == "Linux":
            inventory = _torch_get_device_inventory(torch_indices)
            probe = [{"index": inv["index"], "vram_total_gb": inv["total_gb"]} for inv in inventory]
            resolved = _rocm_system_wide_vram_by_index(probe)
            if inventory and all(inv["index"] in resolved for inv in inventory):
                devices = [
                    {
                        "index": inv["index"],
                        "index_kind": index_kind,
                        "visible_ordinal": inv["visible_ordinal"],
                        "gpu_utilization_pct": None,
                        "temperature_c": None,
                        "vram_used_gb": None,
                        "vram_total_gb": inv["total_gb"],
                        "vram_utilization_pct": None,
                        "power_draw_w": None,
                        "power_limit_w": None,
                        "power_utilization_pct": None,
                    }
                    for inv in inventory
                ]
                _apply_system_wide_vram(devices, resolved)
                _add_torch_card_sensors(devices, [])
                return {
                    "available": True,
                    "backend": _backend_label(device),
                    "parent_visible_gpu_ids": parent_ids,
                    "devices": devices,
                    "index_kind": index_kind,
                }

        torch_devices = [] if no_context else _torch_get_per_device_info(torch_indices)
        if torch_devices:
            devices = []
            for td in torch_devices:
                total = td["total_gb"]
                used = td["used_gb"]
                vram_pct = (
                    round((used / total) * 100, 1) if used is not None and total > 0 else None
                )
                devices.append(
                    {
                        "index": td["index"],
                        "index_kind": index_kind,
                        "visible_ordinal": td["visible_ordinal"],
                        "gpu_utilization_pct": None,
                        "temperature_c": None,
                        "vram_used_gb": used,
                        "vram_total_gb": total,
                        "vram_utilization_pct": vram_pct,
                        "power_draw_w": None,
                        "power_limit_w": None,
                        "power_utilization_pct": None,
                    }
                )
            if IS_ROCM and index_kind == "physical":
                # Physical indices only: a relative index is not a host GPU id.
                _overlay_system_wide_vram(devices)
            _split_cuda_rows_without_smi(devices, torch_indices)
            _add_torch_card_sensors(devices, [str(td.get("name") or "") for td in torch_devices])
            return {
                "available": True,
                "backend": _backend_label(device),
                "parent_visible_gpu_ids": parent_ids,
                "devices": devices,
                "index_kind": index_kind,
            }

    if device == DeviceType.MLX:
        mem = get_gpu_memory_info()
        if not mem.get("available"):
            return {
                "available": False,
                "backend": _backend_label(device),
                "parent_visible_gpu_ids": [],
                "devices": [],
                "index_kind": "relative",
            }
        gpu_utilization_pct = temperature_c = power_draw_w = None
        try:
            from . import apple

            gpu_utilization_pct = _read_apple_gpu_stats().get("utilization_pct")
            temperature_c = apple.read_gpu_temperature_c()
            power_draw_w = apple.read_gpu_power_w()
        except Exception as e:
            logger.debug("Apple GPU telemetry unavailable: %s", e)
        return {
            "available": True,
            "backend": _backend_label(device),
            "parent_visible_gpu_ids": [0],
            "devices": [
                {
                    "index": 0,
                    "index_kind": "relative",
                    "visible_ordinal": 0,
                    "gpu_utilization_pct": gpu_utilization_pct,
                    "temperature_c": temperature_c,
                    "vram_used_gb": round(mem.get("allocated_gb", 0), 2),
                    "vram_total_gb": round(mem.get("total_gb", 0), 2),
                    # Unified memory: free is not total - used.
                    "vram_free_gb": round(mem.get("free_gb", 0), 2),
                    "vram_utilization_pct": round(mem.get("utilization_pct", 0), 1),
                    "power_draw_w": power_draw_w,
                    "power_limit_w": None,
                    "power_utilization_pct": None,
                }
            ],
            "index_kind": "relative",
        }

    return {
        "available": False,
        "backend": _backend_label(device),
        "parent_visible_gpu_ids": [],
        "devices": [],
        "index_kind": "vulkan",
    }


_physical_gpu_count: Optional[int] = None
# Only an SMI count (physical, unfiltered by visibility) can tell if the host is single-GPU.
_physical_gpu_count_from_smi: bool = False
# Re-read NVIDIA counts for late-loading drivers (#9510); `nvidia-smi -L` is TTL cached. None = never re-read.
_PHYSICAL_GPU_COUNT_TTL_SECONDS = 60.0
_physical_gpu_count_checked_at: Optional[float] = None
_physical_gpu_count_refresh_lock = threading.Lock()
_physical_gpu_count_work_lock = threading.Lock()
_physical_gpu_count_refreshing = False
_visible_gpu_count: Optional[int] = None


def _get_parent_visible_gpu_spec() -> Dict[str, Any]:
    if get_device() == DeviceType.CUDA and not IS_ROCM:
        from . import mig
        rows = mig.visible_devices()
        if rows is not None:
            return {
                "raw": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "numeric_ids": [int(r["index"]) for r in rows],
                "supports_explicit_gpu_ids": True,
                "index_kind": "cuda_device",
            }
    if get_device() == DeviceType.XPU:
        xpu_mask_raw = _ze_affinity_mask()
        composite = _xpu_hierarchy_is_composite()

        if xpu_mask_raw is None:
            if composite:
                return {
                    "raw": None,
                    "numeric_ids": list(range(get_physical_gpu_count())),
                    "supports_explicit_gpu_ids": True,
                }
            # FLAT multi-tile/unknown ordinals aren't physical GPU ids; selection needs ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE.
            return {
                "raw": None,
                "numeric_ids": None,
                "supports_explicit_gpu_ids": False,
            }

        xpu_mask = xpu_mask_raw.strip()
        if xpu_mask == "":
            return {
                "raw": xpu_mask,
                "numeric_ids": [],
                "supports_explicit_gpu_ids": True,
            }

        # Subdevice syntax ("N.M") cannot be addressed by root-ID selection.
        has_subdevice = any("." in token.strip() for token in xpu_mask.split(",") if token.strip())
        if has_subdevice:
            return {
                "raw": xpu_mask,
                "numeric_ids": None,
                "supports_explicit_gpu_ids": False,
            }

        # FLAT numeric entries are tile handles, not pinnable root ids.
        if not composite:
            tokens = [token.strip() for token in xpu_mask.split(",") if token.strip()]
            if tokens and all(token.isdecimal() for token in tokens):
                return {
                    "raw": xpu_mask,
                    "numeric_ids": None,
                    "supports_explicit_gpu_ids": False,
                }
            return {
                "raw": xpu_mask,
                "numeric_ids": None,
                "supports_explicit_gpu_ids": False,
            }

        roots = _parse_ze_mask_roots(xpu_mask, _intel_root_device_bound())
        if not roots:
            # Unparseable or out of range: no root to map.
            return {
                "raw": xpu_mask,
                "numeric_ids": None,
                "supports_explicit_gpu_ids": False,
            }

        return {
            "raw": xpu_mask,
            "numeric_ids": roots,
            "supports_explicit_gpu_ids": True,
        }

    # Explicit None checks, not `or`, so "" reads as no visible GPUs.
    cuda_visible = None
    # A stale HIP_VISIBLE_DEVICES on NVIDIA must not override CUDA_VISIBLE_DEVICES.
    _is_rocm_spec = IS_ROCM or (
        "CUDA_VISIBLE_DEVICES" not in os.environ
        and ("HIP_VISIBLE_DEVICES" in os.environ or "ROCR_VISIBLE_DEVICES" in os.environ)
    )
    rocr_mask = False
    if _is_rocm_spec:
        hip_vis = os.environ.get("HIP_VISIBLE_DEVICES")
        # ROCR_VISIBLE_DEVICES is Linux-only; on Windows it masks nothing.
        rocr_vis = None if sys.platform == "win32" else os.environ.get("ROCR_VISIBLE_DEVICES")
        if hip_vis is not None:
            cuda_visible = hip_vis
        elif rocr_vis is not None:
            cuda_visible = rocr_vis
            rocr_mask = True
    if cuda_visible is None:
        cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")

    if cuda_visible is None:
        return {
            "raw": None,
            "numeric_ids": list(range(get_physical_gpu_count())),
            "supports_explicit_gpu_ids": True,
        }

    cuda_visible = cuda_visible.strip()
    if cuda_visible == "" or cuda_visible == "-1":
        return {
            "raw": cuda_visible,
            "numeric_ids": [],
            "supports_explicit_gpu_ids": True,
        }

    # Per runtime: bad index ends the list; on repeats CUDA empties it, HIP skips, ROCr stops.
    numeric_ids = []
    for value in (token.strip() for token in cuda_visible.split(",")):
        prefix = re.fullmatch(r"-?\d+", value) if _is_rocm_spec else re.match(r"[+-]?\d+", value)
        if prefix is None:
            if value and (not numeric_ids or value.upper().startswith(("GPU-", "MIG-"))):
                numeric_ids = None
            break
        gpu_id = int(prefix.group())
        if gpu_id < 0:
            break
        if gpu_id in numeric_ids:
            if _is_rocm_spec and not rocr_mask:
                continue
            if not _is_rocm_spec:
                numeric_ids = []
            break
        numeric_ids.append(gpu_id)
    if numeric_ids is None:
        # nvidia-smi indices match a child's numeric mask only under PCI_BUS_ID (#8873).
        if not _is_rocm_spec and os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID":
            from . import nvidia
            resolved_ids = nvidia.resolve_uuid_mask(cuda_visible)
            if resolved_ids is not None:
                return {
                    "raw": cuda_visible,
                    "numeric_ids": resolved_ids,
                    "supports_explicit_gpu_ids": True,
                }
        return {
            "raw": cuda_visible,
            "numeric_ids": None,
            "supports_explicit_gpu_ids": False,
        }

    return {
        "raw": cuda_visible,
        "numeric_ids": numeric_ids,
        "supports_explicit_gpu_ids": True,
    }


def get_parent_visible_gpu_ids() -> list[int]:
    parent_visible_ids = _get_parent_visible_gpu_spec()["numeric_ids"]
    return list(parent_visible_ids) if parent_visible_ids is not None else []


def resolve_requested_gpu_ids(
    gpu_ids: Optional[list[int]], *, is_vulkan: bool = False
) -> list[int]:
    parent_visible_spec = _get_parent_visible_gpu_spec()
    parent_visible_ids = get_parent_visible_gpu_ids()
    physical_gpu_count = get_physical_gpu_count()

    if gpu_ids is None:
        return [] if is_vulkan else parent_visible_ids

    requested_ids = list(gpu_ids)
    if len(requested_ids) == 0:
        return [] if is_vulkan else parent_visible_ids

    if is_vulkan:
        # Vulkan ordinals are a separate index space from CUDA/ROCm ids (#7239).
        if len(set(requested_ids)) != len(requested_ids):
            raise ValueError(f"Invalid gpu_ids {requested_ids}: duplicate GPU IDs are not allowed.")
        negative_ids = [gpu_id for gpu_id in requested_ids if gpu_id < 0]
        if negative_ids:
            raise ValueError(
                f"Invalid gpu_ids {requested_ids}: GPU IDs must be non-negative. "
                f"Rejected IDs: {negative_ids}."
            )
        return requested_ids

    if not parent_visible_spec["supports_explicit_gpu_ids"]:
        env_var_name = (
            "ZE_AFFINITY_MASK" if get_device() == DeviceType.XPU else "CUDA_VISIBLE_DEVICES"
        )
        raise ValueError(
            f"Invalid gpu_ids {requested_ids}: explicit physical GPU IDs are "
            f"unsupported when {env_var_name} uses non-numeric or subdevice "
            f"entries ({parent_visible_spec['raw']!r}). Omit gpu_ids to use "
            "the parent-visible devices."
        )

    if len(set(requested_ids)) != len(requested_ids):
        raise ValueError(
            f"Invalid gpu_ids {requested_ids}: duplicate GPU IDs are not allowed. "
            f"Parent-visible GPUs: {parent_visible_ids}"
        )

    negative_ids = [gpu_id for gpu_id in requested_ids if gpu_id < 0]
    if negative_ids:
        raise ValueError(
            f"Invalid gpu_ids {requested_ids}: GPU IDs must be non-negative. "
            f"Rejected IDs: {negative_ids}. Parent-visible GPUs: {parent_visible_ids}"
        )

    # Enforce the physical bound only when reliable: torch counts only visible devices.
    if physical_gpu_count > 0 and parent_visible_ids:
        max_parent_id = max(parent_visible_ids)
        if physical_gpu_count > max_parent_id:
            out_of_range = [gpu_id for gpu_id in requested_ids if gpu_id >= physical_gpu_count]
            if out_of_range:
                raise ValueError(
                    f"Invalid gpu_ids {requested_ids}: IDs must be physical GPU IDs "
                    f"between 0 and {physical_gpu_count - 1}. "
                    f"Rejected IDs: {out_of_range}. Parent-visible GPUs: {parent_visible_ids}"
                )

    disallowed_ids = [gpu_id for gpu_id in requested_ids if gpu_id not in parent_visible_ids]
    if disallowed_ids:
        raise ValueError(
            f"Invalid gpu_ids {requested_ids}: requested GPUs {disallowed_ids} are "
            f"outside the parent-visible set {parent_visible_ids}"
        )

    return requested_ids


def _resolve_model_identifier_for_gpu_estimate(
    model_name: str, hf_token: Optional[str] = None
) -> str:
    try:
        from utils.models.model_config import ModelConfig

        config = ModelConfig.from_identifier(model_name, hf_token = hf_token)
        if config and config.is_lora and config.base_model:
            return config.base_model
        return config.identifier if config else model_name
    except Exception as e:
        logger.debug("Could not resolve base model for GPU estimate '%s': %s", model_name, e)
        return model_name


_WEIGHT_EXTS = (".safetensors", ".bin", ".pt", ".pth")
_WEIGHT_COUNTER = re.compile(r"(?:-\d+-of-\d+|\.\d+)$")
_TRAINER_BOOKKEEPING = re.compile(
    r"^(?:optimizer|scheduler|scaler|rng_state|training_args|trainer_state)"
    r"(?:[-_]\d+(?:-of-\d+)?)?$"
)
# A variant (model.fp16) is never opened by a no-variant load; numeric tails are shard counters.
_WEIGHT_VARIANT = re.compile(r"\.([A-Za-z][\w-]*)$")
# The order from_pretrained tries.
_TRANSFORMERS_ARCHIVES = (
    ("model", ".safetensors"),
    ("pytorch_model", ".bin"),
    ("consolidated", ".safetensors"),
    ("consolidated", ".pth"),
)
_DIFFUSERS_ARCHIVES = (
    ("diffusion_pytorch_model", ".safetensors"),
    ("diffusion_pytorch_model", ".bin"),
)
_MODEL_ARCHIVES = _TRANSFORMERS_ARCHIVES + _DIFFUSERS_ARCHIVES
# PEFT adapters load on top of the base model, so never stand in for one.
_ADAPTER_ARCHIVES = (
    ("adapter_model", ".safetensors"),
    ("adapter_model", ".bin"),
)
_WEIGHT_ARCHIVES = _MODEL_ARCHIVES + _ADAPTER_ARCHIVES
# The only indexes a load resolves; any other *.index.json in the folder is never opened.
_WEIGHT_INDEX_NAMES = frozenset(f"{base}{ext}.index.json" for base, ext in _WEIGHT_ARCHIVES)


def _archive_stem(stem: str) -> tuple:
    """(base, variant), with shard counter and variant stripped in either order."""
    stem = _WEIGHT_COUNTER.sub("", stem)
    variant = _WEIGHT_VARIANT.search(stem)
    if variant is None:
        return stem, None
    return _WEIGHT_COUNTER.sub("", stem[: variant.start()]), variant.group(1)


def _declared_library(directories: list) -> Optional[str]:
    for directory in directories:
        try:
            config = json.loads((directory / "config.json").read_text(encoding = "utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(config, dict):
            continue
        if "_class_name" in config or "_diffusers_version" in config:
            return "diffusers"
        if "architectures" in config or "model_type" in config:
            return "transformers"
    return None


def _index_targets(index: Path, directory: Path) -> set:
    try:
        weight_map = json.loads(index.read_text(encoding = "utf-8")).get("weight_map") or {}
        return {Path(os.path.normpath(directory / name)) for name in weight_map.values()}
    except (OSError, ValueError, AttributeError, TypeError):
        return set()


def _indexed_archive(directories: list, base: str, ext: str, tree: dict) -> tuple:
    files, settled, read = tree["files"], tree["settled"], tree["read"]
    chosen: dict = {}
    every: dict = {}
    for directory in directories:
        index = directory / f"{base}{ext}.index.json"
        if index not in read:
            read[index] = _index_targets(index, directory)
        shards = {
            path: files[path]
            for path in read[index]
            if path in files and (path.parent, path.stem) not in settled
        }
        every.update(shards)
        if shards and not chosen:
            chosen = shards
    return chosen, every


def _archive_candidates(directories: list, pool: dict, tree: dict, table: tuple) -> tuple:
    candidates = []
    held: dict = {}
    for base, ext in table:
        direct = {path: size for path, size in pool.items() if path.name == f"{base}{ext}"}
        indexed, all_indexed = _indexed_archive(directories, base, ext, tree)
        if base == "diffusion_pytorch_model" and ext == ".bin":
            # A default diffusers load never reaches .bin.index.json: it wants the unsharded .bin.
            indexed = {}
        counted: dict = {}
        variants: dict = {}
        for path, size in pool.items():
            if path.suffix != ext:
                continue
            stem, variant = _archive_stem(path.stem)
            if stem == base:
                (variants if variant else counted)[path] = size
        # A stale index is bypassed; one naming the direct file decides (Qwen NVFP4 MTP head).
        names_the_direct_file = bool(direct) and set(direct) <= set(indexed)
        # diffusers is the other way round: its index settles a component whenever one exists.
        index_first = names_the_direct_file or (base, ext) == (
            "diffusion_pytorch_model",
            ".safetensors",
        )
        opens = indexed if (indexed and index_first) else (direct or indexed)
        held.update({**direct, **all_indexed, **counted, **variants})
        if opens or counted:
            candidates.append((opens or counted, bool(opens)))
    return candidates, held


def _selected_archive(homes: list, sizes: dict, tree: dict, vendor: set, table: tuple) -> tuple:
    directories = [folder for folder, _ in homes]
    candidates, held = _archive_candidates(directories, sizes, tree, table)
    # A vendor copy never outranks native weights.
    native_pool = {path: size for path, size in sizes.items() if path not in vendor}
    native, _ = _archive_candidates(
        [f for f, is_vendor in homes if not is_vendor], native_pool, tree, table
    )

    archive: dict = {}
    for choices in (native, candidates):
        if choices:
            opens = [entry for entry in choices if entry[1]]
            archive = (opens or choices)[0][0]
            break

    return archive, (set(held) if archive else set())


def _directory_weight_bytes(homes: list, sizes: dict, tree: dict, vendor: set) -> tuple:
    """Homes are decided together: splitting lets one archive lose in halves."""
    transformers_model, transformers_held = _selected_archive(
        homes, sizes, tree, vendor, _TRANSFORMERS_ARCHIVES
    )
    diffusers_model, diffusers_held = _selected_archive(
        homes, sizes, tree, vendor, _DIFFUSERS_ARCHIVES
    )
    library = _declared_library([folder for folder, _ in homes])
    if library == "diffusers" and diffusers_model:
        model = diffusers_model
    elif library == "transformers" and transformers_model:
        model = transformers_model
    else:
        model = {**transformers_model, **diffusers_model}
    model_held = transformers_held | diffusers_held
    adapter, adapter_held = _selected_archive(homes, sizes, tree, vendor, _ADAPTER_ARCHIVES)
    archive = {**model, **adapter}

    # model.pt beside model.safetensors is that archive serialized again.
    alternatives = model_held | adapter_held
    archive_stems = {(path.parent, path.stem) for path in archive}
    alternatives |= {path for path in sizes if (path.parent, path.stem) in archive_stems}
    rest = {path: size for path, size in sizes.items() if path not in alternatives}
    here = {folder for folder, _ in homes}
    above_an_archive = any(
        folder != other and other.is_relative_to(folder)
        for folder in here
        for other in tree.get("archive_dirs", ())
    )
    if archive or above_an_archive:
        rest = {p: s for p, s in rest.items() if not _TRAINER_BOOKKEEPING.match(p.stem)}
    components: dict = {}
    ordered = sorted(rest.items(), key = lambda i: (i[0].suffix != ".safetensors", i[0].name))
    for path, size in ordered:
        components.setdefault(path.stem, size)
    accounted = {path for path in alternatives if path.parent in here} | set(archive)
    # Shards an index no longer names are obsolete.
    for shard in [path for path in archive if path.parent not in here]:
        base, _ = _archive_stem(shard.stem)
        accounted |= {
            path
            for path in tree["files"]
            if path.parent == shard.parent
            and path.suffix == shard.suffix
            and _archive_stem(path.stem)[0] == base
        }
    return sum(archive.values()) + sum(components.values()), accounted


def _get_local_weight_size_bytes(model_name: str) -> Optional[int]:
    # Lexical normpath, so `..` cannot make a named shard look outside the model.
    model_path = Path(os.path.normpath(model_name))
    if not model_path.exists():
        return None

    # Skip training checkpoints: export loads only the root model.
    skip_prefixes = ("checkpoint-", "global_step")
    found = []
    indexed_dirs = []
    index_files = []
    weight_sizes: dict = {}
    homes_by_directory: dict = {}
    vendor: set = set()
    placed: dict = {}
    for file in model_path.rglob("*"):
        if not file.is_file():
            continue
        parent = file.parent
        if parent not in placed:
            rel_parent = parent.relative_to(model_path)
            # A top-level original/ answers to its parent; rel_parent is kept for nested vendor copies.
            is_vendor = rel_parent.parts[:1] == ("original",)
            placed[parent] = (
                any(part.startswith(skip_prefixes) for part in rel_parent.parts),
                is_vendor,
                Path(*rel_parent.parts[1:]) if is_vendor else rel_parent,
                rel_parent,
            )
        skipped, is_vendor, home, rel_parent = placed[parent]
        if skipped or file.name.startswith(skip_prefixes):
            continue
        if is_vendor:
            vendor.add(file)
        homes_by_directory.setdefault(home, {})[parent] = is_vendor
        if file.suffix in _WEIGHT_EXTS:
            try:
                weight_sizes[file] = file.stat().st_size
            except OSError:
                continue
            found.append(rel_parent / file.name)
        elif file.name in _WEIGHT_INDEX_NAMES:
            index_files.append(file)
            indexed_dirs.append(home)

    # A vendor copy of a file the parent directory has is the same weights.
    sizes_by_directory: dict = {}
    names_by_directory: dict = {}
    for rel in sorted(found, key = lambda r: r.parts[:1] == ("original",)):
        directory = Path(*rel.parent.parts[1:]) if rel.parts[:1] == ("original",) else rel.parent
        names = names_by_directory.setdefault(directory, set())
        if rel.name in names:
            continue
        names.add(rel.name)
        sizes_by_directory.setdefault(directory, {})[model_path / rel] = weight_sizes[
            model_path / rel
        ]

    for directory in indexed_dirs:
        sizes_by_directory.setdefault(directory, {})

    # A shallower index can name deeper shards, so it decides first.
    files = dict(weight_sizes)
    read: dict = {}
    for index in index_files:
        read[index] = _index_targets(index, index.parent)
        for target in read[index]:
            if target in files:
                continue
            try:
                relative = target.relative_to(model_path)
                if not target.is_file():
                    continue
                files[target] = target.stat().st_size
            except (OSError, ValueError):
                continue
            if any(part.startswith(skip_prefixes) for part in relative.parts):
                del files[target]
            elif relative.parts[:1] == ("original",):
                vendor.add(target)

    settled: set = set()
    archive_bases = {base for base, _ in _WEIGHT_ARCHIVES}
    archive_dirs = {index.parent for index in index_files} | {
        path.parent for path in weight_sizes if _archive_stem(path.stem)[0] in archive_bases
    }
    tree = {"files": files, "settled": settled, "read": read, "archive_dirs": archive_dirs}
    total = 0
    for directory in sorted(sizes_by_directory, key = lambda d: (len(d.parts), d.as_posix())):
        unclaimed = {
            path: size
            for path, size in sizes_by_directory[directory].items()
            if (path.parent, path.stem) not in settled
        }
        charged, accounted = _directory_weight_bytes(
            sorted(homes_by_directory.get(directory, {model_path / directory: False}).items()),
            unclaimed,
            tree,
            vendor,
        )
        settled |= {(path.parent, path.stem) for path in accounted}
        total += charged
    return total if total > 0 else None


def _get_hf_safetensors_total_params(
    model_name: str, hf_token: Optional[str] = None
) -> Optional[int]:
    try:
        from utils.utils import hf_env_offline

        if hf_env_offline():
            return None

        from huggingface_hub import model_info as hf_model_info
        from hub.utils.hf_tokens import call_hub_with_anonymous_retry

        # A refused token must not drop this to the text-only config estimate.
        info = call_hub_with_anonymous_retry(hf_model_info, hf_token, model_name)
        safetensors = getattr(info, "safetensors", None)
        if isinstance(safetensors, dict):
            total = safetensors.get("total")
            if total:
                return int(total)
    except Exception as e:
        logger.warning("Could not get safetensors metadata for '%s': %s", model_name, e)
    return None


# Mirrors Core's LoRA load routing for fp8 and ModelOpt checkpoints.
_MODELOPT_FP8_ALGOS = ("FP8", "FP8_PER_TENSOR")
_INKLING2_MODEL_TYPES = ("inkling2", "inkling2_text", "inkling2_loop", "inkling2_loop_text")
_PACKED_EXPERT_DTYPES = ("fp4", "mxfp4", "nvfp4", "int4")
_OFF = ("0", "false", "off", "no")


def _namespace_to_plain(value):
    if isinstance(value, types.SimpleNamespace):
        return {k: _namespace_to_plain(v) for k, v in vars(value).items()}
    if isinstance(value, dict):
        return {k: _namespace_to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_namespace_to_plain(v) for v in value]
    return value


def _quant_dict(config) -> Optional[dict]:
    for holder in (config, getattr(config, "text_config", None)):
        quant = _namespace_to_plain(getattr(holder, "quantization_config", None))
        if isinstance(quant, dict):
            return quant
    return None


def _stored_weight_quant_method(config) -> Optional[str]:
    """fp8_block: 4-bit converts to NF4; fp8/nvfp4: kept; dense: 16-bit; None: usual sizing."""
    quant = _quant_dict(config)
    if quant is None:
        return None
    # ModelOpt up to 0.33 wrote no quant_method.
    method = str(
        quant.get("quant_method") or ("modelopt" if quant.get("quant_algo") else "")
    ).lower()
    if method == "fp8":
        nf4_off = os.environ.get("UNSLOTH_FP8_TO_NF4", "").strip().lower() in _OFF
        # DeepSeek-V4 puts expert_dtype beside quantization_config, not inside it.
        experts = (
            quant.get("expert_dtype")
            or getattr(config, "expert_dtype", None)
            or getattr(getattr(config, "text_config", None), "expert_dtype", None)
        )
        packed = str(experts or "").lower() in _PACKED_EXPERT_DTYPES
        if quant.get("weight_block_size") and not (nf4_off or packed):
            return None if quant.get("dequantize") else "fp8_block"
        return "dense" if quant.get("dequantize") else "fp8"
    if quant.get("dequantize"):
        return None
    if method != "modelopt":
        return None
    model_types = {
        str(getattr(c, "model_type", "") or "").lower()
        for c in (config, getattr(config, "text_config", None))
        if c is not None
    }
    if model_types & set(_INKLING2_MODEL_TYPES):
        return None
    inner = quant.get("quantization")
    algo = quant.get("quant_algo") or (inner.get("quant_algo") if isinstance(inner, dict) else None)
    algo = str(algo or "").upper()
    if algo == "NVFP4":
        if (
            os.environ.get("UNSLOTH_COMPRESSED_TENSORS_NVFP4_KERNELS", "1") == "0"
            or os.environ.get("UNSLOTH_PACKED_EXPERTS", "1").strip().lower() in _OFF
        ):
            return "dense"
        return "nvfp4"
    return "fp8" if algo in _MODELOPT_FP8_ALGOS else None


def _frozen_table_stored_bytes_per_param(config) -> int:
    """2 if the n-gram table is unquantized, else 1; subtracting too little is safe."""
    quant = _quant_dict(config)
    if quant is None:
        return 2
    inner = quant.get("quantization") if isinstance(quant.get("quantization"), dict) else {}
    names = []
    for holder, key in [
        (quant, k)
        for k in ("modules_to_not_convert", "ignore", "exclude_modules", "ignored_layers")
    ] + [(inner, "exclude_modules")]:
        value = holder.get(key) or []
        names += (
            [value]
            if isinstance(value, str)
            else list(value)
            if isinstance(value, (list, tuple))
            else []
        )
    table = ("ngram_embedding", "engram_table", "engram.embed")
    return (
        2
        if any(
            any(t in str(n) for t in table) or str(n).rstrip("*").rstrip(".").endswith("engram")
            for n in names
        )
        else 1
    )


def _get_hf_safetensors_file_bytes(
    model_name: str, hf_token: Optional[str] = None
) -> Optional[int]:
    try:
        from utils.utils import hf_env_offline

        if hf_env_offline():
            return None
        from utils.models.model_config import _hub_model_info

        info = _hub_model_info(model_name, hf_token, files_metadata = True)
        # Drafts in subfolders and Mistral's consolidated copy are never loaded.
        shards = [
            s
            for s in (getattr(info, "siblings", None) or [])
            if str(s.rfilename).endswith(".safetensors")
            and "/" not in str(s.rfilename)
            and not str(s.rfilename).startswith("consolidated")
        ]
        if not shards or any(not getattr(s, "size", None) for s in shards):
            return None
        return int(sum(s.size for s in shards))
    except Exception as e:
        logger.debug("Could not get safetensors file sizes for '%s': %s", model_name, e)
        return None


def _fp8_weights_stay_fp8() -> bool:
    try:
        from utils.hardware.nvidia import get_checkpoint_quant_formats
        return "fp8" in get_checkpoint_quant_formats()
    except Exception:
        return False


def _fp8_weight_map_for_estimate(model_name: str, hf_token: Optional[str] = None) -> Optional[dict]:
    try:
        directory = Path(model_name)
        if directory.is_dir():
            index = directory / "model.safetensors.index.json"
            if index.is_file():
                return json.loads(index.read_text(encoding = "utf-8")).get("weight_map")
            single = directory / "model.safetensors"
            if not single.is_file():
                return None
            with open(single, "rb") as f:
                size = int.from_bytes(f.read(8), "little")
                if not 0 < size < (100 << 20):
                    return None
                header = json.loads(f.read(size))
            return {k: "model.safetensors" for k in header if k != "__metadata__"}
        from utils.utils import hf_env_offline

        if "/" not in model_name or hf_env_offline():
            return None
        from huggingface_hub import hf_hub_download

        index_path = hf_hub_download(model_name, "model.safetensors.index.json", token = hf_token)
        return json.loads(Path(index_path).read_text(encoding = "utf-8")).get("weight_map")
    except Exception as e:
        logger.debug("Could not read the safetensors index of '%s': %s", model_name, e)
        return None


def _fp8_experts_kept_below_sm89(
    model_name: str,
    config,
    *,
    opt_in: bool = False,
    load_in_4bit: bool = False,
    hf_token: Optional[str] = None,
) -> bool:
    """Mirrors fp8_experts_stay_fp8_below_sm89 in unsloth/models/_fp8_experts_sm80.py; unsure is no."""
    env = os.environ.get("UNSLOTH_FP8_EXPERTS_KEEP_SM80", "0").strip().lower()
    if not (opt_in or env in ("1", "true", "on", "yes")):
        return False
    try:
        if load_in_4bit or IS_ROCM or get_device() != DeviceType.CUDA:
            return False
        for name, default in (
            ("UNSLOTH_MOE_FP8_FUSED", "auto"),
            ("UNSLOTH_MOE_FP8_FUSED_SM80", "1"),
        ):
            if os.environ.get(name, default).strip().lower() in _OFF + ("dequant",):
                return False
        quant = _quant_dict(config)
        if quant is None or str(quant.get("quant_method") or "").lower() != "fp8":
            return False
        block = quant.get("weight_block_size")
        if quant.get("dequantize") or not (isinstance(block, (list, tuple)) and len(block) == 2):
            return False
        from utils.hardware.nvidia import _min_compute_capability

        floor = _min_compute_capability()
        if floor is None or not ((8, 0) <= tuple(floor) < (8, 9)):
            return False
        spec = importlib.util.find_spec("unsloth_zoo")
        origin = getattr(spec, "origin", None) if spec is not None else None
        if (
            not origin
            or not (Path(origin).parent / "temporary_patches" / "moe_fp8_grouped.py").is_file()
        ):
            return False
        weight_map = _fp8_weight_map_for_estimate(model_name, hf_token = hf_token)
        if not isinstance(weight_map, dict):
            return False
        convert = tuple(
            c for c in (quant.get("modules_to_convert") or ()) if isinstance(c, str) and c
        )
        experts = 0
        for key in weight_map:
            suffix = next((s for s in (".weight_scale_inv", "_scale_inv") if key.endswith(s)), None)
            if suffix is None:
                continue
            weight = key[: -len(suffix)]
            if ".experts." in weight or weight.endswith(".experts"):
                experts += 1
            elif not any(c in weight for c in convert):
                return False
        return experts > 0
    except Exception as e:
        logger.debug("Could not check the sm80 FP8 expert keep for '%s': %s", model_name, e)
        return False


def _core_loads_other_repo(model_name: str, load_in_4bit: bool) -> bool:
    """Core may swap an fp8 repo for another; an fp8 target keeps the fp8 load."""
    try:
        from utils.models.unsloth_mirror import _mapper_tables
        tables = _mapper_tables()
    except Exception:
        tables = None
    if not tables:
        return False
    target = tables[1 if load_in_4bit else 2].get(str(model_name).strip().lower())
    return bool(target) and "fp8" not in str(target).lower()


def _core_runs_prequantized_bnb() -> bool:
    """Mirrors Core's pre-quantized bnb checks without importing torch; unsure is no."""
    device_type = sys.modules.get("unsloth.device_type")
    if device_type is not None and hasattr(device_type, "ALLOW_PREQUANTIZED_MODELS"):
        return device_type.ALLOW_PREQUANTIZED_MODELS is True
    try:
        from utils.bnb_stand_in import low_bit_support

        support = low_bit_support()
        if not support.four_bit:
            return False
        if IS_ROCM:
            # Below bitsandbytes 0.49.2, AMD Instinct cannot run blocksize 64.
            from packaging.version import Version
            return Version(support.version) >= Version("0.49.2")
    except Exception:
        return False
    return True


def _prequantized_bnb_4bit(model_name: str, config, load_in_4bit: bool) -> bool:
    """bnb 4-bit can stay 4-bit with 4-bit off, unless Core swaps in 16-bit."""
    quant = _quant_dict(config)
    if quant is None or str(quant.get("quant_method") or "").lower() != "bitsandbytes":
        return False
    if quant.get("load_in_4bit", quant.get("_load_in_4bit")) is not True:
        return False
    if not _core_runs_prequantized_bnb():
        return False
    if load_in_4bit:
        return True
    try:
        from utils.models.unsloth_mirror import _mapper_tables
        tables = _mapper_tables()
    except Exception:
        tables = None
    if not tables:
        return False
    lower = str(model_name).strip().lower()
    return lower not in tables[0] and lower not in tables[2]


def _stored_weight_bytes_for_load(
    model_name: str,
    config,
    load_in_4bit: bool,
    hf_token: Optional[str] = None,
) -> Optional[int]:
    if config is None or _core_loads_other_repo(model_name, load_in_4bit):
        return None
    method = _stored_weight_quant_method(config)
    if method is None or (method == "fp8_block" and load_in_4bit):
        return None
    return _prequantized_weight_bytes(model_name, config, hf_token = hf_token)


def _prequantized_weight_bytes(
    model_name: str,
    config,
    hf_token: Optional[str] = None,
    keep_fp8_experts: bool = False,
) -> Optional[int]:
    method = _stored_weight_quant_method(config)
    if method in (None, "dense") or (
        method.startswith("fp8") and not (keep_fp8_experts or _fp8_weights_stay_fp8())
    ):
        return None
    return _stored_checkpoint_bytes(model_name, hf_token = hf_token)


def _stored_checkpoint_bytes(model_name: str, hf_token: Optional[str] = None) -> Optional[int]:
    from utils.paths.path_utils import is_network_or_device_path

    if Path(model_name).is_dir():
        # A partial download would read as a small checkpoint.
        for index in Path(model_name).glob("*.safetensors.index.json"):
            try:
                shards = set(
                    json.loads(index.read_text(encoding = "utf-8")).get("weight_map", {}).values()
                )
            except Exception:
                return None
            if any(
                is_network_or_device_path(shard) or not (index.parent / shard).is_file()
                for shard in shards
            ):
                return None
    local = _get_local_weight_size_bytes(model_name)
    if local:
        return local
    if "/" in model_name and not Path(model_name).exists():
        return _get_hf_safetensors_file_bytes(model_name, hf_token = hf_token)
    return None


def _load_config_for_gpu_estimate(model_name: str, hf_token: Optional[str] = None):
    # Read raw config.json so auto_map Python never runs.
    try:
        from utils.transformers_version import _load_config_json

        cfg = _load_config_json(model_name, hf_token = hf_token)
        if cfg is None:
            return None

        def _to_ns(d):
            if isinstance(d, dict):
                return types.SimpleNamespace(**{k: _to_ns(v) for k, v in d.items()})
            return d

        return _to_ns(cfg)
    except Exception as e:
        tier = "default"
        needed = None
        try:
            from utils.transformers_version import _tier_version, get_transformers_tier
            tier = get_transformers_tier(model_name)
            needed = _tier_version(tier)
        except Exception:
            pass
        if tier != "default":
            logger.info(
                "Config for '%s' not parseable by the default transformers; "
                "needs transformers %s and will be loaded with that sidecar in the worker",
                model_name,
                needed or "5.x",
            )
        else:
            logger.warning("Could not load config for '%s': %s", model_name, e)
        return None


_ATTENTION_NEEDS_CORE = ("gemma3n", "deepseek_v4", "gpt_oss")


def _attention_impl_without_core(config, model_class, registered: bool) -> Optional[str]:
    """ "sdpa" stands for all LINEAR_ATTENTION_IMPLS; None when only Core can tell."""
    if not registered:
        return "eager"
    if (
        config.model_type == "gpt_oss"
        and "UNSLOTH_ENABLE_FLEX_ATTENTION" not in os.environ
        and "UNSLOTH_COMPILE_DISABLE" not in os.environ
    ):
        return "flex_attention"
    if (
        getattr(model_class, "_supports_sdpa", None) is True
        and not config.model_type.startswith(_ATTENTION_NEEDS_CORE)
        and getattr(config, "_attn_implementation", None) != "eager"
        and getattr(config, "attn_implementation", None) != "eager"
    ):
        return "sdpa"
    return None


def _determine_attention_impl_for_gpu_estimate(config) -> str:
    # On Windows ROCm torch._C._distributed_c10d will not import, so stub it first.
    if sys.platform == "win32" and IS_ROCM:

        class _Dummy:
            pass

        for _c10d_name in (
            "torch._C._distributed_c10d",
            "torch._C._distributed_autograd",
            "torch._C._distributed_rpc",
        ):
            if _c10d_name not in sys.modules:
                _stub = types.ModuleType(_c10d_name)
                for _sym in (
                    "FakeProcessGroup",
                    "ProcessGroup",
                    "Work",
                    "Store",
                    "PrefixStore",
                    "FileStore",
                    "TCPStore",
                    "HashStore",
                    "Reducer",
                    "Logger",
                    "DistributedDebugLevel",
                    "GradBucket",
                    "BuiltinCommHookType",
                ):
                    setattr(_stub, _sym, _Dummy)
                sys.modules[_c10d_name] = _stub

    try:
        import torch.distributed as _td
        for _attr, _stub in (
            ("is_initialized", lambda: False),
            ("is_available", lambda: False),
            ("get_rank", lambda: 0),
            ("get_world_size", lambda: 1),
            ("is_torchelastic_launched", lambda: False),
        ):
            if not hasattr(_td, _attr):
                setattr(_td, _attr, _stub)
    except ImportError:
        pass

    from transformers import AutoModel, AutoModelForCausalLM
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    model_type = getattr(config, "model_type", None)
    config_class = CONFIG_MAPPING[model_type] if model_type in CONFIG_MAPPING else config.__class__

    model_class = None
    for auto_model in (AutoModelForCausalLM, AutoModel):
        mapping = getattr(auto_model, "_model_mapping", None)
        if mapping is None:
            continue
        try:
            if config_class in mapping:
                model_class = mapping[config_class]
                break
        except Exception:
            continue

    # Importing Core is heavy and sets env vars; Windows ROCm always imports it, as a failed import means eager.
    if "unsloth.models._utils" not in sys.modules and not (sys.platform == "win32" and IS_ROCM):
        impl = _attention_impl_without_core(
            config, model_class, registered = model_type in CONFIG_MAPPING
        )
        if impl is not None:
            return impl

    from unsloth.models._utils import resolve_attention_implementation

    # Deepcopy: the resolver writes onto nested sub-configs.
    impl = resolve_attention_implementation(model_class, copy.deepcopy(config))
    # Inlined because callers stub the unsloth import.
    if isinstance(impl, dict):
        named = [value for key, value in impl.items() if key != "" and value is not None]
        impl = named[0] if named else impl.get("", "eager")
    # gpt-oss resolves to "eager" but trains with FlexAttention.
    in_training = getattr(
        sys.modules["unsloth.models._utils"], "attention_used_in_training", lambda _, name: name
    )
    return in_training(model_type, impl)


def _estimate_fp16_model_size_bytes_from_config(config) -> Optional[int]:
    from .vram_estimation import extract_arch_config, compute_total_params

    arch = extract_arch_config(config)
    if arch is None:
        return None
    return compute_total_params(arch) * 2


def _estimate_fp16_model_size_bytes_from_vllm_utils(config) -> Optional[int]:
    if config is None:
        return None

    previous_unsloth_present = os.environ.get("UNSLOTH_IS_PRESENT")
    os.environ["UNSLOTH_IS_PRESENT"] = "1"
    try:
        from unsloth_zoo import vllm_utils as _vllm_utils

        synthetic_total_bytes = 1024 * (1024**3)
        original_get_mem_info = _vllm_utils.get_mem_info
        try:
            _vllm_utils.get_mem_info = lambda: (
                synthetic_total_bytes,
                synthetic_total_bytes,
            )
            _, _, _, memory_left_for_kv_cache_gb = _vllm_utils.approximate_vllm_memory_usage(
                config,
                load_in_4bit = False,
                load_in_8bit = False,
                max_seq_length = 1,
                gpu_memory_utilization = 1.0,
                enable_lora = False,
                account_for_gradients = False,
                cuda_graph_overhead = False,
            )
        finally:
            _vllm_utils.get_mem_info = original_get_mem_info
    except Exception as e:
        logger.debug("Could not estimate model size via vllm_utils: %s", e)
        return None
    finally:
        if previous_unsloth_present is None:
            os.environ.pop("UNSLOTH_IS_PRESENT", None)
        else:
            os.environ["UNSLOTH_IS_PRESENT"] = previous_unsloth_present

    model_size_gb = 1024.0 - memory_left_for_kv_cache_gb
    if model_size_gb <= 0:
        return None
    return int(round(model_size_gb * (1024**3)))


def estimate_fp16_model_size_bytes(
    model_name: str, hf_token: Optional[str] = None
) -> tuple[Optional[int], str]:
    estimate_model = _resolve_model_identifier_for_gpu_estimate(model_name, hf_token = hf_token)

    total_params = None
    if "/" in estimate_model and not Path(estimate_model).exists():
        total_params = _get_hf_safetensors_total_params(estimate_model, hf_token = hf_token)
    if total_params:
        return int(total_params * 2), "safetensors"

    config = _load_config_for_gpu_estimate(estimate_model, hf_token = hf_token)
    config_bytes: Optional[int] = None
    if config is not None:
        config_bytes = _estimate_fp16_model_size_bytes_from_config(config)

    local_bytes = _get_local_weight_size_bytes(estimate_model)

    # Config bytes cover only the text tower, so take the larger to count vision/audio.
    if config_bytes is not None and local_bytes is not None:
        if local_bytes > config_bytes:
            return local_bytes, "weight_bytes"
        return config_bytes, "config"
    if config_bytes is not None:
        return config_bytes, "config"
    if local_bytes is not None:
        return local_bytes, "weight_bytes"

    vllm_bytes = _estimate_fp16_model_size_bytes_from_vllm_utils(config)
    if vllm_bytes is not None:
        return vllm_bytes, "vllm_utils"

    return None, "unavailable"


def estimate_required_model_memory_gb(
    model_name: str,
    *,
    hf_token: Optional[str] = None,
    training_type: Optional[str] = None,
    load_in_4bit: bool = True,
    batch_size: int = 4,
    max_seq_length: int = 2048,
    lora_rank: int = 16,
    target_modules: Optional[list] = None,
    gradient_checkpointing: str = "unsloth",
    optimizer: str = "adamw_8bit",
    fp8_experts_keep_sm80: bool = False,
    lora_base_precision: Optional[str] = None,
) -> tuple[Optional[float], Dict[str, Any]]:
    from .vram_estimation import (
        TrainingVramConfig,
        extract_arch_config,
        estimate_training_vram,
        frozen_table_params,
        compute_total_params,
        compute_optimizer_bytes,
        compute_gradient_bytes,
        CUDA_OVERHEAD_BYTES,
        QUANT_4BIT_FACTOR,
        DEFAULT_TARGET_MODULES,
    )

    model_size_bytes, source = estimate_fp16_model_size_bytes(model_name, hf_token = hf_token)
    metadata: Dict[str, Any] = {
        "mode": "inference" if training_type is None else "training",
        "model_size_source": source,
    }
    if model_size_bytes is None:
        metadata["required_gb"] = None
        return None, metadata

    model_size_gb = model_size_bytes / (1024**3)
    metadata["model_size_gb"] = round(model_size_gb, 3)
    min_buffer_gb = 2.0

    if training_type is None:
        config = stored_bytes = bnb_bytes = None
        try:
            estimate_model = _resolve_model_identifier_for_gpu_estimate(
                model_name, hf_token = hf_token
            )
            config = _load_config_for_gpu_estimate(estimate_model, hf_token = hf_token)
            if _prequantized_bnb_4bit(estimate_model, config, load_in_4bit):
                load_in_4bit = True
                metadata["prequantized_bnb_4bit"] = True
                # llm_int8_skip_modules stay 16-bit, which the 4-bit factor would discount.
                bnb_bytes = _stored_checkpoint_bytes(estimate_model, hf_token = hf_token)
            else:
                stored_bytes = _stored_weight_bytes_for_load(
                    estimate_model, config, load_in_4bit, hf_token = hf_token
                )
        except Exception as e:
            logger.debug("Could not read the stored quantization of '%s': %s", model_name, e)
        if stored_bytes:
            stored_gb = int(stored_bytes) / (1024**3)
            metadata["prequantized_weight_gb"] = round(stored_gb, 3)
            required_gb = stored_gb + max(stored_gb * 0.3, min_buffer_gb)
        elif load_in_4bit:
            base_4bit_gb = model_size_gb / QUANT_4BIT_FACTOR
            if bnb_bytes:
                # Frozen n-gram tables stay off the GPU; bitsandbytes stores them 16-bit.
                table = frozen_table_params(config) * 2
                gpu_bytes = int(bnb_bytes) - table if int(bnb_bytes) > table else int(bnb_bytes)
                base_4bit_gb = max(base_4bit_gb, gpu_bytes / (1024**3))
            required_gb = base_4bit_gb + max(base_4bit_gb * 0.3, min_buffer_gb)
        elif lora_base_precision:
            from core.training.low_precision import base_precision_weight_share

            base_gb = model_size_gb * base_precision_weight_share(lora_base_precision, config)
            metadata["lora_base_precision"] = lora_base_precision
            required_gb = base_gb + max(base_gb * 0.3, min_buffer_gb)
        else:
            required_gb = model_size_gb * 1.3
        metadata["required_gb"] = round(required_gb, 3)
        return required_gb, metadata

    training_method = (
        "full" if training_type == "Full Finetuning" else ("qlora" if load_in_4bit else "lora")
    )
    vram_config = TrainingVramConfig(
        training_method = training_method,
        batch_size = batch_size,
        max_seq_length = max_seq_length,
        lora_rank = lora_rank,
        target_modules = target_modules or list(DEFAULT_TARGET_MODULES),
        gradient_checkpointing = gradient_checkpointing,
        optimizer = optimizer,
        load_in_4bit = load_in_4bit,
    )

    estimate_model = _resolve_model_identifier_for_gpu_estimate(model_name, hf_token = hf_token)
    config = _load_config_for_gpu_estimate(estimate_model, hf_token = hf_token)
    if config is not None:
        try:
            vram_config.attention_implementation = _determine_attention_impl_for_gpu_estimate(
                config
            )
        except Exception as e:
            # Debug only: expected on every Windows ROCm estimate.
            logger.debug(
                "Could not resolve attention implementation for '%s': %s",
                estimate_model,
                e,
            )
            vram_config.attention_implementation = "eager"
    arch = extract_arch_config(config) if config is not None else None

    if arch is not None:
        if arch.whisper_decoder_layers and training_method == "qlora":
            # The trainer always loads Whisper in 16-bit.
            training_method = vram_config.training_method = "lora"
            load_in_4bit = vram_config.load_in_4bit = False
        # LoRA on fp8/ModelOpt keeps stored weights; Core drops 4-bit except on block fp8, which it converts to NF4.
        method = None
        if training_method == "lora" and _prequantized_bnb_4bit(
            estimate_model, config, load_in_4bit
        ):
            # LoRA "16-bit" on a bnb checkpoint still trains on its 4-bit weights.
            vram_config.training_method = "qlora"
            vram_config.load_in_4bit = True
            metadata["prequantized_bnb_4bit"] = True
        elif training_method != "full" and not _core_loads_other_repo(estimate_model, load_in_4bit):
            method = _stored_weight_quant_method(config)
        stored_bytes = None
        if method is not None and not (method == "fp8_block" and load_in_4bit):
            if load_in_4bit:
                vram_config.training_method = "lora"
                vram_config.load_in_4bit = False
            keep_fp8_experts = (
                method.startswith("fp8")
                and not load_in_4bit
                and _fp8_experts_kept_below_sm89(
                    estimate_model,
                    config,
                    opt_in = fp8_experts_keep_sm80,
                    hf_token = hf_token,
                )
            )
            stored_bytes = _prequantized_weight_bytes(
                estimate_model, config, hf_token = hf_token, keep_fp8_experts = keep_fp8_experts
            )
            if keep_fp8_experts and stored_bytes:
                metadata["fp8_experts_kept_sm80"] = True
        stored_table = 0
        if stored_bytes:
            stored_table = frozen_table_params(config) * _frozen_table_stored_bytes_per_param(
                config
            )
            if int(stored_bytes) > stored_table:
                vram_config.model_weights_override = int(stored_bytes) - stored_table
            else:  # a partial download: keep the computed size
                stored_bytes, stored_table = None, 0
        breakdown = estimate_training_vram(arch, vram_config)
        arch_fp16_bytes = compute_total_params(arch) * 2
        table_bytes = frozen_table_params(config, full_finetuning = training_method == "full") * 2
        if table_bytes:
            metadata["frozen_table_gb"] = round((stored_table or table_bytes) / (1024**3), 2)
        extra_bytes = max(0, int(model_size_bytes) - arch_fp16_bytes - table_bytes)
        if stored_bytes:
            metadata["prequantized_weight_gb"] = round(breakdown.model_weights / (1024**3), 3)
            extra_bytes = 0
        if extra_bytes > 0:
            breakdown.model_weights += extra_bytes
            if training_method == "full":
                extra_params = extra_bytes // 2
                breakdown.optimizer_states += compute_optimizer_bytes(
                    extra_params,
                    vram_config.optimizer,
                )
                breakdown.gradients += compute_gradient_bytes(extra_params)
        from utils.models.diffusion_lm import ACTIVATION_FACTOR, diffusion_lm_profile

        diffusion_profile = diffusion_lm_profile(
            {
                "model_type": getattr(config, "model_type", None),
                "architectures": getattr(config, "architectures", None),
            }
        )
        activation_factor = ACTIVATION_FACTOR.get(diffusion_profile, 1.0)
        if activation_factor != 1.0:
            breakdown.activations = int(breakdown.activations * activation_factor)
            metadata["diffusion_lm_profile"] = diffusion_profile
        required_gb = breakdown.total / (1024**3)
        metadata["required_gb"] = round(required_gb, 3)
        metadata["estimation_mode"] = "detailed"
        metadata["attention_implementation"] = vram_config.attention_implementation
        metadata["vram_breakdown"] = breakdown.to_gb_dict()
        # Parent-visible ids can exceed the visible count after a GPU hotplug; all need entries.
        max_gpus = max(1, get_visible_gpu_count(), len(get_parent_visible_gpu_ids()))
        for n_gpus in range(1, max_gpus + 1):
            metadata["vram_breakdown"][f"min_per_gpu_{n_gpus}"] = round(
                breakdown.min_gpu_vram(n_gpus) / (1024**3), 3
            )
        return required_gb, metadata

    overhead_gb = CUDA_OVERHEAD_BYTES / (1024**3)
    if training_method == "full":
        required_gb = model_size_gb * 3.5 + overhead_gb
    elif training_method == "qlora":
        base_4bit_gb = model_size_gb / QUANT_4BIT_FACTOR
        lora_overhead_gb = model_size_gb * 0.04
        act_gb = model_size_gb * 0.15 * (batch_size / 4) * (max_seq_length / 2048)
        required_gb = base_4bit_gb + lora_overhead_gb + act_gb + overhead_gb
    else:
        lora_overhead_gb = model_size_gb * 0.04
        act_gb = model_size_gb * 0.15 * (batch_size / 4) * (max_seq_length / 2048)
        required_gb = model_size_gb + lora_overhead_gb + act_gb + overhead_gb

    metadata["required_gb"] = round(required_gb, 3)
    metadata["estimation_mode"] = "fallback"
    return required_gb, metadata


_CONCRETE_GFX_ARCH = re.compile(r"^gfx[0-9][0-9a-f]{2,4}$")
_KERNEL_PACK_NAME = re.compile(r"^torch_(.+)\.kpack$", re.IGNORECASE)


def _torch_kernel_pack_arches(torch) -> Optional[set[str]]:
    """Arches with an installed AMD kernel pack; None if torch has no per-arch packs or they can't be read."""
    try:
        pack_dir = Path(torch.__file__).parent / ".kpack"
        if not pack_dir.is_dir():
            return None
        arches: set[str] = set()
        for entry in pack_dir.iterdir():
            match = _KERNEL_PACK_NAME.match(entry.name)
            if not match:
                continue
            arch = match.group(1).lower()
            # A family or generic pack could cover devices no token names.
            if not _CONCRETE_GFX_ARCH.match(arch):
                return None
            arches.add(arch)
        return arches or None
    except Exception as e:
        logger.debug("torch kernel pack probe failed: %s", e)
        return None


def _props_gfx_arch(props) -> str:
    for attr in ("gcnArchName", "gcn_arch_name", "arch_name", "gfx_arch_name"):
        arch = (getattr(props, attr, "") or "").split(":")[0].strip().lower()
        if arch:
            return arch
    return ""


def _torch_ordinal_physical_ids(device_count: int) -> Optional[list[int]]:
    visible_spec = _get_parent_visible_gpu_spec()
    physical_ids = visible_spec["numeric_ids"]
    if physical_ids is None:
        return None
    if device_count > len(physical_ids):
        # Without a mask, torch ordinals include GPUs AMD SMI may miss (#8792).
        if visible_spec["raw"] is None:
            return list(range(device_count))
        logger.debug(
            "Skipping torch arch gate: %s torch devices but mask %r names %s ids",
            device_count,
            visible_spec["raw"],
            len(physical_ids),
        )
        return None
    return list(physical_ids)


def rocm_ordinals_without_torch_kernels() -> set[int]:
    """Use torch's presented arch even under HSA_OVERRIDE_GFX_VERSION (#7624)."""
    try:
        torch = torch_facts()
        if not (
            getattr(torch.version, "hip", None) is not None
            or "rocm" in getattr(torch, "__version__", "").lower()
        ):
            return set()
        if not (hasattr(torch, "cuda") and torch.cuda.is_available()):
            return set()

        tokens = [
            token
            for token in (
                str(arch).split(":")[0].strip().lower()
                for arch in (torch.cuda.get_arch_list() or ())
            )
            if token
        ]
        # Generic code objects cover devices no exact token names.
        unknown = sorted(t for t in tokens if not _CONCRETE_GFX_ARCH.match(t))
        if unknown:
            logger.debug("torch arch list carries non-concrete tokens %s; not gating", unknown)
            return set()
        if not tokens:
            return set()
        supported = set(tokens)
        packs = _torch_kernel_pack_arches(torch)
        if packs is not None:
            supported &= packs

        gaps: set[int] = set()
        for ordinal in range(torch.cuda.device_count()):
            try:
                props = torch.cuda.get_device_properties(ordinal)
            except Exception:
                continue
            arch = _props_gfx_arch(props)
            if not arch:
                logger.debug("Torch arch gate: device %s reports no arch; not gating it", ordinal)
                continue
            if arch not in supported:
                gaps.add(ordinal)
        return gaps
    except Exception as e:
        logger.debug("torch arch coverage probe failed: %s", e)
        return set()


def rocm_gpu_ids_without_torch_kernels() -> set[int]:
    if _rocm_device_ordinal_active() or _rocm_visibility_masks_are_stacked():
        return set()
    gaps = rocm_ordinals_without_torch_kernels()
    if not gaps:
        return set()
    try:
        import torch

        count = torch.cuda.device_count()
        physical_ids = _torch_ordinal_physical_ids(count)
        if physical_ids is None:
            return set()
        if len(gaps) < count:
            return {physical_ids[o] for o in gaps}
        logger.warning(
            "The installed PyTorch build has no kernels for any GPU on this host "
            "(built for %s); leaving device selection alone.",
            _torch_kernel_arch_tokens(),
        )
    except Exception as e:
        logger.debug("Could not map torch devices to physical ids: %s", e)
    return set()


def _torch_kernel_arch_tokens() -> list[str]:
    try:
        import torch

        tokens = {
            str(arch).split(":")[0].strip().lower()
            for arch in (torch.cuda.get_arch_list() or ())
            if str(arch).strip()
        }
        packs = _torch_kernel_pack_arches(torch)
        return sorted(tokens & packs if packs is not None else tokens)
    except Exception:
        return []


def _describe_rocm_gpus(gpu_ids) -> list[str]:
    wanted = {int(gpu_id) for gpu_id in gpu_ids}
    labels: Dict[int, str] = {}
    try:
        import torch

        count = torch.cuda.device_count()
        physical_ids = _get_parent_visible_gpu_spec()["numeric_ids"]
        if physical_ids is None or count > len(physical_ids):
            physical_ids = list(range(count))
        for ordinal, physical in enumerate(physical_ids[:count]):
            if physical not in wanted:
                continue
            props = torch.cuda.get_device_properties(ordinal)
            arch = _props_gfx_arch(props)
            detail = ", ".join(
                part for part in (str(getattr(props, "name", "") or ""), arch) if part
            )
            labels[physical] = f"GPU {physical} ({detail})" if detail else f"GPU {physical}"
    except Exception as e:
        logger.debug("Could not describe GPUs %s: %s", sorted(wanted), e)
    return [labels.get(gpu_id, f"GPU {gpu_id}") for gpu_id in sorted(wanted)]


def torch_kernels_refusal(ordinal: int) -> str:
    import torch

    props = torch.cuda.get_device_properties(ordinal)
    arch = _props_gfx_arch(props)
    built_for = ", ".join(_torch_kernel_arch_tokens()) or "other GPU architectures"
    message = (
        f"{getattr(props, 'name', '') or f'GPU {ordinal}'} ({arch}) cannot run the PyTorch build this "
        f"Unsloth Studio installed, which has kernels for {built_for} only."
    )
    if os.name == "nt" and os.environ.get("HSA_OVERRIDE_GFX_VERSION"):
        message += " HSA_OVERRIDE_GFX_VERSION has no effect on Windows."
    if _torch_kernel_pack_arches(torch) is None:
        return f"{message} Pick another GPU, or reinstall Unsloth Studio for that card."
    return (
        f"{message} Pick another GPU, or set UNSLOTH_ROCM_GFX_ARCH={arch} and run "
        f"`unsloth studio update` to install its kernels."
    )


def reject_gpu_ids_without_torch_kernels(gpu_ids) -> None:
    uncovered = sorted(
        set(int(gpu_id) for gpu_id in gpu_ids) & rocm_gpu_ids_without_torch_kernels()
    )
    if not uncovered:
        return
    built_for = ", ".join(_torch_kernel_arch_tokens()) or "other GPU architectures"
    raise ValueError(
        f"{', '.join(_describe_rocm_gpus(uncovered))} cannot run the PyTorch build this Unsloth Studio installed, "
        f"which has kernels for {built_for} only. Pick another GPU, or reinstall Unsloth "
        f"Studio for that card."
    )


# From TheRock 10.1 HIP loads a kernel pack per device arch. Older runtimes (the rocm7.14.0 wheel) load the first covered
# device's pack and register it for every card, so a card of another arch faults at its first kernel launch.
# Keyed on the wheel's +rocm tag: the 10.1 runtime still reports torch.version.hip as 7.16.
_KPACK_PER_ARCH_ROCM = (10, 1)


def rocm_ordinals_on_another_arch_pack() -> tuple[str, set[int]]:
    """(arch whose kernel pack this process loads, torch ordinals of another arch), or ("", set()). Fails open."""
    try:
        import torch

        match = re.search(r"\+rocm(\d+)\.(\d+)", str(getattr(torch, "__version__", "") or ""))
        if not match or (int(match[1]), int(match[2])) >= _KPACK_PER_ARCH_ROCM:
            return "", set()
        packs = _torch_kernel_pack_arches(torch)
        if not packs or not torch.cuda.is_available():
            return "", set()
        arches = []
        for ordinal in range(torch.cuda.device_count()):
            try:
                arches.append(_props_gfx_arch(torch.cuda.get_device_properties(ordinal)))
            except Exception:
                arches.append("")
        for arch in arches:
            if not arch:
                # An unread card ahead of the first covered one may be the one whose pack loads.
                return "", set()
            if arch in packs:
                return arch, {o for o, a in enumerate(arches) if a and a != arch}
        return "", set()
    except Exception as e:
        logger.debug("kernel pack arch probe failed: %s", e)
        return "", set()


def reject_ordinals_on_another_arch_pack(ordinals) -> None:
    """For work run in this process (the image engine), where every visible card shares one loaded kernel pack."""
    loaded, foreign = rocm_ordinals_on_another_arch_pack()
    bad = sorted(set(int(o) for o in ordinals) & foreign)
    if not bad:
        return
    try:
        visible = get_parent_visible_gpu_ids()
        physical = [visible[o] if o < len(visible) else o for o in bad]
    except Exception:
        physical = bad
    raise ValueError(
        f"{', '.join(_describe_rocm_gpus(physical))} cannot run here: this ROCm runtime loads the {loaded} "
        f"kernels for every GPU in the process. Pick a {loaded} GPU, or leave the GPU selection on automatic."
    )


def gpu_ids_with_torch_kernels() -> Optional[list[int]]:
    uncovered = rocm_gpu_ids_without_torch_kernels()
    if not uncovered:
        return None
    try:
        import torch
        visible = _torch_ordinal_physical_ids(torch.cuda.device_count())
    except Exception as e:
        logger.debug("Could not map torch devices to physical ids: %s", e)
        return None
    covered = [gpu_id for gpu_id in visible or () if gpu_id not in uncovered]
    if not covered:
        return None
    logger.warning(
        "Hiding GPU(s) %s from this worker: the installed PyTorch build has no kernels "
        "for their architecture.",
        sorted(uncovered),
    )
    return covered


def auto_select_gpu_ids(
    model_name: str,
    *,
    hf_token: Optional[str] = None,
    training_type: Optional[str] = None,
    load_in_4bit: bool = True,
    batch_size: int = 4,
    max_seq_length: int = 2048,
    lora_rank: int = 16,
    target_modules: Optional[list] = None,
    gradient_checkpointing: str = "unsloth",
    optimizer: str = "adamw_8bit",
    required_override_gb: Optional[float] = None,
    required_override_source: str = "override",
    max_gpus: Optional[int] = None,
    fp8_experts_keep_sm80: bool = False,
    lora_base_precision: Optional[str] = None,
) -> tuple[Optional[list[int]], Dict[str, Any]]:
    metadata: Dict[str, Any] = {"selection_mode": "auto"}

    if get_device() not in (DeviceType.CUDA, DeviceType.XPU):
        metadata["selection_mode"] = "non_accelerator"
        return None, metadata

    if required_override_gb is None:
        required_gb, estimate_metadata = estimate_required_model_memory_gb(
            model_name,
            hf_token = hf_token,
            training_type = training_type,
            load_in_4bit = load_in_4bit,
            batch_size = batch_size,
            max_seq_length = max_seq_length,
            lora_rank = lora_rank,
            target_modules = target_modules,
            gradient_checkpointing = gradient_checkpointing,
            optimizer = optimizer,
            fp8_experts_keep_sm80 = fp8_experts_keep_sm80,
            lora_base_precision = lora_base_precision,
        )
    else:
        required_gb = float(required_override_gb)
        estimate_metadata = {
            "mode": "inference" if training_type is None else "training",
            "model_size_source": required_override_source,
            "required_gb": round(required_gb, 3),
        }
    metadata.update(estimate_metadata)
    parent_visible_spec = _get_parent_visible_gpu_spec()
    metadata["parent_cuda_visible_devices"] = parent_visible_spec["raw"]

    if not parent_visible_spec["supports_explicit_gpu_ids"]:
        metadata["selection_mode"] = "inherit_parent_visible"
        metadata["selected_gpu_ids"] = None
        return None, metadata

    # Must precede the free-memory rank and every fallback.
    _uncovered = rocm_gpu_ids_without_torch_kernels()
    if _uncovered:
        logger.warning(
            "Excluding GPU(s) %s from automatic selection: the installed PyTorch "
            "build has no kernels for their architecture.",
            sorted(_uncovered),
        )

    def _covered(ids):
        return [gpu_id for gpu_id in ids if gpu_id not in _uncovered]

    if required_gb is None:
        parent_ids = _covered(get_parent_visible_gpu_ids())
        metadata["selection_mode"] = "fallback_all"
        metadata["selected_gpu_ids"] = parent_ids
        return parent_ids, metadata

    smi_by_ordinal = (
        _smi_rows_for_cuda_ordinals(get_parent_visible_gpu_ids())
        if parent_visible_spec.get("index_kind") != "cuda_device"
        and _mask_names_cuda_ordinals(parent_visible_spec)
        else None
    )
    if smi_by_ordinal is not None:
        utilization = smi_by_ordinal
    elif parent_visible_spec.get("index_kind") != "cuda_device" and _mask_names_cuda_ordinals(
        parent_visible_spec
    ):
        # These rows carry mask ids, so the MIG correction must not run on them.
        utilization = {
            "mig_corrected": True,
            "devices": [
                {
                    "index": td["index"],
                    "vram_total_gb": td["total_gb"],
                    "vram_used_gb": td["used_gb"],
                }
                for td in _torch_get_per_device_info(get_parent_visible_gpu_ids())
            ],
        }
    else:
        utilization = get_visible_gpu_utilization()
    devices = [d for d in utilization.get("devices", []) if d.get("index") not in _uncovered]
    # MIG instance rows carry slice memory; the card correction would overwrite it.
    if not utilization.get("mig_corrected") and utilization.get("index_kind") != "cuda_device":
        devices = _with_mig_instance_memory(devices)
    parent_ids = _covered(get_parent_visible_gpu_ids())

    if not devices:
        metadata["selection_mode"] = "fallback_all"
        metadata["selected_gpu_ids"] = parent_ids
        return parent_ids, metadata

    gpu_candidates = []
    for device in devices:
        free_gb = device_free_vram_gb(device)
        if free_gb is None:
            continue
        gpu_candidates.append(
            {
                "index": device["index"],
                "free_gb": free_gb,
            }
        )

    if not gpu_candidates:
        metadata["selection_mode"] = "fallback_all"
        metadata["selected_gpu_ids"] = parent_ids
        return parent_ids, metadata

    ranked = sorted(gpu_candidates, key = lambda item: (-item["free_gb"], item["index"]))
    free_by_index = {item["index"]: item["free_gb"] for item in ranked}
    selected: list[int] = []
    usable_gb = 0.0
    multi_gpu_overhead = 0.85

    # Activations do not shard: each GPU needs its weight shard plus the full activation cost.
    vram_breakdown = estimate_metadata.get("vram_breakdown", {})

    # A ROCm APU's free memory is the shared host pool, so a fitting discrete card goes first.
    if IS_ROCM and len(ranked) > 1:
        unified = {
            td["index"]
            for td in _torch_get_device_inventory(get_parent_visible_gpu_ids())
            if td.get("_rocm_known_unified")
        }
        if unified and ranked[0]["index"] in unified:
            discrete = next(
                (c for c in ranked if c["index"] not in unified and c["free_gb"] >= required_gb),
                None,
            )
            if discrete is not None:
                ranked = [discrete] + [c for c in ranked if c is not discrete]

    for candidate in ranked[:max_gpus]:
        selected.append(candidate["index"])
        if len(selected) == 1:
            usable_gb = candidate["free_gb"]
        else:
            first_gpu_id = selected[0]
            usable_gb = free_by_index[first_gpu_id] + sum(
                free_by_index[gpu_id] * multi_gpu_overhead for gpu_id in selected[1:]
            )

        total_fits = usable_gb >= required_gb

        per_gpu_fits = True
        if total_fits and len(selected) > 1:
            min_key = f"min_per_gpu_{len(selected)}"
            min_per_gpu_gb = vram_breakdown.get(min_key)
            if min_per_gpu_gb is not None:
                smallest_free = min(free_by_index[gpu_id] for gpu_id in selected)
                per_gpu_fits = smallest_free >= min_per_gpu_gb

        if total_fits and per_gpu_fits:
            metadata["usable_gb"] = round(usable_gb, 3)
            metadata["selection_mode"] = "auto"
            metadata["selected_gpu_ids"] = selected
            logger.debug(
                "Selected GPUs automatically: model=%s selected=%s usable_gb=%s "
                "required_gb=%s multi_gpu_overhead=%s",
                model_name,
                selected,
                metadata["usable_gb"],
                metadata.get("required_gb"),
                multi_gpu_overhead,
            )
            return selected, metadata

    fallback_all = [c["index"] for c in gpu_candidates] if gpu_candidates else parent_ids
    metadata["selection_mode"] = "fallback_all"
    if ranked:
        fallback_usable = ranked[0]["free_gb"] + sum(
            c["free_gb"] * multi_gpu_overhead for c in ranked[1:max_gpus]
        )
    else:
        fallback_usable = 0.0
    metadata["usable_gb"] = round(fallback_usable, 3)
    metadata["selected_gpu_ids"] = fallback_all
    (logger.warning if max_gpus is None else logger.debug)(
        "Falling back to all visible GPUs; model may not fit: model=%s "
        "selected=%s usable_gb=%s required_gb=%s multi_gpu_overhead=%s",
        model_name,
        fallback_all,
        metadata["usable_gb"],
        metadata.get("required_gb"),
        multi_gpu_overhead,
    )
    return fallback_all, metadata


def prepare_gpu_selection(
    gpu_ids: Optional[list[int]],
    *,
    model_name: str,
    hf_token: Optional[str] = None,
    training_type: Optional[str] = None,
    load_in_4bit: bool = True,
    batch_size: int = 4,
    max_seq_length: int = 2048,
    lora_rank: int = 16,
    target_modules: Optional[list] = None,
    gradient_checkpointing: str = "unsloth",
    optimizer: str = "adamw_8bit",
    required_override_gb: Optional[float] = None,
    required_override_source: str = "override",
    max_gpus: Optional[int] = None,
    fp8_experts_keep_sm80: bool = False,
    lora_base_precision: Optional[str] = None,
) -> tuple[Optional[list[int]], Dict[str, Any]]:
    if gpu_ids and get_device() not in (DeviceType.CUDA, DeviceType.XPU):
        raise ValueError(
            f"gpu_ids {list(gpu_ids)} is only supported on CUDA and Intel XPU "
            f"devices, but the current backend is '{get_device().value}'."
        )

    if gpu_ids:
        resolved = resolve_requested_gpu_ids(gpu_ids)
        reject_gpu_ids_without_torch_kernels(resolved)
        metadata = {
            "selection_mode": "explicit",
            "selected_gpu_ids": resolved,
        }
        return resolved, metadata

    selected_gpu_ids, metadata = auto_select_gpu_ids(
        model_name,
        hf_token = hf_token,
        training_type = training_type,
        load_in_4bit = load_in_4bit,
        batch_size = batch_size,
        max_seq_length = max_seq_length,
        lora_rank = lora_rank,
        target_modules = target_modules,
        gradient_checkpointing = gradient_checkpointing,
        optimizer = optimizer,
        required_override_gb = required_override_gb,
        required_override_source = required_override_source,
        max_gpus = max_gpus,
        fp8_experts_keep_sm80 = fp8_experts_keep_sm80,
        lora_base_precision = lora_base_precision,
    )
    return selected_gpu_ids, metadata


def _with_mig_instance_memory(devices: list[Dict[str, Any]]) -> list[Dict[str, Any]]:
    if IS_ROCM or not devices or get_device() != DeviceType.CUDA:
        return devices
    try:
        from . import nvidia
        mig_known = nvidia.get_mig_gpu_indices_or_none()
    except Exception:
        return devices
    indices = {d.get("index") for d in devices}
    mig = None if mig_known is None else mig_known & indices
    if mig is not None and not mig:
        return devices
    slices: Dict[int, tuple[int, int]] = {}
    try:
        from core.inference.llama_cpp import LlamaCppBackend
        slices = {idx: (free, total) for idx, free, total in LlamaCppBackend._get_gpu_memory_nvml()}
    except Exception as e:
        logger.debug("NVML MIG slice probe failed: %s", e)
    if mig is None:
        if not slices:
            return devices
        mig = set(slices) & indices
    out = []
    for device in devices:
        idx = device.get("index")
        if idx in mig:
            free_mib, total_mib = slices.get(idx, (0, 0))
            known = total_mib > 0
            device = {
                **device,
                "vram_total_gb": round(total_mib / 1024, 2) if known else None,
                "vram_used_gb": round(max(0, total_mib - free_mib) / 1024, 2) if known else None,
            }
        out.append(device)
    return out


def _nvidia_physical_gpu_row_count() -> Optional[int]:
    # Count only GPU rows: MIG instances add indented `nvidia-smi -L` rows.
    try:
        from . import nvidia
        return nvidia.get_physical_gpu_count(gpu_rows_only = True)
    except Exception:
        return None


def _run_physical_gpu_count_probe() -> None:
    global _physical_gpu_count, _physical_gpu_count_from_smi, _physical_gpu_count_checked_at
    count = _nvidia_physical_gpu_row_count()
    _physical_gpu_count_checked_at = time.monotonic()
    previous = _physical_gpu_count
    if count is None or previous is None:
        return
    if count <= previous and (_physical_gpu_count_from_smi or count < 1):
        return
    logger.info("Physical GPU count changed from %d to %d (nvidia-smi)", previous, count)
    _physical_gpu_count = count
    _physical_gpu_count_from_smi = True


def _refresh_physical_gpu_count() -> None:
    """Off-thread because async routes reach this and nvidia-smi can take seconds."""
    checked_at = _physical_gpu_count_checked_at
    if checked_at is None or time.monotonic() - checked_at < _PHYSICAL_GPU_COUNT_TTL_SECONDS:
        return
    _schedule_single_flight_refresh(
        "_physical_gpu_count_refreshing",
        _physical_gpu_count_refresh_lock,
        _physical_gpu_count_work_lock,
        _run_physical_gpu_count_probe,
        "gpu-count-refresh",
        "GPU count",
    )


def get_physical_gpu_count() -> int:
    """Count from nvidia-smi -L ignores CUDA_VISIBLE_DEVICES; torch fallback for ROCm/XPU."""
    global _physical_gpu_count, _physical_gpu_count_from_smi, _physical_gpu_count_checked_at
    if _physical_gpu_count is not None:
        _refresh_physical_gpu_count()
        return _physical_gpu_count

    device = get_device()

    if device == DeviceType.CUDA:
        count = None
        try:
            if IS_ROCM:
                from . import amd
                count = amd.get_physical_gpu_count()
            else:
                count = _nvidia_physical_gpu_row_count()
        except Exception:
            pass
        if not IS_ROCM:
            _physical_gpu_count_checked_at = time.monotonic()
        if count is not None:
            _physical_gpu_count = count
            _physical_gpu_count_from_smi = True
            return _physical_gpu_count
        count = _torch_get_physical_gpu_count()
        _physical_gpu_count = count if count is not None else 1
        return _physical_gpu_count

    if device == DeviceType.XPU:
        count = _torch_get_physical_gpu_count()
        _physical_gpu_count = count if count is not None else 1
        return _physical_gpu_count

    if device == DeviceType.MLX:
        _physical_gpu_count = 1
        return _physical_gpu_count

    _physical_gpu_count = 0

    return _physical_gpu_count


def _backend_visible_devices_env() -> Optional[str]:
    if get_device() == DeviceType.XPU:
        return _ze_affinity_mask()
    if IS_ROCM:
        return _get_parent_visible_gpu_spec().get("raw")
    return os.environ.get("CUDA_VISIBLE_DEVICES")


def get_vulkan_inference_gpu_info() -> Optional[Dict[str, Any]]:
    try:
        from core.inference.llama_cpp import (
            LlamaCppBackend,
            _apply_igpu_host_reserve_mib,
        )
    except Exception as e:
        logger.debug("Could not inspect the llama.cpp Vulkan backend: %s", e)
        return None

    try:
        if not LlamaCppBackend._is_vulkan_backend():
            return None
    except Exception as e:
        logger.debug("Could not identify the llama.cpp Vulkan backend: %s", e)
        return None

    result = {
        "available": False,
        "backend": "vulkan",
        "backend_cuda_visible_devices": None,
        "parent_visible_gpu_ids": [],
        "devices": [],
        "index_kind": "vulkan",
    }
    try:
        for row in LlamaCppBackend.vulkan_device_inventory():
            result["devices"].append(_vulkan_inference_device(row, _apply_igpu_host_reserve_mib))
    except Exception as e:
        logger.debug("Vulkan GPU visibility query failed: %s", e)
        return result

    result["available"] = bool(result["devices"])
    return result


def _vulkan_inference_device(row: Dict[str, Any], apply_igpu_host_reserve_mib) -> Dict[str, Any]:
    ordinal = row["index"]
    shared_memory = bool(row["is_igpu"])
    free_mib = apply_igpu_host_reserve_mib(row["free_mib"], shared_memory)
    total_mib = 0 if shared_memory else row["total_mib"]
    budget_mib = total_mib or free_mib
    used_mib = max(0, total_mib - free_mib) if total_mib else None
    return {
        "index": ordinal,
        "index_kind": "vulkan",
        "visible_ordinal": ordinal,
        "name": row["name"],
        "memory_total_gb": round(budget_mib / 1024, 2),
        "vram_used_gb": round(used_mib / 1024, 2) if used_mib is not None else None,
        "vram_free_gb": round(free_mib / 1024, 2),
        **({"vram_free_bytes": row["free_mib"] * 1024**2} if not shared_memory else {}),
        "vram_utilization_pct": round((used_mib / total_mib) * 100, 1)
        if used_mib is not None and total_mib > 0
        else None,
        "shared_memory": shared_memory,
        **({"pci_id": row["pci_id"]} if row.get("pci_id") else {}),
        **({} if row.get("type_known", True) else {"type_known": False}),
    }


def mark_displayed_vulkan_devices(gpu_info: Dict[str, Any], inference_info: Dict[str, Any]) -> None:
    """For the Live monitor: is_displayed_gpu is True/False only when proven; a name mismatch proves nothing."""
    devices = inference_info.get("devices") or []
    for dev in devices:
        dev["is_displayed_gpu"] = False if dev.get("shared_memory") else None
    candidates = [dev for dev in devices if not dev.get("shared_memory")]
    if not gpu_info.get("available"):
        for dev in candidates:
            if dev.get("type_known") is not False:
                dev["is_displayed_gpu"] = True
        return
    displayed = [
        d
        for d in gpu_info.get("devices") or []
        if not d.get("shared_memory") and not d.get("unified_memory")
    ]
    if not displayed or not candidates:
        return

    from . import nvidia

    if gpu_info.get("backend") == "cuda" and any(dev.get("pci_id") for dev in candidates):
        # Bus ids are keyed by nvidia-smi row, which only a physical index names.
        bus_ids = nvidia.get_pci_bus_ids()
        displayed_bus = {
            bus_ids.get(d.get("index")) if d.get("index_kind", "physical") == "physical" else None
            for d in displayed
        }
        if None not in displayed_bus:
            for dev in candidates:
                if dev.get("pci_id"):
                    dev["is_displayed_gpu"] = (
                        nvidia._normalize_bus_id(dev["pci_id"]) in displayed_bus
                    )
            return
    names = [_real_card_name(d) for d in displayed]
    vulkan_names = [_real_card_name(dev) for dev in candidates]
    if not all(names) or not all(vulkan_names):
        return
    if _vulkan_list_filtered():
        return
    for dev, name in zip(candidates, vulkan_names):
        if dev.get("type_known") is not False and vulkan_names.count(name) <= names.count(name):
            dev["is_displayed_gpu"] = True


def _vulkan_list_filtered() -> bool:
    if str(os.environ.get("GGML_VK_VISIBLE_DEVICES") or "").strip():
        return True
    # Mesa boolean: these values leave every device exposed.
    force = str(os.environ.get("MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE") or "").strip().lower()
    if force not in ("", "0", "n", "no", "f", "false"):
        return True
    return any(
        "!" in str(os.environ.get(name) or "") for name in ("DRI_PRIME", "MESA_VK_DEVICE_SELECT")
    )


def _real_card_name(device: Dict[str, Any]) -> str:
    """The Vulkan probe labels unnamed devices Vulkan<i>, which identifies nothing."""
    from utils.card_names import card_name_key

    name = str(device.get("name") or "")
    if re.fullmatch(r"\s*Vulkan\d+\s*", name, re.IGNORECASE):
        return ""
    return card_name_key(name)


def get_mixed_vulkan_inference_gpu_info(
    cuda_info: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    try:
        from core.inference.llama_cpp import (
            LlamaCppBackend,
            _apply_igpu_host_reserve_mib,
        )

        if not {"cuda", "vulkan"} <= LlamaCppBackend._installed_ggml_backends():
            return None
        if not cuda_info or cuda_info.get("backend") != "cuda":
            if _backend_label(get_device()) == "cuda":
                return None
            devices = _nvidia_inference_devices()
            if not devices or not all((d["memory_total_gb"] or 0) > 0 for d in devices):
                return None
            cuda_info = {
                "available": True,
                "backend": "cuda",
                "backend_cuda_visible_devices": None,
                "parent_visible_gpu_ids": [],
                "devices": devices,
                "gguf_gpu_ids_supported": False,
            }
        if not cuda_info.get("devices"):
            return None
        rows = LlamaCppBackend.vulkan_device_inventory()
    except Exception as e:
        logger.debug("Could not inspect the llama.cpp Vulkan devices beside CUDA: %s", e)
        return None
    if not rows:
        return None

    from . import nvidia

    cuda_devices = cuda_info["devices"]
    bus_ids = nvidia.get_pci_bus_ids() if any(row.get("pci_id") for row in rows) else {}
    cuda_bus_ids = {
        bus_ids[d["index"]]
        for d in cuda_devices
        if d.get("index_kind") == "physical" and d.get("index") in bus_ids
    }
    # Match by id only if every CUDA row has one, else a card could count twice.
    by_id = bool(cuda_bus_ids) and len(cuda_bus_ids) == len(cuda_devices)
    cuda_names = [d.get("name") for d in cuda_devices]
    extra = []
    for row in rows:
        # llama.cpp adds an iGPU only when no discrete GPU was found.
        if row["is_igpu"]:
            continue
        key = nvidia._normalize_bus_id(row.get("pci_id") or "")
        if by_id and key is not None:
            covered = key in cuda_bus_ids
        else:
            covered = row["name"] in cuda_names
            if covered:
                cuda_names.remove(row["name"])
        if not covered:
            extra.append(_vulkan_inference_device(row, _apply_igpu_host_reserve_mib))
    if not extra:
        return None
    return {
        **cuda_info,
        "backend": "cuda+vulkan",
        "devices": [*cuda_devices, *extra],
        "index_kind": "mixed",
        "vram_used_gb_aggregate": None,
    }


def _installed_llama_backend() -> Optional[str]:
    from core.inference.llama_cpp import LlamaCppBackend
    from utils.llama_cpp_freshness import read_install_marker
    from utils.prebuilt.llama_backend import marker_backend

    binary = LlamaCppBackend._find_llama_server_binary()
    backend = marker_backend(read_install_marker(binary))
    if backend or not binary or get_device() != DeviceType.CPU:
        return backend
    return "cuda" if "cuda" in LlamaCppBackend._installed_ggml_backends(binary) else None


# Probe readings passed through to the Live monitor.
LIVE_GPU_TELEMETRY_KEYS = (
    "gpu_utilization_pct",
    "temperature_c",
    "power_draw_w",
    "power_limit_w",
    "vram_free_bytes",
    "pcie_link_width",
    "pcie_link_gen",
)


def _smi_inference_device(
    index: int,
    ordinal: int,
    name: Optional[str],
    total_gb: Optional[float],
    used_gb: Optional[float],
) -> Dict[str, Any]:
    known = total_gb is not None and used_gb is not None
    return {
        "index": index,
        "index_kind": "physical",
        "visible_ordinal": ordinal,
        "name": name,
        "memory_total_gb": total_gb,
        "vram_used_gb": used_gb,
        "vram_free_gb": round(max(0.0, total_gb - used_gb), 2) if known else None,
        "vram_utilization_pct": round((used_gb / total_gb) * 100, 1)
        if known and total_gb > 0
        else None,
        "shared_memory": False,
    }


def _nvidia_inference_devices(*, launcher_orders_pci: bool = False) -> list[Dict[str, Any]]:
    from core.inference.llama_cpp import LlamaCppBackend

    from . import nvidia

    allowed = LlamaCppBackend._visible_devices_mask("CUDA_VISIBLE_DEVICES")
    mask_order: Optional[list[int]] = None
    if launcher_orders_pci and os.environ.get("CUDA_VISIBLE_DEVICES") is not None:
        # CUDA's mask rules: a -1 ends it, a repeat empties it.
        mask_order = _get_parent_visible_gpu_spec().get("numeric_ids")
        allowed = set(mask_order) if mask_order is not None else None
    if allowed is None and os.environ.get("CUDA_VISIBLE_DEVICES") is not None:
        return []  # A UUID/MIG mask names cards nvidia-smi rows cannot be matched to.
    physical = [
        row
        for row in (nvidia.get_physical_gpu_inventory().get("devices") or [])
        if isinstance(row.get("index"), int)
    ]
    # nvidia-smi rows are PCI order; CUDA ordinals match them only under PCI_BUS_ID.
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID" and (
        allowed is not None or (len(physical) > 1 and not launcher_orders_pci)
    ):
        return []
    if mask_order is not None:
        # CUDA stops at the first ordinal with no card.
        physical_ids = {row["index"] for row in physical}
        allowed = set()
        for index in mask_order:
            if index not in physical_ids:
                break
            allowed.add(index)
    rows = [row for row in physical if allowed is None or row["index"] in allowed]
    if not rows:
        return []
    if allowed is not None:
        try:
            order = (
                list(mask_order)
                if mask_order is not None
                else [int(x) for x in os.environ["CUDA_VISIBLE_DEVICES"].split(",") if x.strip()]
            )
        except ValueError:
            order = nvidia.resolve_uuid_mask(os.environ["CUDA_VISIBLE_DEVICES"].strip()) or []
        rows.sort(
            key = lambda row: order.index(row["index"]) if row["index"] in order else len(order)
        )
    usage = nvidia.get_visible_gpu_utilization([row["index"] for row in rows])
    usage_by_index = {d.get("index"): d for d in usage.get("devices") or []}
    devices = []
    for ordinal, row in enumerate(rows):
        util = usage_by_index.get(row["index"], {})
        device = _smi_inference_device(
            row["index"],
            ordinal,
            row.get("name"),
            row.get("memory_total_gb") or util.get("vram_total_gb"),
            util.get("vram_used_gb"),
        )
        device.update({k: util[k] for k in LIVE_GPU_TELEMETRY_KEYS if k in util})
        devices.append(device)
    return devices


def torchless_cuda_llama_host(llama_backend: Optional[str] = None) -> bool:
    if IS_ROCM or get_device() != DeviceType.CPU:
        return False
    if llama_backend is None:
        try:
            llama_backend = _installed_llama_backend()
        except Exception as e:
            logger.debug("Could not read the installed llama.cpp backend: %s", e)
            return False
    return llama_backend == "cuda"


def _torchless_cuda_ids_are_physical() -> bool:
    try:
        from core.inference.llama_cpp import LlamaCppBackend

        from . import mig

        # An unusable ROCm torch still makes the launcher renumber the pin from 0.
        return not LlamaCppBackend._host_torch_is_rocm() and mig.smi_ids_name_cuda_cards()
    except Exception as e:
        logger.debug("MIG probe failed; not offering torchless GPU picks: %s", e)
        return False


def _torchless_cuda_can_pin() -> bool:
    from core.inference.llama_cpp import LlamaCppBackend

    # llama.cpp reopens cards hidden by CUDA_VISIBLE_DEVICES through Vulkan.
    return "vulkan" not in LlamaCppBackend._installed_ggml_backends()


def torchless_cuda_gpu_ids() -> Optional[list[int]]:
    """None delegates to torch. An empty list rejects all explicit picks."""
    if not torchless_cuda_llama_host():
        return None
    # A torch fallback would accept an inherited numeric mask as proof of a valid pin.
    if not _torchless_cuda_ids_are_physical() or not _torchless_cuda_can_pin():
        return []
    try:
        devices = _nvidia_inference_devices(launcher_orders_pci = True)
    except Exception as e:
        logger.debug("CUDA inference GPU query failed: %s", e)
        return []
    return [d["index"] for d in devices]


def resolve_torchless_cuda_gpu_ids(gpu_ids: list[int], available: list[int]) -> list[int]:
    requested = list(gpu_ids)
    if len(set(requested)) != len(requested):
        raise ValueError(
            f"Invalid gpu_ids {requested}: duplicate GPU IDs are not allowed. "
            f"Available GPUs: {available}"
        )
    unknown = [gpu_id for gpu_id in requested if gpu_id not in available]
    if unknown:
        raise ValueError(
            f"Invalid gpu_ids {requested}: requested GPUs {unknown} are not among the "
            f"GPUs llama.cpp can use here: {available}"
        )
    return requested


def get_cross_vendor_inference_gpu_info() -> Optional[Dict[str, Any]]:
    """CUDA uses nvidia-smi only, as a CUDA context would pin VRAM."""
    try:
        llama_backend = _installed_llama_backend()
    except Exception as e:
        logger.debug("Could not read the installed llama.cpp backend: %s", e)
        return None
    if llama_backend == "rocm" and _backend_label(get_device()) != "rocm":
        return _hip_llama_inference_gpu_info()
    if llama_backend != "cuda" or _backend_label(get_device()) == "cuda":
        return None
    torchless = torchless_cuda_llama_host(llama_backend) and _torchless_cuda_ids_are_physical()
    try:
        devices = _nvidia_inference_devices(launcher_orders_pci = torchless)
    except Exception as e:
        logger.debug("CUDA inference GPU query failed: %s", e)
        return None
    # Not []: the load estimate reads that as "no GPU".
    if not devices or not all((d["memory_total_gb"] or 0) > 0 for d in devices):
        return None
    return {
        "available": True,
        "backend": llama_backend,
        "backend_cuda_visible_devices": None,
        "parent_visible_gpu_ids": [],
        "devices": devices,
        "index_kind": "physical",
        # Beside a ROCm/XPU torch these ids would clash with torch's numbering.
        "gguf_gpu_ids_supported": torchless and _torchless_cuda_can_pin(),
    }


def _hip_llama_inference_gpu_info() -> Optional[Dict[str, Any]]:
    try:
        from core.inference.llama_cpp import LlamaCppBackend
        rows = LlamaCppBackend.hip_device_inventory(display = True)
    except Exception as e:
        logger.debug("ROCm llama.cpp device query failed: %s", e)
        return None
    if not rows:
        return None
    # Windows HIP reports free near total regardless of other users, so usage is unknown.
    usage_known = sys.platform != "win32"
    devices = [
        _smi_inference_device(
            row["index"],
            row["index"],
            row["name"],
            round(row["total_mib"] / 1024, 2),
            round((row["total_mib"] - row["free_mib"]) / 1024, 2) if usage_known else None,
        )
        for row in rows
    ]
    return {
        "available": True,
        "backend": "rocm",
        "backend_cuda_visible_devices": None,
        "parent_visible_gpu_ids": [],
        "devices": devices,
        "index_kind": "physical",
        "vram_used_gb_aggregate": None if usage_known else _fill_windows_hip_usage(devices, rows),
    }


def _fill_windows_hip_usage(
    devices: list[Dict[str, Any]], rows: list[Dict[str, Any]]
) -> Optional[float]:
    """Returns the total used GB. HIP rows carry no LUID, so cards of the same name only count there."""
    names = [_normalize_adapter_name(str(d.get("name") or "")) for d in devices]
    useds_by_name: dict[str, dict[int, float]] = {}
    for luid, record in (_windows_amd_adapter_records_by_luid() or {}).items():
        name = _normalize_adapter_name(record["name"])
        if name not in names:
            continue
        used = _rocm_windows_adapter_memory_bytes(luid, ("Dedicated Usage",))
        # A removed card leaves its record but no counter.
        if used is not None:
            useds_by_name.setdefault(name, {})[luid] = float(used)
    positions: dict[str, list[int]] = {}
    for position, name in enumerate(names):
        positions.setdefault(name, []).append(position)
    matched = _attribute_adapter_useds_by_key(
        {name: list(useds.values()) for name, useds in useds_by_name.items()},
        positions,
        [{"total_bytes": row["total_mib"] * 1024**2} for row in rows],
    )
    if matched is None:
        return None
    _rocm_windows_pdh_prune({luid for useds in useds_by_name.values() for luid in useds})
    for device, name, used in zip(devices, names, matched[0]):
        if used is None:
            continue
        (luid,) = useds_by_name[name]
        total_gb = device["memory_total_gb"]
        used_gb = used / 1024**3
        device["vram_used_gb"] = round(used_gb, 2)
        device["vram_free_gb"] = round(max(0.0, total_gb - used_gb), 2)
        device["vram_utilization_pct"] = round(used_gb / total_gb * 100, 1)
        device["gpu_utilization_pct"] = _rocm_windows_perf_counter_gpu_util_pct(luid)
        device["temperature_c"] = _rocm_windows_d3dkmt_temperature_c(luid)
    return round(matched[1] / 1024**3, 2)


def _llama_cpp_offloads_to_metal() -> bool:
    try:
        from core.inference.llama_cpp import (
            LlamaCppBackend,
            _metal_devices_env_hides_all,
            _metal_offload_forced_off_for_polling,
        )
        return (
            not _metal_devices_env_hides_all()
            and LlamaCppBackend._build_has_metal()
            and not _metal_offload_forced_off_for_polling()
        )
    except Exception as e:
        logger.debug("Could not tell whether llama.cpp offloads to Metal: %s", e)
        return False


def get_apple_metal_inference_gpu_info() -> Optional[Dict[str, Any]]:
    if not is_apple_silicon() or get_device() == DeviceType.MLX:
        return None
    if not _llama_cpp_offloads_to_metal():
        return None
    try:
        import psutil
        total_bytes = int(psutil.virtual_memory().total)
    except Exception as e:
        logger.debug("Apple Metal inventory could not read total memory: %s", e)
        return None
    if total_bytes <= 0:
        return None
    working_set_bytes = _metal_recommended_working_set_bytes(allow_import = False) or total_bytes
    total_gb = round(total_bytes / (1024**3), 2)
    device: Dict[str, Any] = {
        "index": 0,
        "index_kind": "relative",
        "visible_ordinal": 0,
        "name": "Apple Silicon (Metal)",
        "memory_total_gb": total_gb,
        "shared_memory": True,
        "shared_memory_host_backed_gb": total_gb,
        "metal_working_set_gb": round(working_set_bytes / (1024**3), 2),
        # No vram_used_gb: AGX in-use is system-wide; the switch budget would count it all as freed.
    }
    return {
        "available": True,
        "backend": "metal",
        "backend_cuda_visible_devices": None,
        "parent_visible_gpu_ids": [],
        "devices": [device],
        "index_kind": "relative",
        "gguf_gpu_ids_supported": False,
    }


def _integrated_host_backed(cli_total_gb: Optional[float], total_gb: float) -> Dict[str, Any]:
    dedicated_gb = _integrated_dedicated_gb(cli_total_gb, total_gb)
    if dedicated_gb is None:
        return {"shared_memory_host_backed_gb": total_gb}
    return {
        "vram_dedicated_gb": dedicated_gb,
        "shared_memory_host_backed_gb": round(total_gb - dedicated_gb, 2),
    }


def _repair_smi_visible_devices(
    devices: list[Dict[str, Any]], parent_visible_ids: Optional[list[int]]
) -> bool:
    if not devices:
        return False
    try:
        inventory, key_field = _integrated_cuda_inventory(parent_visible_ids)
    except Exception as e:  # noqa: BLE001 - the caller keeps the rows nvidia-smi found
        logger.debug("torch inventory unavailable while repairing a GPU capacity: %s", e)
        return all(dev.get("memory_total_gb") is not None for dev in devices)
    for dev in devices:
        td = inventory.get(dev.get(key_field))
        if td is None:
            continue
        cli_total_gb = dev.get("memory_total_gb")
        if cli_total_gb is None:
            dev["memory_total_gb"] = td["total_gb"]
        if not td.get("_cuda_integrated"):
            continue
        if _integrated_total_is_understated(dev.get("memory_total_gb"), td["total_gb"]):
            dev["memory_total_gb"] = td["total_gb"]
        dev["unified_memory"] = True
        # gpu-vram.ts splits pools on shared_memory alone; without it the row counts twice.
        dev["shared_memory"] = True
        dev.update(_integrated_host_backed(cli_total_gb, dev["memory_total_gb"]))
    return all(dev.get("memory_total_gb") is not None for dev in devices)


_last_good_visible_info: Dict[tuple, tuple] = {}
_last_good_visible_lock = threading.Lock()


def get_backend_visible_gpu_info() -> Dict[str, Any]:
    device = get_device()
    key = (
        str(device),
        os.environ.get("CUDA_VISIBLE_DEVICES"),
        os.environ.get("HIP_VISIBLE_DEVICES"),
        os.environ.get("ROCR_VISIBLE_DEVICES"),
        os.environ.get("ZE_AFFINITY_MASK"),
    )
    started = time.monotonic()
    info = _probe_backend_visible_gpu_info(device)
    confirmed_empty = info.pop("_confirmed_empty", False)
    info.pop("probe_failed", None)
    info.pop("smi_absent", None)
    found = bool(info.get("available") and info.get("devices"))
    if found or confirmed_empty:
        with _last_good_visible_lock:
            prior = _last_good_visible_info.get(key)
            if prior is None or prior[0] <= started:
                _last_good_visible_info[key] = (started, copy.deepcopy(info) if found else None)
        return info
    # NVIDIA only: elsewhere no probe can prove a device went away.
    if device != DeviceType.CUDA or IS_ROCM:
        return info
    with _last_good_visible_lock:
        last = (_last_good_visible_info.get(key) or (0.0, None))[1]
    if last is None:
        return info
    logger.warning(
        "GPU inventory probe came back empty after an earlier read found %d device(s); "
        "keeping that inventory (marked stale) instead of reporting no GPU.",
        len(last.get("devices") or []),
    )
    stale = copy.deepcopy(last)
    stale["stale"] = True
    for dev in stale.get("devices") or []:
        for k in ("vram_used_gb", "vram_free_gb", "vram_utilization_pct"):
            if k in dev:
                dev[k] = None
    return stale


def current_gpu_index_kind(is_vulkan: bool = False) -> str:
    if is_vulkan:
        return "vulkan"
    try:
        if _get_parent_visible_gpu_spec().get("index_kind") == "cuda_device":
            return "cuda_device"
    except Exception:
        pass
    return "physical"


def _mig_backend_visible_gpu_info(raw_mask) -> Optional[Dict[str, Any]]:
    from . import mig

    rows = mig.visible_devices()
    if rows is None:
        return None
    devices = []
    for ordinal, row in enumerate(rows):
        total_mib = int(row.get("memory_total_mib") or 0)
        devices.append(
            {
                "index": int(row["index"]),
                "index_kind": "cuda_device",
                "visible_ordinal": ordinal,
                "name": row.get("name"),
                "uuid": row["uuid"],
                "memory_total_gb": round(total_mib / 1024, 2) if total_mib else None,
            }
        )
    return {
        "available": bool(devices),
        "backend_cuda_visible_devices": raw_mask,
        "parent_visible_gpu_ids": [d["index"] for d in devices],
        "devices": devices,
        "index_kind": "cuda_device",
    }


def _probe_backend_visible_gpu_info(device) -> Dict[str, Any]:
    if device in (DeviceType.CUDA, DeviceType.XPU):
        parent_visible_ids = get_parent_visible_gpu_ids()
        unrepaired_smi_result: Optional[Dict[str, Any]] = None
        # An empty nvidia-smi answer under this mask is the one proof of "no GPU".
        smi_answered_empty = False
        if device == DeviceType.CUDA and not IS_ROCM:
            try:
                from . import nvidia

                parent_visible_spec = _get_parent_visible_gpu_spec()
                if parent_visible_spec.get("index_kind") == "cuda_device":
                    mig_result = _mig_backend_visible_gpu_info(parent_visible_spec["raw"])
                    if mig_result is not None:
                        mig_result["backend"] = _backend_label(device)
                        return mig_result
                result = nvidia.get_backend_visible_gpu_info(
                    parent_visible_spec["numeric_ids"],
                    parent_visible_spec["raw"],
                )
                smi_answered_empty = (
                    not result.get("available")
                    and not result.get("probe_failed")
                    and not result.get("smi_absent")
                    and result.get("index_kind") != "unresolved"
                )
                if result.get("available"):
                    if _repair_smi_visible_devices(
                        result.get("devices") or [], parent_visible_spec["numeric_ids"]
                    ):
                        result["backend"] = _backend_label(device)
                        return result
                    # FASTEST_FIRST order makes the torch join mislabel cards.
                    if _cuda_join_is_unsafe(parent_visible_spec["numeric_ids"]):
                        logger.debug(
                            "Keeping the nvidia-smi rows: CUDA_DEVICE_ORDER does not "
                            "match nvidia-smi, so no torch row can be trusted here."
                        )
                        result["backend"] = _backend_label(device)
                        return result
                    unrepaired_smi_result = result
            except Exception as e:
                logger.warning("Backend GPU visibility query failed: %s", e)

        # Torch fallback: ROCm, XPU, or nvidia-smi missing.
        if parent_visible_ids:
            torch_indices = parent_visible_ids
            index_kind = "physical"
        else:
            visible_count = _torch_get_physical_gpu_count() or 0
            torch_indices = list(range(visible_count))
            index_kind = "relative"
        torch_devices = _torch_get_device_inventory(torch_indices)
        if torch_devices:
            if IS_ROCM and platform.system() == "Linux":
                shared_host_gb = _rocm_linux_shared_pool_host_gb_by_index(torch_devices)
                for td in torch_devices:
                    if td["index"] in shared_host_gb:
                        host_gb = shared_host_gb[td["index"]]
                        # A measured zero is published: an absent figure renders as all host memory.
                        td["shared_memory_host_backed_gb"] = host_gb
                        # shared_memory also collapses rows into one pool; set it only when host_gb > 0.
                        if host_gb > 0:
                            td["shared_memory"] = True
            elif IS_ROCM and platform.system() == "Windows":
                shared_host_gb = _windows_rocm_shared_pool_host_gb_by_index(torch_devices)
                for td in torch_devices:
                    if td["index"] in shared_host_gb:
                        td["shared_memory_host_backed_gb"] = shared_host_gb[td["index"]]
            devices = [
                {
                    "index": td["index"],
                    "index_kind": index_kind,
                    "visible_ordinal": td["visible_ordinal"],
                    "name": td["name"],
                    "memory_total_gb": td["total_gb"],
                    "shared_memory": bool(td.get("shared_memory") or td.get("_cuda_integrated")),
                    **(
                        _integrated_host_backed(None, td["total_gb"])
                        if td.get("_cuda_integrated")
                        else {
                            "shared_memory_host_backed_gb": td.get("shared_memory_host_backed_gb")
                        }
                    ),
                    # A ROCm APU's total is the GTT pool, not a VRAM ceiling, even where not shared_memory.
                    "unified_memory": bool(
                        td.get("_rocm_known_unified") or td.get("_cuda_integrated")
                    ),
                }
                for td in torch_devices
            ]
            if IS_ROCM:
                uncovered = rocm_gpu_ids_without_torch_kernels()
                for dev in devices:
                    if dev["index"] in uncovered:
                        dev["no_torch_kernels"] = True
            if unrepaired_smi_result is not None and len(devices) < len(
                unrepaired_smi_result.get("devices") or []
            ):
                unrepaired_smi_result["backend"] = _backend_label(device)
                return unrepaired_smi_result

            return {
                "available": True,
                "backend": _backend_label(device),
                "backend_cuda_visible_devices": _backend_visible_devices_env(),
                "parent_visible_gpu_ids": parent_visible_ids,
                "devices": devices,
                "index_kind": index_kind,
            }

        if unrepaired_smi_result is not None:
            unrepaired_smi_result["backend"] = _backend_label(device)
            return unrepaired_smi_result

        return {
            "available": False,
            "backend": _backend_label(device),
            "backend_cuda_visible_devices": _backend_visible_devices_env(),
            "parent_visible_gpu_ids": parent_visible_ids,
            "devices": [],
            "index_kind": "physical",
            "_confirmed_empty": smi_answered_empty,
        }

    if device == DeviceType.MLX:
        mem = get_gpu_memory_info()
        if not mem.get("available"):
            return {
                "available": False,
                "backend": _backend_label(device),
                "backend_cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "parent_visible_gpu_ids": [],
                "devices": [],
                "index_kind": "relative",
            }
        memory_total_gb = round(mem.get("total_gb", 0), 2)
        try:
            working_set_bytes = int(_metal_recommended_working_set_bytes() or 0)
        except Exception:
            working_set_bytes = 0
        metal_working_set_gb = (
            round(working_set_bytes / (1024**3), 2) if working_set_bytes > 0 else None
        )
        return {
            "available": True,
            "backend": _backend_label(device),
            "backend_cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "parent_visible_gpu_ids": [0],
            "devices": [
                {
                    "index": 0,
                    "index_kind": "relative",
                    "visible_ordinal": 0,
                    "name": mem.get("device_name", "MLX"),
                    "memory_total_gb": memory_total_gb,
                    "shared_memory": True,
                    "shared_memory_host_backed_gb": memory_total_gb,
                    "metal_working_set_gb": metal_working_set_gb,
                }
            ],
            "index_kind": "relative",
        }

    return {
        "available": False,
        "backend": _backend_label(device),
        "backend_cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "parent_visible_gpu_ids": [],
        "devices": [],
        "index_kind": "vulkan",
        **_torch_gpu_mismatch_report(),
    }


def get_visible_gpu_count() -> int:
    global _visible_gpu_count
    if _visible_gpu_count is not None:
        return _visible_gpu_count

    if get_device() == DeviceType.XPU:
        xpu_mask_raw = _ze_affinity_mask()
        xpu_mask_set = xpu_mask_raw is not None
        xpu_visible = (xpu_mask_raw or "").strip()
        if xpu_mask_set and xpu_visible == "":
            _visible_gpu_count = 0
            return _visible_gpu_count

        try:
            import torch
            _visible_gpu_count = torch.xpu.device_count()
        except Exception as e:
            logger.debug(
                "torch.xpu.device_count() failed, falling back to mask parsing: %s",
                e,
            )
            if xpu_visible:
                # Without torch the XPU hierarchy mode is unknown, so count unique root ids.
                if xpu_visible == "*":
                    _visible_gpu_count = get_physical_gpu_count()
                else:
                    # FLAT entries are tile handles, so only COMPOSITE ids are bounded by the card count.
                    bound = _intel_root_device_bound() if _xpu_hierarchy_is_composite() else None
                    roots = _parse_ze_mask_roots(xpu_visible, bound)
                    _visible_gpu_count = len(roots)
            else:
                _visible_gpu_count = get_physical_gpu_count()
        return _visible_gpu_count

    visible_spec = _get_parent_visible_gpu_spec()
    if visible_spec["raw"] is not None:
        raw = visible_spec["raw"].strip()
        if raw == "" or raw == "-1":
            _visible_gpu_count = 0
        elif visible_spec["numeric_ids"] is not None:
            _visible_gpu_count = len(visible_spec["numeric_ids"])
        else:
            _visible_gpu_count = len([x for x in raw.split(",") if x.strip()])
        return _visible_gpu_count

    try:
        _visible_gpu_count = torch_facts().cuda.device_count()
    except Exception:
        _visible_gpu_count = get_physical_gpu_count()

    return _visible_gpu_count


def _rocr_relative_visibility(value: str) -> Optional[str]:
    """HIP indexes the ROCr-filtered list; clearing ROCR could let HSA crash on hidden agents."""
    if sys.platform == "win32" or "HIP_VISIBLE_DEVICES" in os.environ:
        return None
    rocr = os.environ.get("ROCR_VISIBLE_DEVICES")
    if rocr is None:
        return None
    # Stacked masks were already translated once (rocdevice.cpp:391).
    if _rocm_visibility_masks_are_stacked():
        return None
    try:
        agents = [int(token.strip()) for token in rocr.split(",") if token.strip()]
        wanted = [int(token.strip()) for token in value.split(",") if token.strip()]
    except ValueError:
        return None
    if not agents or not wanted or any(gpu_id not in agents for gpu_id in wanted):
        return None
    return ",".join(str(agents.index(gpu_id)) for gpu_id in wanted)


def _unmasked_ids_are_smi_rows() -> bool:
    try:
        return _smi_visible_utilization({"numeric_ids": None, "raw": None}) is not None
    except Exception:
        return False


def apply_gpu_ids(
    gpu_ids,
    backend: Optional[str] = None,
    rocm_build: Optional[bool] = None,
) -> None:
    if gpu_ids is None:
        return

    # An empty list inherits the parent: CUDA_VISIBLE_DEVICES="" would disable CUDA.
    if isinstance(gpu_ids, (list, tuple)) and len(gpu_ids) == 0:
        return

    global _visible_gpu_count

    if (
        backend == DeviceType.CUDA.value or (backend is None and DEVICE == DeviceType.CUDA)
    ) and not IS_ROCM:
        from . import mig

        ids = gpu_ids if isinstance(gpu_ids, (list, tuple)) else str(gpu_ids).split(",")
        mask = mig.mask_for(ids)
        if mask is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = mask
            _visible_gpu_count = None
            return

    if isinstance(gpu_ids, (list, tuple)):
        value = ",".join(str(g) for g in gpu_ids)
    else:
        value = str(gpu_ids)

    # No get_device() here: probing before the mask is written latches device enumeration.
    _is_xpu = DEVICE == DeviceType.XPU
    if backend is not None:
        _is_xpu = backend == DeviceType.XPU.value
    elif DEVICE is None:
        # version.xpu can be None on a working XPU build, so also check _is_compiled().
        try:
            import torch as _torch

            _ver = _torch.version
            _is_comp = getattr(getattr(_torch, "xpu", None), "_is_compiled", None)
            _xpu_build = (callable(_is_comp) and bool(_is_comp())) or (
                getattr(_ver, "xpu", None) is not None
            )
            if os.environ.get("UNSLOTH_FORCE_XPU") == "1":
                _is_xpu = _xpu_build
            else:
                # Mirror detect_hardware: with CUDA hidden, writing CUDA_VISIBLE_DEVICES would re-expose it.
                _cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
                _cuda_hidden = _cvd is not None and _cvd.strip() in ("", "-1")
                _is_xpu = _xpu_build and (
                    _cuda_hidden
                    or (getattr(_ver, "cuda", None) is None and getattr(_ver, "hip", None) is None)
                )
        except Exception as e:
            logger.debug(
                "apply_gpu_ids: torch XPU probe skipped (%s: %s)",
                type(e).__name__,
                e,
            )
    if _is_xpu:
        os.environ["ZE_AFFINITY_MASK"] = value
        # Clearing inherited CUDA_VISIBLE_DEVICES could flip the worker back to CUDA on hybrid hosts.
        _visible_gpu_count = None
        logger.info("Applied gpu_ids: ZE_AFFINITY_MASK='%s'", value)
        return

    # Judge by the build: a stale ROCR var on NVIDIA would move a CUDA pin.
    _rocm_build = IS_ROCM or bool(rocm_build)
    if not _rocm_build and rocm_build is None:
        try:
            import torch as _torch
            _rocm_build = (
                getattr(_torch.version, "hip", None) is not None
                or "rocm" in getattr(_torch, "__version__", "").lower()
            )
        except Exception as e:
            logger.debug(
                "apply_gpu_ids: torch ROCm probe skipped (%s: %s)",
                type(e).__name__,
                e,
            )

    if _rocm_build:
        _relative = _rocr_relative_visibility(value)
        if _relative is not None:
            value = _relative

    # Unmasked smi-row ids are PCI order, so override an explicit FASTEST_FIRST.
    if (
        not _rocm_build
        and os.environ.get("CUDA_VISIBLE_DEVICES") is None
        and os.environ.get("CUDA_DEVICE_ORDER", "PCI_BUS_ID") != "PCI_BUS_ID"
        and _unmasked_ids_are_smi_rows()
    ):
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = value
    _inherits_rocm_visibility = (
        "HIP_VISIBLE_DEVICES" in os.environ or "ROCR_VISIBLE_DEVICES" in os.environ
    )
    _is_rocm = _rocm_build or _inherits_rocm_visibility
    if _is_rocm:
        os.environ["HIP_VISIBLE_DEVICES"] = value
        # ROCR stays inherited: narrowing it too made torch.cuda.is_available() False.
    _visible_gpu_count = None
    if _is_rocm:
        logger.info("Applied gpu_ids: CUDA_VISIBLE_DEVICES='%s' (rocm)", value)
    else:
        logger.info("Applied gpu_ids: CUDA_VISIBLE_DEVICES='%s'", value)


def get_device_map(gpu_ids: Optional[list[int]] = None) -> str:
    device = get_device()
    if device in (DeviceType.CUDA, DeviceType.XPU):
        multi_gpu = gpu_ids is not None and len(gpu_ids) > 1

        if not multi_gpu:
            parent_visible_spec = _get_parent_visible_gpu_spec()
            if device == DeviceType.CUDA:
                # UUID/MIG masks cannot be split into ids; several visible GPUs means sharding.
                if parent_visible_spec["numeric_ids"] is None and get_visible_gpu_count() > 1:
                    multi_gpu = True
            elif device == DeviceType.XPU and gpu_ids is None:
                # An explicit gpu_ids=[0] means exactly device 0 and must stay sequential.
                supports_physical = parent_visible_spec["supports_explicit_gpu_ids"]
                has_multiple_numeric = (
                    parent_visible_spec["numeric_ids"] is not None
                    and len(parent_visible_spec["numeric_ids"]) > 1
                )
                has_multiple_unresolved = (
                    parent_visible_spec["numeric_ids"] is None and get_visible_gpu_count() > 1
                )
                if has_multiple_unresolved or (not supports_physical and has_multiple_numeric):
                    multi_gpu = True

        if multi_gpu:
            return "unsloth_balanced" if device == DeviceType.CUDA else "balanced"

    return "sequential"


def get_offloaded_device_map_entries(model) -> dict[str, str]:
    hf_device_map = getattr(model, "hf_device_map", None)
    if not isinstance(hf_device_map, dict):
        return {}
    return {
        module_name: placement
        for module_name, placement in hf_device_map.items()
        if placement in ("cpu", "disk")
    }


def raise_if_offloaded(
    model,
    device_map: str,
    context: str = "Loading",
) -> None:
    offloaded = get_offloaded_device_map_entries(model)
    if not offloaded:
        return
    example = ", ".join(f"{name}={placement}" for name, placement in list(offloaded.items())[:5])
    raise ValueError(
        f"{context} does not support models loaded with CPU or disk offload. "
        f"device_map='{device_map}' produced offloaded modules: {example}"
    )


def get_torch_device_str() -> str:
    device = get_device()
    if device == DeviceType.CUDA:
        return "cuda"
    elif device == DeviceType.XPU:
        return "xpu"
    return "cpu"


# Copy of unsloth_zoo.dataset_num_proc's AUTO_NUM_PROC_CAP; keep in sync.
_STUDIO_NUM_PROC_CAP = 8


def safe_num_proc(desired: Optional[int] = None) -> int:
    """Safe num_proc for dataset.map(): 1 on Windows/macOS, capped at 4 with several visible GPUs (fork deadlock)."""
    if sys.platform in ("win32", "darwin"):
        return 1

    if desired is None or not isinstance(desired, int):
        desired = max(1, (os.cpu_count() or 1) // 3)

    # Heuristic counts look like user intent downstream, so cap them here (#2693).
    if desired > _STUDIO_NUM_PROC_CAP:
        # Don't mention UNSLOTH_DATASET_NUM_PROC: this int cannot express its in-process setting.
        logger.info(
            f"num_proc {desired} -> {_STUDIO_NUM_PROC_CAP}: tokenization stops "
            f"scaling well before this and each worker holds its own tokenizer copy."
        )
        desired = _STUDIO_NUM_PROC_CAP

    visible = get_visible_gpu_count()
    if visible > 1:
        capped = max(1, min(4, desired))
        logger.info(
            f"Multi-GPU detected ({visible} visible GPUs) -- "
            f"capping num_proc {desired} -> {capped} to avoid fork deadlocks"
        )
        return capped

    return max(1, desired)


def safe_thread_num_proc(desired: Optional[int] = None) -> int:
    if desired is None or not isinstance(desired, int):
        desired = max(1, (os.cpu_count() or 1) // 3)

    return max(1, desired)


def _in_multi_gpu_rank() -> bool:
    try:
        return int(os.environ.get("UNSLOTH_STUDIO_PARALLEL_WORLD", "1") or 1) > 1
    except ValueError:
        return False


def dataset_map_num_proc(
    desired: Optional[int] = None, *, serial_as_none: bool = True
) -> Optional[int]:
    """None means no pool; pass serial_as_none=False for config values, where None means auto-size."""
    if sys.platform in ("win32", "darwin"):
        # UNSLOTH_DATASET_NUM_PROC is deliberately unvetoed: users may opt into spawn workers.
        if _num_proc_override_is_set():
            return _bounded_by_the_shared_policy(desired, serial_as_none)
        # Not 1: some map sites would build a Pool(1) that re-imports __main__ on spawn (#3211, #3397).
        return None

    if _in_multi_gpu_rank() and not _num_proc_override_is_set():
        # Forking from a multi-GPU rank holding CUDA/NCCL threads can deadlock and hang all ranks.
        return None if serial_as_none else 1

    if get_device() == DeviceType.XPU:
        try:
            import torch
        except Exception:
            return _bounded_by_the_shared_policy(desired, serial_as_none)

        xpu = getattr(torch, "xpu", None)
        is_initialized = getattr(xpu, "is_initialized", None)
        if callable(is_initialized):
            try:
                if is_initialized():
                    if _num_proc_override_is_set():
                        return _bounded_by_the_shared_policy(desired, serial_as_none)
                    # A config None would be auto-sized and fork the initialized Level-Zero context.
                    return None if serial_as_none else 1
            except Exception as e:
                logger.debug("torch.xpu.is_initialized() probe failed: %s", e)

    return _bounded_by_the_shared_policy(desired, serial_as_none)


def light_map_num_proc(dataset, desired: Optional[int] = None) -> Optional[int]:
    asked = type(desired) is int
    if not asked and not getattr(dataset, "cache_files", None) and not _num_proc_override_is_set():
        return None
    return dataset_map_num_proc(desired if asked else None)


# Not "unsloth.dataset_num_proc": a later real import of unsloth would get this module.
_LOCAL_POLICY_MODULE = "unsloth_studio_local_dataset_num_proc"


def _shared_policy():
    """Avoid `import unsloth.dataset_num_proc` unless unsloth is loaded: its __init__ patches torch."""
    try:
        import unsloth_zoo.dataset_num_proc as policy
        return policy
    except Exception:
        pass
    if "unsloth" in sys.modules:
        try:
            import unsloth.dataset_num_proc as policy
            return policy
        except Exception as e:
            logger.debug("local dataset_num_proc fallback unavailable: %s", e)
            return None
    cached = sys.modules.get(_LOCAL_POLICY_MODULE)
    if cached is not None:
        return cached
    try:
        import importlib.util

        # find_spec does not execute a top-level package, so unsloth is not imported.
        package = importlib.util.find_spec("unsloth")
        if package is None or not package.submodule_search_locations:
            return None
        path = Path(list(package.submodule_search_locations)[0]) / "dataset_num_proc.py"
        if not path.is_file():
            return None
        spec = importlib.util.spec_from_file_location(_LOCAL_POLICY_MODULE, path)
        policy = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(policy)
        sys.modules[_LOCAL_POLICY_MODULE] = policy
        return policy
    except Exception as e:
        logger.debug("local dataset_num_proc fallback unavailable: %s", e)
    return None


def _num_proc_override_is_set() -> bool:
    """Asks the policy, not os.environ: an ignored value like -1 must not skip the multi-GPU cap."""
    policy = _shared_policy()
    if policy is None:
        return False
    parsed = getattr(policy, "environment_override", None)
    if parsed is None:
        # Older policies lack the public reader; treating presence as set errs toward the override.
        return bool(os.environ.get(policy.NUM_PROC_ENV_VAR, "").strip())
    try:
        was_set, _value = parsed()
    except Exception as e:
        logger.debug("dataset_num_proc override unreadable: %s", e)
        return False
    return bool(was_set)


def _bounded_by_the_shared_policy(
    desired: Optional[int], serial_as_none: bool = True
) -> Optional[int]:
    """Pass `desired` through as written: pre-resolving an auto request hides it from the policy."""
    policy = _shared_policy()
    if policy is None:
        return safe_num_proc(desired)

    try:
        bounded = policy.get_dataset_num_proc(desired, serial_as_none = serial_as_none)
    except Exception as e:
        logger.debug("dataset_num_proc policy unavailable: %s", e)
        return safe_num_proc(desired)

    if isinstance(bounded, int) and bounded > 1 and not _num_proc_override_is_set():
        bounded = safe_num_proc(bounded)
    return bounded
