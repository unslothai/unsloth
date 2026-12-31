# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import ctypes
import functools
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Optional

from loggers import get_logger

from . import gpu_query

from utils.native_path_leases import child_env_without_native_path_secret
from utils.subprocess_compat import (
    windows_hidden_subprocess_kwargs as _windows_hidden_subprocess_kwargs,
)

logger = get_logger(__name__)


def _parse_smi_value(raw: str):
    raw = raw.strip()
    if not raw or raw == "[N/A]":
        return None
    try:
        return float(raw)
    except (ValueError, TypeError):
        return None


def _is_npu(name: str) -> bool:
    """RTX Spark's NPU is listed by nvidia-smi but is not a CUDA GPU."""
    return name.casefold() == "nvidia npu"


def _build_gpu_metrics(
    vram_used_mb, vram_total_mb, power_draw, power_limit, **extra
) -> dict[str, Any]:
    return {
        **extra,
        "vram_used_gb": round(vram_used_mb / 1024, 2) if vram_used_mb is not None else None,
        "vram_total_gb": round(vram_total_mb / 1024, 2) if vram_total_mb is not None else None,
        "vram_utilization_pct": round((vram_used_mb / vram_total_mb) * 100, 1)
        if vram_used_mb is not None and vram_total_mb and vram_total_mb > 0
        else None,
        "power_draw_w": power_draw,
        "power_limit_w": power_limit,
        "power_utilization_pct": round((power_draw / power_limit) * 100, 1)
        if power_draw is not None and power_limit and power_limit > 0
        else None,
    }


def _visible_ordinal_map(parent_visible_ids: Optional[list[int]]) -> Optional[dict[int, int]]:
    if parent_visible_ids is None:
        return None
    return {gpu_id: ordinal for ordinal, gpu_id in enumerate(parent_visible_ids)}


def _uuid_visible_ordinal_map(
    parent_cuda_visible_devices: Optional[str], gpu_rows: list[tuple[int, str]]
) -> Optional[dict[int, int]]:
    """Resolve an ordered full-GPU UUID mask against nvidia-smi rows."""
    tokens = [token.strip().lower() for token in (parent_cuda_visible_devices or "").split(",")]
    # CUDA stops at the first empty entry.
    if "" in tokens:
        tokens = tokens[: tokens.index("")]
    if not tokens or any(not token.startswith("gpu-") for token in tokens):
        return None

    visible_ordinals: dict[int, int] = {}
    for ordinal, token in enumerate(tokens):
        matches = [idx for idx, gpu_uuid in gpu_rows if gpu_uuid.lower().startswith(token)]
        if len(matches) != 1 or matches[0] in visible_ordinals:
            return None
        visible_ordinals[matches[0]] = ordinal
    return visible_ordinals


_UUID_MASK_TTL_S = 30.0
_uuid_mask_cache: dict[tuple[str, int], tuple[float, Optional[list[int]]]] = {}


def resolve_uuid_mask(parent_cuda_visible_devices: str) -> Optional[list[int]]:
    # Keyed on the static generation so invalidate_static() drops it.
    key = (parent_cuda_visible_devices, gpu_query._static_gen)
    hit = _uuid_mask_cache.get(key)
    if hit is not None and time.monotonic() - hit[0] < _UUID_MASK_TTL_S:
        return None if hit[1] is None else list(hit[1])
    ids = _query_uuid_mask(parent_cuda_visible_devices)
    _uuid_mask_cache.clear()
    _uuid_mask_cache[key] = (time.monotonic(), ids)
    return None if ids is None else list(ids)


def _query_uuid_mask(parent_cuda_visible_devices: str) -> Optional[list[int]]:
    gpu_rows = [
        (int(row[0]), row[1])
        for row in query_rows("index,uuid") or ()
        if len(row) == 2 and row[0].isdecimal()
    ]
    visible_ordinals = _uuid_visible_ordinal_map(parent_cuda_visible_devices, gpu_rows)
    if visible_ordinals is None:
        return None
    return sorted(visible_ordinals, key = visible_ordinals.__getitem__)


def get_physical_gpu_count(gpu_rows_only: bool = False) -> Optional[int]:
    probe = _mig_probe_start()
    published = False
    try:
        result = run_smi("-L", timeout = 5)
        # Publish this listing so memory polls reuse it.
        published = True
        _mig_finish(probe, result)
        if result.returncode == 0 and result.stdout.strip():
            lines = result.stdout.strip().splitlines()
            if gpu_rows_only:
                rows = [line for line in lines if line.startswith("GPU ")]
                # Ids are 0..count-1, so only an NPU after the cards can be left out.
                while rows and _is_npu(rows[-1].partition(": ")[2].partition(" (UUID")[0].strip()):
                    rows.pop()
                return len(rows)
            return len(lines)
        logger.warning(
            "nvidia-smi -L returned code %d; caller should fall back to torch",
            result.returncode,
        )
    except Exception as e:
        if not published:
            # A raise must leave MIG unknown, not the old answer.
            _mig_finish(probe, None)
        logger.warning("nvidia-smi -L failed: %s; caller should fall back to torch", e)
    return None


# MIG discovery cache: one entry (gen, seq, at, indices), indices None meaning unknown
# (the probe failed, answered empty, or its listing was already superseded). Every probe
# takes a sequence number when it starts and may only replace an entry of its own static
# generation from an earlier-started probe, so the latest-started probe always wins. An
# answer lives for gpu_query's static TTL from when its listing was taken; an unknown
# for a short backoff, so a broken nvidia-smi adds no work per poll.
_MIG_FAILURE_RETRY_S = 5.0
_mig_entry: Optional[tuple[int, int, float, Optional[frozenset[int]]]] = None
_mig_seq = 0
_mig_lock = threading.Lock()
_MISS = object()


def _mig_probe_start() -> tuple[int, int, float]:
    global _mig_seq
    with _mig_lock:
        _mig_seq += 1
        return gpu_query._static_gen, _mig_seq, time.monotonic()


def _mig_cached() -> Any:
    entry = _mig_entry
    if entry is None or entry[0] != gpu_query._static_gen:
        return _MISS
    ttl = gpu_query.ttl_for(gpu_query.STATIC)
    life = ttl if entry[3] is not None else min(ttl, _MIG_FAILURE_RETRY_S)
    return entry[3] if time.monotonic() - entry[2] < life else _MISS


def _mig_finish(probe: tuple[int, int, float], result: Any) -> Optional[frozenset[int]]:
    global _mig_entry
    gen, seq, started = probe
    stdout = getattr(result, "stdout", None)
    indices: Optional[frozenset[int]] = None
    at = time.monotonic()
    if getattr(result, "returncode", 1) == 0 and isinstance(stdout, str) and stdout.strip():
        taken = _listing_taken_at(started, stdout)
        if taken is None:
            # A newer listing replaced this one: never publish or act on it.
            cached = _mig_cached()
            return None if cached is _MISS else cached
        indices, at = _parse_mig_gpu_indices(stdout), taken
    with _mig_lock:
        if gen != gpu_query._static_gen:
            return None
        cur = _mig_entry
        if cur is not None and cur[0] == gen and cur[1] > seq:
            return cur[3]
        _mig_entry = (gen, seq, at, indices)
        return indices


def _listing_taken_at(started: float, stdout: Any) -> Optional[float]:
    if not gpu_query.enabled():
        return started
    try:
        at = gpu_query.answered_at([_nvidia_smi_executable(), "-L"], stdout)
    except Exception:
        return None
    return None if at is None else min(at, started)


def _parse_mig_gpu_indices(stdout: Any) -> frozenset[int]:
    if not isinstance(stdout, str):
        return frozenset()
    indices: set[int] = set()
    current: Optional[int] = None
    for line in stdout.splitlines():
        if line.startswith("GPU "):
            head = line[4:].split(":", 1)[0].strip()
            current = int(head) if head.isdecimal() else None
        elif current is not None and line.strip().startswith("MIG "):
            indices.add(current)
    return frozenset(indices)


_mig_mode_entry: Optional[tuple[int, float, Optional[frozenset[int]]]] = None


def get_mig_mode_gpu_indices_or_none() -> Optional[set[int]]:
    """MIG-mode cards, with or without instances (without: no -L MIG row or CUDA device); None if query fails."""
    global _mig_mode_entry
    entry = _mig_mode_entry
    if entry is not None and entry[0] == gpu_query._static_gen:
        ttl = gpu_query.ttl_for(gpu_query.STATIC)
        if time.monotonic() - entry[1] < (
            ttl if entry[2] is not None else min(ttl, _MIG_FAILURE_RETRY_S)
        ):
            return None if entry[2] is None else set(entry[2])
    gen, indices = gpu_query._static_gen, None
    rows = query_rows("index,mig.mode.current")
    if rows and all(len(row) == 2 and row[0].isdecimal() for row in rows):
        indices = frozenset(int(index) for index, mode in rows if mode.lower() == "enabled")
    _mig_mode_entry = (gen, time.monotonic(), indices)
    return None if indices is None else set(indices)


def get_mig_gpu_indices() -> set[int]:
    """Empty if MIG discovery is unknown (see _or_none). A MIG card's --query-gpu memory is not its CUDA slice's."""
    return set(_mig_gpu_lookup() or ())


def get_mig_gpu_indices_or_none() -> Optional[set[int]]:
    """None means MIG discovery is unknown; an empty set means no card has instances."""
    indices = _mig_gpu_lookup()
    return None if indices is None else set(indices)


def _mig_gpu_lookup() -> Optional[frozenset[int]]:
    cached = _mig_cached()
    if cached is not _MISS:
        return cached
    probe = _mig_probe_start()
    return _mig_finish(probe, _run_mig_listing())


def _run_mig_listing() -> Any:
    try:
        return run_smi("-L", timeout = 5)
    except Exception:
        return None


def get_primary_gpu_utilization() -> dict[str, Any]:
    rows = query_rows(
        "utilization.gpu,temperature.gpu,memory.used,memory.total,power.draw,power.limit"
    )
    if not rows or len(rows[0]) < 6:
        return {"available": False}
    parts = rows[0]

    return _build_gpu_metrics(
        vram_used_mb = _parse_smi_value(parts[2]),
        vram_total_mb = _parse_smi_value(parts[3]),
        power_draw = _parse_smi_value(parts[4]),
        power_limit = _parse_smi_value(parts[5]),
        available = True,
        gpu_utilization_pct = _parse_smi_value(parts[0]),
        temperature_c = _parse_smi_value(parts[1]),
    )


def get_visible_gpu_utilization(
    parent_visible_ids: Optional[list[int]], parent_cuda_visible_devices: Optional[str] = None
) -> dict[str, Any]:
    visible_ordinals = _visible_ordinal_map(parent_visible_ids)
    includes_uuid = parent_visible_ids is None
    query_fields = "index,"
    if includes_uuid:
        query_fields += "uuid,"
    query_fields += (
        "utilization.gpu,temperature.gpu,memory.used,memory.total,power.draw,power.limit"
    )
    try:
        # Max link gen: the current gen downshifts at idle.
        extended_fields = query_fields + ",memory.free,pcie.link.width.current,pcie.link.gen.max"
        for fields in (extended_fields, query_fields):
            # The name comes last: it can hold commas.
            result = run_smi(
                f"--query-gpu={fields},name", "--format=csv,noheader,nounits", timeout = 5
            )
            # Exit 9, 12, 15 mean the driver is down, so no base-query retry.
            if result.returncode in (0, 9, 12, 15):
                break
    except (OSError, subprocess.TimeoutExpired) as e:
        logger.warning("nvidia-smi query failed in get_visible_gpu_utilization: %s", e)
        return {
            "available": False,
            "backend_cuda_visible_devices": parent_cuda_visible_devices,
            "parent_visible_gpu_ids": parent_visible_ids or [],
            "devices": [],
            "index_kind": "physical" if parent_visible_ids is not None else "unresolved",
        }
    if result.returncode != 0 or not result.stdout.strip():
        return {
            "available": False,
            "backend_cuda_visible_devices": parent_cuda_visible_devices,
            "parent_visible_gpu_ids": parent_visible_ids or [],
            "devices": [],
            "index_kind": "physical" if parent_visible_ids is not None else "unresolved",
        }

    gpu_rows: list[tuple[int, list[str]]] = []
    for line in result.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < (8 if includes_uuid else 7) or _is_npu(parts[-1]):
            continue

        try:
            idx = int(parts[0])
        except (ValueError, TypeError):
            continue
        gpu_rows.append((idx, parts))

    if parent_visible_ids is None:
        visible_ordinals = _uuid_visible_ordinal_map(
            parent_cuda_visible_devices,
            [(idx, parts[1]) for idx, parts in gpu_rows],
        )
        if visible_ordinals is None:
            return {
                "available": False,
                "backend_cuda_visible_devices": parent_cuda_visible_devices,
                "parent_visible_gpu_ids": [],
                "devices": [],
                "index_kind": "unresolved",
            }

    devices = []
    field_offset = 1 if includes_uuid else 0
    for idx, parts in gpu_rows:
        if visible_ordinals is not None and idx not in visible_ordinals:
            continue

        visible_ordinal = visible_ordinals[idx] if visible_ordinals is not None else len(devices)
        optional = {}
        extra_fields = (
            ("vram_free_bytes", 1024**2, 0),
            ("pcie_link_width", 1, 1),
            ("pcie_link_gen", 1, 1),
        )
        for (key, scale, minimum), raw in zip(extra_fields, parts[7 + field_offset :]):
            try:
                value = int(raw)
            except ValueError:  # [N/A] on unsupported hardware.
                continue
            if value >= minimum:
                optional[key] = value * scale
        devices.append(
            _build_gpu_metrics(
                vram_used_mb = _parse_smi_value(parts[3 + field_offset]),
                vram_total_mb = _parse_smi_value(parts[4 + field_offset]),
                power_draw = _parse_smi_value(parts[5 + field_offset]),
                power_limit = _parse_smi_value(parts[6 + field_offset]),
                index = visible_ordinal if includes_uuid else idx,
                index_kind = "relative" if includes_uuid else "physical",
                visible_ordinal = visible_ordinal,
                gpu_utilization_pct = _parse_smi_value(parts[1 + field_offset]),
                temperature_c = _parse_smi_value(parts[2 + field_offset]),
                **optional,
            )
        )

    # nvidia-smi emits physical order; a reordering mask needs sorting.
    devices.sort(key = lambda d: d["visible_ordinal"])

    return {
        "available": len(devices) > 0,
        "backend_cuda_visible_devices": parent_cuda_visible_devices,
        "parent_visible_gpu_ids": parent_visible_ids or [],
        "devices": devices,
        "index_kind": "relative" if includes_uuid else "physical",
    }


_WSL_NVIDIA_SMI = "/usr/lib/wsl/lib/nvidia-smi"


def _nvidia_smi_executable() -> str:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    if platform.system() != "Windows":
        # WSL: nvidia-smi is often off PATH (secure_path strips it).
        if platform.system() == "Linux" and os.path.isfile(_WSL_NVIDIA_SMI):
            return _WSL_NVIDIA_SMI
        return "nvidia-smi"
    for base, tail in (
        (os.environ.get("ProgramFiles"), r"NVIDIA Corporation\NVSMI\nvidia-smi.exe"),
        (os.environ.get("SystemRoot"), r"System32\nvidia-smi.exe"),
    ):
        if not base:
            continue
        candidate = os.path.join(base, tail)
        if os.path.isfile(candidate):
            return candidate
    return "nvidia-smi"


def run_smi(*args: str, timeout: float, **kwargs: Any) -> subprocess.CompletedProcess:
    return gpu_query.run_nvidia_smi(
        [_nvidia_smi_executable(), *args],
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        timeout = timeout,
        env = child_env_without_native_path_secret(),
        **_windows_hidden_subprocess_kwargs(),
        **kwargs,
    )


def query_rows(fields: str, timeout: float = 5) -> Optional[list[list[str]]]:
    try:
        result = run_smi(f"--query-gpu={fields}", "--format=csv,noheader,nounits", timeout = timeout)
        if result.returncode != 0:
            return None
        return [
            [cell.strip() for cell in line.split(",")]
            for line in result.stdout.strip().splitlines()
        ]
    except Exception as e:
        log = logger.debug if isinstance(e, FileNotFoundError) else logger.warning
        log("nvidia-smi query of %s failed: %s", fields, e)
        return None


def parse_compute_cap(raw: str) -> Optional[tuple[int, int]]:
    major, _, minor = raw.partition(".")
    return (int(major), int(minor)) if major.isdigit() and minor.isdigit() else None


@functools.cache
def driver_versions() -> tuple[Optional[str], Optional[str]]:
    """(driver, CUDA) from nvidia-smi's header; newer drivers print "KMD Version" and "CUDA UMD Version"."""
    try:
        header = run_smi(timeout = 10).stdout or ""
    except Exception as e:
        logger.debug("nvidia-smi versions unavailable: %s", e)
        return None, None
    driver = re.search(r"(?:Driver|KMD) Version:\s*([\d.]+)", header)
    cuda = re.search(r"CUDA(?: UMD)? Version:\s*(\d+\.\d+)", header)
    return (driver.group(1) if driver else None, cuda.group(1) if cuda else None)


# "nvidia-smi is not on this machine" is a conclusive answer, not a failed probe: it is the normal state of every CPU-only, AMD and Intel host, and the installers read the same absence the same way. Distinct from None, which means a probe that WAS found could not answer (a hung driver, a permission fault, a non-zero exit).
NVIDIA_SMI_ABSENT = object()


# This thread's last inventory exit code; nvidia-smi exit 6 means "No devices were found".
_inventory_exit = threading.local()


_CM_GETIDLIST_FILTER_PRESENT = 0x100
_CR_BUFFER_SMALL = 0x1A
_LOAD_LIBRARY_SEARCH_SYSTEM32 = 0x800


def _windows_has_no_nvidia_pci_device() -> bool:
    # A PCI-only filter misses Hyper-V's PCIP devices. The registry also lists removed cards.
    try:
        cfgmgr = ctypes.WinDLL("cfgmgr32.dll", winmode = _LOAD_LIBRARY_SEARCH_SYSTEM32)
        flags = _CM_GETIDLIST_FILTER_PRESENT
        for _ in range(3):
            size = ctypes.c_ulong()
            if cfgmgr.CM_Get_Device_ID_List_SizeW(ctypes.byref(size), None, flags) != 0:
                return False
            buf = ctypes.create_unicode_buffer(size.value)
            rc = cfgmgr.CM_Get_Device_ID_ListW(None, buf, size.value, flags)
            if rc == _CR_BUFFER_SMALL:
                continue
            if rc != 0:
                return False
            ids = buf[:].upper()
            return r"PCI\VEN_" in ids and "VEN_10DE" not in ids and "VEN_1414&DEV_008E" not in ids
    except (AttributeError, OSError, ValueError) as e:
        logger.debug("Device listing failed: %s", e)
    return False


def _query_gpu_inventory(caller: str) -> Any:
    """None means nvidia-smi could not answer, unlike an empty list."""
    if platform.system() == "Windows" and _windows_has_no_nvidia_pci_device():
        return NVIDIA_SMI_ABSENT
    try:
        result = run_smi(
            "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits", timeout = 10
        )
    except FileNotFoundError as e:
        # Normal on non-NVIDIA hosts and polled every minute, so don't warn.
        logger.debug("nvidia-smi is not installed (%s): %s", caller, e)
        return NVIDIA_SMI_ABSENT
    except (OSError, subprocess.TimeoutExpired) as e:
        logger.warning("nvidia-smi query failed in %s: %s", caller, e)
        return None
    _inventory_exit.code = result.returncode
    if result.returncode != 0:
        return None

    rows: list[dict[str, Any]] = []
    for line in result.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            idx = int(parts[0])
        except (ValueError, TypeError):
            continue
        name = parts[1] if len(parts) == 3 else ", ".join(parts[1:-1])
        if _is_npu(name):
            continue
        # "[N/A]" memory is a missing metric, not a missing card: keep the row.
        mem_total_mb = _parse_smi_value(parts[-1])
        rows.append(
            {
                "index": idx,
                "name": name,
                "memory_total_gb": round(mem_total_mb / 1024, 2)
                if mem_total_mb is not None
                else None,
            }
        )
    return rows


def linux_has_no_nvidia_pci_device() -> bool:
    """True only when the PCI bus answers without one; WSL's bus never lists the card."""
    root = "/sys/bus/pci/devices"
    vendors = set()
    try:
        for device in os.listdir(root):
            with open(os.path.join(root, device, "vendor"), encoding = "utf-8") as f:
                vendors.add(f.read().strip().lower())
    except OSError:
        return False
    return bool(vendors) and "0x10de" not in vendors and not os.path.exists("/dev/dxg")


def _linux_nvidia_procfs_gpu_count() -> int:
    """How many GPUs the NVIDIA kernel driver enumerates under /proc, or 0. One subdirectory per GPU, published whatever nvidia-smi's state is, which is why the installer falls back to it too. Never raises; 0 on any platform without it."""
    if platform.system() != "Linux":
        return 0
    try:
        entries = os.listdir("/proc/driver/nvidia/gpus")
    except OSError:
        return 0
    return len(entries)


def has_nvidia_driver() -> bool:
    return (
        shutil.which(_nvidia_smi_executable()) is not None or _linux_nvidia_procfs_gpu_count() > 0
    )


# Native tensor-core support: FP8 needs sm_89+, NVFP4 sm_100+.
_CHECKPOINT_QUANT_MIN_CAPABILITY = (("fp8", (8, 9)), ("nvfp4", (10, 0)))


def _min_compute_capability() -> Optional[tuple[int, int]]:
    return min(get_compute_capabilities().values(), default = None)


def get_checkpoint_quant_formats() -> list[str]:
    """Quant formats all cards run natively, as a load may land on any; none if capability is unreadable."""
    floor = _min_compute_capability()
    if floor is None:
        return []
    return [fmt for fmt, needed in _CHECKPOINT_QUANT_MIN_CAPABILITY if floor >= needed]


# Below 8.0 (no bfloat16), int8 full finetuning would upcast to float32.
_INT8_FULL_FINETUNING_MIN_CAPABILITY = (8, 0)


def int8_full_finetuning_hardware() -> bool:
    floor = _min_compute_capability()
    return floor is not None and floor >= _INT8_FULL_FINETUNING_MIN_CAPABILITY


def _fp8_rowwise_gemm_runs() -> bool:
    """Whether row-wise fp8 runs: probed verdicts win; else False on Windows, whose torch wheels lack the kernel."""
    import sys

    probed = sys.modules.get("core.inference.diffusion_fp8_unit_scale")
    verdicts = [v for v in getattr(probed, "_ROWWISE", {}).values() if isinstance(v, bool)]
    if verdicts:
        return all(verdicts)
    return sys.platform != "win32"


def _fp8_tensorwise_backend_available() -> bool:
    """Whether core has tensorwise FP8; read from source so the polled route imports neither unsloth nor torch."""
    try:
        import importlib.util
        from pathlib import Path

        spec = importlib.util.find_spec("unsloth")
        roots = list(spec.submodule_search_locations or ()) if spec else []
        for root in roots:
            source = Path(root, "kernels", "fp8.py")
            if source.is_file():
                match = re.search(
                    r"^_FP8_ROWWISE_BACKENDS\s*=\s*\(([^)]*)\)",
                    source.read_text(encoding = "utf-8", errors = "replace"),
                    re.M,
                )
                return bool(match and "tensorwise" in match.group(1))
    except Exception:  # unknown counts as absent
        pass
    return False


def get_checkpoint_quant_dequant_only(formats: list[str]) -> list[str]:
    """Listed FP8 formats that run row-wise checkpoints dequantized; block-scaled FP8 (Triton GEMM) is not covered."""
    if "fp8" not in formats:
        return []
    if _fp8_rowwise_gemm_runs() or _fp8_tensorwise_backend_available():
        return []
    return ["fp8_rowwise"]


def get_compute_capabilities() -> dict[int, tuple[int, int]]:
    capabilities: dict[int, tuple[int, int]] = {}
    for row in query_rows("index,compute_cap") or ():
        # An NPU listed beside the GPU runs no CUDA kernels; skip it, not the whole host.
        if row[-1].strip("[]").upper() == "N/A":
            continue
        cap = parse_compute_cap(row[-1])
        if not row[0].isdigit() or cap is None:
            return {}
        capabilities[int(row[0])] = cap
    return capabilities


def cards_with_capability(floor: tuple[int, int]) -> list[int]:
    """Physical ids of the visible cards at or above ``floor``, in mask order; [] when that is all of them, none,
    or unknown."""
    from utils.hardware import mig

    caps = get_compute_capabilities()
    if len(caps) < 2 or mig.visible_devices(listing = True) is not None:
        return []
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        visible = sorted(caps)
    else:
        tokens = [token.strip() for token in mask.split(",") if token.strip()]
        if not all(token.isdecimal() for token in tokens):
            visible = resolve_uuid_mask(mask.strip()) or []
        elif os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID":
            visible = [int(token) for token in tokens]
        else:
            return []
    if any(i not in caps for i in visible):
        return []
    kept = [i for i in visible if caps[i] >= floor]
    return kept if len(kept) < len(visible) else []


def get_card_identities() -> dict[int, tuple[str, ...]]:
    identities: dict[int, tuple[str, ...]] = {}
    for parts in query_rows("index,name,memory.total,compute_cap,clocks.max.sm") or ():
        if len(parts) < 5 or not parts[0].isdigit():
            return {}
        # nvidia-smi csv does not quote, so rejoin names holding commas.
        identities[int(parts[0])] = (", ".join(parts[1:-3]), *parts[-3:])
    return identities


def _normalize_bus_id(bus_id: str) -> Optional[tuple[int, str]]:
    domain, sep, rest = bus_id.strip().partition(":")
    if not sep:
        return None
    try:
        return int(domain, 16), rest.upper()
    except ValueError:
        return None


def get_cuda_ordinal_smi_rows() -> Optional[list[int]]:
    """None if unreadable; [] if any card is integrated (smi memory is not its pool)."""
    devices = get_cuda_device_info()
    if not devices or any(device is None for device in devices):
        return None
    row_by_bus = {bus_id: row for row, bus_id in get_pci_bus_ids().items()}
    rows = []
    for bus_id, integrated, _total, _name in devices:
        key = _normalize_bus_id(bus_id)
        if key not in row_by_bus:
            return None
        if integrated:
            # Known answer, so cacheable.
            return []
        rows.append(row_by_bus[key])
    return rows


# Exit 2 (no driver) and no output (no device) are definite answers.
_CUDA_DEVICE_INFO_SCRIPT = r"""
import ctypes, sys
try:
    lib = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
except OSError:
    sys.exit(2)
rc = lib.cuInit(0)
if rc == 100:  # CUDA_ERROR_NO_DEVICE
    sys.exit(0)
if rc != 0:
    sys.exit(3)
count = ctypes.c_int(0)
if lib.cuDriverGetVersion(ctypes.byref(count)) == 0:
    print("DRIVER", count.value)
if lib.cuDeviceGetCount(ctypes.byref(count)) != 0:
    sys.exit(4)
total_mem = lib.cuDeviceTotalMem_v2
total_mem.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.c_int]
for ordinal in range(count.value):
    dev = ctypes.c_int(0)
    bus = ctypes.create_string_buffer(64)
    name = ctypes.create_string_buffer(256)
    integrated = ctypes.c_int(0)
    total = ctypes.c_size_t(0)
    if (
        lib.cuDeviceGet(ctypes.byref(dev), ordinal) != 0
        or lib.cuDeviceGetAttribute(ctypes.byref(integrated), 18, dev) != 0  # CU_DEVICE_ATTRIBUTE_INTEGRATED
        or total_mem(ctypes.byref(total), dev) != 0
        or lib.cuDeviceGetName(name, 256, dev) != 0
    ):
        print("ERR")  # this ordinal did not answer; the others still count
        continue
    # The bus id is informational: a driver that cannot report it (some virtualised ones) still answers.
    bus_id = bus.value.decode() if lib.cuDeviceGetPCIBusId(bus, 64, dev) == 0 and bus.value else "-"
    print(bus_id, integrated.value, total.value, name.value.decode(errors = "replace"))
"""


# Attributes only: no context, so it costs no VRAM.
_CUDA_CARD_SPEED_SCRIPT = r"""
import ctypes, sys
try:
    lib = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
except OSError:
    sys.exit(2)
count = ctypes.c_int(0)
if lib.cuInit(0) != 0 or lib.cuDeviceGetCount(ctypes.byref(count)) != 0:
    sys.exit(3)
for ordinal in range(count.value):
    dev = ctypes.c_int(0)
    bus = ctypes.create_string_buffer(64)
    if lib.cuDeviceGet(ctypes.byref(dev), ordinal) != 0 or lib.cuDeviceGetPCIBusId(bus, 64, dev) != 0:
        continue
    values = []
    # CU_DEVICE_ATTRIBUTE_ GLOBAL_MEMORY_BUS_WIDTH (bits), MEMORY_CLOCK_RATE (kHz), MULTIPROCESSOR_COUNT, CLOCK_RATE (kHz)
    for attribute in (37, 36, 16, 13):
        value = ctypes.c_int(0)
        if lib.cuDeviceGetAttribute(ctypes.byref(value), attribute, dev) != 0:
            value.value = 0
        values.append(value.value)
    print(bus.value.decode(), *values)
"""


# Read in a child: this process must never hold a CUDA context.
_CUDA_MEMORY_SCRIPT = r"""
import ctypes, sys
try:
    lib = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
except OSError:
    sys.exit(2)
if lib.cuInit(0) != 0:
    sys.exit(3)
count = ctypes.c_int(0)
if lib.cuDeviceGetCount(ctypes.byref(count)) != 0:
    sys.exit(4)
mem_info = lib.cuMemGetInfo_v2
mem_info.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
for ordinal in range(count.value):
    dev, ctx = ctypes.c_int(0), ctypes.c_void_p()
    free, total = ctypes.c_size_t(0), ctypes.c_size_t(0)
    if (
        lib.cuDeviceGet(ctypes.byref(dev), ordinal) != 0
        or lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev) != 0
    ):
        print("ERR")
        continue
    ok = lib.cuCtxSetCurrent(ctx) == 0 and mem_info(ctypes.byref(free), ctypes.byref(total)) == 0
    lib.cuDevicePrimaryCtxRelease(dev)
    sms = ctypes.c_int(0)
    lib.cuDeviceGetAttribute(ctypes.byref(sms), 16, dev)  # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
    print(*((free.value, total.value, sms.value) if ok else ("ERR",)))
"""
_cuda_sm_counts: list[int] = []


def get_cuda_memory() -> Optional[list[Optional[tuple[int, int]]]]:
    """(free, total) bytes per ordinal, read in a child; uncached."""
    global _cuda_sm_counts
    import sys

    from utils.child_stdio import utf8_child_env

    try:
        child = subprocess.run(
            [sys.executable, "-c", _CUDA_MEMORY_SCRIPT],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 15,
            env = utf8_child_env(child_env_without_native_path_secret()),
            **_windows_hidden_subprocess_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if child.returncode != 0:
        return None
    memory: list[Optional[tuple[int, int]]] = []
    sms: list[int] = []
    for line in child.stdout.strip().splitlines():
        parts = line.split()
        if parts == ["ERR"]:
            memory.append(None)
            sms.append(0)
        elif len(parts) in (2, 3) and all(p.isdigit() for p in parts):
            memory.append((int(parts[0]), int(parts[1])))
            sms.append(int(parts[2]) if len(parts) == 3 else 0)
        else:
            return None
    _cuda_sm_counts = sms
    return memory


def cuda_memory_by_ordinal(count: int) -> dict[int, tuple[int, int]]:
    try:
        memory = get_cuda_memory()
    except Exception as e:  # torch can still answer
        logger.debug("CUDA memory child failed: %s", e)
        return {}
    if memory is None or len(memory) != count:
        return {}
    return {o: card for o, card in enumerate(memory) if card is not None and card[1] > 0}


def get_cuda_free_mib() -> Optional[list[Optional[int]]]:
    memory = get_cuda_memory()
    if memory is None:
        return None
    return [None if card is None else card[0] // (1024 * 1024) for card in memory]


def lone_cuda_sm_count() -> Optional[int]:
    """SMs of the only visible card, from the last get_cuda_memory()."""
    return _cuda_sm_counts[0] or None if len(_cuda_sm_counts) == 1 else None


_WDDM_COUNTS_OTHERS_ENV = "UNSLOTH_WDDM_CUDA_COUNTS_OTHERS"
_nvml_lock = threading.Lock()
_nvml_cards: dict[str, Any] = {}


class _NvmlMemory(ctypes.Structure):
    # nvmlMemory_t (v1) field order.
    _fields_ = [(name, ctypes.c_ulonglong) for name in ("total", "free", "used")]


def nvml_card(uuid: str) -> Any:
    """(library, handle) for a card, opened once; None when NVML does not know it."""
    with _nvml_lock:
        if uuid not in _nvml_cards:
            _nvml_cards[uuid] = None
            if sys.platform == "win32":
                root = os.environ.get("SystemRoot", r"C:\Windows")
                lib = ctypes.CDLL(os.path.join(root, "System32", "nvml.dll"))
            else:
                lib = ctypes.CDLL("libnvidia-ml.so.1")
            handle = ctypes.c_void_p()
            if (
                lib.nvmlInit_v2() == 0
                and lib.nvmlDeviceGetHandleByUUID(uuid.encode(), ctypes.byref(handle)) == 0
            ):
                _nvml_cards[uuid] = (lib, handle)
        return _nvml_cards[uuid]


def _wddm_hides_others() -> bool:
    from utils.paths.path_utils import _is_wsl

    if not (sys.platform == "win32" or _is_wsl()):
        return False
    value = os.environ.get(_WDDM_COUNTS_OTHERS_ENV, "").strip().lower()
    return value not in ("0", "false", "no", "off")


def wddm_free_bytes(uuid: Any, total_bytes: int) -> Optional[int]:
    """Free bytes on the whole card under WDDM (Windows, WSL2), where cuMemGetInfo misses other processes."""
    return nvml_free_bytes(uuid, total_bytes) if _wddm_hides_others() else None


# (mask, CUDA ordinal) -> (uuid, total bytes): a card does not change while Studio runs.
_engine_cards: dict[tuple[Optional[str], int], tuple[str, int]] = {}


def _engine_card(ordinal: int, mask: Optional[str]) -> Optional[tuple[str, int]]:
    """The card that a program started with this CUDA_VISIBLE_DEVICES (None: ours) calls ``ordinal``."""
    key = (mask, ordinal)
    if key in _engine_cards:
        return _engine_cards[key]
    rows = query_rows("uuid,memory.total") or []
    if any(len(row) != 2 or not row[1].isdigit() for row in rows):
        return None
    if len(rows) > 1:
        ours = [
            e.strip() for e in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if e.strip()
        ]
        if mask is not None:
            entries = [e.strip() for e in mask.split(",") if e.strip()]
            if ordinal >= len(entries):
                return None
            entry = entries[ordinal]
            if entry in ours:
                ordinal = ours.index(entry)
            elif not ours and entry.isdigit():
                ordinal = int(entry)
            else:
                return None
        order = get_cuda_ordinal_smi_rows() or []
        rows = [rows[order[ordinal]]] if ordinal < len(order) and order[ordinal] < len(rows) else []
    elif ordinal:
        return None
    if not rows:
        return None
    _engine_cards[key] = (rows[0][0], int(rows[0][1]) << 20)
    return _engine_cards[key]


def wddm_engine_memory_mib(device: str, mask: Optional[str] = None) -> Optional[tuple[int, int]]:
    """(free, total) MiB of the whole card that sd.cpp calls ``device`` (CUDA0); None outside WDDM or when unknown."""
    if not _wddm_hides_others() or not device[4:].isdigit():
        return None
    card = _engine_card(int(device[4:]), mask)
    free = None if card is None else nvml_free_bytes(*card)
    return None if free is None else (free >> 20, card[1] >> 20)


def nvml_free_bytes(uuid: Any, total_bytes: int) -> Optional[int]:
    """Free bytes on the whole card, read without a CUDA context."""
    if not uuid:
        return None
    try:
        card = nvml_card(f"GPU-{str(uuid).removeprefix('GPU-')}")
        if card is None:
            return None
        lib, handle = card
        memory = _NvmlMemory()
        if lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(memory)) != 0:
            return None
    except Exception as exc:  # noqa: BLE001 - no NVML: CUDA's own reading stands
        logger.debug("NVML free memory probe failed: %s", exc)
        return None
    if abs(int(memory.total) - total_bytes) > max(total_bytes // 10, 1024**3):
        return None
    return int(memory.free)


_CUDA_DEVICE_INFO_RETRY_S = 60.0
_CUDA_DEVICE_INFO_CACHE: dict[tuple, tuple[Optional[float], Any]] = {}
_cuda_driver_major: Optional[int] = None


def cuda_driver_major() -> Optional[int]:
    return _cuda_driver_major


def get_cuda_device_info() -> Optional[list[Optional[tuple[str, bool, int, str]]]]:
    """Per ordinal (bus id, integrated, bytes, name); [] no device, None unknown. Child: CUDA must not init here."""
    key = (
        os.environ.get("CUDA_VISIBLE_DEVICES"),
        os.environ.get("CUDA_DEVICE_ORDER"),
        gpu_query.static_generation(),
    )
    hit = _CUDA_DEVICE_INFO_CACHE.get(key)
    if hit is not None and (
        hit[0] is None or time.monotonic() - hit[0] < _CUDA_DEVICE_INFO_RETRY_S
    ):
        return None if hit[1] is None else list(hit[1])
    info = _query_cuda_device_info()
    complete = info is not None and all(device is not None for device in info)
    _CUDA_DEVICE_INFO_CACHE[key] = (None if complete else time.monotonic(), info)
    return None if info is None else list(info)


def cuda_device_info_or_torch(
    torch_mod: Any = None,
) -> Optional[list[Optional[tuple[str, bool, int, str]]]]:
    import sys

    info = get_cuda_device_info()
    torch = sys.modules.get("torch") if torch_mod is None else torch_mod
    cuda = getattr(torch, "cuda", None)
    try:
        count = int(cuda.device_count()) if cuda is not None else None
    except Exception:
        count = None
    if count is None or (
        info is not None and len(info) == count and all(d is not None for d in info)
    ):
        return info
    out = list(info) if info is not None and len(info) == count else [None] * count
    for ordinal, device in enumerate(out):
        if device is not None:
            continue
        try:
            props = cuda.get_device_properties(ordinal)
        except Exception:
            continue
        integrated = bool(
            getattr(props, "is_integrated", False) or getattr(props, "integrated", False)
        )
        out[ordinal] = ("", integrated, int(props.total_memory), str(props.name or ""))
    return out if info is not None or any(d is not None for d in out) else None


def _query_cuda_device_info() -> Optional[list[Optional[tuple[str, bool, int, str]]]]:
    import sys

    from utils.child_stdio import utf8_child_env

    try:
        child = subprocess.run(
            [sys.executable, "-c", _CUDA_DEVICE_INFO_SCRIPT],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 15,
            env = utf8_child_env(child_env_without_native_path_secret()),
            **_windows_hidden_subprocess_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if child.returncode == 2:
        return []
    if child.returncode != 0:
        return None
    global _cuda_driver_major
    devices: list[Optional[tuple[str, bool, int, str]]] = []
    for line in child.stdout.strip().splitlines():
        if line.startswith("DRIVER "):
            _cuda_driver_major = int(line.split()[1]) // 1000
            continue
        if line.strip() == "ERR":
            devices.append(None)
            continue
        parts = line.strip().split(" ", 3)
        if len(parts) < 3 or parts[1] not in ("0", "1") or not parts[2].isdigit():
            return None
        devices.append(
            (
                "" if parts[0] == "-" else parts[0],
                parts[1] == "1",
                int(parts[2]),
                parts[3] if len(parts) > 3 else "",
            )
        )
    return devices


def get_pci_bus_ids() -> dict[int, tuple[int, str]]:
    bus_ids: dict[int, tuple[int, str]] = {}
    for row in query_rows("index,pci.bus_id") or ():
        key = _normalize_bus_id(row[-1])
        if row[0].isdigit() and key is not None:
            bus_ids[int(row[0])] = key
    return bus_ids


_CUDA_CARD_SPEED_CACHE: dict[int, dict[tuple[int, str], tuple[float, float]]] = {}
_CUDA_CARD_SPEED_RETRY_S = 300.0
_cuda_card_speed_retry_at = 0.0


def get_cuda_card_speeds(*, timeout: float = 15) -> dict[int, tuple[float, float]]:
    """nvidia-smi index -> (memory GB/s, SM x GHz); unanswered cards are left out."""
    global _cuda_card_speed_retry_at
    import sys

    from utils.child_stdio import utf8_child_env

    generation = gpu_query.static_generation()
    speeds = _CUDA_CARD_SPEED_CACHE.get(generation)
    if speeds is None:
        if time.monotonic() < _cuda_card_speed_retry_at:
            return {}
        try:
            child = gpu_query.run_nvidia_smi(
                [sys.executable, "-c", _CUDA_CARD_SPEED_SCRIPT],
                cache = False,
                capture_output = True,
                text = True,
                encoding = "utf-8",
                errors = "replace",
                timeout = timeout,
                env = utf8_child_env(child_env_without_native_path_secret()),
                **_windows_hidden_subprocess_kwargs(),
            )
        except subprocess.TimeoutExpired:
            _cuda_card_speed_retry_at = time.monotonic() + _CUDA_CARD_SPEED_RETRY_S
            return {}
        except OSError:
            return {}
        if child.returncode != 0:
            return {}
        speeds = {}
        for line in child.stdout.splitlines():
            parts = line.split()
            key = _normalize_bus_id(parts[0]) if len(parts) == 5 else None
            if key is None or not all(p.isdigit() for p in parts[1:]):
                continue
            bits, mem_khz, units, khz = map(int, parts[1:])
            if min(bits, mem_khz, units, khz) > 0:
                speeds[key] = (bits / 8 * mem_khz * 2 / 1e6, units * khz / 1e6)
        _CUDA_CARD_SPEED_CACHE.clear()
        _CUDA_CARD_SPEED_CACHE[generation] = speeds
    return {i: speeds[key] for i, key in get_pci_bus_ids().items() if key in speeds}


_REMAP_FIELDS = (
    "gpu_uuid",
    "gpu_bus_id",
    "remapped_rows.correctable",
    "remapped_rows.uncorrectable",
    "remapped_rows.pending",
    "remapped_rows.failure",
)
REMAP_PENDING_WARNING = "pending row remap: reboot the GPU"
REMAP_FAILURE_WARNING = "row remap failure"


def _remap_flag(raw: str) -> Optional[bool]:
    value = raw.strip().lower()
    if value in ("yes", "1", "true"):
        return True
    if value in ("no", "0", "false"):
        return False
    # No answer is never read as healthy.
    return None


def _remap_count(raw: str) -> Optional[int]:
    value = raw.strip()
    return int(value) if value.isdigit() else None


def parse_row_remap_rows(stdout: str) -> list[dict[str, Any]]:
    devices = []
    for line in (stdout or "").strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != len(_REMAP_FIELDS) or not parts[0].startswith("GPU-"):
            continue
        pending, failure = _remap_flag(parts[4]), _remap_flag(parts[5])
        warnings = []
        if pending:
            warnings.append(REMAP_PENDING_WARNING)
        if failure:
            warnings.append(REMAP_FAILURE_WARNING)
        if warnings:
            status = "warning"
        elif pending is False and failure is False:
            status = "ok"
        else:
            status = "unknown"
        devices.append(
            {
                "uuid": parts[0],
                "pci_bus_id": parts[1],
                "remapped_rows_correctable": _remap_count(parts[2]),
                "remapped_rows_uncorrectable": _remap_count(parts[3]),
                "remap_pending": pending,
                "remap_failure": failure,
                "status": status,
                "warnings": warnings,
            }
        )
    return devices


def get_row_remap_health() -> dict[str, Any]:
    checked_at = time.time()
    try:
        result = run_smi(
            "--query-remapped-rows=" + ",".join(_REMAP_FIELDS),
            "--format=csv,noheader,nounits",
            timeout = 5,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        return {
            "status": "unknown",
            "devices": [],
            "warnings": [],
            "checked_at": checked_at,
            "error": type(e).__name__,
        }
    if result.returncode != 0:
        return {
            "status": "unknown",
            "devices": [],
            "warnings": [],
            "checked_at": checked_at,
            "error": "unsupported",
        }
    devices = parse_row_remap_rows(result.stdout)
    warnings = [
        f"{device['uuid']}: {warning}" for device in devices for warning in device["warnings"]
    ]
    if warnings:
        status = "warning"
    elif devices and all(device["status"] == "ok" for device in devices):
        status = "ok"
    else:
        status = "unknown"
    return {
        "status": status,
        "devices": devices,
        "warnings": warnings,
        "checked_at": checked_at,
        "error": None,
    }


def get_physical_gpu_inventory() -> dict[str, Any]:
    """index is nvidia-smi's row number, not an id a caller may pin."""
    rows = _query_gpu_inventory("get_physical_gpu_inventory")
    if (rows is NVIDIA_SMI_ABSENT or rows is None) and _linux_nvidia_procfs_gpu_count():
        # Driver is loaded but the CLI is missing; the installer reads procfs too.
        return {
            "available": True,
            "source": "proc-driver-nvidia",
            "devices": [
                {
                    "vendor": "nvidia",
                    "index": ordinal,
                    "name": None,
                    "memory_total_gb": None,
                    "source": "proc-driver-nvidia",
                }
                for ordinal in range(_linux_nvidia_procfs_gpu_count())
            ],
            "error": None,
            "absent": False,
        }
    if rows is NVIDIA_SMI_ABSENT:
        return {
            "available": False,
            "source": "nvidia-smi",
            "devices": [],
            "error": "nvidia-smi is not installed",
            "absent": True,
        }
    if rows is None:
        return {
            "available": False,
            "source": "nvidia-smi",
            "devices": [],
            "error": "nvidia-smi did not answer",
            "absent": False,
        }
    return {
        "available": bool(rows),
        "source": "nvidia-smi",
        "devices": [{**row, "vendor": "nvidia", "source": "nvidia-smi"} for row in rows],
        "error": None,
        "absent": False,
    }


def get_backend_visible_gpu_info(
    parent_visible_ids: Optional[list[int]], backend_cuda_visible_devices: Optional[str]
) -> dict[str, Any]:
    # UUID/MIG mask: nvidia-smi rows cannot be mapped to visible devices.
    if parent_visible_ids is None:
        return {
            "available": False,
            "backend_cuda_visible_devices": backend_cuda_visible_devices,
            "parent_visible_gpu_ids": [],
            "devices": [],
            "index_kind": "unresolved",
        }
    visible_ordinals = _visible_ordinal_map(parent_visible_ids)
    _inventory_exit.code = None
    rows = _query_gpu_inventory("get_backend_visible_gpu_info")
    if rows is None or rows is NVIDIA_SMI_ABSENT:
        out = {
            "available": False,
            "backend_cuda_visible_devices": backend_cuda_visible_devices,
            "parent_visible_gpu_ids": parent_visible_ids or [],
            "devices": [],
            "index_kind": "physical",
        }
        if rows is NVIDIA_SMI_ABSENT:
            out["smi_absent"] = True
        elif getattr(_inventory_exit, "code", None) != 6:
            # Exit 6 means no cards, not unknown.
            out["probe_failed"] = True
        return out

    devices = []
    for row in rows:
        idx = row["index"]
        if visible_ordinals is not None and idx not in visible_ordinals:
            continue
        devices.append(
            {
                "index": idx,
                "index_kind": "physical",
                "visible_ordinal": (
                    visible_ordinals[idx] if visible_ordinals is not None else len(devices)
                ),
                "name": row["name"],
                "memory_total_gb": row["memory_total_gb"],
            }
        )

    return {
        "available": len(devices) > 0,
        "backend_cuda_visible_devices": backend_cuda_visible_devices,
        "parent_visible_gpu_ids": parent_visible_ids or [],
        "devices": devices,
        "index_kind": "physical",
    }
