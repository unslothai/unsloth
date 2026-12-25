# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
import platform
import shutil
import subprocess
import threading
import time
from typing import Any, Collection, Optional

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
    # CUDA stops at the first empty entry: a leading one hides every GPU, so leave it unresolved.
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
    """Physical nvidia-smi indices for a full-GPU UUID mask, in mask order; None if any token is unresolvable."""
    # Keyed on the static generation so invalidate_static() (eGPU hotplug, driver reset) drops it;
    # gpu_query never caches failures, so a hung nvidia-smi costs its timeout per call.
    key = (parent_cuda_visible_devices, gpu_query._static_gen)
    hit = _uuid_mask_cache.get(key)
    if hit is not None and time.monotonic() - hit[0] < _UUID_MASK_TTL_S:
        return None if hit[1] is None else list(hit[1])
    ids = _query_uuid_mask(parent_cuda_visible_devices)
    _uuid_mask_cache.clear()
    _uuid_mask_cache[key] = (time.monotonic(), ids)
    return None if ids is None else list(ids)


def _query_uuid_mask(parent_cuda_visible_devices: str) -> Optional[list[int]]:
    try:
        result = gpu_query.run_nvidia_smi(
            [_nvidia_smi_executable(), "--query-gpu=index,uuid", "--format=csv,noheader"],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 5,
            env = child_env_without_native_path_secret(),
            **_windows_hidden_subprocess_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        logger.warning("nvidia-smi query failed while resolving a UUID mask: %s", e)
        return None
    if result.returncode != 0:
        return None
    gpu_rows = []
    for line in result.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0].isdecimal():
            gpu_rows.append((int(parts[0]), parts[1]))
    visible_ordinals = _uuid_visible_ordinal_map(parent_cuda_visible_devices, gpu_rows)
    if visible_ordinals is None:
        return None
    return sorted(visible_ordinals, key = visible_ordinals.__getitem__)


def get_physical_gpu_count(gpu_rows_only: bool = False) -> Optional[int]:
    """Return physical GPU count via nvidia-smi, or None on failure. ``gpu_rows_only`` skips the indented MIG child rows."""
    probe = _mig_probe_start()
    published = False
    try:
        result = gpu_query.run_nvidia_smi(
            [_nvidia_smi_executable(), "-L"],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 5,
            env = child_env_without_native_path_secret(),
            **_windows_hidden_subprocess_kwargs(),
        )
        # Same listing get_mig_gpu_indices parses: publish it so memory polls reuse it.
        published = True
        _mig_finish(probe, result)
        if result.returncode == 0 and result.stdout.strip():
            lines = result.stdout.strip().splitlines()
            if gpu_rows_only:
                return sum(1 for line in lines if line.startswith("GPU "))
            return len(lines)
        logger.warning(
            "nvidia-smi -L returned code %d; caller should fall back to torch",
            result.returncode,
        )
    except Exception as e:
        if not published:
            # This probe is the latest started: a raise must leave MIG unknown, not the old answer.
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
    """The fresh entry's indices (None = unknown), or _MISS when a probe is due."""
    entry = _mig_entry
    if entry is None or entry[0] != gpu_query._static_gen:
        return _MISS
    # Same lifetime as gpu_query's static inventory: UNSLOTH_GPU_QUERY_STATIC_TTL (0 too).
    ttl = gpu_query.ttl_for(gpu_query.STATIC)
    life = ttl if entry[3] is not None else min(ttl, _MIG_FAILURE_RETRY_S)
    return entry[3] if time.monotonic() - entry[2] < life else _MISS


def _mig_finish(probe: tuple[int, int, float], result: Any) -> Optional[frozenset[int]]:
    """Publishes a probe's outcome (None if the query raised); returns the indices or None."""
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
    """Start time of the gpu_query entry holding this -L stdout answer (or the query start when the
    cache is off); None if a newer listing replaced it."""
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
    """Physical indices of cards in MIG mode, with instances or not, or None when the query fails.
    A MIG-mode card with no instances has no ``-L`` MIG row and no CUDA device either."""
    global _mig_mode_entry
    entry = _mig_mode_entry
    if entry is not None and entry[0] == gpu_query._static_gen:
        ttl = gpu_query.ttl_for(gpu_query.STATIC)
        if time.monotonic() - entry[1] < (
            ttl if entry[2] is not None else min(ttl, _MIG_FAILURE_RETRY_S)
        ):
            return None if entry[2] is None else set(entry[2])
    gen, indices = gpu_query._static_gen, None
    try:
        result = gpu_query.run_nvidia_smi(
            [
                _nvidia_smi_executable(),
                "--query-gpu=index,mig.mode.current",
                "--format=csv,noheader",
            ],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 5,
            env = child_env_without_native_path_secret(),
            **_windows_hidden_subprocess_kwargs(),
        )
        stdout = getattr(result, "stdout", None)
        if getattr(result, "returncode", 1) == 0 and isinstance(stdout, str) and stdout.strip():
            found: set[int] = set()
            for line in stdout.splitlines():
                parts = [part.strip() for part in line.split(",")]
                if len(parts) != 2 or not parts[0].isdecimal():
                    found = None
                    break
                if parts[1].lower() == "enabled":
                    found.add(int(parts[0]))
            indices = None if found is None else frozenset(found)
    except Exception:
        indices = None
    _mig_mode_entry = (gen, time.monotonic(), indices)
    return None if indices is None else set(indices)


def get_mig_gpu_indices() -> set[int]:
    """Physical indices of GPUs with MIG instances (indented ``MIG`` rows under their
    ``GPU N:`` row in ``nvidia-smi -L``). CUDA sees such a card as one slice, so its
    ``--query-gpu`` memory is the whole card's, not the device's. Empty when discovery
    is unknown: placement uses get_mig_gpu_indices_or_none to tell the two apart."""
    return set(_mig_gpu_lookup() or ())


def get_mig_gpu_indices_or_none() -> Optional[set[int]]:
    """``get_mig_gpu_indices``, but None when MIG discovery is unknown: the latest-started
    probe of this generation failed, answered empty or was superseded, or none has run.
    An empty set means a listing answered and no card has MIG instances."""
    indices = _mig_gpu_lookup()
    return None if indices is None else set(indices)


def _mig_gpu_lookup() -> Optional[frozenset[int]]:
    cached = _mig_cached()
    if cached is not _MISS:
        return cached
    probe = _mig_probe_start()
    return _mig_finish(probe, _run_mig_listing())


def _run_mig_listing() -> Any:
    """``nvidia-smi -L`` through gpu_query, or None when it raised."""
    try:
        return gpu_query.run_nvidia_smi(
            [_nvidia_smi_executable(), "-L"],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 5,
            env = child_env_without_native_path_secret(),
            **_windows_hidden_subprocess_kwargs(),
        )
    except Exception:
        return None


def get_primary_gpu_utilization() -> dict[str, Any]:
    try:
        result = gpu_query.run_nvidia_smi(
            [
                _nvidia_smi_executable(),
                "--query-gpu=utilization.gpu,temperature.gpu,"
                "memory.used,memory.total,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 5,
            env = child_env_without_native_path_secret(),
            **_windows_hidden_subprocess_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        logger.warning("nvidia-smi query failed in get_primary_gpu_utilization: %s", e)
        return {"available": False}
    if result.returncode != 0 or not result.stdout.strip():
        return {"available": False}

    first_line = result.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    if len(parts) < 6:
        return {"available": False}

    return _build_gpu_metrics(
        vram_used_mb = _parse_smi_value(parts[2]),
        vram_total_mb = _parse_smi_value(parts[3]),
        power_draw = _parse_smi_value(parts[4]),
        power_limit = _parse_smi_value(parts[5]),
        available = True,
        gpu_utilization_pct = _parse_smi_value(parts[0]),
        temperature_c = _parse_smi_value(parts[1]),
    )


def _gpu_uuids_by_index() -> Optional[dict[int, str]]:
    try:
        result = gpu_query.run_nvidia_smi(
            [_nvidia_smi_executable(), "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 5,
            env = child_env_without_native_path_secret(),
            **_windows_hidden_subprocess_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    uuids = {}
    for line in result.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            try:
                uuids[int(parts[0])] = parts[1]
            except ValueError:
                continue
    return uuids or None


# A driver that rejects the process query is not asked again on every poll.
_PROCESS_QUERY_BACKOFF_S = 60.0
_process_query_failed_at: Optional[float] = None


def get_process_vram_mib_by_uuid(pids: Collection[int]) -> Optional[dict[str, float]]:
    """MiB each GPU (by UUID) holds for ``pids``, CUDA context included. None when none of them
    is listed (a container's PID namespace hides them) or a size is unreadable (WDDM's [N/A])."""
    global _process_query_failed_at
    failed_at = _process_query_failed_at
    if failed_at is not None and time.monotonic() - failed_at < _PROCESS_QUERY_BACKOFF_S:
        return None
    try:
        result = gpu_query.run_nvidia_smi(
            [
                _nvidia_smi_executable(),
                "--query-compute-apps=gpu_uuid,pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 5,
            env = child_env_without_native_path_secret(),
            **_windows_hidden_subprocess_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        logger.debug("nvidia-smi process query failed: %s", e)
        _process_query_failed_at = time.monotonic()
        return None
    if result.returncode != 0:
        _process_query_failed_at = time.monotonic()
        return None
    _process_query_failed_at = None
    totals: dict[str, float] = {}
    for line in result.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[1])
        except ValueError:
            continue
        if pid not in pids:
            continue
        used = _parse_smi_value(parts[2])
        if used is None:
            _process_query_failed_at = time.monotonic()
            return None
        totals[parts[0]] = totals.get(parts[0], 0.0) + used
    return totals or None


def _unsloth_vram_mib_by_index(
    uuid_by_index: Optional[dict[int, str]],
) -> Optional[dict[int, float]]:
    from utils.process_tree import own_process_tree_pids

    by_uuid = get_process_vram_mib_by_uuid(own_process_tree_pids())
    if by_uuid is None:
        return None
    if uuid_by_index is None:
        uuid_by_index = _gpu_uuids_by_index()
    if not uuid_by_index or not set(by_uuid) <= set(uuid_by_index.values()):
        return None
    return {idx: by_uuid.get(uuid, 0.0) for idx, uuid in uuid_by_index.items()}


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
        # Use max link gen, not current: the current gen downshifts at idle.
        extended_fields = query_fields + ",memory.free,pcie.link.width.current,pcie.link.gen.max"
        for fields in (extended_fields, query_fields):
            result = gpu_query.run_nvidia_smi(
                [
                    _nvidia_smi_executable(),
                    f"--query-gpu={fields}",
                    "--format=csv,noheader,nounits",
                ],
                capture_output = True,
                text = True,
                encoding = "utf-8",
                errors = "replace",
                timeout = 5,
                env = child_env_without_native_path_secret(),
                **_windows_hidden_subprocess_kwargs(),
            )
            # Retry the base query unless the driver itself is down (9 not loaded, 12 no NVML, 15 GPU lost).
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
        if len(parts) < (8 if includes_uuid else 7):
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

    unsloth_mib = (
        _unsloth_vram_mib_by_index(
            {idx: parts[1] for idx, parts in gpu_rows} if includes_uuid else None
        )
        if gpu_query.process_vram_wanted()
        else None
    )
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
                **(
                    {"unsloth_used_gb": round(unsloth_mib.get(idx, 0.0) / 1024, 2)}
                    if unsloth_mib is not None
                    else {}
                ),
                **optional,
            )
        )

    # nvidia-smi emits physical row order, so a reordering mask would hand back devices whose position contradicts their own visible_ordinal.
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
    """The nvidia-smi to run, resolving the standard Windows locations off PATH. A driver install can leave nvidia-smi.exe in the NVSMI directory or the driver store without putting either on PATH, and a bare "nvidia-smi" then raises FileNotFoundError, leaving the physical inventory empty on exactly the host this inventory exists for: real GPUs, a PyTorch that cannot see them. Same two locations setup.ps1 falls back to. Returns the bare name when nothing better is found, so the caller's existing OSError handling still applies."""
    found = shutil.which("nvidia-smi")
    if found:
        return found
    if platform.system() != "Windows":
        # WSL: often off PATH (secure_path strips it), and no /proc/driver/nvidia fallback.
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


# "nvidia-smi is not on this machine" is a conclusive answer, not a failed probe: it is the normal state of every CPU-only, AMD and Intel host, and the installers read the same absence the same way. Distinct from None, which means a probe that WAS found could not answer (a hung driver, a permission fault, a non-zero exit).
NVIDIA_SMI_ABSENT = object()


# This thread's last inventory exit code: exit 6 is nvidia-smi's own "No devices were found".
_inventory_exit = threading.local()


def _query_gpu_inventory(caller: str) -> Any:
    """None when nvidia-smi could not answer at all, not the empty list of a working driver with no cards; never raises, and needs no DeviceType.CUDA precondition."""
    try:
        result = gpu_query.run_nvidia_smi(
            [
                _nvidia_smi_executable(),
                "--query-gpu=index,name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 10,
            env = child_env_without_native_path_secret(),
            **_windows_hidden_subprocess_kwargs(),
        )
    except FileNotFoundError as e:
        # No nvidia-smi at all, the NORMAL state of every CPU-only, AMD and Intel host. This is called on a 60 second refresh reached from the health and system polls, so warning here would log a line every minute on machines that are working correctly.
        logger.debug("nvidia-smi is not installed (%s): %s", caller, e)
        return NVIDIA_SMI_ABSENT
    except (OSError, subprocess.TimeoutExpired) as e:
        # Past this point an nvidia-smi WAS found, so a failure is a real fault on this host.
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
        # Rejoin in case the GPU name contains commas
        name = parts[1] if len(parts) == 3 else ", ".join(parts[1:-1])
        # RTX Spark's MCDM NPU: listed by nvidia-smi, not a CUDA GPU, no memory metrics.
        if name.casefold() == "nvidia npu":
            continue
        # A capacity this build of nvidia-smi will not report ("[N/A]", as _parse_smi_value already recognises) is a missing metric, not a missing card. Dropping the row hid the GPU from the whole inventory, and the Linux procfs fallback does not run either since it answers for a query that FAILED rather than one that came back short: the host lost its mismatch and its repair guidance over an unknown size.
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


# Native tensor-core support: FP8 from Ada / Hopper (sm_89), NVFP4 from Blackwell (sm_100, sm_120).
_CHECKPOINT_QUANT_MIN_CAPABILITY = (("fp8", (8, 9)), ("nvfp4", (10, 0)))


def _min_compute_capability() -> Optional[tuple[int, int]]:
    """Compute capability of the least capable NVIDIA card; None when unreadable or there is none."""
    try:
        result = gpu_query.run_nvidia_smi(
            [_nvidia_smi_executable(), "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 5,
            env = child_env_without_native_path_secret(),
            **_windows_hidden_subprocess_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    capabilities: list[tuple[int, int]] = []
    for line in result.stdout.strip().splitlines():
        cap = line.strip()
        # A device with no compute capability (an NPU nvidia-smi lists beside the GPU) runs no CUDA
        # kernels, so no load lands there; skip it rather than reading the whole host as unknown.
        if cap.strip("[]").upper() == "N/A":
            continue
        major, _, minor = cap.partition(".")
        if not (major.isdigit() and minor.isdigit()):
            return None
        capabilities.append((int(major), int(minor)))
    if not capabilities:
        return None
    return min(capabilities)


def get_checkpoint_quant_formats() -> list[str]:
    """Prequantized checkpoint formats every NVIDIA card runs natively (Hub Recommended filter).
    A load may land on any card, so the least capable one answers; an unreadable card counts as none."""
    floor = _min_compute_capability()
    if floor is None:
        return []
    return [fmt for fmt, needed in _CHECKPOINT_QUANT_MIN_CAPABILITY if floor >= needed]


# Core's int8 training layers take 16-bit weights; below 8.0 (no bfloat16) a full finetune upcasts them
# to float32, so nothing would convert.
_INT8_FULL_FINETUNING_MIN_CAPABILITY = (8, 0)


def int8_full_finetuning_hardware() -> bool:
    """Whether every NVIDIA card here can run float8_training = 'int8' (compute capability 8.0+)."""
    floor = _min_compute_capability()
    return floor is not None and floor >= _INT8_FULL_FINETUNING_MIN_CAPABILITY


def _fp8_rowwise_gemm_runs() -> bool:
    """Whether torch's row-wise fp8 ``_scaled_mm`` runs here. Torch-free: a verdict this process already
    probed wins (any card without it answers False); else the platform, since the Windows torch wheels ship
    no row-wise kernel ("Rowwise scaling is not currently supported on your device")."""
    import sys

    probed = sys.modules.get("core.inference.diffusion_fp8_unit_scale")
    verdicts = [v for v in getattr(probed, "_ROWWISE", {}).values() if isinstance(v, bool)]
    if verdicts:
        return all(verdicts)
    return sys.platform != "win32"


def _fp8_tensorwise_backend_available() -> bool:
    """Whether the installed core library runs FP8 checkpoints on the tensorwise ``_scaled_mm`` when the
    row-wise one is missing. Read from its source, so the polled route imports neither unsloth nor torch."""
    try:
        import importlib.util
        import re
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
    except Exception:  # noqa: BLE001 -- unknown counts as absent
        pass
    return False


def get_checkpoint_quant_dequant_only(formats: list[str]) -> list[str]:
    """Checkpoint kinds that load here but run dequantized to 16-bit. ``fp8_rowwise``: per-channel (row-wise
    scaled) FP8 checkpoints, when torch has no row-wise fp8 GEMM and the core library has no tensorwise
    fallback. Block-scaled FP8 checkpoints run their own Triton GEMM and are not covered. The checkpoints stay
    listed in ``formats``; this only says the FP8 speedup is not delivered for that kind."""
    if "fp8" not in formats:
        return []
    if _fp8_rowwise_gemm_runs() or _fp8_tensorwise_backend_available():
        return []
    return ["fp8_rowwise"]


def get_compute_capabilities() -> dict[int, tuple[int, int]]:
    """nvidia-smi row index -> (major, minor), no mask and no torch; {} when unreadable."""
    try:
        result = gpu_query.run_nvidia_smi(
            [_nvidia_smi_executable(), "--query-gpu=index,compute_cap", "--format=csv,noheader"],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 5,
            env = child_env_without_native_path_secret(),
            **_windows_hidden_subprocess_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return {}
    if result.returncode != 0:
        return {}
    capabilities: dict[int, tuple[int, int]] = {}
    for line in result.stdout.strip().splitlines():
        index, _, cap = (part.strip() for part in line.partition(","))
        major, _, minor = cap.partition(".")
        if not (index.isdigit() and major.isdigit() and minor.isdigit()):
            return {}
        capabilities[int(index)] = (int(major), int(minor))
    return capabilities


def get_card_identities() -> dict[int, tuple[str, ...]]:
    """nvidia-smi row index -> (name, total memory, compute cap, max SM clock), no mask and no torch.

    Equal rows pick the same precision and artifacts on either card. {} when unreadable.
    """
    try:
        result = gpu_query.run_nvidia_smi(
            [
                _nvidia_smi_executable(),
                "--query-gpu=index,name,memory.total,compute_cap,clocks.max.sm",
                "--format=csv,noheader",
            ],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 5,
            env = child_env_without_native_path_secret(),
            **_windows_hidden_subprocess_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return {}
    if result.returncode != 0:
        return {}
    identities: dict[int, tuple[str, ...]] = {}
    for line in result.stdout.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 5 or not parts[0].isdigit():
            return {}
        # nvidia-smi csv does not quote: a name holding commas spans several parts, so rejoin it.
        identities[int(parts[0])] = (", ".join(parts[1:-3]), *parts[-3:])
    return identities


def _normalize_bus_id(bus_id: str) -> Optional[tuple[int, str]]:
    """'00000000:3B:00.0' (nvidia-smi) and '0000:3b:00.0' (driver API) -> (domain, 'BUS:DEV.FN')."""
    domain, sep, rest = bus_id.strip().partition(":")
    if not sep:
        return None
    try:
        return int(domain, 16), rest.upper()
    except ValueError:
        return None


def get_cuda_ordinal_smi_rows() -> Optional[list[int]]:
    """nvidia-smi row index for each CUDA ordinal of this process's environment, matched by PCI bus id.

    Establishes the ordinal mapping under any CUDA_DEVICE_ORDER / numeric mask without opening a CUDA
    context here: the ordinals come from the driver query (get_cuda_device_info), the rows from nvidia-smi.
    None when either side is unreadable or the two do not join; [] when an integrated card is among them,
    whose nvidia-smi memory is a carve-out rather than its shared pool.
    """
    devices = get_cuda_device_info()
    if not devices or any(device is None for device in devices):
        return None
    try:
        smi = gpu_query.run_nvidia_smi(
            [_nvidia_smi_executable(), "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 5,
            env = child_env_without_native_path_secret(),
            **_windows_hidden_subprocess_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if smi.returncode != 0:
        return None
    row_by_bus: dict[tuple[int, str], int] = {}
    for line in smi.stdout.strip().splitlines():
        index, _, bus_id = (part.strip() for part in line.partition(","))
        key = _normalize_bus_id(bus_id)
        if not index.isdigit() or key is None:
            return None
        row_by_bus[key] = int(index)
    rows = []
    for bus_id, integrated, _total, _name in devices:
        key = _normalize_bus_id(bus_id)
        if key not in row_by_bus:
            return None
        if integrated:
            # The row is a carve-out or N/A; only torch reports the shared pool. Known, so cacheable.
            return []
        rows.append(row_by_bus[key])
    return rows


# Exit 2 (no NVIDIA driver) and no output (no device) are definite answers.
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
    print(*((free.value, total.value) if ok else ("ERR",)))
"""


def get_cuda_memory() -> Optional[list[Optional[tuple[int, int]]]]:
    """(free, total) bytes per ordinal from a driver-API child, so torch's ~600 MiB context per card stays out; None if unread. Uncached: free memory moves."""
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
    for line in child.stdout.strip().splitlines():
        parts = line.split()
        if parts == ["ERR"]:
            memory.append(None)
        elif len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            memory.append((int(parts[0]), int(parts[1])))
        else:
            return None
    return memory


def cuda_memory_by_ordinal(count: int) -> dict[int, tuple[int, int]]:
    """get_cuda_memory() for torch's ``count`` cards; {} when unread or for other cards. Ordinals missing here go to torch."""
    try:
        memory = get_cuda_memory()
    except Exception as e:  # noqa: BLE001 - torch can still answer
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


_CUDA_DEVICE_INFO_RETRY_S = 60.0
_CUDA_DEVICE_INFO_CACHE: dict[tuple, tuple[Optional[float], Any]] = {}


def get_cuda_device_info() -> Optional[list[Optional[tuple[str, bool, int, str]]]]:
    """(bus id or "", integrated, total bytes, name) per CUDA ordinal (None: no answer); [] no device, None unknown.
    A driver-API child, never get_device_properties: that initialises CUDA here, then device calls pin contexts."""
    # Per mask and inventory generation: hardware re-detection (gpu_query.invalidate_static) asks again.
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
    """get_cuda_device_info() with unanswered ordinals filled from get_device_properties: detection only widens."""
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
    devices: list[Optional[tuple[str, bool, int, str]]] = []
    for line in child.stdout.strip().splitlines():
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
    """nvidia-smi row index -> normalized PCI bus id; {} when nvidia-smi does not answer."""
    try:
        smi = gpu_query.run_nvidia_smi(
            [_nvidia_smi_executable(), "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 5,
            env = child_env_without_native_path_secret(),
            **_windows_hidden_subprocess_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return {}
    if smi.returncode != 0:
        return {}
    bus_ids: dict[int, tuple[int, str]] = {}
    for line in smi.stdout.strip().splitlines():
        index, _, bus_id = (part.strip() for part in line.partition(","))
        key = _normalize_bus_id(bus_id)
        if index.isdigit() and key is not None:
            bus_ids[int(index)] = key
    return bus_ids


_CUDA_CARD_SPEED_CACHE: dict[int, dict[tuple[int, str], tuple[float, float]]] = {}
_CUDA_CARD_SPEED_RETRY_S = 300.0
_cuda_card_speed_retry_at = 0.0


def get_cuda_card_speeds(*, timeout: float = 15) -> dict[int, tuple[float, float]]:
    """nvidia-smi index -> (memory GB/s, SM x GHz) for comparing; unanswered cards are left out, a hang retries later."""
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
    # "[N/A]", "[Not Supported]", "[Unknown Error]": no answer, never read as healthy.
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
        result = gpu_query.run_nvidia_smi(
            [
                _nvidia_smi_executable(),
                "--query-remapped-rows=" + ",".join(_REMAP_FIELDS),
                "--format=csv,noheader,nounits",
            ],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 5,
            env = child_env_without_native_path_secret(),
            **_windows_hidden_subprocess_kwargs(),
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
    """Display-only: ``index`` is nvidia-smi's row number, not an id a caller may pin."""
    rows = _query_gpu_inventory("get_physical_gpu_inventory")
    if (rows is NVIDIA_SMI_ABSENT or rows is None) and _linux_nvidia_procfs_gpu_count():
        # The kernel driver is loaded and enumerating cards; only the CLI is missing. _has_usable_nvidia_gpu() reads the same directory, so without this the installer can repair a CUDA wheel on a host the backend insists has no card. No name and no capacity: procfs gives neither, and an invented one would be worse than an honest blank.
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
        # An answer, and the caller must not read it as "some probe failed": an AMD-only host has no nvidia-smi by design.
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
    # parent_visible_ids None (UUID/MIG mask): cannot map nvidia-smi rows to visible devices.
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
            # No answer is unknown, not "no cards"; exit 6 ("No devices were found") is an answer.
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
