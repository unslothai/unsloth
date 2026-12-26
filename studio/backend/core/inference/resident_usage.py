# SPDX-License-Identifier: AGPL-3.0-only

"""Best-effort, per-process resource data for the owner inventory."""

import math
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import psutil

_MIB = 1024**2
_WEIGHT_SUFFIXES = {".bin", ".safetensors", ".gguf", ".pt", ".pth", ".onnx", ".q4nx"}
_sample_lock = threading.Lock()
_cpu_samples = {}


def _portion(used, capacity):
    return {
        "bytes": used,
        "percent": 100 * used / capacity if capacity and used is not None else None,
    }


def _process_samples(pid):
    if not pid:
        return {}
    try:
        root = psutil.Process(pid)
        processes = [root, *root.children(recursive = True)]
    except psutil.Error:
        return {}

    readings = {}
    for process in processes:
        try:
            with process.oneshot():
                identity = (process.pid, process.create_time())
                cpu = process.cpu_times()
                rss = process.memory_info().rss
            if sys.platform == "darwin":
                from core.inference.llama_cpp import LlamaCppBackend
                usage = LlamaCppBackend._darwin_rusage(process.pid)
                if usage is not None:
                    rss = usage[1]
            readings[identity] = (cpu.user + cpu.system, rss)
        except psutil.Error:
            continue
    return readings


def _cpu_percent(resident_id, readings, now, cores):
    """Delta across polls normalized to all host logical CPUs. New processes need a second sample."""
    with _sample_lock:
        for key, (stamp, _) in list(_cpu_samples.items()):
            if now - stamp > 30:
                _cpu_samples.pop(key, None)
        previous = _cpu_samples.get(resident_id)
        if previous is not None and now <= previous[0]:
            return None
        _cpu_samples[resident_id] = (now, readings)
    if previous is None or not cores:
        return None
    stamp, before = previous
    common = before.keys() & readings.keys()
    if not common:
        return None
    cpu_seconds = sum(max(0, readings[key][0] - before[key][0]) for key in common)
    return min(100.0, 100 * cpu_seconds / ((now - stamp) * cores))


def _pmon_rows(output):
    """Parse named columns because drivers add video engine fields between SM and framebuffer."""
    columns = None
    for line in output.splitlines():
        parts = line.split()
        if line.lstrip().startswith("#"):
            header = parts[1:]
            if {"gpu", "pid", "sm", "fb"}.issubset(header):
                columns = tuple(header.index(key) for key in ("gpu", "pid", "sm", "fb"))
            continue
        if columns is None or len(parts) <= max(columns):
            continue
        gpu, pid, sm, memory = (parts[index] for index in columns)
        if gpu.isdigit() and pid.isdigit():
            yield (
                int(gpu),
                int(pid),
                int(sm) if sm.isdigit() else None,
                (int(memory) if memory.isdigit() else None),
            )


def _nvidia_process_usage():
    from utils.hardware import gpu_query
    from utils.hardware.nvidia import _nvidia_smi_executable
    from utils.subprocess_compat import windows_hidden_subprocess_kwargs

    try:
        result = gpu_query.run_nvidia_smi(
            [_nvidia_smi_executable(), "pmon", "-s", "um", "-c", "1"],
            kind = gpu_query.DISPLAY,
            timeout = 2,
            capture_output = True,
            text = True,
            **windows_hidden_subprocess_kwargs(),
        )
        return list(_pmon_rows(result.stdout)) if result.returncode == 0 else []
    except (OSError, subprocess.SubprocessError):
        return []


def _sum_by_gpu(rows, pids):
    memory, compute = defaultdict(int), defaultdict(int)
    for gpu, pid, sm, mib in rows:
        if pid not in pids:
            continue
        if sm is not None:
            compute[gpu] += sm
        if mib is not None:
            memory[gpu] += mib * _MIB
    return memory, {gpu: min(100, percent) for gpu, percent in compute.items()}


def _weight_paths(path):
    if path.is_dir():
        for index, candidate in enumerate(path.rglob("*")):
            if index >= 4096:
                raise OSError("Model directory exceeds the inventory scan limit")
            if candidate.suffix.lower() in _WEIGHT_SUFFIXES:
                yield candidate
    else:
        from core.inference.llama_cpp import _SHARD_FULL_RE
        match = _SHARD_FULL_RE.fullmatch(path.name)
        if match is None:
            yield path
        else:
            prefix, _, count = match.groups()
            for sibling in path.parent.glob(f"{prefix}-*-of-{count}.gguf"):
                shard = _SHARD_FULL_RE.fullmatch(sibling.name)
                if shard and shard[1] == prefix and 1 <= int(shard[2]) <= int(count):
                    yield sibling


@lru_cache(maxsize = 128)
def _disk_footprint(paths, _minute):
    """Logical weight sizes, deduplicated within this model. Volumes can be shared across rows."""
    volumes, sizes, seen = {}, defaultdict(int), set()
    try:
        for name in paths:
            for path in _weight_paths(Path(name)):
                resolved = path.resolve(strict = True)
                info = resolved.stat()
                identity = (info.st_dev, info.st_ino)
                if identity in seen or not resolved.is_file():
                    continue
                seen.add(identity)
                sizes[info.st_dev] += info.st_size
                volumes.setdefault(info.st_dev, resolved)
        capacity = sum(shutil.disk_usage(path).total for path in volumes.values())
    except (OSError, RuntimeError):
        return _portion(None, None)
    return _portion(sum(sizes.values()) if seen else None, capacity)


def _local_weights(reference):
    if not isinstance(reference, str) or not reference:
        return ()
    if os.path.isabs(reference):
        return (reference,)
    from utils.utils import hf_cache_snapshot_dir_for_repo

    snapshot = hf_cache_snapshot_dir_for_repo(reference)
    return (str(snapshot),) if snapshot else ()


def _gguf_weights(llama):
    intent = getattr(llama, "last_load_intent", None)
    return tuple(
        dict.fromkeys(
            path
            for path in (
                getattr(llama, "gguf_path", None),
                getattr(intent, "mmproj_path", None),
                getattr(llama, "mtp_draft_path", None),
                getattr(llama, "_gguf_lora_path", None),
            )
            if path and os.path.isabs(path)
        )
    )


class ResidentUsage:
    def __init__(self):
        from utils.hardware import get_visible_gpu_utilization, is_apple_silicon
        from utils.host_memory import cgroup_memory_budgets

        self.ram = min(
            [psutil.virtual_memory().total, *(limit for _, limit in cgroup_memory_budgets())]
        )
        self.cores = psutil.cpu_count()
        try:
            self.gpu = get_visible_gpu_utilization(no_context = True)
        except Exception:  # noqa: BLE001 - keep the CPU, RAM and disk readouts
            self.gpu = {}
        devices = self.gpu.get("devices") or []
        self.unified = is_apple_silicon() or bool(
            devices
            and all(
                device.get("unified_memory") or device.get("shared_memory") for device in devices
            )
        )
        self.nvidia = self.gpu.get("backend") == "cuda" and self.gpu.get("index_kind") == "physical"
        self.pmon = _nvidia_process_usage() if self.nvidia else []

    def read(
        self,
        resident_id,
        identifier,
        *,
        llama = None,
        backend = None,
        npu = None,
    ):
        if llama is not None:
            pid = getattr(getattr(llama, "_process", None), "pid", None)
            weights = _gguf_weights(llama)
        elif backend is not None:
            managed = getattr(backend, "_managed_engine", None)
            process = getattr(managed, "process", None) or getattr(backend, "_proc", None)
            pid = getattr(process, "pid", None)
            weights = _local_weights(identifier)
        else:
            engine, model = npu
            pid = getattr(getattr(engine, "_server", None), "pid", None)
            weights = _local_weights((model.local or {}).get("folder") or model.hf_repo)

        now = time.monotonic()
        samples = _process_samples(pid)
        live_vram, sm = _sum_by_gpu(self.pmon, {pid, *(p for p, _ in samples)})
        amounts = live_vram
        index_kind = self.gpu.get("index_kind")
        devices = self.gpu.get("devices") or []
        if llama is not None and not self.unified and not amounts:
            gpu_buffers = getattr(llama, "gpu_footprint_gb", lambda: None)()
            if gpu_buffers:
                amounts = {gpu: round(gib * 1024**3) for gpu, gib in gpu_buffers.items()}
                if index_kind != "physical":
                    devices = []
            else:
                vulkan = getattr(llama, "vulkan_gpu_footprint_gb", lambda: None)()
                if vulkan:
                    amounts = {gpu: round(gib * 1024**3) for gpu, gib in vulkan.items()}
                    # CUDA/ROCm ordinals cannot be used to look up a Vulkan device.
                    devices = []
                    main = sys.modules.get("main")
                    cached = getattr(main, "_system_gpu_cache", None)
                    if cached and cached[1][1].get("backend") == "vulkan":
                        devices = cached[1][1].get("devices") or []
        capacities = {}
        for device in devices:
            gib = device.get("vram_total_gb") or device.get("memory_total_gb")
            if isinstance(gib, (int, float)) and math.isfinite(gib) and gib > 0:
                capacities[device.get("index")] = gib * 1024**3
        capacity = (
            sum(capacities[gpu] for gpu in amounts)
            if amounts and amounts.keys() <= capacities.keys()
            else None
        )
        vram = sum(amounts.values()) if amounts else None
        if (
            llama is not None
            and getattr(llama, "_gpu_offload_active", None) is False
            and vram is None
        ):
            vram = 0
            capacity = sum(capacities.values())
        return {
            "vram": _portion(vram, capacity),
            "unified_memory": self.unified,
            "dram": _portion(
                sum(rss for _, rss in samples.values()) if samples else None, self.ram
            ),
            "disk": _disk_footprint(weights, int(now // 60)) if weights else _portion(None, None),
            "cpu_percent": _cpu_percent(resident_id, samples, now, self.cores),
            "gpu_compute": [
                {"gpu": gpu, "percent": percent} for gpu, percent in sorted(sm.items())
            ],
        }
