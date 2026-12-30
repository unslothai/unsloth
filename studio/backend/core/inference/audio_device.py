# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Choices match RAG_EMBED_DEVICE (core/rag/config.py)."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any, Optional

from loggers import get_logger

logger = get_logger(__name__)

__all__ = [
    "AUDIO_DEVICE_CHOICES",
    "audio_device_default",
    "audio_device_env_locked",
    "audio_device_forces_cpu",
    "mask_accelerators_for_cpu_audio",
    "normalize_audio_device",
    "stt_auto_required_vram_mib",
    "stt_auto_uses_cpu",
    "stt_device_default",
    "stt_device_forces_cpu",
    "stt_device_preference",
    "stt_model_weight_bytes",
    "stt_target_gpu_free_mib",
]

# Weights plus runtime activation/conformer/KV buffers and a WDDM/driver cushion.
_STT_AUTO_VRAM_WEIGHT_MULTIPLIER = 1.5
_STT_AUTO_VRAM_OVERHEAD_MIB = 1024
_GPU_VISIBILITY_MASK_VARS = (
    "CUDA_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
)
_NON_WEIGHT_SUFFIXES = frozenset(
    {
        ".json",
        ".txt",
        ".md",
        ".wav",
        ".mp3",
        ".flac",
        ".ogg",
        ".py",
        ".yaml",
        ".yml",
        ".model",
        ".tiktoken",
        ".vocab",
        ".merges",
        ".spm",
    }
)

AUDIO_DEVICE_CHOICES = ("auto", "cpu", "gpu")

_CPU_ALIASES = frozenset({"cpu", "ram", "cpu_ram", "system", "system_ram"})
_GPU_ALIASES = frozenset(
    {"gpu", "cuda", "rocm", "hip", "xpu", "mps", "metal", "accelerator", "accel"}
)


def normalize_audio_device(value: Optional[str]) -> str:
    text = str(value or "").strip().lower()
    if not text:
        return "auto"
    if text in _CPU_ALIASES:
        return "cpu"
    if text in _GPU_ALIASES:
        return "gpu"
    if text == "auto":
        return "auto"
    return "auto"


def audio_device_default() -> str:
    """Does not reach GGUF TTS: headless callers send gpu_memory_mode, gpu_layers"""
    return normalize_audio_device(os.environ.get("UNSLOTH_AUDIO_DEVICE"))


def audio_device_env_locked() -> bool:
    return bool(str(os.environ.get("UNSLOTH_AUDIO_DEVICE") or "").strip())


def stt_device_default() -> str:
    if audio_device_env_locked():
        return audio_device_default()
    try:
        from utils.stt_device_settings import get_stored_stt_device
        return get_stored_stt_device()
    except Exception:  # noqa: BLE001 - store unavailable: detect as before
        return "auto"


def stt_device_preference(value: Optional[str]) -> str:
    if value is None:
        return stt_device_default()
    return normalize_audio_device(value)


def stt_device_forces_cpu(value: Optional[str]) -> bool:
    return stt_device_preference(value) == "cpu"


def stt_model_weight_bytes(*paths: Any, fallback_bytes: int = 0) -> int:
    total = 0
    for raw in paths:
        if not raw:
            continue
        try:
            p = Path(raw)
            if p.is_file():
                total += p.stat().st_size
            elif p.is_dir():
                for f in p.rglob("*"):
                    try:
                        if f.is_file() and f.suffix.lower() not in _NON_WEIGHT_SUFFIXES:
                            total += f.stat().st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total if total > 0 else max(0, int(fallback_bytes or 0))


def stt_auto_required_vram_mib(weight_bytes: int) -> int:
    if weight_bytes <= 0:
        return 0
    return (
        math.ceil((weight_bytes * _STT_AUTO_VRAM_WEIGHT_MULTIPLIER) / (1024 * 1024))
        + _STT_AUTO_VRAM_OVERHEAD_MIB
    )


def _has_gpu_visibility_mask() -> bool:
    return any(bool((os.environ.get(var) or "").strip()) for var in _GPU_VISIBILITY_MASK_VARS)


def _probe_vulkan_free_mib(
    *,
    binary: Optional[str],
    target_vk_idx: Optional[int],
) -> tuple[bool, Optional[int]]:
    from core.inference.llama_cpp import LlamaCppBackend

    rows = LlamaCppBackend._run_vulkan_probe(binary) or []
    if not rows:
        return False, None
    want = target_vk_idx if target_vk_idx is not None else 0
    row = next((r for r in rows if r.get("index") == want), None)
    if row is None and target_vk_idx is None and len(rows) == 1:
        row = rows[0]
    if row is None or row.get("is_igpu") or not row.get("total_mib"):
        return True, None
    return True, max(0, int(row["free_mib"]))


def _cuda_integrated_info() -> Optional[list[Any]]:
    try:
        from utils.hardware import nvidia

        return nvidia.cuda_device_info_or_torch(sys.modules.get("torch"))
    except Exception as exc:  # noqa: BLE001 - fail open on unreadable CUDA device info
        logger.debug("STT auto VRAM probe: CUDA integrated check failed: %s", exc)
        return None


def _probe_windows_rocm_free_mib() -> tuple[bool, Optional[int]]:
    """Read Windows ROCm discrete GPU free VRAM via PDH without creating a HIP context."""
    from utils.hardware import gpu_query
    from utils.hardware import hardware as hw_mod

    mod, _ = hw_mod._torch_get_device_module()
    if mod is None:
        return False, None
    parent_visible_spec = hw_mod._get_parent_visible_gpu_spec()
    win_numeric_ids = parent_visible_spec.get("numeric_ids")
    if win_numeric_ids:
        win_ids = list(win_numeric_ids)
    else:
        count = hw_mod._torch_get_physical_gpu_count() or 0
        win_ids = list(range(count))
    if not win_ids:
        return False, None
    # Check unified/APU status BEFORE _rocm_windows_per_device_vram so it never calls
    # mod.mem_get_info() (which permanently pins a ~612 MiB HIP context).
    for ordinal in range(len(win_ids)):
        try:
            props = mod.get_device_properties(ordinal)
        except Exception:  # noqa: BLE001 - unreadable properties fall through to counter read
            continue
        if hw_mod._rocm_props_are_positively_unified(props):
            return True, None
    with gpu_query.fresh_reads():
        win_devices, _ = hw_mod._rocm_windows_per_device_vram(win_ids)
    if not win_devices:
        return False, None
    target = next((d for d in win_devices if d.get("visible_ordinal") == 0), win_devices[0])
    total_gb = target.get("total_gb")
    used_gb = target.get("used_gb")
    if not total_gb or used_gb is None:
        return False, None
    return True, max(0, int(max(0.0, float(total_gb) - float(used_gb)) * 1024))


def _is_unified_hardware_target(hardware: Any, dev_type: Any, target: dict[str, Any]) -> bool:
    if (
        target.get("unified_memory")
        or target.get("shared_memory")
        or target.get("vram_dedicated_gb") is not None
    ):
        return True
    ordinal = int(target.get("visible_ordinal") or 0)
    if hardware.IS_ROCM:
        if sys.platform == "win32" or "torch" in sys.modules:
            try:
                from utils.hardware import hardware as hw_mod

                mod, _ = hw_mod._torch_get_device_module()
                if mod is not None and hw_mod._rocm_props_are_positively_unified(
                    mod.get_device_properties(ordinal)
                ):
                    return True
            except Exception as exc:  # noqa: BLE001 - fail open on unreadable ROCm properties
                logger.debug("STT auto VRAM probe: ROCm unified check failed: %s", exc)
        return False
    if dev_type == hardware.DeviceType.CUDA:
        info = _cuda_integrated_info()
        if info and any(d is not None and bool(d[1]) for d in info):
            if len(info) == 1:
                return True
            if (os.environ.get("CUDA_DEVICE_ORDER") or "").strip().upper() != "PCI_BUS_ID":
                return True
            if 0 <= ordinal < len(info) and info[ordinal] is not None and bool(info[ordinal][1]):
                return True
    return False


def stt_target_gpu_free_mib(
    *,
    backend: Optional[str] = None,
    binary: Optional[str] = None,
    vulkan_device_index: Optional[int] = None,
) -> Optional[int]:
    normalized_backend = str(backend or "").strip().lower()
    if sys.platform == "darwin" or normalized_backend in ("cpu", "metal"):
        return None
    if normalized_backend == "vulkan":
        try:
            answered, free_mib = _probe_vulkan_free_mib(
                binary = binary, target_vk_idx = vulkan_device_index
            )
        except Exception as exc:  # noqa: BLE001 - fail open on Vulkan probe errors
            logger.debug("STT auto VRAM probe: Vulkan probe failed: %s", exc)
            answered, free_mib = False, None
        if answered:
            return free_mib
        if (
            vulkan_device_index is not None
            or (os.environ.get("GGML_VK_VISIBLE_DEVICES") or "").strip()
            or _has_gpu_visibility_mask()
        ):
            return None
    try:
        from utils import hardware
        from utils.hardware import gpu_query

        dev_type = hardware.get_device()
        if dev_type == hardware.DeviceType.MLX:
            return None
        if dev_type in (hardware.DeviceType.CUDA, hardware.DeviceType.XPU):
            if hardware.IS_ROCM and sys.platform == "win32":
                handled, free_mib = _probe_windows_rocm_free_mib()
                if handled:
                    return free_mib
            else:
                # Always pass no_context=True so hardware probing never leaks a CUDA/HIP context.
                with gpu_query.fresh_reads():
                    util = hardware.get_visible_gpu_utilization(no_context = True) or {}
                devices = list(util.get("devices") or ())
                if devices:
                    target = next(
                        (d for d in devices if d.get("visible_ordinal") == 0),
                        devices[0],
                    )
                    if not target.get("vram_total_gb") or _is_unified_hardware_target(
                        hardware, dev_type, target
                    ):
                        return None
                    free_gb = hardware.device_free_vram_gb(target)
                    if free_gb is not None:
                        return max(0, int(float(free_gb) * 1024))
    except Exception as exc:  # noqa: BLE001 - fail open on GPU probe errors
        logger.debug("STT auto VRAM probe: utils.hardware probe failed: %s", exc)
    try:
        from core.inference import llama_cpp
        from core.inference.llama_cpp import LlamaCppBackend

        if normalized_backend == "vulkan" or LlamaCppBackend._is_vulkan_backend(binary):
            return None
        with llama_cpp._without_torch_gpu_probe():
            gpus = LlamaCppBackend._get_gpu_memory(binary) or []
        info = _cuda_integrated_info()
        if info and any(d is not None and bool(d[1]) for d in info):
            if len(info) == 1 and len(gpus) == 1:
                return None
            order = (os.environ.get("CUDA_DEVICE_ORDER") or "").strip().upper()
            if order != "PCI_BUS_ID":
                return None
            if _has_gpu_visibility_mask():
                phys_ids = LlamaCppBackend._resolve_visible_physical_ids()
                if phys_ids is None:
                    return None
            else:
                phys_ids = list(range(len(info)))
            integrated_phys = {
                phys_ids[i]
                for i, d in enumerate(info)
                if i < len(phys_ids) and d is not None and bool(d[1])
            }
            gpus = [g for g in gpus if g[0] not in integrated_phys]
        discrete = next((g for g in gpus if g[2] > 0), None)
        if discrete is not None:
            return max(0, int(discrete[1]))
    except Exception as exc:  # noqa: BLE001 - fail open on fallback GPU probe errors
        logger.debug("STT auto VRAM probe: llama_cpp fallback probe failed: %s", exc)
    return None


def stt_auto_uses_cpu(
    weight_bytes: int,
    *,
    backend: Optional[str] = None,
    binary: Optional[str] = None,
    vulkan_device_index: Optional[int] = None,
    model_label: str = "",
) -> bool:
    required_mib = stt_auto_required_vram_mib(weight_bytes)
    if required_mib <= 0:
        return False
    free_mib = stt_target_gpu_free_mib(
        backend = backend,
        binary = binary,
        vulkan_device_index = vulkan_device_index,
    )
    if free_mib is None:
        return False
    if free_mib < required_mib:
        label = f" ({model_label})" if model_label else ""
        logger.info(
            "STT%s: %.2f GiB free VRAM is below the ~%.2f GiB needed; loading on CPU in Auto mode "
            "to avoid slowing down resident GPU models.",
            label,
            free_mib / 1024.0,
            required_mib / 1024.0,
        )
        return True
    return False


def audio_device_forces_cpu(value: Optional[str]) -> bool:
    if value is None:
        return audio_device_default() == "cpu"
    return normalize_audio_device(value) == "cpu"


def audio_load_runs_on_cpu(
    audio_type: Optional[str],
    value: Optional[str],
    model: Any = None,
) -> bool:
    if audio_device_forces_cpu(value) or getattr(model, "cpu_only", False):
        return True
    from core.inference.audio_cpp_models import AUDIO_CPP_AUDIO_TYPES

    if audio_type not in AUDIO_CPP_AUDIO_TYPES:
        return False
    from core.inference.audio_cpp_server import runtime_runs_on_cpu

    return runtime_runs_on_cpu()


def mask_accelerators_for_cpu_audio(env: dict) -> None:
    """Before torch import; keep ROCR mask: clearing it exposes more agents."""
    from utils.hidden_cuda import hidden_cuda

    env["CUDA_VISIBLE_DEVICES"] = hidden_cuda()
    env["HIP_VISIBLE_DEVICES"] = "-1"
