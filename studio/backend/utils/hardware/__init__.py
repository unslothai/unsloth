# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Hardware detection and GPU utilities."""

from typing import Optional

from . import hardware as _hardware
from .hardware import (
    LIVE_GPU_TELEMETRY_KEYS,
    DeviceType,
    DEVICE,
    CHAT_ONLY,
    detect_hardware,
    get_device,
    is_apple_silicon,
    clear_gpu_cache,
    get_gpu_memory_info,
    log_gpu_memory,
    get_gpu_summary,
    get_package_versions,
    get_gpu_utilization,
    cpu_frequency_mhz,
    npu_load_percent,
    get_visible_gpu_utilization,
    rocm_windows_apu_card_bytes,
    rocm_windows_apu_free_bytes,
    rocm_windows_apu_own_free_bytes,
    rocm_windows_apu_own_memory,
    rocm_windows_free_is_untrusted,
    trusted_mem_get_info,
    get_backend_visible_gpu_info,
    get_vulkan_inference_gpu_info,
    get_apple_metal_inference_gpu_info,
    get_cross_vendor_inference_gpu_info,
    get_mixed_vulkan_inference_gpu_info,
    mark_displayed_vulkan_devices,
    get_physical_gpu_count,
    get_visible_gpu_count,
    get_parent_visible_gpu_ids,
    gpu_ids_with_torch_kernels,
    resolve_requested_gpu_ids,
    estimate_fp16_model_size_bytes,
    estimate_required_model_memory_gb,
    auto_select_gpu_ids,
    prepare_gpu_selection,
    safe_num_proc,
    safe_thread_num_proc,
    dataset_map_num_proc,
    light_map_num_proc,
    get_device_map,
    get_offloaded_device_map_entries,
    raise_if_offloaded,
    apply_gpu_ids,
)

from .vram_estimation import (
    ModelArchConfig,
    TrainingVramConfig,
    VramBreakdown,
    extract_arch_config,
    estimate_training_vram,
)


def ensure_hardware_detected(epoch: Optional[int] = None) -> DeviceType:
    """Pass the epoch through: dropping it raises in the warm's _run_stage and leaves detection undone."""
    return _hardware.ensure_hardware_detected(epoch)


def start_background_detection() -> None:
    """Put detection on a daemon thread if nothing is running it yet."""
    _hardware.start_background_detection()


def export_capability() -> dict:
    """Return live export capability from the hardware module."""
    return _hardware.export_capability()


def video_capability() -> dict:
    """Return live video-generation capability from the hardware module."""
    return _hardware.video_capability()


def amd_driver_warning_report() -> dict:
    """Return the AMD driver idle-eviction notice, if the startup check flagged one."""
    return _hardware.amd_driver_warning_report()


def get_torch_device_str() -> str:
    """Return the torch device string ("cuda", "xpu", "cpu") for the detected hardware."""
    return _hardware.get_torch_device_str()


__all__ = [
    "LIVE_GPU_TELEMETRY_KEYS",
    "DeviceType",
    "DEVICE",
    "CHAT_ONLY",
    "IS_ROCM",
    "detect_hardware",
    "ensure_hardware_detected",
    "start_background_detection",
    "get_device",
    "export_capability",
    "video_capability",
    "amd_driver_warning_report",
    "is_apple_silicon",
    "clear_gpu_cache",
    "get_gpu_memory_info",
    "log_gpu_memory",
    "get_gpu_summary",
    "get_package_versions",
    "get_gpu_utilization",
    "cpu_frequency_mhz",
    "npu_load_percent",
    "get_visible_gpu_utilization",
    "rocm_windows_apu_card_bytes",
    "rocm_windows_apu_free_bytes",
    "rocm_windows_apu_own_free_bytes",
    "rocm_windows_apu_own_memory",
    "rocm_windows_free_is_untrusted",
    "trusted_mem_get_info",
    "get_backend_visible_gpu_info",
    "get_vulkan_inference_gpu_info",
    "get_apple_metal_inference_gpu_info",
    "get_cross_vendor_inference_gpu_info",
    "get_mixed_vulkan_inference_gpu_info",
    "mark_displayed_vulkan_devices",
    "get_physical_gpu_count",
    "get_visible_gpu_count",
    "get_parent_visible_gpu_ids",
    "gpu_ids_with_torch_kernels",
    "resolve_requested_gpu_ids",
    "estimate_fp16_model_size_bytes",
    "estimate_required_model_memory_gb",
    "auto_select_gpu_ids",
    "prepare_gpu_selection",
    "get_torch_device_str",
    "safe_num_proc",
    "safe_thread_num_proc",
    "dataset_map_num_proc",
    "light_map_num_proc",
    "get_device_map",
    "get_offloaded_device_map_entries",
    "raise_if_offloaded",
    "apply_gpu_ids",
    "ModelArchConfig",
    "TrainingVramConfig",
    "VramBreakdown",
    "extract_arch_config",
    "estimate_training_vram",
]


def __getattr__(name: str):
    """Resolve IS_ROCM lazily so callers see the live value detect_hardware()
    sets in hardware.py."""
    if name == "IS_ROCM":
        return getattr(_hardware, "IS_ROCM")
    raise AttributeError(name)
