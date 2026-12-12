# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""hipBLASLt for the Windows ROCm training worker, where measured faster.

On gfx1151 Linux, unsloth_zoo switches training GEMMs to hipBLASLt when the model is prepared. Windows ROCm torch
ignores the runtime BLAS setter, so there only TORCH_BLAS_PREFER_HIPBLASLT=1 set before torch is imported switches
it, and it is process wide. Studio knows the run's config before it spawns the worker, so it sets the variable in
the worker's environment only for configs measured faster (gfx1151, Windows 11, torch 2.11.0+rocm7.14.0, rocBLAS
vs hipBLASLt step time on Qwen3 0.6B / 1.7B / 4B):
  LoRA (16-bit) and QLoRA (4-bit), 1.7B: 5-10% faster; 4B: 9-17% faster (seq 512 / 1024 / 2048).
  0.6B: LoRA +1 to +3% slower at seq 1024 / 2048 (faster at 512), QLoRA up to +6% slower.
  Full finetuning: 0.6B +8 to +15% slower, 1.7B +1 to +2% slower, 4B no change.
So the rule is LoRA/QLoRA on a dense text model of at least 1.7B parameters; anything else keeps rocBLAS.

A user-set TORCH_BLAS_PREFER_HIPBLASLT / TORCH_BLAS_PREFER_CUBLASLT always wins. UNSLOTH_ROCM_PREFER_ROCBLAS=1 keeps
rocBLAS (kill switch); =0 asks for hipBLASLt for every config. Linux, macOS, CUDA, CPU: nothing is set.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Callable, Mapping, Optional

from loggers import get_logger

logger = get_logger(__name__)

ENV = "TORCH_BLAS_PREFER_HIPBLASLT"
USER_PINS = ("TORCH_BLAS_PREFER_HIPBLASLT", "TORCH_BLAS_PREFER_CUBLASLT")
PREFER_ROCBLAS_ENV = "UNSLOTH_ROCM_PREFER_ROCBLAS"
# Measured archs only; widen with evidence.
MEASURED_ARCHES = frozenset({"gfx1151"})
MIN_HIP = (7, 13)
# Smallest measured-faster model (Qwen3-1.7B, 1.72B parameters); 0.6B was slower.
MIN_PARAMS = 1_700_000_000
TRAINING_TYPE = "LoRA/QLoRA"
# Measured on text-only dense runs; these run another GEMM mix.
_UNMEASURED_KINDS = ("is_embedding", "is_decision", "is_dataset_image", "is_dataset_audio")


def _prefer_rocblas_flag(environ: Mapping[str, str]) -> Optional[bool]:
    value = environ.get(PREFER_ROCBLAS_ENV)
    if value is None:
        return None
    value = value.strip().lower()
    if value in ("1", "on", "true", "yes"):
        return True
    if value in ("0", "off", "false", "no"):
        return False
    return None


def _hip_at_least(version: Any, minimum: tuple) -> bool:
    try:
        parts = str(version).split("+")[0].split(".")
        return (int(parts[0]), int(parts[1])) >= tuple(minimum)
    except Exception:
        return False


def _visible_rocm_arches(torch_module: Any) -> list[str]:
    """gfx names of every device this process sees, [] when torch is not a ROCm build or the read fails."""
    try:
        if not getattr(getattr(torch_module, "version", None), "hip", None):
            return []
        cuda = torch_module.cuda
        if not cuda.is_available():
            return []
        # Same spellings as hardware detection: gcnArchName alone is empty on AMD SDK / Radeon wheels.
        from utils.hardware.hardware import _props_gfx_arch

        count = max(int(cuda.device_count()), 1)
        return sorted({_props_gfx_arch(cuda.get_device_properties(i)) for i in range(count)})
    except Exception:
        return []


def _model_params(config: Mapping[str, Any], hf_token: Optional[str]) -> Optional[int]:
    """Total parameters of a dense model from its config.json (cached; never runs remote code), None if unknown
    or a mixture of experts."""
    try:
        from utils.hardware.hardware import (
            _load_config_for_gpu_estimate,
            _resolve_model_identifier_for_gpu_estimate,
        )
        from utils.hardware.vram_estimation import compute_total_params, extract_arch_config

        name = (
            config.get("model_snapshot_path")
            or config.get("model_local_path")
            or config["model_name"]
        )
        name = _resolve_model_identifier_for_gpu_estimate(name, hf_token = hf_token)
        hf_config = _load_config_for_gpu_estimate(name, hf_token = hf_token)
        arch = extract_arch_config(hf_config) if hf_config is not None else None
        if arch is None or arch.num_experts:
            return None
        return int(compute_total_params(arch))
    except Exception as exc:
        logger.debug("hipBLASLt rule: model size unknown: %s", exc)
        return None


def config_measured_faster(*, training_type: str, params: Optional[int]) -> bool:
    """True only inside the measured-faster region: LoRA/QLoRA (16-bit or 4-bit, every tested seq length), dense
    model >= MIN_PARAMS."""
    return training_type == TRAINING_TYPE and params is not None and params >= MIN_PARAMS


def worker_blas_env(
    config: Mapping[str, Any],
    hf_token: Optional[str] = None,
    *,
    platform: Optional[str] = None,
    environ: Optional[Mapping[str, str]] = None,
    torch_module: Any = None,
    params_fn: Optional[Callable[[Mapping[str, Any], Optional[str]], Optional[int]]] = None,
) -> dict[str, str]:
    """Env to add to the training worker: {TORCH_BLAS_PREFER_HIPBLASLT: "1"} or {}. Never raises."""
    try:
        platform = sys.platform if platform is None else platform
        if not platform.startswith("win"):
            return {}
        environ = os.environ if environ is None else environ
        if any(k in environ for k in USER_PINS):
            return {}
        flag = _prefer_rocblas_flag(environ)
        if flag is True:
            return {}
        # The parent imported torch for hardware detection; never import it here just to decide.
        torch_module = sys.modules.get("torch") if torch_module is None else torch_module
        if torch_module is None:
            return {}
        arches = _visible_rocm_arches(torch_module)
        if not arches:
            return {}
        if flag is False:
            # Asked for hipBLASLt; on Windows only the pre-import env can honour it.
            return {ENV: "1"}
        if any(a not in MEASURED_ARCHES for a in arches):
            return {}
        if not _hip_at_least(getattr(torch_module.version, "hip", None), MIN_HIP):
            return {}
        if config.get("batch_members") or any(config.get(k) for k in _UNMEASURED_KINDS):
            # Multi-adapter batches, embedding / decision / vision / audio runs: not measured.
            return {}
        params = (params_fn or _model_params)(config, hf_token)
        if not config_measured_faster(
            training_type = str(config.get("training_type") or ""),
            params = params,
        ):
            return {}
        logger.info(
            "Windows ROCm %s: training worker uses hipBLASLt (%s=1; set %s=1 to keep rocBLAS)",
            arches[0],
            ENV,
            PREFER_ROCBLAS_ENV,
        )
        return {ENV: "1"}
    except Exception as exc:
        logger.debug("hipBLASLt rule skipped: %s", exc)
        return {}
