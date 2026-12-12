# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows ROCm training worker env: hipBLASLt for measured-faster configs, or when explicitly requested.

Windows ROCm torch ignores the runtime BLAS setter, so only TORCH_BLAS_PREFER_HIPBLASLT set before torch loads works.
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
MEASURED_ARCHES = frozenset({"gfx1151"})
MIN_HIP = (7, 13)
# Smallest measured-faster model (Qwen3-1.7B, 1.72B parameters); 0.6B was slower.
MIN_PARAMS = 1_700_000_000
TRAINING_TYPE = "LoRA/QLoRA"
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
