# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Decision layer for the diffusion load: dense int8/fp8 footprints; no torch import."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Callable, Optional

from .diffusion_fp16_variant import is_fp16_twin, shadowed_twins

_MIB_PER_GB = 1000.0**3 / (1024.0 * 1024.0)  # Component sizes below are in decimal GB.

_QUANT_STEADY_FACTOR: dict[str, float] = {
    "int8": 0.55,
    "fp8": 0.55,
    "mxfp8": 0.58,
    "nvfp4": 0.33,
}

# Measured residency over bf16 plus slack; 0.33 would keep a non-fitting model resident.
_POLICY_STEADY_FACTOR: dict[str, float] = {
    "zimg_rg76_v1": 0.50,
    "flux_r420_v1": 0.45,
    "qwen21_r020_v1": 0.50,
    "qwen2512_m120_attn8_v1": 0.42,
    "qwen_p02_v1": 0.47,
}


def policy_steady_factor(family: Any, base_repo: Optional[str] = None) -> Optional[float]:
    from .diffusion_nvfp4_flag import nvfp4_diffusion_enabled

    if not nvfp4_diffusion_enabled():
        return None
    try:
        from .diffusion_nvfp4_policy import resolve_policy
        policy = resolve_policy(getattr(family, "name", family), base_repo)
    except Exception:  # noqa: BLE001 -- an unresolvable policy just means the plain factor
        return None
    return None if policy is None else _POLICY_STEADY_FACTOR.get(policy.policy_id)


# bf16-resident decimal GB (transformer, text encoders, VAE), not download size.
_FAMILY_BF16_GB: dict[str, tuple[float, float, float]] = {
    "flux.1": (23.8, 9.8, 0.2),
    "flux.1-kontext": (23.8, 9.8, 0.2),
    "flux.2-klein": (7.8, 8.0, 0.2),
    "flux.3-klein": (11.1, 8.9, 0.2),
    # MiniMax-H3 plans its own placement; this row only sizes the hosted pre-quantized DiT.
    "minimax-h3-image": (66.2, 66.7, 2.3),
    "flux.3-klein-base": (11.1, 8.9, 0.2),
    "flux.2-dev": (64.5, 48.0, 0.4),
    "qwen-image": (40.9, 16.6, 0.3),
    "qwen-image-edit": (40.9, 16.6, 0.3),
    "qwen-image-layered": (40.9, 16.6, 0.3),
    "qwen-image-2.1": (14.2, 17.5, 1.4),
    "z-image": (12.3, 8.0, 0.2),
    "krea-2": (26.3, 8.9, 0.5),
    "moss-image": (10.2, 15.9, 0.3),
    # Ships fp32; bf16-resident is half.
    "lumina-2": (5.2, 5.2, 0.2),
    "hunyuanimage-2.1": (32.5, 16.3, 0.8),
    # Includes four text encoders.
    "hidream-i1": (34.2, 28.8, 0.2),
    # Two DiTs resident; stored float8, so bf16 doubles the size.
    "ideogram-4": (37.2, 16.3, 0.2),
    "ideogram-4.6": (18.6, 16.3, 0.2),
}

# Hub download bytes over bf16-resident bytes; absent means bf16.
_FAMILY_HUB_DOWNLOAD_FACTOR: dict[str, float] = {
    "z-image": 2.0,
    "lumina-2": 2.0,
    "ideogram-4": 0.5,
}

# Z-Image base ships bf16, unlike the fp32 Turbo.
_BASE_REPO_HUB_DOWNLOAD_FACTOR: dict[str, float] = {
    "tongyi-mai/z-image": 1.0,
}


DENOISER_SUBFOLDERS = ("transformer/", "unconditional_transformer/")

# Download bytes per resident byte; unknown bases stay 1:1.
_BASE_RESIDENT_FACTORS: dict = {
    "tongyi-mai/z-image-turbo": (2.0, 1.0),
    "tongyi-mai/z-image": (1.0, 1.0),
    "alpha-vllm/lumina-image-2.0": (2.0, 2.0),
    "ideogram-ai/ideogram-4-fp8": (0.5, 0.5),
    # DiT and text encoder (both fp8) widen to bf16 at load.
    "ideogram-ai/ideogram-4.6-dev-fp8": (0.5, 0.54),
    # SDXL ships fp32 (unet/ is a companion), so both factors are 2; fp16 twins price 1:1.
    "stabilityai/stable-diffusion-xl-base-1.0": (2.0, 2.0),
    "stabilityai/sdxl-turbo": (2.0, 2.0),
}


def resident_bytes_from_declared(
    base_repo: Optional[str],
    declared_files: Any,
    *,
    prequant_bytes: int = 0,
    extra_bf16_bytes: int = 0,
    dtype_scale: float = 1.0,
) -> Optional[int]:
    denoiser_factor, companion_factor = _BASE_RESIDENT_FACTORS.get(
        _base_key(base_repo) if base_repo else "", (1.0, 1.0)
    )
    denoiser = 0
    companions = 0
    twins = 0  # already at load width: 1:1
    declared_files = list(declared_files or ())
    shadowed = shadowed_twins(path for path, _size in declared_files)
    for path, size in declared_files:
        size = int(size or 0)
        if size <= 0 or str(path) in shadowed:
            continue
        if is_fp16_twin(str(path)):
            twins += size
        elif str(path).startswith(DENOISER_SUBFOLDERS):
            denoiser += size
        else:
            companions += size
    prequant_bytes = max(0, int(prequant_bytes or 0))
    extra_bf16_bytes = max(0, int(extra_bf16_bytes or 0))
    dtype_scale = max(1.0, float(dtype_scale or 1.0))
    if (
        denoiser <= 0
        and companions <= 0
        and twins <= 0
        and prequant_bytes <= 0
        and extra_bf16_bytes <= 0
    ):
        return None
    dtype_resident = (
        int(denoiser / max(denoiser_factor, 0.01))
        + int(companions / max(companion_factor, 0.01))
        + twins
        + extra_bf16_bytes
    )
    return int(dtype_resident * dtype_scale) + prequant_bytes


def companion_bytes_from_declared(
    base_repo: Optional[str],
    declared_files: Any,
    *,
    dtype_scale: float = 1.0,
) -> Optional[int]:
    """text encoder and VAE bytes."""
    _denoiser_factor, companion_factor = _BASE_RESIDENT_FACTORS.get(
        _base_key(base_repo) if base_repo else "", (1.0, 1.0)
    )
    declared_files = list(declared_files or ())
    shadowed = shadowed_twins(path for path, _size in declared_files)
    kept = [
        (str(path), max(0, int(size or 0)))
        for path, size in declared_files
        if not str(path).startswith(DENOISER_SUBFOLDERS + ("unet/",)) and str(path) not in shadowed
    ]
    companions = sum(size for path, size in kept if not is_fp16_twin(path))
    twins = sum(size for path, size in kept if is_fp16_twin(path))
    if companions + twins <= 0:
        return None
    return int(
        (int(companions / max(companion_factor, 0.01)) + twins)
        * max(1.0, float(dtype_scale or 1.0))
    )


def _base_key(base_repo: Optional[str]) -> str:
    from .diffusion_families import canonical_base
    return canonical_base(base_repo).strip().lower()


def hub_download_factor(fam: Any, base_repo: Optional[str] = None) -> float:
    override = _BASE_REPO_HUB_DOWNLOAD_FACTOR.get(_base_key(base_repo)) if base_repo else None
    if override is not None:
        return override
    return _FAMILY_HUB_DOWNLOAD_FACTOR.get(getattr(fam, "name", None), 1.0)


_BASE_REPO_BF16_GB: dict[str, tuple[float, float, float]] = {
    "black-forest-labs/flux.2-klein-9b": (18.2, 16.4, 0.2),
    "black-forest-labs/flux.2-klein-base-9b": (18.2, 16.4, 0.2),
    "black-forest-labs/flux.2-klein-9b-kv": (18.2, 16.4, 0.2),
}


def base_repo_bf16_components_gb(base_repo: Optional[str]) -> Optional[tuple[float, float, float]]:
    if not base_repo:
        return None
    return _BASE_REPO_BF16_GB.get(_base_key(base_repo))


def family_bf16_components_gb(
    fam: Any, base_repo: Optional[str] = None
) -> Optional[tuple[float, float, float]]:
    """bf16 GB of transformer, text encoder, VAE; None when unknown."""
    override = base_repo_bf16_components_gb(base_repo)
    if override is not None:
        return override
    name = getattr(fam, "name", None)
    return _FAMILY_BF16_GB.get(name) if name else None


@dataclass(frozen = True)
class DenseQuantEstimate:
    scheme: str
    steady_transformer_mib: int
    transient_transformer_mib: int
    companions_mib: int
    prequant: bool
    download_transformer_mib: int = 0
    # 0 means no split (no encoder-streaming tier).
    text_encoders_mib: int = 0

    @property
    def transient_total_mib(self) -> int:
        return self.transient_transformer_mib + self.companions_mib

    @property
    def steady_total_mib(self) -> int:
        return self.steady_transformer_mib + self.companions_mib


def estimate_dense_quant(
    fam: Any,
    scheme: str,
    *,
    base_repo: Optional[str] = None,
    prequant_available: bool = False,
) -> Optional[DenseQuantEstimate]:
    """Footprint estimate from the family table; None when the family or scheme factor is unknown."""
    from .diffusion_nvfp4_flag import nvfp4_blocked

    if nvfp4_blocked(scheme):
        return None
    components = family_bf16_components_gb(fam, base_repo)
    factor = _QUANT_STEADY_FACTOR.get(scheme)
    if scheme == "nvfp4":
        factor = policy_steady_factor(fam, base_repo) or factor
    if components is None or factor is None:
        return None
    transformer_gb, text_encoders_gb, vae_gb = components
    steady = int(transformer_gb * factor * _MIB_PER_GB)
    transient = steady if prequant_available else int(transformer_gb * _MIB_PER_GB)
    companions = int((text_encoders_gb + vae_gb) * _MIB_PER_GB)
    hub_factor = hub_download_factor(fam, base_repo)
    return DenseQuantEstimate(
        scheme = scheme,
        steady_transformer_mib = steady,
        transient_transformer_mib = transient,
        companions_mib = companions,
        prequant = prequant_available,
        download_transformer_mib = int(transformer_gb * hub_factor * _MIB_PER_GB),
        text_encoders_mib = int(text_encoders_gb * _MIB_PER_GB),
    )


def free_disk_bytes(folder: Any) -> int:
    """Free room where ``folder`` is, or where it will be made."""
    import shutil

    probe = str(folder)
    while not os.path.isdir(probe) and os.path.dirname(probe) != probe:
        probe = os.path.dirname(probe)
    return int(shutil.disk_usage(probe).free)


def _hf_cache_free_mib() -> Optional[int]:
    try:
        # The folder the download goes to: huggingface_hub's constant keeps the one from the start.
        from utils.hf_cache_settings import active_hf_hub_cache
        return free_disk_bytes(active_hf_hub_cache()) // (1024 * 1024)
    except Exception:  # noqa: BLE001 -- disk probing must never sink the candidate
        return None


def _has_usable_prequant(
    fam: Any, scheme: str, prequant_path: Optional[str], base_repo: Optional[str]
) -> bool:
    """Is a prequant checkpoint for the scheme usable?"""
    try:
        from .diffusion_prequant import usable_prequant_source
        return (
            usable_prequant_source(fam, scheme, path_override = prequant_path, base_repo = base_repo)
            is not None
        )
    except Exception:  # noqa: BLE001 -- prequant probing must never sink the candidate
        return False


def resolve_dense_quant_candidate(
    *,
    fam: Any,
    target: Any,
    requested: Optional[str],
    base_repo: Optional[str] = None,
    prequant_path: Optional[str] = None,
    force_dense: bool = False,
    other_on_disk: Optional[Callable[[], bool]] = None,
    logger: Optional[logging.Logger] = None,
) -> Optional[DenseQuantEstimate]:
    """``other_on_disk``: given when other full or hosted weights, not a GGUF, load instead of a declined candidate."""
    from .diffusion_transformer_quant import (
        dense_transformer_supported,
        normalize_transformer_quant,
        select_transformer_quant_scheme,
    )

    if normalize_transformer_quant(requested) is None:
        return None
    if not dense_transformer_supported(target):
        return None
    scheme = select_transformer_quant_scheme(
        target,
        requested,
        family = getattr(fam, "name", None),
        base_repo = base_repo,
        has_prequant = lambda candidate: _has_usable_prequant(
            fam, candidate, prequant_path, base_repo
        ),
    )
    if scheme is None:
        return None
    prequant_available = False
    prequant_cached = False
    if not force_dense:
        try:
            from .diffusion_prequant import prequant_checkpoint_cached, usable_prequant_source

            src = usable_prequant_source(
                fam, scheme, path_override = prequant_path, base_repo = base_repo
            )
            prequant_available = src is not None
            if src is not None and getattr(src, "kind", None) == "path":
                prequant_cached = True
            elif src is not None:
                # Pin the active cache root, else a moved cache reads as uncached.
                from utils.hf_cache_settings import active_hf_hub_cache
                prequant_cached = prequant_checkpoint_cached(src, cache_dir = active_hf_hub_cache())
        except Exception:  # noqa: BLE001 -- prequant probing must never sink the candidate
            prequant_available = False
            prequant_cached = False
    estimate = estimate_dense_quant(
        fam, scheme, base_repo = base_repo, prequant_available = prequant_available
    )
    if estimate is not None and logger is not None:
        logger.info(
            "diffusion.auto_policy: dense %s candidate steady=%d MiB transient=%d MiB "
            "companions=%d MiB prequant=%s",
            scheme,
            estimate.steady_transformer_mib,
            estimate.transient_transformer_mib,
            estimate.companions_mib,
            prequant_available,
        )
    if estimate is not None and not (estimate.prequant and prequant_cached):
        needed_mib = (
            estimate.steady_transformer_mib
            if estimate.prequant
            else estimate.download_transformer_mib
        )
        free_mib = _hf_cache_free_mib()
        # A smaller file is not given up for a larger download: that fits even less.
        smallest = (
            other_on_disk is not None
            and estimate.prequant
            and needed_mib < estimate.download_transformer_mib
        )
        if (
            free_mib is not None
            and free_mib < needed_mib + 10 * 1024
            and not (smallest and not other_on_disk())
        ):
            if logger is not None:
                logger.info(
                    "diffusion.auto_policy: skipping dense %s (~%d MiB download, "
                    "only %d MiB free in the model cache)",
                    scheme,
                    needed_mib,
                    free_mib,
                )
            return None
    return estimate


# Explicit precision fails closed unless this env var allows fallback.
_PRECISION_FALLBACK_ENV = "UNSLOTH_DIFFUSION_ALLOW_PRECISION_FALLBACK"


def precision_fallback_allowed() -> bool:
    value = str(os.environ.get(_PRECISION_FALLBACK_ENV, "")).strip().lower()
    return value in ("1", "true", "yes", "on")


def precision_refusal_message(
    control: str,
    requested: str,
    reason: str,
    *,
    off_label: Optional[str],
    auto_available: bool = True,
) -> str:
    """text_encoder_quant has no auto mode, so never suggest Auto for it. No ``off_label``: Off may not run either."""
    remedy = (
        "Set Precision (Advanced settings) to Auto to let the backend pick the fastest one this host can run"
        + (f", or {off_label}." if off_label else ".")
        if auto_available
        else f"{off_label[:1].upper()}{off_label[1:]}."
    )
    return f"{control}='{requested}' could not be used: {reason}. {remedy}"


RESOLVED_APPLIED = "applied"
RESOLVED_FELL_BACK = "fell_back"
RESOLVED_UNSUPPORTED = "unsupported"

_RESOLVED_OFF_VALUES = frozenset({"", "none", "off", "false", "0"})

_RESOLVED_COMPARABLE = frozenset({"transformer_quant", "text_encoder_quant"})


def _resolved_norm(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().lower().replace("-", "_")
    return "" if text in _RESOLVED_OFF_VALUES else text


def _resolved_values_match(explicit: Any, engaged: Any) -> bool:
    if isinstance(explicit, bool) or isinstance(engaged, bool):
        return bool(explicit) == bool(engaged)
    return _resolved_norm(explicit) == _resolved_norm(engaged)


def build_resolved_record(controls: dict[str, tuple]) -> dict[str, dict[str, Any]]:
    """controls values are (explicit, engaged, reason[, status]) tuples."""
    record: dict[str, dict[str, Any]] = {}
    for name, entry in controls.items():
        explicit, engaged, reason = entry[0], entry[1], entry[2]
        status = entry[3] if len(entry) > 3 else None
        left_to_backend = explicit is None or (
            isinstance(explicit, str) and explicit.strip().lower() in ("", "auto")
        )
        if left_to_backend:
            status = RESOLVED_APPLIED
        elif status is None:
            status = (
                RESOLVED_FELL_BACK
                if name in _RESOLVED_COMPARABLE and not _resolved_values_match(explicit, engaged)
                else RESOLVED_APPLIED
            )
        record[name] = {
            "value": engaged,
            "requested": None if left_to_backend else explicit,
            "source": "auto" if left_to_backend else "explicit",
            "status": status,
            "reason": reason,
        }
    from .diffusion_nvfp4_route import annotate_resolved

    return annotate_resolved(record)


def format_resolved_for_log(record: Optional[dict[str, dict[str, Any]]]) -> str:
    parts = []
    for name, entry in (record or {}).items():
        value = entry.get("value")
        if entry.get("source") == "auto":
            note = "auto"
        else:
            note = f"requested {entry.get('requested')}"
            if entry.get("status") != RESOLVED_APPLIED:
                note += f", {entry.get('status')}"
        parts.append(f"{name}={value}({note})")
    return " ".join(parts)


def format_generation_for_log(
    result: dict[str, Any],
    *,
    engine: str,
    steps: Any = None,
    strength: Any = None,
    upscale: Any = None,
    loras: Any = None,
) -> str:
    images = result.get("images") or ()
    size = getattr(images[0], "size", None) if images else None
    if not isinstance(size, tuple):
        size = None
    fields = {
        "engine": engine,
        "workflow": result.get("workflow"),
        "images": len(images),
        "size": f"{size[0]}x{size[1]}" if size else None,
        "seeds": result.get("seeds") or result.get("seed"),
        "steps": steps,
        "strength": strength,
        "upscale": upscale,
        "loras": loras or result.get("active_loras") or None,
        "reference_resolution": result.get("reference_resolution"),
        "localized_edit": result.get("localized_edit"),
    }
    return " ".join(f"{k}={v}" for k, v in fields.items() if v is not None)
