# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Seeds an official pipeline pick with its hosted pre-quantized transformer to avoid bf16 shards;
torch-free at import"""

from __future__ import annotations

import os
from typing import Any, Optional

from .diffusion_families import IDEOGRAM4_FAMILY_NAME, IDEOGRAM46_FAMILY_NAME

# Planner declined (dense shards kept): the loader must not re-decide and fetch the artifact inline.
PIPELINE_SEED_DECLINED = "__declined__"

DENOISER_COMPONENT = "transformer"

# Ideogram's assembler never sees ``pipe_kwargs``, so a seed would be dropped after the plan dropped its dense shards.
_UNSEEDABLE_PIPELINE_FAMILIES = (IDEOGRAM4_FAMILY_NAME, IDEOGRAM46_FAMILY_NAME)


def pipeline_seed_supported(fam: Any) -> bool:
    name = str(getattr(fam, "name", "") or "")
    return bool(name) and name not in _UNSEEDABLE_PIPELINE_FAMILIES


HOSTED_INT8_LORA_ENV = "UNSLOTH_DIFFUSION_HOSTED_INT8_LORA"
# Not every hosted family: MiniMax-H3-Image has its own loader (hosted_dit_takes_loras), FLUX.2 Klein LoKr files fail on int8
# weights (diffusers fuses q/k/v for them), the rest are not checked.
_HOSTED_INT8_LORA_FAMILIES = frozenset(
    {
        "flux.3-klein",
        "flux.3-klein-base",
        "krea-2",
        "moss-image",
        "qwen-image-2.1",
        "z-image",
    }
)


def hosted_int8_loras_enabled() -> bool:
    return (os.environ.get(HOSTED_INT8_LORA_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def hosted_int8_takes_loras(fam: Any) -> bool:
    """Whether a load that names LoRAs may put them on the hosted int8 denoiser instead of fetching the released bf16
    one to quantize it again. ``UNSLOTH_DIFFUSION_HOSTED_INT8_LORA=0``: always the released one."""
    return hosted_int8_loras_enabled() and getattr(fam, "name", None) in _HOSTED_INT8_LORA_FAMILIES


def denoiser_prequant_source(
    fam: Any,
    scheme: Optional[str],
    *,
    base_repo: Optional[str],
    path_override: Optional[str] = None,
    local_files_only: bool = False,
    hf_token: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> Optional[Any]:
    """The ``PrequantSource`` a pipeline pick would seed its denoiser from, or None.
    ``usable_prequant_source``, not ``resolve_prequant_source``: an override the loader would refuse
    must read as no source here. ``local_files_only`` / ``hf_token`` / ``cache_dir`` reach its hosted
    header probe. Never raises."""
    wanted = (scheme or "").strip().lower()
    if wanted in ("", "auto", "off", "none") or wanted == PIPELINE_SEED_DECLINED:
        return None
    try:
        from .diffusion_prequant import usable_prequant_source
        return usable_prequant_source(
            fam,
            wanted,
            path_override = path_override,
            base_repo = base_repo,
            local_files_only = local_files_only,
            hf_token = hf_token,
            cache_dir = cache_dir,
        )
    except Exception:  # noqa: BLE001 -- an unanswerable registry keeps the released bf16 denoiser
        return None


def denoiser_prequant_cached(
    fam: Any,
    scheme: Optional[str],
    *,
    base_repo: Optional[str],
    path_override: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> bool:
    """Whether the artifact this seed would open is ALREADY on disk, answered without a Hub call.
    The offline twin of the ``model_info`` probe the online plan makes, so a load that may not
    download can still seed from the cache an earlier load built. Never raises."""
    source = denoiser_prequant_source(
        fam,
        scheme,
        base_repo = base_repo,
        path_override = path_override,
        local_files_only = True,
        cache_dir = cache_dir,
    )
    if source is None:
        return False
    if getattr(source, "kind", None) != "repo":
        # ``usable_prequant_source`` already proved a local override present and baked for this scheme.
        return True
    try:
        from .diffusion_prequant import prequant_checkpoint_cached

        # Offline: the load walks to the first cached name, so any cached readable name is what it opens.
        return prequant_checkpoint_cached(source, cache_dir = cache_dir, online = False)
    except Exception:  # noqa: BLE001 -- an unreadable cache is not proof the artifact is there
        return False


def denoiser_prequant_pipe_kwargs(
    fam: Any,
    base_repo: str,
    *,
    scheme: Optional[str],
    dtype: Any,
    device: str,
    hf_token: Optional[str] = None,
    target: Any = None,
    path_override: Optional[str] = None,
    fast_accum: Optional[bool] = None,
    local_files_only: bool = False,
    cache_dir: Optional[str] = None,
    logger: Any = None,
    placement_device: Optional[str] = None,
    host_copy_follows: bool = False,
    on_host_memory_error: Optional[Any] = None,
) -> dict[str, Any]:
    """``_denoiser_prequant_pipe_kwargs`` with the native ROCm ConvRot read scoped to a ROCm int8 seed."""
    from .diffusion_rocm_hosted_int8 import rocm_native_read_scope
    with rocm_native_read_scope(target, scheme):
        return _denoiser_prequant_pipe_kwargs(
            fam,
            base_repo,
            scheme = scheme,
            dtype = dtype,
            device = device,
            hf_token = hf_token,
            target = target,
            path_override = path_override,
            fast_accum = fast_accum,
            local_files_only = local_files_only,
            cache_dir = cache_dir,
            logger = logger,
            placement_device = placement_device,
            host_copy_follows = host_copy_follows,
            on_host_memory_error = on_host_memory_error,
        )


def _denoiser_prequant_pipe_kwargs(
    fam: Any,
    base_repo: str,
    *,
    scheme: Optional[str],
    dtype: Any,
    device: str,
    hf_token: Optional[str] = None,
    target: Any = None,
    path_override: Optional[str] = None,
    fast_accum: Optional[bool] = None,
    local_files_only: bool = False,
    cache_dir: Optional[str] = None,
    logger: Any = None,
    placement_device: Optional[str] = None,
    host_copy_follows: bool = False,
    on_host_memory_error: Optional[Any] = None,
) -> dict[str, Any]:
    """``{"transformer": module}`` for pipeline assembly, or ``{}`` when it cannot be seeded, which
    obliges the caller to re-plan at bf16 and restore the dropped shards. ``placement_device``: where the
    module is materialised, ``on_host_memory_error``: see ``load_prequantized_transformer``."""
    try:
        if not pipeline_seed_supported(fam):
            return {}
        source = denoiser_prequant_source(
            fam,
            scheme,
            base_repo = base_repo,
            path_override = path_override,
            local_files_only = local_files_only,
            hf_token = hf_token,
            cache_dir = cache_dir,
        )
        if source is None:
            return {}
        rocm_hosted = False
        if target is not None:
            from .diffusion_transformer_quant import dense_transformer_supported
            if not dense_transformer_supported(target):
                # ROCm has no torchao path: only an explicit int8 RDNA pick seeds, read as native W8A8 Linears.
                from .diffusion_rocm_hosted_int8 import rocm_image_hosted_int8_reason
                if rocm_image_hosted_int8_reason(fam, scheme, target) is None:
                    return {}
                rocm_hosted = True
        import diffusers

        from .diffusion_prequant import load_prequantized_transformer
        from .diffusion_transformer_quant import DEFAULT_MIN_LINEAR_FEATURES

        class_name = str(getattr(fam, "transformer_class", ""))
        transformer_cls = getattr(diffusers, class_name, None)
        if transformer_cls is None:
            from .diffusion_moss_image import in_tree_class
            transformer_cls = in_tree_class(class_name)
        if transformer_cls is None:
            _warn(
                logger,
                str(scheme or ""),
                ValueError(
                    f"transformer class {getattr(fam, 'transformer_class', None)!r} "
                    "not found in diffusers"
                ),
            )
            return {}
        if rocm_hosted:
            from .diffusion_rocm_hosted_int8 import load_rocm_hosted_transformer

            module = load_rocm_hosted_transformer(
                fam,
                transformer_cls,
                base_repo,
                source,
                hf_token = hf_token,
                cache_dir = cache_dir,
                local_files_only = local_files_only,
                logger = logger,
            )
            if module is None:
                if logger is not None:
                    logger.info(
                        "diffusion.denoiser_prequant: the hosted int8 ConvRot checkpoint for %s was not read "
                        "as native W8A8 Linears, so the released denoiser is loaded and quantised at load",
                        getattr(fam, "name", None),
                    )
                return {}
            if logger is not None:
                logger.info(
                    "diffusion.denoiser_prequant: seeded the int8 denoiser for %s from the hosted ConvRot "
                    "checkpoint as native W8A8 Linears on this ROCm GPU (%s)",
                    getattr(fam, "name", None),
                    source.location,
                )
            return {DENOISER_COMPONENT: module}
        module = load_prequantized_transformer(
            transformer_cls,
            base_repo,
            source,
            device = device,
            dtype = dtype,
            hf_token = hf_token,
            scheme = scheme,
            min_features = DEFAULT_MIN_LINEAR_FEATURES,
            fast_accum = fast_accum,
            cache_dir = cache_dir,
            local_files_only = local_files_only,
            logger = logger,
            placement_device = placement_device,
            host_copy_follows = host_copy_follows,
            family = getattr(fam, "name", None),
            on_host_memory_error = on_host_memory_error,
        )
        if module is None:
            if logger is not None:
                logger.info(
                    "diffusion.denoiser_prequant: no usable %s checkpoint for %s, so the released "
                    "denoiser is loaded and quantised at runtime instead",
                    scheme,
                    getattr(fam, "name", None),
                )
            return {}
        if logger is not None:
            logger.info(
                "diffusion.denoiser_prequant: seeded the %s pre-quantized denoiser for %s (%s)",
                scheme,
                getattr(fam, "name", None),
                source.location,
            )
        return {DENOISER_COMPONENT: module}
    except Exception as exc:  # noqa: BLE001 -- seeding is an optimisation, never a blocker
        from .diffusion_batched import HostMemoryLoadError, is_host_memory_error

        if isinstance(exc, HostMemoryLoadError):
            raise
        if on_host_memory_error is not None and is_host_memory_error(exc):
            # The native ROCm read raises its own allocation failure.
            short = on_host_memory_error(exc)
            if short is not None:
                raise short from exc
        _warn(logger, "pipe_kwargs", exc)
        return {}


def prequant_artifact_label(source: Any, module: Any = None) -> Optional[str]:
    """Labels the file that loaded (on module), since a fallback-only repo serves a different file."""
    if source is None:
        return None
    kind = getattr(source, "kind", None)
    location = getattr(source, "location", None)
    if not location:
        return None
    if kind != "repo":
        return f"prequant:{location}"
    filename = _loaded_filename(module) or getattr(source, "filename", None)
    return f"prequant:{location}/{filename}" if filename else f"prequant:{location}"


def _loaded_filename(module: Any) -> Optional[str]:
    path = getattr(module, "_unsloth_prequant_path", None)
    if not path:
        return None
    import os

    return os.path.basename(str(path)) or None


def _warn(logger: Any, what: str, exc: Exception) -> None:
    if logger is not None:
        logger.warning("diffusion.denoiser_prequant: %s failed: %s", what, exc)
