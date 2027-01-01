# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Hosted denoisers seed a video pipeline all or nothing."""

from __future__ import annotations

from typing import Any, Optional

from .diffusion_batched import host_memory_load_error, raise_if_host_memory_error
from .diffusion_load_stop import raise_if_load_stopped

MOE_SECOND_DENOISER = "transformer_2"


def hosted_denoiser_refused(
    source: Any,
    scheme: Optional[str],
    base_repo: Optional[str],
    *,
    component: Optional[str] = None,
    hf_token: Optional[str] = None,
) -> bool:
    """Whether the loader would refuse hosted source by its header; asked before staging. Unknown is not a refusal."""
    if getattr(source, "kind", None) != "repo":
        return False
    try:
        from .diffusion import hub_cache_dir
        from .diffusion_prequant import hosted_prequant_refusal
        from .diffusion_transformer_quant import DEFAULT_MIN_LINEAR_FEATURES

        return (
            hosted_prequant_refusal(
                source,
                str(scheme or "").strip().lower(),
                base = base_repo,
                min_features = DEFAULT_MIN_LINEAR_FEATURES,
                component = component,
                hf_token = hf_token,
                cache_dir = hub_cache_dir(),
            )
            is not None
        )
    except Exception:  # noqa: BLE001 -- an unanswerable probe keeps today's plan
        return False


def denoiser_components(fam: Any) -> tuple[str, ...]:
    if getattr(fam, "is_moe", False):
        return ("transformer", MOE_SECOND_DENOISER)
    return ("transformer",)


def denoiser_prequant_sources(
    fam: Any,
    scheme: Optional[str],
    base_repo: Optional[str],
    *,
    hf_token: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Covers every denoiser or returns None: a partial set is never returned."""
    wanted = (scheme or "").strip().lower()
    if wanted in ("", "auto", "off", "none"):
        return None
    try:
        from .diffusion_nvfp4_flag import nvfp4_blocked

        if nvfp4_blocked(wanted):
            return None
        from .video_dmd import dmd_timesteps

        if dmd_timesteps(base_repo) is not None:
            # A DMD student never takes its base model's hosted denoiser.
            return None
        from .diffusion_prequant import resolve_prequant_source
        from .video_families import video_family_prequant_task_specific

        sources: dict[str, Any] = {}
        for component in denoiser_components(fam):
            task = None if component == "transformer" else component
            if task is not None and not video_family_prequant_task_specific(fam, wanted, task):
                # Without its own row, ``task`` resolves expert 1's file: loads fine, wrong weights.
                return None
            sources[component] = resolve_prequant_source(
                fam,
                wanted,
                base_repo = base_repo,
                task = task,
            )
            if sources[component] is None:
                return None
        for component, source in sources.items():
            if hosted_denoiser_refused(
                source, wanted, base_repo, component = component, hf_token = hf_token
            ):
                return None
        return sources or None
    except Exception:  # noqa: BLE001 -- an unanswerable registry keeps the dense denoiser
        return None


def cached_denoisers_stand_in(repo_id: str, *, cache_dir: Optional[str]) -> bool:
    """Whether every denoiser of a video model lies in the cache as FP8 / INT8 file. Asked by model-list scans: no Hub."""
    from .diffusion_families import canonical_base
    from .diffusion_prequant import (
        _hosted_repo_on_disk,
        cached_checkpoint_path,
        candidate_filenames_of,
    )
    from .video_families import detect_video_family

    fam = detect_video_family(repo_id)
    if fam is None:
        return False
    # Checked first: judging loadability imports torchao, taking seconds.
    schemes = [
        row[-2]
        for row in (*fam.prequant_repos, *fam.prequant_variant_repos)
        if _hosted_repo_on_disk(row[-1], (cache_dir, None))
    ]
    for scheme in dict.fromkeys(schemes):
        sources = denoiser_prequant_sources(fam, scheme, canonical_base(repo_id))
        if sources and all(
            source.kind == "repo"
            and cached_checkpoint_path(
                source, cache_dir = cache_dir, names = candidate_filenames_of(source), online = False
            )
            for source in sources.values()
        ):
            return True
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
    local_files_only: bool = False,
    cache_dir: Optional[str] = None,
    logger: Any = None,
    placement_device: Optional[str] = None,
) -> dict[str, Any]:
    """``{}`` means re-plan memory at bf16; raises only HostMemoryLoadError."""
    try:
        import functools
        import gc

        sources = denoiser_prequant_sources(fam, scheme, base_repo, hf_token = hf_token)
        if not sources:
            return {}
        if target is not None:
            from .diffusion_transformer_quant import dense_transformer_supported
            if not dense_transformer_supported(target):
                return {}
        import diffusers

        from .diffusion_prequant import load_prequantized_transformer
        from .diffusion_transformer_quant import DEFAULT_MIN_LINEAR_FEATURES

        transformer_cls = getattr(diffusers, str(getattr(fam, "transformer_class", "")), None)
        if transformer_cls is None:
            _warn(
                logger,
                scheme or "",
                ValueError(
                    f"transformer class {getattr(fam, 'transformer_class', None)!r} "
                    "not found in diffusers"
                ),
            )
            return {}
        seeded: dict[str, Any] = {}
        for component, source in sources.items():
            module = load_prequantized_transformer(
                transformer_cls,
                base_repo,
                source,
                device = device,
                placement_device = placement_device,
                dtype = dtype,
                hf_token = hf_token,
                scheme = scheme,
                min_features = DEFAULT_MIN_LINEAR_FEATURES,
                config_subfolder = component,
                component = component,
                cache_dir = cache_dir,
                local_files_only = local_files_only,
                logger = logger,
                on_host_memory_error = functools.partial(host_memory_load_error, fam, "denoiser"),
            )
            if module is None:
                seeded.clear()
                gc.collect()
                if logger is not None:
                    logger.info(
                        "video.denoiser_prequant: the %s checkpoint for %s %s was not loaded",
                        scheme,
                        getattr(fam, "name", None),
                        component,
                    )
                return {}
            seeded[component] = module
            from .diffusion_prequant_cache import note_hit, path_in_cache

            if getattr(source, "kind", None) == "path" and path_in_cache(source.location):
                note_hit(source.location, logger)
            gc.collect()
        if logger is not None:
            logger.info(
                "video.denoiser_prequant: seeded %s pre-quantized denoiser(s) for %s (%s)",
                len(seeded),
                getattr(fam, "name", None),
                scheme,
            )
        return seeded
    except Exception as exc:  # noqa: BLE001 -- seeding is an optimisation, never a blocker
        raise_if_load_stopped()
        raise_if_host_memory_error(exc, fam, "denoiser")
        _warn(logger, "pipe_kwargs", exc)
        return {}


def _warn(logger: Any, what: str, exc: Exception) -> None:
    if logger is not None:
        logger.warning("video.denoiser_prequant: %s failed: %s", what, exc)
