# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Hosted int8 codes differ slightly from an at-load build of the released bf16 weights."""

from __future__ import annotations

import os
from typing import Any, Callable, Optional

from .diffusion_load_stop import raise_if_load_stopped

FP16_CARD_HOSTED_INT8_ENV = "UNSLOTH_FP16_CARD_HOSTED_INT8"
FP16_CARD_HOSTED_INT8_FLUX2_KLEIN_ENV = "UNSLOTH_FP16_CARD_HOSTED_INT8_FLUX2_KLEIN"
FP16_CARD_HOSTED_INT8_ZIMAGE_ENV = "UNSLOTH_FP16_CARD_HOSTED_INT8_ZIMAGE"
FP16_CARD_HOSTED_INT8_QWEN21_TURBO_ENV = "UNSLOTH_FP16_CARD_HOSTED_INT8_QWEN21_TURBO"
# Only families whose hosted read was scored against a dense reference; hosted codes differ from at-load ones.
FP16_CARD_HOSTED_INT8_FAMILIES = frozenset(
    {"qwen-image-2.1", "flux.2-klein", "flux.3-klein", "moss-image", "z-image"}
)
_FP16_CARD_HOSTED_INT8_FAMILY_ENVS: dict[str, str] = {
    "flux.2-klein": FP16_CARD_HOSTED_INT8_FLUX2_KLEIN_ENV,
    "z-image": FP16_CARD_HOSTED_INT8_ZIMAGE_ENV,
}
# Variant bases (canonical, lower keys) hosting their own int8 ConvRot DiT; each value is its kill switch.
FP16_CARD_HOSTED_INT8_VARIANT_BASES: dict[str, dict[str, str]] = {
    "qwen-image-2.1": {"qwen/qwen-image-2.1-turbo": FP16_CARD_HOSTED_INT8_QWEN21_TURBO_ENV},
}
FP16_CARD_HOSTED_INT8_AUTO_FAMILIES = frozenset({"moss-image"})
# Free host RAM (MiB) the build needs, as anonymous memory: VmHWM also counts droppable mapped file pages.
FP16_CARD_HOSTED_INT8_AUTO_HOST_PEAK_MIB: dict[str, int] = {"moss-image": 17000}
SMALL_HOST_FIRST_BASES = frozenset({"qwen/qwen-image-2.1"})
_TAG = "diffusion.fp16_hosted_int8"


def fp16_card_hosted_int8_enabled() -> bool:
    raw = (os.environ.get(FP16_CARD_HOSTED_INT8_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def fp16_card_hosted_int8_family_enabled(family_name: Optional[str]) -> bool:
    env = _FP16_CARD_HOSTED_INT8_FAMILY_ENVS.get(str(family_name or ""))
    if env is None:
        return True
    raw = (os.environ.get(env) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def _official_hub_base(fam: Any, base: Optional[str]) -> bool:
    """Mirrors and admitted variant bases of the family's Hub repo also count."""
    try:
        official = str(getattr(fam, "base_repo", "") or "")
        if not base or not official:
            return False
        from .diffusion_families import _is_local_path, canonical_base
        from .diffusion_prequant import _HUB_REPO_ID

        text = str(base).strip()
        if not _HUB_REPO_ID.fullmatch(text) or _is_local_path(text):
            return False
        canon = canonical_base(text).lower()
        if canon == canonical_base(official).lower():
            return True
        env = FP16_CARD_HOSTED_INT8_VARIANT_BASES.get(str(getattr(fam, "name", "") or ""), {}).get(
            canon
        )
        if env is None:
            return False
        return (os.environ.get(env) or "").strip().lower() not in ("0", "off", "false", "no")
    except Exception:  # noqa: BLE001 - unanswerable keeps the at-load build
        return False


def fp16_card_hosted_int8_reason(
    fam: Any, native_scheme: Optional[str], target: Any
) -> Optional[str]:
    try:
        if fam is None or not fp16_card_hosted_int8_enabled():
            return None
        from .diffusion_native_quant import int8_rotation_group
        from .diffusion_rocm_hosted_int8 import _hosted_convrot_file
        from .diffusion_transformer_quant import (
            TQ_INT8,
            fp16_card_int8_act,
            fp16_card_int8_host,
            int8_convrot_enabled,
        )

        if (
            native_scheme != TQ_INT8
            or not fp16_card_int8_host(target)
            or not fp16_card_int8_act(target)
        ):
            return None
        name = getattr(fam, "name", None)
        if name not in FP16_CARD_HOSTED_INT8_FAMILIES or not fp16_card_hosted_int8_family_enabled(
            name
        ):
            return None
        if _hosted_convrot_file(fam) is None or not int8_convrot_enabled(name):
            return None
        if int(int8_rotation_group() or 0) <= 0:
            return None
        return "the fp16-only card's int8 build is W8A8 ConvRot, which the hosted int8 ConvRot file holds"
    except Exception:  # noqa: BLE001 - unanswerable keeps the at-load build
        return None


def fp16_card_hosted_int8_transformer(
    fam: Any,
    target: Any,
    transformer_cls: Any,
    *,
    base: Optional[str],
    config_source: Optional[str],
    hf_token: Optional[str] = None,
    cache_dir: Optional[str] = None,
    logger: Any = None,
) -> Any:
    """Cache only, so the load never pulls bytes the plan did not count. Raises only an allocation failure."""
    try:
        if not _official_hub_base(fam, base) or transformer_cls is None:
            return None
        from .diffusion_denoiser_prequant import denoiser_prequant_source, prequant_artifact_label
        from .diffusion_rocm_hosted_int8 import load_rocm_hosted_transformer, rocm_convrot_source
        from .diffusion_transformer_quant import TQ_INT8

        source = denoiser_prequant_source(
            fam,
            TQ_INT8,
            base_repo = base,
            local_files_only = True,
            hf_token = hf_token,
            cache_dir = cache_dir,
        )
        if source is None or getattr(source, "kind", None) != "repo":
            return None
        module = load_rocm_hosted_transformer(
            fam,
            transformer_cls,
            base,
            source,
            hf_token = hf_token,
            cache_dir = cache_dir,
            local_files_only = True,
            logger = logger,
            compute_dtype = getattr(target, "dtype", None),
            config_source = config_source,
            tag = _TAG,
        )
        if module is None:
            return None
        try:
            module._unsloth_prequant_artifact = prequant_artifact_label(
                rocm_convrot_source(source) or source, module
            )
        except Exception:  # noqa: BLE001 - the status label only
            pass
        if logger is not None:
            logger.info(
                "%s: %s int8 denoiser read from the hosted ConvRot checkpoint as native W8A8 Linears in %s "
                "(no dense shards read, no load-time quantise; %s=0 keeps the at-load build)",
                _TAG,
                getattr(fam, "name", None),
                str(getattr(target, "dtype", None)).replace("torch.", ""),
                FP16_CARD_HOSTED_INT8_ENV,
            )
        return module
    except Exception as exc:  # noqa: BLE001 - a hosted problem keeps the at-load build
        raise_if_load_stopped()
        from .diffusion_batched import raise_if_host_memory_error
        from .diffusion_native_hosted import raise_if_allocation_failure

        raise_if_host_memory_error(exc, fam, "denoiser")
        raise_if_allocation_failure(exc)
        if logger is not None:
            logger.warning("%s: hosted read skipped (%s)", _TAG, exc)
        return None


def _dense_dit_fits_host(
    fam: Any, base: Optional[str], cache_dir: Optional[str]
) -> tuple[Optional[bool], str]:
    """fits is None when unpriced."""
    import torch

    from .diffusion_small_host import (
        StoredComponent,
        dense_load_fits,
        host_commit_mib,
        host_ram_mib,
        resolve_snapshot_dir,
        snapshot_weights_complete,
        stored_components,
    )

    comp = None
    source = "family table"
    snapshot = resolve_snapshot_dir(base, cache_dir) if base else None
    if snapshot is not None:
        stored = stored_components(snapshot)
        if "transformer" in stored and snapshot_weights_complete(
            snapshot, skip = tuple(n for n in stored if n != "transformer")
        ):
            comp, source = stored["transformer"], "snapshot"
    if comp is None:
        from .diffusion_auto_policy import family_bf16_components_gb

        table = family_bf16_components_gb(fam, base)
        if not table or not table[0]:
            return None, "DiT size unknown"
        comp = StoredComponent(
            "transformer", int(table[0] * 1000.0**3 / (1024.0 * 1024.0)), "bfloat16"
        )
    total, available = host_ram_mib()
    fits, dense = dense_load_fits(
        {"transformer": comp},
        torch.float16,
        host_total_mib = total,
        host_available_mib = available,
        host_commit_mib = host_commit_mib(),
    )
    return fits, f"dense float16 DiT ~{dense} MiB ({source}), {available} MiB available host RAM"


def hosted_auto_host_ram_shortfall(fam: Any, *, whole_pc: bool = False) -> Optional[str]:
    try:
        name = getattr(fam, "name", None)
        peak = FP16_CARD_HOSTED_INT8_AUTO_HOST_PEAK_MIB.get(name)
        if name not in FP16_CARD_HOSTED_INT8_AUTO_FAMILIES or peak is None:
            return None
        from .diffusion_memory import _host_ram_capacity_mib
        from .diffusion_small_host import (
            _capped,
            _host_ram_limit_mib,
            host_ram_mib,
            host_reserve_mib,
        )
        from utils.host_memory import ram_for_a_load_mib

        if whole_pc:
            total = _capped(_host_ram_capacity_mib(), _host_ram_limit_mib())
            available = ram_for_a_load_mib(total)
        else:
            total, available = host_ram_mib()
        if available is None:
            return "host RAM unreadable"
        need = int(peak) + host_reserve_mib(total)
        if available >= need:
            return None
        return (
            f"the hosted int8 ConvRot build needs ~{peak} MiB of host RAM (+{need - int(peak)} MiB reserve), "
            f"{available} MiB available: AUTO keeps the at-load per-row int8 build"
        )
    except Exception:  # noqa: BLE001 - unanswerable keeps the at-load route
        return "host RAM unreadable"


def hosted_auto_ram_refusal(fam: Any) -> str:
    from .diffusion_small_host import host_ram_mib, host_reserve_mib

    total, available = host_ram_mib()
    peak = FP16_CARD_HOSTED_INT8_AUTO_HOST_PEAK_MIB.get(getattr(fam, "name", None), 0)
    need = (int(peak) + host_reserve_mib(total)) / 1024
    free = "an unknown amount" if available is None else f"{available / 1024:.1f} GiB"
    return (
        f"The free RAM went down since this model was downloaded: its INT8 file needs about {need:.1f} GiB of free "
        f"RAM to load, and {free} is available. Close other applications and load it again."
    )


def small_host_hosted_int8_reason(
    fam: Any,
    target: Any,
    *,
    base: Optional[str],
    cache_dir: Optional[str] = None,
    require_cached: bool = False,
    has_lora: bool = False,
    dense_on_disk: Optional[Callable[[], bool]] = None,
    whole_pc: bool = False,
) -> Optional[str]:
    try:
        if fam is None or has_lora or not _official_hub_base(fam, base):
            return None
        from .diffusion_small_host import small_host_disabled
        from .diffusion_transformer_quant import TQ_INT8, fp16_card_native_scheme

        if small_host_disabled():
            return None
        name = getattr(fam, "name", None)
        scheme = fp16_card_native_scheme(target, TQ_INT8, family = name)
        if scheme != TQ_INT8 or fp16_card_hosted_int8_reason(fam, scheme, target) is None:
            return None
        measured = name in FP16_CARD_HOSTED_INT8_AUTO_FAMILIES
        if measured and hosted_auto_host_ram_shortfall(fam, whole_pc = whole_pc) is not None:
            return None
        if not measured:
            fits, why = _dense_dit_fits_host(fam, base, cache_dir)
            if fits is not False:
                if not require_cached or dense_on_disk is None or dense_on_disk():
                    return None
                why = f"{why}, but only the hosted file is on disk"
        if (
            require_cached
            and fp16_card_hosted_int8_cached(fam, scheme, target, base = base, cache_dir = cache_dir)
            is None
        ):
            return None
        if measured:
            return (
                "measured on a T4: the hosted int8 ConvRot W8A8 build is faster and closer to the float32 reference "
                f"than the at-load int8 build, and this host's RAM covers its ~"
                f"{FP16_CARD_HOSTED_INT8_AUTO_HOST_PEAK_MIB.get(name)} MiB peak "
                f"({FP16_CARD_HOSTED_INT8_ENV}=0 keeps the at-load route)"
            )
        return (
            f"{why}: the low-RAM route would quantise the dense DiT per row at load; the hosted int8 ConvRot file "
            f"holds this card's W8A8 build ({FP16_CARD_HOSTED_INT8_ENV}=0 keeps the at-load route)"
        )
    except Exception:  # noqa: BLE001 - unanswerable keeps the old route
        return None


def small_host_route_first(
    fam: Any,
    target: Any,
    *,
    base: Optional[str],
    cache_dir: Optional[str] = None,
) -> bool:
    try:
        from .diffusion_families import canonical_base
        from .diffusion_small_host import small_host_disabled
        from .diffusion_transformer_quant import TQ_INT8, fp16_card_int8_scheme

        if (
            canonical_base(base).lower() not in SMALL_HOST_FIRST_BASES
            or small_host_disabled()
            or fp16_card_int8_scheme(target, TQ_INT8, getattr(fam, "name", None)) != TQ_INT8
        ):
            return False
        return _dense_dit_fits_host(fam, base, cache_dir)[0] is False
    except Exception:  # noqa: BLE001 - unanswerable keeps the Turing default
        return False


def fp16_card_hosted_int8_planned_scheme(
    fam: Any,
    target: Any,
    transformer_quant: Optional[str],
    *,
    kind: str,
    speed_mode: Optional[str] = None,
    forces_offload: bool = False,
    has_lora: bool = False,
    base: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> Optional[str]:
    """Must settle the native scheme the way the load does, before any download. Never raises."""
    try:
        if kind != "pipeline" or fam is None or has_lora:
            return None
        from .diffusion_transformer_quant import (
            TQ_INT8,
            fp16_card_native_scheme,
            native_quant_scheme,
            normalize_transformer_quant,
            turing_auto_int8_reason,
        )

        name = getattr(fam, "name", None)
        raw = transformer_quant
        if raw is None or str(raw).strip().lower() in ("", "auto"):
            # Speed off rewrites AUTO to off (``diffusion_speed.SPEED_OFF``).
            if speed_mode is not None and str(speed_mode).strip().lower() == "off":
                return None
            if forces_offload or (
                turing_auto_int8_reason(target, name, base = base) is None
                and small_host_hosted_int8_reason(fam, target, base = base, cache_dir = cache_dir)
                is None
            ):
                return None
            pinned = TQ_INT8
        else:
            pinned = normalize_transformer_quant(raw)
        if native_quant_scheme(target, pinned, family = name) is not None:
            return None
        return fp16_card_native_scheme(target, pinned, family = name)
    except Exception:  # noqa: BLE001 - unanswerable keeps the dense shards in the plan
        return None


def fp16_card_hosted_int8_plan_source(
    fam: Any,
    native_scheme: Optional[str],
    target: Any,
    *,
    base: Optional[str],
    hf_token: Optional[str] = None,
    cache_dir: Optional[str] = None,
    local_files_only: bool = False,
) -> Any:
    """Applies the load's gate and header check, so the plan never drops shards for a file the load refuses."""
    try:
        if (
            not _official_hub_base(fam, base)
            or fp16_card_hosted_int8_reason(fam, native_scheme, target) is None
        ):
            return None
        from .diffusion_denoiser_prequant import denoiser_prequant_source
        from .diffusion_prequant import _planning_min_features, hosted_prequant_refusal
        from .diffusion_rocm_hosted_int8 import rocm_convrot_source
        from .diffusion_transformer_quant import TQ_INT8

        source = denoiser_prequant_source(
            fam,
            TQ_INT8,
            base_repo = base,
            local_files_only = local_files_only,
            hf_token = hf_token,
            cache_dir = cache_dir,
        )
        if source is None or getattr(source, "kind", None) != "repo":
            return None
        convrot = rocm_convrot_source(source)
        if convrot is None:
            return None
        if (
            hosted_prequant_refusal(
                convrot,
                TQ_INT8,
                base = base,
                min_features = _planning_min_features(None),
                cache_dir = cache_dir,
                local_files_only = local_files_only,
            )
            is not None
        ):
            return None
        return convrot
    except Exception:  # noqa: BLE001 - unanswerable keeps the dense shards in the plan
        return None


def fp16_card_hosted_int8_cached(
    fam: Any,
    native_scheme: Optional[str],
    target: Any,
    *,
    base: Optional[str],
    cache_dir: Optional[str] = None,
) -> Optional[str]:
    """The cached hosted file this load will read, or None. Cache only, never the Hub. Never raises."""
    try:
        if (
            not _official_hub_base(fam, base)
            or fp16_card_hosted_int8_reason(fam, native_scheme, target) is None
        ):
            return None
        from .diffusion_denoiser_prequant import denoiser_prequant_source
        from .diffusion_prequant import cached_checkpoint_path
        from .diffusion_rocm_hosted_int8 import rocm_convrot_source
        from .diffusion_transformer_quant import TQ_INT8

        source = denoiser_prequant_source(
            fam, TQ_INT8, base_repo = base, local_files_only = True, cache_dir = cache_dir
        )
        convrot = rocm_convrot_source(source) if source is not None else None
        if convrot is None:
            return None
        path = cached_checkpoint_path(convrot, cache_dir = cache_dir)
        return str(path) if path else None
    except Exception:  # noqa: BLE001 - a prefetch hint only
        return None
