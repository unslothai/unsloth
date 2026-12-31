# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""UNSLOTH_VIDEO_SMALL_HOST=0: no staging, =1: stage all fits; ..._FIT=0: no bf16 mapping or refusal."""

from __future__ import annotations

import gc
import json
import os
import re
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

SMALL_HOST_ENV = "UNSLOTH_VIDEO_SMALL_HOST"
FIT_ENV = "UNSLOTH_VIDEO_SMALL_HOST_FIT"
_MIB = 1024 * 1024
# device bytes the staged load needs above its own weights (CUDA context grows, allocator rounding)
_DEVICE_MARGIN_MIB = 768
# a candidate this small converts in RAM even on a small host
_STAGE_MIN_MIB = 512


def _env() -> str:
    return (os.environ.get(SMALL_HOST_ENV) or "").strip().lower()


def stage_disabled() -> bool:
    return _env() in ("0", "off", "false", "no")


def stage_forced() -> bool:
    return _env() in ("1", "on", "true", "yes", "force")


def fit_enabled() -> bool:
    return (os.environ.get(FIT_ENV) or "").strip().lower() not in ("0", "off", "false", "no")


class HostRamRefusal(RuntimeError):
    """The load cannot fit host RAM even after staging; raised before the pipeline loads."""


def _keep_regex(patterns: Any) -> Optional[Any]:
    pats = [str(p) for p in (patterns or ()) if p]
    if not pats:
        return None
    # transformers' own rule (modeling_utils: ``(^|\.)module($|\.)``)
    return re.compile("|".join(rf"((^|\.){re.escape(p)}($|\.))" for p in pats))


def loaded_mib(cand: Any) -> Optional[int]:
    """MiB once loaded at the half dtype: fp32 tensors halve except ``_keep_in_fp32_modules``."""
    from .diffusion_cast_cache import _shard_header

    parts = getattr(cand, "parts", None) or {}
    keep = _keep_regex(parts.get("keep_in_fp32"))
    # bf16 source loading at float16 (narrow): kept modules widen to fp32
    narrow = parts.get("from") == "bfloat16"
    total = 0
    for shard in getattr(cand, "shards", None) or ():
        header = _shard_header(shard)
        if header is None:
            return None
        for name, entry in header.items():
            if not isinstance(entry, dict):
                continue
            try:
                begin, end = (int(v) for v in entry.get("data_offsets") or (0, 0))
            except (TypeError, ValueError):
                return None
            size = end - begin
            tag = entry.get("dtype")
            if tag == "F64":
                size = size // 4 if keep is None or not keep.search(name) else size // 2
            elif tag == "F32" and (keep is None or not keep.search(name)):
                size //= 2
            elif narrow and tag in ("F16", "BF16") and keep is not None and keep.search(name):
                size *= 2
            total += size
    return -(-total // _MIB)


@dataclass(frozen = True)
class StagePlan:
    engaged: bool
    reason: str
    stage: tuple = ()
    dense_mib: int = 0
    available_mib: Optional[int] = None
    reserve_mib: int = 0
    skipped: dict = field(default_factory = dict)
    split: dict = field(default_factory = dict)
    others_mib: int = 0
    backed: tuple = ()
    host_mib: Optional[int] = None
    refusal: Optional[str] = None


def plan_stage(
    misses: dict,
    *,
    available_mib: Optional[int],
    reserve_mib: int,
    device_free_mib: Optional[int],
    forced: bool = False,
    disabled: bool = False,
    others_mib: int = 0,
    source_castable: Optional[Iterable] = None,
    backable: Optional[dict] = None,
    refuse: bool = False,
    label: str = "this model",
    total_mib: Optional[int] = None,
    instead: Optional[str] = None,
) -> StagePlan:
    """Stage the largest misses until the rest fits host RAM; map ``backable`` while it still overruns."""
    if disabled:
        return StagePlan(False, f"{SMALL_HOST_ENV}=0")
    sizes = {k: int(v) for k, v in misses.items() if v is not None}
    dense = sum(sizes.values())
    others = max(0, int(others_mib or 0))
    backable = {k: int(v) for k, v in (backable or {}).items() if v}
    if not sizes and not backable:
        return StagePlan(False, "no cast-cache miss to convert", dense_mib = 0, others_mib = others)
    if available_mib is None and not forced:
        return StagePlan(False, "host RAM unreadable", dense_mib = dense, others_mib = others)
    beside = f" + {others} MiB of other converted components" if others else ""
    fits = available_mib is not None and dense + others + reserve_mib <= int(available_mib)
    if fits and not forced:
        return StagePlan(
            False,
            f"dense conversion ({dense} MiB{beside}) fits {available_mib} MiB available host RAM",
            dense_mib = dense,
            available_mib = available_mib,
            reserve_mib = reserve_mib,
            others_mib = others,
        )
    stage = []
    skipped = {}
    split = {}
    left = dense
    for name, mib in sorted(sizes.items(), key = lambda kv: (-kv[1], kv[0])):
        if (
            not forced
            and available_mib is not None
            and left + others + reserve_mib <= int(available_mib)
        ):
            break
        if mib < _STAGE_MIN_MIB:
            skipped[name] = "small"
            continue
        card = None if device_free_mib is None else int(device_free_mib) - _DEVICE_MARGIN_MIB
        if card is not None and mib <= card:
            stage.append(name)
            left -= mib
            continue
        # Split: the host share must fit beside the rest of the load's conversions.
        host_room = (
            None
            if available_mib is None
            else int(available_mib) - reserve_mib - others - (left - mib)
        )
        if (
            card is not None
            and (source_castable is None or name in source_castable)
            and card >= _STAGE_MIN_MIB
            and host_room is not None
            and mib - card <= host_room
        ):
            stage.append(name)
            split[name] = card
            left -= mib
            continue
        skipped[name] = (
            f"needs {mib + _DEVICE_MARGIN_MIB} MiB of the card, {device_free_mib} MiB free, and its host share "
            f"does not fit {host_room} MiB"
        )
    why = (
        f"{SMALL_HOST_ENV}=1"
        if forced
        else f"dense conversion needs ~{dense} MiB{beside} + {reserve_mib} MiB reserve of host RAM, "
        f"{available_mib} MiB available"
    )
    # Host RAM keeps the small misses, which are neither staged nor cast from shards, and the others.
    host = sum(sizes[n] for n, w in skipped.items() if w == "small") + (
        left - sum(sizes[n] for n in skipped)
    )
    rest = others
    backed = []
    if available_mib is not None:
        for name, mib in sorted(backable.items(), key = lambda kv: (-kv[1], kv[0])):
            if host + rest + reserve_mib <= int(available_mib):
                break
            backed.append(name)
            rest = max(0, rest - mib)
    host += rest
    refusal = None
    # Refuse only over weights the load would convert in host RAM: with none left, refusing changes nothing.
    if (
        refuse
        and not forced
        and available_mib is not None
        and host > 0
        and host + reserve_mib > int(available_mib)
    ):
        from .diffusion_small_host import _refusal
        refusal = _refusal(host, reserve_mib, available_mib, label, total_mib, instead)
    return StagePlan(
        bool(stage) or bool(backed),
        why,
        tuple(stage),
        dense,
        available_mib,
        reserve_mib,
        skipped,
        split,
        others,
        tuple(backed),
        host,
        refusal,
    )


def _component_dir(cand: Any) -> str:
    return str(Path(cand.config_path).parent)


def _device_load_kwargs(cand: Any, device: Any) -> dict:
    from .diffusion_cast_cache import _load_kwargs

    kwargs = _load_kwargs(cand)
    kwargs.pop("output_loading_info", None)
    kwargs["device_map"] = {"": str(device)}
    return kwargs


def stage_on_device(
    cand: Any,
    device: Any,
    *,
    logger: Any = None,
    cancel_check: Optional[Callable[[], None]] = None,
) -> bool:
    import torch

    from .diffusion_cast_cache import _state_names, save

    t0 = time.perf_counter()
    module = None
    try:
        module = cand.cls.from_pretrained(_component_dir(cand), **_device_load_kwargs(cand, device))
        module.eval()
        if cancel_check is not None:
            cancel_check()
        names = _state_names(module)
        if not names:
            return False
        cand.names = names
        path = save(cand, module, logger = logger, check = cancel_check)
        if logger is not None:
            logger.info(
                "video.small_host: %s staged on %s in %.1f s (%s)",
                cand.component,
                device,
                time.perf_counter() - t0,
                "cast cache written" if path else "not written",
            )
        return bool(path)
    finally:
        module = None
        gc.collect()
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


def _device_free_mib(device: Any) -> Optional[int]:
    try:
        import torch

        dev = torch.device(device)
        if dev.type != "cuda" or not torch.cuda.is_available():
            return None
        from .diffusion_memory import cuda_mem_get_info

        free, _total = cuda_mem_get_info(dev)
        return int(free // _MIB)
    except Exception:  # noqa: BLE001
        return None


def converted_others_mib(
    source: Any,
    cands: list,
    *,
    torch_dtype: Any,
    cache_dir: Optional[str] = None,
    revision: Optional[str] = None,
    skip: Any = (),
) -> int:
    """Host RAM MiB the load converts outside the cast cache; 0 if unreadable."""
    try:
        import torch

        from . import diffusion_cast_cache as cc

        index = cc._read_json(
            cc._cache._local_file(str(source), "model_index.json", cache_dir, revision)
        )
        if not isinstance(index, dict):
            return 0
        names = {c.component for c in cands}
        skip = set(skip or ())
        total = 0
        for component, spec in index.items():
            if component.startswith("_") or component in skip or component in names:
                continue
            if (
                not isinstance(spec, (list, tuple))
                or len(spec) != 2
                or spec[0] not in cc._LIBRARIES
            ):
                continue
            dtype = cc._component_dtype(torch_dtype, component)
            if not cc._is_half(dtype):
                continue
            want = "F16" if dtype == torch.float16 else "BF16"
            for shard in (
                cc._shards_of(str(source), component, cc._STEMS[spec[0]], cache_dir, revision) or ()
            ):
                header = cc._shard_header(shard) or {}
                for name, entry in header.items():
                    if name == "__metadata__" or not isinstance(entry, dict):
                        continue
                    if entry.get("dtype") in ("F16", "BF16") and entry.get("dtype") != want:
                        begin, end = (int(v) for v in entry.get("data_offsets") or (0, 0))
                        total += end - begin
        return -(-total // _MIB)
    except Exception:  # noqa: BLE001 - unpriced, as before
        return 0


@dataclass(frozen = True)
class _Priced:
    plan: StagePlan
    misses: dict
    backable: dict
    # Cached float16 casts and all of theirs: always mapped, else a later load converts them in host RAM.
    premapped: list
    narrow: list
    narrow_mib: dict
    available_mib: Optional[int]
    refuse: bool


def _price(
    cands: list,
    *,
    others_mib: int,
    narrow: Iterable,
    label: str,
    instead: Optional[str],
    ram_mib: tuple,
    device_free_mib: Optional[int],
) -> _Priced:
    from .diffusion_cast_cache import cached_components
    from .diffusion_small_host import host_ram_check_disabled, host_reserve_mib

    cached = set(cached_components(cands))
    misses = {c.component: loaded_mib(c) for c in cands if c.component not in cached}
    fit = fit_enabled() and not stage_disabled()
    names = {c.component for c in cands}
    narrow = [c for c in narrow or () if c.component not in names] if fit else []
    narrow_cached = set(cached_components(narrow))
    narrow_mib = {c.component: loaded_mib(c) for c in narrow}
    backable = {n: v for n, v in narrow_mib.items() if n not in narrow_cached}
    refuse = fit and not host_ram_check_disabled()
    total, available = ram_mib
    plan = plan_stage(
        misses,
        available_mib = available,
        reserve_mib = host_reserve_mib(total),
        device_free_mib = device_free_mib,
        forced = stage_forced(),
        disabled = stage_disabled(),
        others_mib = others_mib,
        source_castable = {c.component for c in cands if getattr(c, "library", None) == "diffusers"},
        backable = backable,
        refuse = refuse,
        label = label,
        total_mib = total,
        instead = instead,
    )
    premapped = sorted(n for n in narrow_mib if n in narrow_cached)
    return _Priced(plan, misses, backable, premapped, narrow, narrow_mib, available, refuse)


def refusal_with_all_ram(
    cands: list,
    *,
    others_mib: int = 0,
    narrow: Iterable = (),
    card_mib: Optional[int] = None,
    label: str = "this model",
    instead: Optional[str] = None,
) -> Optional[str]:
    """What ``stage_misses`` refuses even with all the RAM and the whole card free, so for certain on this PC."""
    from .diffusion_small_host import host_ram_mib

    if not cands and not narrow:
        return None
    total, _available = host_ram_mib()
    if not total:
        return None
    return _price(
        cands,
        others_mib = others_mib,
        narrow = narrow,
        label = label,
        instead = instead,
        ram_mib = (total, total),
        device_free_mib = card_mib,
    ).plan.refusal


def stage_misses(
    cands: list,
    device: Any,
    *,
    logger: Any = None,
    cancel_check: Optional[Callable[[], None]] = None,
    others_mib: int = 0,
    narrow: Iterable = (),
    label: str = "this model",
    instead: Optional[str] = None,
) -> list:
    """Stages cands a dense load would not fit; raises HostRamRefusal if host RAM is still short."""
    if (not cands and not narrow) or device is None:
        return []
    try:
        import torch

        if torch.device(device).type != "cuda":
            return []
        from .diffusion_small_host import host_ram_mib

        ram = host_ram_mib()
        priced = _price(
            cands,
            others_mib = others_mib,
            narrow = narrow,
            label = label,
            instead = instead,
            ram_mib = ram,
            device_free_mib = _device_free_mib(device),
        )
        plan, misses, backable = priced.plan, priced.misses, priced.backable
        narrow, premapped = priced.narrow, priced.premapped
        available, refuse = priced.available_mib, priced.refuse
        if logger is not None and (plan.engaged or plan.skipped or misses or plan.refusal):
            logger.info(
                "video.small_host: engaged=%s (%s); stage=%s%s%s",
                plan.engaged,
                plan.reason,
                list(plan.stage),
                f" skipped={json.dumps(plan.skipped)}" if plan.skipped else "",
                f" mapped={list(plan.backed)} host={plan.host_mib} MiB" if plan.backed else "",
            )
        if premapped and logger is not None:
            logger.info(
                "video.small_host: mapping cached float16 casts of %s (~%d MiB not converted in host RAM)",
                premapped,
                sum(int(priced.narrow_mib[n] or 0) for n in premapped),
            )
        if plan.refusal is not None:
            if logger is not None:
                logger.error("video.small_host: refusing load: %s", plan.refusal)
            raise HostRamRefusal(plan.refusal)
        done = list(premapped)
        by_name = {c.component: c for c in cands}
        from .diffusion_cast_cache import save_from_source

        for name in plan.stage:
            if cancel_check is not None:
                cancel_check()
            if plan.split.get(name):
                # accelerate's cpu offload returns the host share as meta tensors, so cast from the source shards.
                t0 = time.perf_counter()
                if save_from_source(by_name[name], logger = logger, check = cancel_check) is not None:
                    done.append(name)
                    if logger is not None:
                        logger.info(
                            "video.small_host: %s cast written from its source shards in %.1f s (host RAM: one "
                            "tensor at a time); the load maps it",
                            name,
                            time.perf_counter() - t0,
                        )
                continue
            if stage_on_device(by_name[name], device, logger = logger, cancel_check = cancel_check):
                done.append(name)
        if plan.skipped and not stage_disabled():
            # Runs even when nothing was staged: a lone DiT too big for the card needs its cast written from shards.
            for name, why in plan.skipped.items():
                if name not in by_name or why == "small":
                    continue
                if cancel_check is not None:
                    cancel_check()
                t0 = time.perf_counter()
                if save_from_source(by_name[name], logger = logger, check = cancel_check) is not None:
                    done.append(name)
                    if logger is not None:
                        logger.info(
                            "video.small_host: %s cast written from its source shards in %.1f s (host RAM: one "
                            "tensor at a time); the load maps it",
                            name,
                            time.perf_counter() - t0,
                        )
        by_narrow = {c.component: c for c in narrow}
        for name in plan.backed:
            if cancel_check is not None:
                cancel_check()
            t0 = time.perf_counter()
            if save_from_source(by_narrow[name], logger = logger, check = cancel_check) is not None:
                done.append(name)
                if logger is not None:
                    logger.info(
                        "video.small_host: %s float16 cast written from its bf16 shards in %.1f s (host RAM: one "
                        "tensor at a time); the load maps it",
                        name,
                        time.perf_counter() - t0,
                    )
        if refuse and available is not None and plan.host_mib is not None:
            # Re-price on what was actually staged or written: a failed one converts in host RAM after all.
            planned = set(plan.stage) | {
                n for n, w in plan.skipped.items() if w != "small" and n in misses
            }
            host = plan.host_mib + sum(misses[n] or 0 for n in planned if n not in done)
            host += sum(backable[n] for n in plan.backed if n not in done)
            if host > plan.host_mib and host + plan.reserve_mib > int(available):
                from .diffusion_small_host import _refusal

                why = _refusal(host, plan.reserve_mib, available, label, ram[0], instead)
                if logger is not None:
                    logger.error("video.small_host: refusing load: %s", why)
                raise HostRamRefusal(why)
        return done
    except HostRamRefusal:
        raise
    except Exception as exc:  # noqa: BLE001 - the dense load still runs
        if cancel_check is not None:
            cancel_check()
        if logger is not None:
            logger.warning(
                "video.small_host: staging skipped (%s: %s)", type(exc).__name__, str(exc)[:200]
            )
        return []


def mapped_encoder_decision(
    source: Any,
    dtype: Any,
    *,
    device: str,
    cache_dir: Optional[str] = None,
    revision: Optional[str] = None,
    skip: Iterable = (),
    label: str = "this model",
    logger: Any = None,
) -> Any:
    """For a single-file denoiser: the bf16 encoders stay in their files when a float16 copy would not fit RAM."""
    import torch

    if dtype is not torch.float16 or stage_disabled() or not fit_enabled():
        return None
    from .diffusion_prequant_cache import _local_file
    from .diffusion_small_host import (
        decide_small_host,
        host_commit_mib,
        host_ram_mib,
        stored_components,
    )

    index = _local_file(str(source), "model_index.json", cache_dir, revision)
    if index is None:
        return None
    skip = set(skip)
    encoders = {
        # T5's fp32 layers stay in the file as well
        name: replace(comp, kept_fp32_mib = 0)
        for name, comp in stored_components(Path(index).parent).items()
        if name.startswith("text_encoder") and name not in skip
    }
    total, available = host_ram_mib()
    decision = decide_small_host(
        encoders,
        dtype,
        device = device,
        host_total_mib = total,
        host_available_mib = available,
        host_commit_mib = host_commit_mib(),
    )
    if not decision.engaged:
        return None
    if decision.refuse:
        if logger is not None:
            logger.error("video.small_host: refusing load: %s", decision.refuse)
        raise HostRamRefusal(decision.refuse.replace("this model", label, 1))
    if logger is not None:
        logger.info(
            "video.small_host: %s kept in the bf16 files (%s)",
            ", ".join(sorted(decision.storage_dtypes)),
            decision.reason,
        )
    return decision


def cast_mapped_encoders_(
    pipe: Any,
    decision: Any,
    dtype: Any,
    *,
    resident_device: Any = None,
    logger: Any = None,
) -> None:
    """Run before the memory plan places the encoders: each layer turns float16 on the card."""
    from .diffusion_small_host import cast_resident_, prepare_streamed_encoder_
    for name in decision.storage_dtypes:
        module = getattr(pipe, name, None)
        if module is None:
            continue
        if resident_device is not None:
            cast_resident_(module, resident_device, dtype)
            continue
        mib = prepare_streamed_encoder_(module, dtype, map_kept = True)
        if logger is not None:
            logger.info("video.small_host: %s casts %d MiB layer by layer", name, mib)
