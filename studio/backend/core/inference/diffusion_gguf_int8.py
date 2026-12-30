# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""On NVIDIA bf16 cards, auto runs image GGUFs of 4 bits or less as INT8 if no hosted INT8 file is on disk."""

from __future__ import annotations

import os
import re
import sys
import threading
import time
import weakref
from typing import Any, Callable, Optional

GGUF_INT8_ENV = "UNSLOTH_DIFFUSION_GGUF_INT8"
# INT8 adds little error up to 4 bits; wider files lose more.
MAX_GGUF_BITS = 4
# Add a family only after comparing its pictures with bf16.
FAMILIES = frozenset(
    {
        "flux.3-klein",
        "flux.3-klein-base",
        "flux.2-klein",
        "qwen-image-2.1",
        "z-image",
        "qwen-image",
        "qwen-image-edit",
        "flux.1",
        "flux.1-kontext",
    }
)
# Their INT8 builds have no rotation table; ``diffusion_gguf_w8a8.mark`` rotates.
ROTATED_BY_THE_ROUTE = frozenset({"qwen-image", "qwen-image-edit", "flux.1", "flux.1-kontext"})
NOT_COMPARED = frozenset({"nvidia/Qwen-Image-Flash"})
# Krea-dev: pictures not compared. schnell: 4 steps save less than each start's kernel checks cost.
NOT_COMPARED_NAMES = {"flux.1": ("krea", "schnell")}
# Family's only compared release; others run as stored.
COMPARED_RELEASE = {"qwen-image-edit": "qwen-image-edit-2511"}
STORED_FOR_LORA_REASON = "a LoRA is on, so the GGUF file runs as stored"
FIRST_START_REASON = (
    "the first load with this card, driver and PyTorch runs the GGUF file as stored. Studio checks its INT8 kernels "
    "after the first picture and then uses them"
)
REFUSED_REASON = "this card has no INT8 kernels for it, so the GGUF file runs as stored"
ALLOWED_ATTR = "_unsloth_gguf_int8_allowed"


def enabled() -> bool:
    raw = (os.environ.get(GGUF_INT8_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def narrow_enough(gguf_filename: Optional[str]) -> bool:
    from .diffusion_gguf_route import _GGUF_BITS_RE, gguf_quant_token

    token = gguf_quant_token(gguf_filename)
    match = _GGUF_BITS_RE.match((token or "").removeprefix("UD-"))
    return match is not None and int(match.group(1)) <= MAX_GGUF_BITS


def takes(
    fam: Any,
    target: Any,
    gguf_filename: Optional[str],
    base_repo: Optional[str],
    *names: Optional[str],
) -> bool:
    """A klein 9B KV or Krea-dev file can have the stock base_repo: names must carry its own repo and base."""
    import torch

    from .diffusion_families import family_pipeline_class, named_variant_base

    family = getattr(fam, "name", None)
    return bool(
        enabled()
        and getattr(target, "device", None) == "cuda"
        and getattr(target, "backend", "cuda") == "cuda"
        and getattr(target, "dtype", None) == torch.bfloat16
        and not getattr(fam, "single_file_is_pipeline", False)
        and family in FAMILIES
        and not any(
            named_variant_base(fam, n) in NOT_COMPARED for n in (base_repo, gguf_filename, *names)
        )
        and not _kept_out_by_name(fam, base_repo, gguf_filename, *names)
        and family_pipeline_class(fam, base_repo, gguf_filename, *names)
        == getattr(fam, "pipeline_class", None)
        and _compared_release(family, gguf_filename, *filter(_names_a_release, names), base_repo)
        and _rotated(family)
        and narrow_enough(gguf_filename)
    )


def _kept_out_by_name(fam: Any, *names: Optional[str]) -> bool:
    from .diffusion_families import _first_variant, canonical_base
    from .family_name_match import model_identity

    keys = NOT_COMPARED_NAMES.get(fam.name, ())
    # A dev file with an unreadable model card gets the default base, schnell.
    own = tuple(n for n in names if canonical_base(n) != fam.base_repo)
    if _first_variant(fam.transformer_config_variants, own):
        names = own
    return any(key in model_identity(name).lower() for name in names for key in keys)


def _fold(text: Optional[str]) -> str:
    return "".join(c for c in (text or "").lower() if c.isalnum())


def _names_a_release(name: Optional[str]) -> bool:
    """A repo or folder without a release (Qwen-Image-Edit-Rapid-AIO-GGUF) leaves the answer to the base."""
    return re.search(r"qwenimage[a-z]*2[5-9]\d\d", _fold(name)) is not None


def _compared_release(family: Optional[str], *names: Optional[str]) -> bool:
    release = COMPARED_RELEASE.get(family)
    if release is None:
        return True
    named = next((_fold(n) for n in names if "qwenimage" in _fold(n)), "")
    return _fold(release) in named


def _rotated(family: Optional[str]) -> bool:
    from .diffusion_transformer_quant import (
        INT8_CONVROT_ENV,
        TQ_INT8,
        convrot_spec_for_scheme,
        int8_convrot_enabled,
    )
    if family in ROTATED_BY_THE_ROUTE:
        switch = (os.environ.get(INT8_CONVROT_ENV) or "").strip().lower()
        return switch not in ("0", "off", "false", "no")
    return bool(int8_convrot_enabled(family) and convrot_spec_for_scheme(TQ_INT8, family)[0])


def reason(gguf_filename: Optional[str]) -> str:
    from .diffusion_gguf_route import gguf_quant_token
    token = gguf_quant_token(gguf_filename)
    return (
        f"the GGUF file{f' ({token})' if token else ''} stays as stored and each layer is turned into INT8 as it is "
        "used, which is faster. Set Precision to Off to run it as stored"
    )


def allow(pipe: Any) -> None:
    pipe.__dict__[ALLOWED_ATTR] = True


_CHECKED: set = set()
_SOURCES = (
    "diffusion_gguf_w8a8.py",
    "diffusion_gguf_rotq_triton.py",
    "diffusion_native_w8a8_cuda.py",
    "diffusion_int8_gemm.py",
)
_HELD_ATTR = "_unsloth_gguf_int8_held"  # [(Linear, its mark)] of a load that waits for the check


def _store() -> Any:
    from .diffusion_probe_cache import Namespace
    return Namespace("gguf_int8", _SOURCES)


def checked(target: Any) -> bool:
    from . import diffusion_gguf_w8a8 as w8a8
    try:
        index = w8a8._card_index(target)
        return index in _CHECKED or _store().get(f"cuda:{index}", "checked") is True
    except Exception:  # noqa: BLE001 - unknown: not checked
        return False


def _note_checked(index: int) -> None:
    _CHECKED.add(index)
    _store().put(f"cuda:{index}", "checked", True)


def multiply_in_int8(
    pipe: Any,
    family: Any,
    target: Any,
    speed_applied: dict,
    logger: Any = None,
) -> bool:
    if not getattr(pipe, "__dict__", {}).get(ALLOWED_ATTR) or not speed_applied.get(
        "compiled_dequant"
    ):
        return False
    from . import diffusion_gguf_w8a8 as w8a8

    transformer, name = getattr(pipe, "transformer", None), getattr(family, "name", None)
    if checked(target):
        marked = w8a8.install(transformer, family, target, families = (name,), logger = logger)
        if marked:
            speed_applied[w8a8.SPEED_OPTIM] = True
        return bool(marked)
    try:
        if transformer is not None and w8a8._refusal(family, target, None) is None:
            w8a8.mark(transformer, name)
            pipe.__dict__[_HELD_ATTR] = [
                (m, getattr(m, w8a8._MARK)) for m in w8a8._marked(transformer)
            ]
            w8a8.unmark(transformer)
    except Exception as exc:  # noqa: BLE001 - a faster multiply only
        w8a8.unmark(transformer)
        pipe.__dict__.pop(_HELD_ATTR, None)
        if logger is not None:
            logger.info("diffusion.gguf_w8a8: bf16 multiply kept (%s)", exc)
    return False


def speed_optim() -> str:
    from .diffusion_gguf_w8a8 import SPEED_OPTIM
    return SPEED_OPTIM


def waits_for_check(pipe: Any) -> bool:
    return bool(getattr(pipe, "__dict__", {}).get(_HELD_ATTR))


IDLE_CHECK_S = 3.0
# A kernel compiling at Generate finishes beside the picture, so few at a time.
IDLE_BUILD_THREADS = 2


def _training() -> bool:
    """Never constructs a service; an unreadable one counts as busy."""
    try:
        for module, attr, probe in (
            ("core.training.training", "_training_backend", "is_training_active"),
            ("core.training.diffusion_training_service", "_service", "is_active"),
        ):
            service = getattr(sys.modules.get(module), attr, None)
            if service is not None and getattr(service, probe)():
                return True
    except Exception:  # noqa: BLE001
        return True
    return False


def check_on_idle(
    pipe: Any,
    target: Any,
    lock: Any,
    *,
    renders: Callable[[], int],
    engaged: Callable[[], None],
    refused: Callable[[], None] = lambda: None,
    logger: Any = None,
) -> Any:
    """Once idle, on a thread: builds run without the render lock, checks hold it."""
    from core.rag.conversation_archive import inference_holders

    from .diffusion_vae_fold_race import _last_request, _lower_thread_priority, studio_busy

    held = weakref.ref(pipe)
    del pipe
    # a chat run goes on after its request ended
    stopped = lambda: (  # noqa: E731
        held() is None or inference_holders() > 0 or studio_busy() or _training()
    )

    def idle() -> bool:
        quiet = time.monotonic()
        while held() is not None:
            time.sleep(0.25)
            if stopped() or renders() < 1:
                quiet = time.monotonic()
            elif time.monotonic() - max(quiet, _last_request()) >= IDLE_CHECK_S:
                return True
        return False

    def run() -> None:
        _lower_thread_priority()
        spent = [0.0]
        try:
            while idle():
                start = time.perf_counter()
                done = _check(held, target, lock, stopped, engaged, refused, spent, logger)
                spent[0] += time.perf_counter() - start
                if done:
                    return
        except Exception as exc:  # noqa: BLE001 - a faster multiply only: the next load checks
            if logger is not None:
                logger.info("diffusion.gguf_w8a8: the check on idle time failed (%s)", exc)

    thread = threading.Thread(target = run, name = "unsloth-gguf-int8-check", daemon = True)
    thread.start()
    return thread


def _check(
    held: Any,
    target: Any,
    lock: Any,
    stopped: Callable[[], bool],
    engaged: Callable[[], None],
    refused: Callable[[], None],
    spent: list,
    logger: Any,
) -> bool:
    from . import diffusion_gguf_rotq_triton as gguf_rotq
    from . import diffusion_gguf_w8a8 as w8a8
    from . import diffusion_native_w8a8_cuda as cuda_rotq
    from .diffusion_cuda_graph import hold_device_off_capture
    from .diffusion_triton_build import CheckStopped, KernelsFirst, stop_point

    start, index, longest = time.perf_counter(), w8a8._card_index(target), [0.0]

    def marks() -> list:
        # read at each use: a local list would keep an unloaded model on the card
        return getattr(held(), "__dict__", {}).get(_HELD_ATTR) or []

    count = len(marks())
    if not count:
        return True

    def locked(step: Callable[[], Any]) -> Any:
        while True:
            try:
                return under_lock(step)
            except KernelsFirst as first:
                jobs = first.jobs
            cuda_rotq.build_first(index, jobs, stopped, IDLE_BUILD_THREADS)

    def under_lock(step: Callable[[], Any]) -> Any:
        if stopped() or not lock.acquire(blocking = False):
            raise CheckStopped
        try:
            with hold_device_off_capture(index) as safe:
                if not safe:
                    raise CheckStopped
                value, held_s = cuda_rotq.eager_check(index, stopped, step)
                longest[0] = max(longest[0], held_s)
                return value
        finally:
            lock.release()

    def convert_and_engage() -> Optional[str]:
        why = w8a8._multiply_refusal(index)
        if why is None:
            gguf_rotq.prepare([module for module, _mark in marks()], index)
        _note_checked(index)
        stop_point()  # a request that came meanwhile renders on the model as found
        pipe = held()
        if pipe is not None:
            waiting = pipe.__dict__.pop(_HELD_ATTR, None) or ()
            if why is None:
                for module, mark in waiting:
                    setattr(module, w8a8._MARK, mark)
                engaged()
            else:
                refused()
        return why

    try:
        cuda_rotq._prebuild(index, stopped, IDLE_BUILD_THREADS)
        builds = gguf_rotq.start_builds(
            [module for module, _mark in marks()], index, stopped, IDLE_BUILD_THREADS
        )
        if builds is not None:
            builds.shutdown(wait = True)
        if stopped() or not cuda_rotq.first_checks(index, lambda: stopped() or lock.locked()):
            raise CheckStopped
        if not locked(lambda: cuda_rotq.eager_route_ready(index)):
            cuda_rotq.build_eager_tile(index, stopped, IDLE_BUILD_THREADS)
        why = locked(convert_and_engage)
    except CheckStopped:
        if logger is not None:
            logger.info(
                "diffusion.gguf_w8a8: the check on idle time gave way after %.1f s, it goes on at the next idle time",
                time.perf_counter() - start,
            )
        return False
    if logger is not None:
        logger.info(
            "diffusion.gguf_w8a8: INT8 multiply checked on idle time in %.1f s (longest step %.2f s)%s",
            spent[0] + time.perf_counter() - start,
            longest[0],
            f": {why}" if why else f", {count} GGUF linears multiply in INT8 from here on",
        )
    return True
