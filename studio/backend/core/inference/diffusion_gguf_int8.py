# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto runs a 4-bit (or narrower) GGUF image denoiser through the INT8 ConvRot kernels on an NVIDIA bf16 card when the
hosted INT8 file is not on disk: every multiply turns its packed weight into rotated INT8 rows (``diffusion_gguf_w8a8``).
The packed weights stay the only stored copy, so memory, streaming and LoRAs work as before.

The kernels are checked once per card, driver and PyTorch. No load or render waits for that: the first load of an
install runs the file as stored and ``check_on_idle`` follows. UNSLOTH_DIFFUSION_GGUF_INT8=0 turns it off."""

from __future__ import annotations

import os
import threading
import time
import weakref
from typing import Any, Callable, Optional

GGUF_INT8_ENV = "UNSLOTH_DIFFUSION_GGUF_INT8"
# Output error of one FLUX.3 klein Linear against its bf16 weight, GGUF -> the same GGUF through INT8: Q3_K 0.153 -> 0.154,
# Q4_K 0.076 -> 0.077, Q5_K 0.037 -> 0.039, Q6_K 0.019 -> 0.022.
MAX_GGUF_BITS = 4
# Pictures compared with the bf16 model on 8 prompts, at most 0.015 LPIPS behind the stored GGUF. Add a family after that.
FAMILIES = frozenset({"flux.3-klein", "z-image"})
STORED_FOR_LORA_REASON = "a LoRA is on, so the GGUF file runs as stored"
FIRST_START_REASON = (
    "the first load with this card, driver and PyTorch runs the GGUF file as stored. Studio checks its INT8 kernels "
    "after the first picture and then uses them"
)
ALLOWED_ATTR = "_unsloth_gguf_int8_allowed"


def enabled() -> bool:
    raw = (os.environ.get(GGUF_INT8_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def narrow_enough(gguf_filename: Optional[str]) -> bool:
    from .diffusion_gguf_route import _GGUF_BITS_RE, gguf_quant_token

    token = gguf_quant_token(gguf_filename)
    match = _GGUF_BITS_RE.match((token or "").removeprefix("UD-"))
    return match is not None and int(match.group(1)) <= MAX_GGUF_BITS


def takes(fam: Any, target: Any, gguf_filename: Optional[str], base_repo: Optional[str]) -> bool:
    import torch

    from .diffusion_families import family_prequant_repo
    from .diffusion_transformer_quant import TQ_INT8, convrot_spec_for_scheme, int8_convrot_enabled

    family = getattr(fam, "name", None)
    return bool(
        enabled()
        and getattr(target, "device", None) == "cuda"
        and getattr(target, "backend", "cuda") == "cuda"
        and getattr(target, "dtype", None) == torch.bfloat16
        and not getattr(fam, "single_file_is_pipeline", False)
        and family in FAMILIES
        # Z-Image: the undistilled base is another model than Turbo, and its pictures were not compared
        and family_prequant_repo(fam, TQ_INT8, base_repo) is not None
        # unrotated INT8 costs accuracy, so only the families with a rotated table
        and int8_convrot_enabled(family)
        and convrot_spec_for_scheme(TQ_INT8, family)[0]
        and narrow_enough(gguf_filename)
    )


def reason(gguf_filename: Optional[str]) -> str:
    from .diffusion_gguf_route import gguf_quant_token
    token = gguf_quant_token(gguf_filename)
    return (
        f"the GGUF file{f' ({token})' if token else ''} stays as stored and each layer is turned into INT8 as it is "
        "used, which is faster. Set Precision to Off to run it as stored"
    )


def allow(pipe: Any) -> None:
    """This load may turn its packed weights into INT8 at every multiply (``multiply_in_int8``)."""
    pipe.__dict__[ALLOWED_ATTR] = True


_CHECKED: set = set()  # card indexes whose per-multiply kernels were checked in this process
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
    """Whether this install checked the INT8 kernels on this card (same driver, PyTorch and switches). The first load
    does not: the check takes 5 to 21 s there, so that load runs the file as stored and ``check_on_idle`` follows."""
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
    """After a speed layer: marks the packed Linears of an ``allow``ed pipe once the compiled dequant is in. On a
    card this install has not checked, the marks wait on the pipe for ``check_on_idle`` and this load starts as stored."""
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
# A kernel that is compiling when Generate is clicked compiles to its end beside the picture: few at a time.
IDLE_BUILD_THREADS = 2


def check_on_idle(
    pipe: Any,
    target: Any,
    lock: Any,
    *,
    renders: Callable[[], int],
    engaged: Callable[[], None],
    logger: Any = None,
) -> Any:
    """Checks the per-multiply kernels once Studio had nothing to do for ``IDLE_CHECK_S`` after the first picture. They
    compile without the render ``lock``; the short checks hold it, end between two kernels when a request comes, and go
    on at the next idle time. A pipe that waits for them multiplies in INT8 from then on (``engaged``). Returns the thread.
    """
    from .diffusion_vae_fold_race import _last_request, _lower_thread_priority, studio_busy

    held = weakref.ref(pipe)
    del pipe
    stopped = lambda: held() is None or studio_busy()  # noqa: E731

    def idle() -> bool:
        quiet = time.monotonic()
        while held() is not None:
            time.sleep(0.25)
            if studio_busy() or renders() < 1:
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
                done = _check(held, target, lock, stopped, engaged, spent, logger)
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
    spent: list,
    logger: Any,
) -> bool:
    """One idle spell of the check; False when a request ended it. What passed is kept (on disk or in this process)."""
    from . import diffusion_gguf_rotq_triton as gguf_rotq
    from . import diffusion_gguf_w8a8 as w8a8
    from . import diffusion_native_w8a8_cuda as cuda_rotq
    from .diffusion_cuda_graph import hold_device_off_capture
    from .diffusion_triton_build import CheckStopped, KernelsFirst, stop_point

    start, index, longest = time.perf_counter(), w8a8._card_index(target), [0.0]
    marks = getattr(held(), "__dict__", {}).get(_HELD_ATTR) or []
    if not marks:
        return True
    linears = [module for module, _mark in marks]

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
            gguf_rotq.prepare(linears, index)
        _note_checked(index)
        stop_point()  # a request that came meanwhile renders all its pictures the way it found the model
        pipe = held()
        if pipe is not None:
            pipe.__dict__.pop(_HELD_ATTR, None)
            if why is None:
                for module, mark in marks:
                    setattr(module, w8a8._MARK, mark)
                engaged()
        return why

    try:
        # compiled beside whatever comes, on their own threads: a request only keeps the rest from starting
        cuda_rotq._prebuild(index, stopped, IDLE_BUILD_THREADS)
        builds = gguf_rotq.start_builds(linears, index, stopped, IDLE_BUILD_THREADS)
        if builds is not None:
            builds.shutdown(wait = True)
        if stopped() or not cuda_rotq.first_checks(index, stopped):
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
            f": {why}" if why else f", {len(marks)} GGUF linears multiply in INT8 from here on",
        )
    return True
