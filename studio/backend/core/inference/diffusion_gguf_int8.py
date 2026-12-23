# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto runs a 4-bit (or narrower) GGUF denoiser through the INT8 ConvRot kernels on an NVIDIA bf16 card when the
hosted INT8 file is not on disk. One of two ways per load, never both:

- once at load, where the larger INT8 weights and the text encoder stay on the card together: each Linear is dequantised
  on the card and requantised from the user's own file, one at a time (no download, no dense copy of the model);
- at every multiply (``diffusion_gguf_w8a8``) otherwise, and with a LoRA: the packed weights stay the only stored copy.

UNSLOTH_DIFFUSION_GGUF_INT8=0 turns both off, =step always takes the second, =load allows the first for every family."""

from __future__ import annotations

import contextvars
import functools
import os
import threading
import time
import weakref
from typing import Any, Callable, Optional

GGUF_INT8_ENV = "UNSLOTH_DIFFUSION_GGUF_INT8"
# Output error of one FLUX.3 klein Linear against its bf16 weight, GGUF -> the same GGUF through INT8: Q3_K 0.153 -> 0.154,
# Q4_K 0.076 -> 0.077, Q5_K 0.037 -> 0.039, Q6_K 0.019 -> 0.022.
MAX_GGUF_BITS = 4


def enabled() -> bool:
    raw = (os.environ.get(GGUF_INT8_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


# Converted once at load by default: measured against bf16 on 8 prompts. Z-Image-Turbo lost 0.018 LPIPS to its GGUF that
# way (limit 0.015) and nothing at every multiply; a family without a measurement takes the multiply too.
LOAD_FAMILIES = frozenset({"flux.3-klein"})
# Layers that see only the prompt (32 rows): the multiply leaves them in bf16 (``MIN_ROWS``), so the load does too.
_BF16_AT_LOAD = {"z-image": ("cap_embedder.", "context_refiner.")}


def steps_only(family: Any) -> bool:
    raw = (os.environ.get(GGUF_INT8_ENV) or "").strip().lower()
    return raw == "step" or (raw != "load" and getattr(family, "name", None) not in LOAD_FAMILIES)


def load_filter(
    family: Optional[str], filter_fn: Callable[[Any, str], bool]
) -> Callable[[Any, str], bool]:
    """``filter_fn`` without the layers this family keeps in bf16 when it is converted at load."""
    keep = _BF16_AT_LOAD.get(family, ())
    return lambda module, name: not name.startswith(keep) and filter_fn(module, name)


def narrow_enough(gguf_filename: Optional[str]) -> bool:
    from .diffusion_gguf_route import _GGUF_BITS_RE, gguf_quant_token

    token = gguf_quant_token(gguf_filename)
    match = _GGUF_BITS_RE.match((token or "").removeprefix("UD-"))
    return match is not None and int(match.group(1)) <= MAX_GGUF_BITS


def takes(fam: Any, scheme: Optional[str], target: Any, gguf_filename: Optional[str]) -> bool:
    import torch

    from .diffusion_transformer_quant import TQ_INT8, convrot_spec_for_scheme, int8_convrot_enabled

    family = getattr(fam, "name", None)
    return bool(
        enabled()
        and scheme == TQ_INT8
        and getattr(target, "device", None) == "cuda"
        and getattr(target, "backend", "cuda") == "cuda"
        and getattr(target, "dtype", None) == torch.bfloat16
        and not getattr(fam, "single_file_is_pipeline", False)
        # unrotated INT8 costs accuracy, so only the families with a rotated table
        and int8_convrot_enabled(family)
        and convrot_spec_for_scheme(scheme, family)[0]
        and narrow_enough(gguf_filename)
    )


def reason(gguf_filename: Optional[str]) -> str:
    from .diffusion_gguf_route import gguf_quant_token
    token = gguf_quant_token(gguf_filename)
    return (
        f"the GGUF file{f' ({token})' if token else ''} runs as INT8, which is faster. A LoRA loads the same file "
        "again and runs a little slower. Set Precision to Off to run it as stored"
    )


STORED_FOR_LORA_REASON = "a LoRA is on, so the GGUF file runs as stored"
STEPS_ATTR = "_unsloth_gguf_int8_steps"


def steps_reason(gguf_filename: Optional[str]) -> str:
    from .diffusion_gguf_route import gguf_quant_token
    token = gguf_quant_token(gguf_filename)
    return (
        f"the GGUF file{f' ({token})' if token else ''} stays as stored and each layer is turned into INT8 as it is "
        "used, which is faster. Set Precision to Off to run it as stored"
    )


FIRST_START_REASON = (
    "the first load with this card, driver and PyTorch runs the GGUF file as stored. Studio checks its INT8 kernels "
    "after the first picture and then uses them"
)


def allow_steps(pipe: Any) -> None:
    """This load may turn its packed weights into INT8 at every multiply (``multiply_in_int8``)."""
    pipe.__dict__[STEPS_ATTR] = True
    if _WANTS_LOAD.get():
        pipe.__dict__[WANTED_ATTR] = _LOAD_CALL.get()


# This load would be converted once, if that were compiled already (``diffusion_gguf_int8_prepare``).
WANTED_ATTR = "_unsloth_gguf_int8_wanted_call"
_WANTS_LOAD: contextvars.ContextVar = contextvars.ContextVar("_gguf_int8_wants", default = False)


def load_is_prepared(family: Any, target: Any) -> bool:
    """Whether a load may convert now: kernels checked, compile stored. If not, this load asks for it on idle time."""
    from .diffusion_gguf_int8_prepare import ready

    fine = checked(target) and ready(family, target)
    _WANTS_LOAD.set(not fine)
    return fine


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
    """After a speed layer: marks the packed Linears of an ``allow_steps`` pipe once the compiled dequant is in. On a
    card this install has not checked, the marks wait on the pipe for ``check_on_idle`` and this load starts as stored."""
    if not getattr(pipe, "__dict__", {}).get(STEPS_ATTR) or not speed_applied.get(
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


def wants_load(pipe: Any) -> bool:
    return getattr(pipe, "__dict__", {}).get(WANTED_ATTR) is not None


def first_start(pipe: Any, target: Any) -> bool:
    """This load would use an INT8 path, but the install has not checked the kernels on this card yet."""
    return bool(getattr(pipe, "__dict__", {}).get(STEPS_ATTR)) and not checked(target)


IDLE_CHECK_S = 3.0


def check_on_idle(
    pipe: Any,
    target: Any,
    lock: Any,
    *,
    renders: Callable[[], int],
    engaged: Callable[[], None],
    family: Any = None,
    logger: Any = None,
) -> Any:
    """Checks the per-multiply kernels once Studio had nothing to do for ``IDLE_CHECK_S`` after the first picture. They
    compile without the render ``lock``; the short checks hold it, end between two kernels when a request comes, and go
    on at the next idle time. A pipe that waits for them multiplies in INT8 from then on (``engaged``). Then a load that
    could be converted once has that compiled ahead. Returns the thread."""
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
        spent, done = [0.0], False
        try:
            while idle():
                start = time.perf_counter()
                done = done or _check(held, target, lock, stopped, engaged, spent, logger)
                spent[0] += time.perf_counter() - start
                if done and _prepare_load(held, family, target, stopped, logger):
                    return
        except Exception as exc:  # noqa: BLE001 - a faster multiply only: the next load checks
            if logger is not None:
                logger.info("diffusion.gguf_w8a8: the check on idle time failed (%s)", exc)

    thread = threading.Thread(target = run, name = "unsloth-gguf-int8-check", daemon = True)
    thread.start()
    return thread


def _prepare_load(
    held: Any, family: Any, target: Any, stopped: Callable[[], bool], logger: Any
) -> bool:
    from . import diffusion_gguf_int8_prepare as prepare
    call = getattr(held(), "__dict__", {}).get(WANTED_ATTR)
    return call is None or prepare.build(call, family, target, stopped, logger)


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
    from .diffusion_triton_build import CheckStopped, stop_point

    start, index, longest = time.perf_counter(), w8a8._card_index(target), [0.0]
    marks = getattr(held(), "__dict__", {}).get(_HELD_ATTR) or []
    if not marks and checked(target):
        return True
    linears = [module for module, _mark in marks]

    def locked(step: Callable[[], Any]) -> Any:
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
        if why is None and linears:
            gguf_rotq.prepare(linears, index)
        _note_checked(index)
        stop_point()  # a request that came meanwhile renders all its pictures the way it found the model
        pipe = held()
        if pipe is not None:
            pipe.__dict__.pop(_HELD_ATTR, None)
            if why is None and marks:
                for module, mark in marks:
                    setattr(module, w8a8._MARK, mark)
                engaged()
        return why

    try:
        # compiled beside whatever comes, on their own threads: a request only keeps the rest from starting
        cuda_rotq._prebuild(index, stopped)
        builds = gguf_rotq.start_builds(linears, index, stopped) if linears else None
        if builds is not None:
            builds.shutdown(wait = True)
        if not locked(lambda: cuda_rotq.eager_route_ready(index)):
            cuda_rotq.build_eager_tile(index, stopped)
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
            f": {why}"
            if why
            else f", {len(marks)} GGUF linears multiply in INT8 from here on"
            if marks
            else "",
        )
    return True


LOAD_CALL_ATTR = "_unsloth_gguf_int8_load_call"
_LOAD_CALL: contextvars.ContextVar = contextvars.ContextVar("_gguf_int8_load_call", default = None)
# this request only: the cancel token of a finished load, and the adapters a later request brings itself
_NOT_REPLAYED = ("_load_token", "loras", "_gguf_as_stored")


def remember_load_call(method: Callable[..., Any]) -> Callable[..., Any]:
    """Outermost on ``load_pipeline``: what it was called with, for ``mark`` (the inner wrappers consume arguments)."""

    @functools.wraps(method)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        call = (args, {k: v for k, v in kwargs.items() if k not in _NOT_REPLAYED})
        token = _LOAD_CALL.set(call)
        _WANTS_LOAD.set(False)
        try:
            return method(self, *args, **kwargs)
        finally:
            _LOAD_CALL.reset(token)

    return wrapped


def mark(pipe: Any) -> None:
    """``pipe`` runs a GGUF as INT8: keep the load call that reads the same file again (``stored_load_call``)."""
    pipe.__dict__[LOAD_CALL_ATTR] = _LOAD_CALL.get()


def stored_load_call(pipe: Any) -> Optional[tuple]:
    """(args, kwargs) that load this pipe's GGUF as stored from disk, or None when it is not a GGUF run as INT8."""
    call = getattr(pipe, "__dict__", {}).get(LOAD_CALL_ATTR)
    if call is None:
        return None
    args, kwargs = call
    return args, {**kwargs, "_gguf_as_stored": True, "local_files_only": True}


def runs_as_int8(pipe: Any) -> bool:
    return stored_load_call(pipe) is not None


def lora_runs_on_the_stored_file(method: Callable[..., Any]) -> Callable[..., Any]:
    """Outermost on ``generate``, before it takes its slot: INT8 weights take no adapter after the load, a GGUF does."""

    @functools.wraps(method)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        self._load_stored_gguf_for_loras(kwargs.get("loras"))
        return method(self, *args, **kwargs)

    return wrapped


def _dense_linear(module: Any, device: Any, dtype: Any) -> Any:
    import torch
    from diffusers.quantizers.gguf import utils as gguf_utils

    def plain(param: Any) -> Any:
        moved = param.to(device)
        if getattr(param, "quant_type", None) is not None:
            # looked up per call: install_exact_dequant / the compiled dequant replace it on the module
            moved = gguf_utils.dequantize_gguf_tensor(moved)
        return torch.nn.Parameter(moved.as_subclass(torch.Tensor).to(dtype), requires_grad = False)

    dense = torch.nn.Linear(
        module.in_features, module.out_features, bias = False, device = "meta", dtype = dtype
    )
    dense.weight = plain(module.weight)
    if module.bias is not None:
        dense.bias = plain(module.bias)
    return dense.train(module.training)


def quantize_linears(
    transformer: Any,
    config: Any,
    filter_fn: Callable[[Any, str], bool],
    *,
    group: int,
    suffixes: tuple,
    device: Any,
    dtype: Any,
    cancel_check: Optional[Callable[[], None]] = None,
) -> tuple[str, ...]:
    """Every GGUFLinear becomes a rotated INT8 Linear (``filter_fn``) or a dense one, on ``device``; returns the rotated
    names. Peak above the result: one dense layer. A raise leaves a mixed model, so the caller reads the file again."""
    import torch
    from diffusers.quantizers.gguf.utils import GGUFLinear
    from torchao.quantization import quantize_

    from .diffusion_convrot import rotate_linears_
    from .diffusion_transformer_quant import convrot_fqns

    packed = [(n, m) for n, m in transformer.named_modules() if isinstance(m, GGUFLinear)]
    if not packed:
        raise RuntimeError("the GGUF holds no packed Linear")
    wanted = {name for name, module in packed if filter_fn(module, name)}
    rotated = tuple(n for n in convrot_fqns(transformer, filter_fn, group, suffixes) if n in wanted)
    if not rotated:
        raise RuntimeError("no Linear of this GGUF matches the family's INT8 table")
    turn = set(rotated)
    with torch.no_grad():
        for name, module in packed:
            if cancel_check is not None:
                cancel_check()
            holder = torch.nn.ModuleDict({"layer": _dense_linear(module, device, dtype)})
            if name in turn:
                rotate_linears_(holder, ("layer",), group)
            if name in wanted:
                quantize_(holder, config, filter_fn = lambda m, _n: isinstance(m, torch.nn.Linear))
            parent, _, leaf = name.rpartition(".")
            setattr(transformer.get_submodule(parent), leaf, holder["layer"])
    return rotated
