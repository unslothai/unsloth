# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto runs a 4-bit (or narrower) GGUF denoiser through the INT8 ConvRot kernels on an NVIDIA bf16 card when the
hosted INT8 file is not on disk. One of two ways per load, never both:

- once at load, where the larger INT8 weights and the text encoder stay on the card together: each Linear is dequantised
  on the card and requantised from the user's own file, one at a time (no download, no dense copy of the model);
- at every multiply (``diffusion_gguf_w8a8``) otherwise, and with a LoRA: the packed weights stay the only stored copy.

UNSLOTH_DIFFUSION_GGUF_INT8=0 turns both off, =step always takes the second."""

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


def steps_only() -> bool:
    return (os.environ.get(GGUF_INT8_ENV) or "").strip().lower() == "step"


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


def allow_steps(pipe: Any) -> None:
    """This load may turn its packed weights into INT8 at every multiply (``multiply_in_int8``)."""
    pipe.__dict__[STEPS_ATTR] = True


def multiply_in_int8(
    pipe: Any,
    family: Any,
    target: Any,
    speed_applied: dict,
    logger: Any = None,
) -> bool:
    """After a speed layer: marks the packed Linears of an ``allow_steps`` pipe once the compiled dequant is in."""
    if not getattr(pipe, "__dict__", {}).get(STEPS_ATTR) or not speed_applied.get(
        "compiled_dequant"
    ):
        return False
    from . import diffusion_gguf_w8a8 as w8a8

    marked = w8a8.install(
        getattr(pipe, "transformer", None),
        family,
        target,
        families = (getattr(family, "name", None),),
        logger = logger,
    )
    if marked:
        speed_applied[w8a8.SPEED_OPTIM] = True
    return bool(marked)


IDLE_CHECK_S = 10.0


def check_multiply_on_idle(
    pipe: Any,
    target: Any,
    lock: Any,
    *,
    logger: Any = None,
) -> Any:
    """A model converted at the load needs the per-multiply kernels only once a LoRA comes, and their check takes 12 s
    the first time on an install. It runs here once nothing was asked of Studio for ``IDLE_CHECK_S``, under the render
    ``lock``, so that LoRA does not wait for it. Returns the thread."""
    held = weakref.ref(pipe)

    def run() -> None:
        from . import diffusion_gguf_w8a8 as w8a8
        from .diffusion_cuda_graph import hold_device_off_capture
        from .diffusion_vae_fold_race import _last_request, studio_busy

        quiet = time.monotonic()
        while time.monotonic() - max(quiet, _last_request()) < IDLE_CHECK_S:
            time.sleep(0.25)
            if held() is None:
                return
            if studio_busy():
                quiet = time.monotonic()
        if not lock.acquire(blocking = False):
            return
        try:
            index, start = w8a8._card_index(target), time.perf_counter()
            with hold_device_off_capture(index) as safe:
                if safe and held() is not None:
                    w8a8._multiply_refusal(index)
                    if logger is not None:
                        logger.info(
                            "diffusion.gguf_w8a8: INT8 multiply checked on idle time in %.1f s, ready for a LoRA",
                            time.perf_counter() - start,
                        )
        except Exception:  # noqa: BLE001 - the load that needs it checks again
            pass
        finally:
            lock.release()

    if not enabled():
        return None
    thread = threading.Thread(target = run, name = "unsloth-gguf-int8-check", daemon = True)
    thread.start()
    return thread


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
