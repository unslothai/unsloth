# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""A bitsandbytes 4-bit load that does not fit on the GPU loads again with offload_layers = "auto", as packed GGUF does."""

import contextvars
import functools
import gc
import inspect
import os

import torch

__all__ = ["AUTO_OFFLOAD_4BIT_ENV", "BnbDoesNotFit", "offload_4bit_that_does_not_fit"]

AUTO_OFFLOAD_4BIT_ENV = "UNSLOTH_4BIT_AUTO_OFFLOAD"
_OFF = ("0", "false", "no", "off", "none")
# True while a load runs that will be repeated with offload_layers = "auto" when its weights do not fit.
_WILL_RETRY = contextvars.ContextVar("unsloth_bnb_auto_offload", default = False)


class BnbDoesNotFit(ValueError):
    """The 4-bit weights do not fit on the GPU. `all_cpu`: transformers put all of them on the CPU, which loads."""

    def __init__(
        self,
        message,
        all_cpu = False,
    ):
        super().__init__(message)
        self.all_cpu = all_cpu


def will_retry_with_offload():
    return _WILL_RETRY.get()


def _may_offload(options):
    """Whether this load is one offload_layers = "auto" takes, and the caller left the placement to Unsloth."""
    get = options.get
    if (
        get("load_in_4bit") is not True
        or os.environ.get(AUTO_OFFLOAD_4BIT_ENV, "1").strip().lower() in _OFF
    ):
        return False
    if any(
        get(key)
        for key in (
            "load_in_8bit",
            "load_in_fp8",
            "full_finetuning",
            "fast_inference",
            "qat_scheme",
        )
    ):
        return False
    # offload_layers = 0 is a choice too. A config object may have been changed by the first try.
    taken = (
        "offload_layers",
        "block_swap_layers",
        "quantization_config",
        "config",
        "max_memory",
        "gguf_file",
        "state_dict",
    )
    if any(get(key) is not None for key in taken):
        return False
    checkpointing = get("use_gradient_checkpointing", "unsloth")
    if not checkpointing or str(checkpointing).strip().lower() in _OFF:
        return False
    try:
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            return False
        from ._uma_safetensors import is_integrated_unified_memory_gpu
        from ._utils import block_swap_load_device
        from .gguf_packed import _rocm_unified_memory_device

        device = block_swap_load_device(get("device_map"))
        if device is None or is_integrated_unified_memory_gpu():
            return False
        return not (getattr(torch.version, "hip", None) and _rocm_unified_memory_device(device))
    except Exception:
        return False


def _options(signature, args, kwargs):
    bound = signature.bind_partial(*args, **kwargs)
    bound.apply_defaults()
    options = dict(bound.arguments)
    for name, parameter in signature.parameters.items():
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            options.update(options.pop(name, {}))
    return options


def offload_4bit_that_does_not_fit(load):
    """Decorates from_pretrained: only a load that fails today is repeated, so nothing that fits gets slower."""
    signature = inspect.signature(load)

    @functools.wraps(load)
    def from_pretrained(*args, **kwargs):
        try:
            retry = not _WILL_RETRY.get() and _may_offload(_options(signature, args, kwargs))
        except TypeError:  # wrong arguments: the load itself names them
            retry = False
        if not retry:
            return load(*args, **kwargs)
        token = _WILL_RETRY.set(True)
        try:
            return load(*args, **kwargs)
        except BnbDoesNotFit as error:
            all_cpu = error.all_cpu
        finally:
            _WILL_RETRY.reset(token)
        # Outside the except block: the error's traceback held what the first try had loaded.
        gc.collect()
        torch.cuda.empty_cache()
        print(
            "Unsloth: the model does not fit on the GPU in 4-bit, so it loads with offload_layers = 'auto' (layers the "
            f"GPU cannot hold stream from host RAM, which is slower). Pass offload_layers = 0 or set "
            f"{AUTO_OFFLOAD_4BIT_ENV}=0 to turn this off."
        )
        try:
            return load(*args, **{**kwargs, "offload_layers": "auto"})
        except Exception as error:
            if not all_cpu:
                raise
            print(
                f"Unsloth: offload_layers = 'auto' did not work here ({error}). Loading on the CPU instead."
            )
        gc.collect()
        torch.cuda.empty_cache()
        return load(*args, **kwargs)

    return from_pretrained
