# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_OFFLOAD_REF_MODEL=1: full fine-tuning GRPO / RLOO keeps the frozen reference in pinned host memory
and copies it bit for bit onto the GPU only for each reference scoring call.

Declined (reference stays resident): DeepSpeed, FSDP, sync_ref_model, PEFT, multi-device or hooked
dispatch, and non-dense / quantized / meta parameters."""

from __future__ import annotations

import functools
import os

import torch

__all__ = [
    "ref_offload_enabled",
    "HostResidentParameters",
    "wrap_reference_offload",
]

ENGAGED_COUNT = 0
_STATE = "_unsloth_ref_offload_state"
_SCORING_METHODS = ("_get_per_token_logps_and_entropies", "_get_per_token_logps")


def ref_offload_enabled() -> bool:
    return os.environ.get("UNSLOTH_OFFLOAD_REF_MODEL", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _log(message):
    if os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") in ("1", "True", "true"):
        print(f"Unsloth: reference offload: {message}", flush = True)


def _request_exact_pinned():
    # Exact-size pinned blocks on torch 2.14+ CUDA; a no-op if already on or unsupported.
    try:
        from unsloth_zoo.gradient_checkpointing import _maybe_enable_exact_pinned
        _maybe_enable_exact_pinned()
    except Exception:
        pass


class HostResidentParameters:
    """Keeps ``module``'s parameters in (pinned) host memory; ``load`` puts a GPU copy in place."""

    def __init__(self, module, device):
        self.device = device
        self.entries = []
        self.nbytes = 0
        _request_exact_pinned()
        for parameter in module.parameters():  # deduplicated: tied weights move once
            data = parameter.data.detach()
            try:  # straight into pinned memory: a card writes there many times faster than into pageable memory
                host = torch.empty_like(data, device = "cpu", pin_memory = True).copy_(data)
            except RuntimeError:
                # pinning can fail (WSL, pinned limit): a pageable copy is slower, not wrong
                host = data.to("cpu", copy = True)
            self.entries.append((parameter, host))
            self.nbytes += host.numel() * host.element_size()
        self.resident = True

    def offload(self):
        for parameter, host in self.entries:
            parameter.data = host
        self.resident = False

    def load(self):
        for parameter, host in self.entries:
            parameter.data = host.to(self.device, non_blocking = True, copy = True)
        self.resident = True


def _unwrap(model):
    for _ in range(4):
        inner = getattr(model, "module", None)
        if isinstance(inner, torch.nn.Module):
            model = inner
            continue
        inner = getattr(model, "_orig_mod", None)
        if isinstance(inner, torch.nn.Module):
            model = inner
            continue
        break
    return model


def _decline_reason(trainer, ref_model):
    if not torch.cuda.is_available():
        return "no CUDA device"
    if getattr(trainer, "is_deepspeed_enabled", False) or getattr(
        trainer, "is_fsdp_enabled", False
    ):
        return "DeepSpeed / FSDP manage the reference parameters"
    if any(name in vars(trainer) for name in _SCORING_METHODS):
        # Context parallelism binds its own scoring methods per instance, shadowing the class wrapper.
        return "the scoring methods are instance-bound (context parallelism)"
    if getattr(getattr(trainer, "args", None), "sync_ref_model", False):
        return "sync_ref_model updates the reference on the GPU"
    if getattr(ref_model, "peft_config", None):
        return "a PEFT reference"
    device_map = getattr(ref_model, "hf_device_map", None)
    if isinstance(device_map, dict) and len(set(map(str, device_map.values()))) > 1:
        return "the reference is dispatched over several devices"
    if any(hasattr(module, "_hf_hook") for module in ref_model.modules()):
        return "accelerate hooks manage the reference placement"
    devices = set()
    for parameter in ref_model.parameters():
        data = parameter.data
        if (
            type(parameter) is not torch.nn.Parameter
            or type(data) is not torch.Tensor
            or data.is_meta
            or not data.is_floating_point()
        ):
            return (
                f"a {type(parameter).__name__} / {data.dtype} parameter is not a plain dense tensor"
            )
        devices.add(data.device)
    if len(devices) != 1 or next(iter(devices)).type != "cuda":
        return f"parameters on {sorted(map(str, devices))}"
    return None


def install_reference_offload(trainer):
    """Moves ``trainer.ref_model``'s parameters to host memory; returns the state or None."""
    ref_model = getattr(trainer, "ref_model", None)
    if not ref_offload_enabled() or not isinstance(ref_model, torch.nn.Module):
        return None
    module = _unwrap(ref_model)
    if getattr(module, _STATE, None) is not None:
        return getattr(module, _STATE)
    reason = _decline_reason(trainer, module)
    if reason is not None:
        print(
            f"Unsloth: UNSLOTH_OFFLOAD_REF_MODEL is set, but the reference stays on the GPU: {reason}."
        )
        return None
    device = next(module.parameters()).device
    state = HostResidentParameters(module, device)
    state.offload()
    setattr(module, _STATE, state)
    _log(f"{state.nbytes / 2**30:.2f} GiB of reference weights moved to host memory")
    return state


def _wrap_scoring(function):
    if getattr(function, "_unsloth_ref_offload", False):
        return function

    @functools.wraps(function)
    def wrapped(self, model, *args, **kwargs):
        global ENGAGED_COUNT
        state = None
        ref_model = getattr(self, "ref_model", None)
        if ref_model is not None and model is not None:
            unwrapped = _unwrap(model)
            if unwrapped is _unwrap(ref_model):
                state = getattr(unwrapped, _STATE, None)
        if state is None or state.resident:
            return function(self, model, *args, **kwargs)
        try:
            # Inside the try: a load failing on parameter k must not keep parameters 0..k-1 on the GPU.
            state.load()
            result = function(self, model, *args, **kwargs)
        finally:
            state.offload()
        ENGAGED_COUNT += 1
        return result

    wrapped._unsloth_ref_offload = True
    return wrapped


def wrap_reference_offload(trainer_cls):
    """Host-resident reference for ``trainer_cls`` when UNSLOTH_OFFLOAD_REF_MODEL=1; returns wrapped names."""
    wrapped = []
    for name in _SCORING_METHODS:
        function = getattr(trainer_cls, name, None)
        if function is None or not callable(function):
            continue
        setattr(trainer_cls, name, _wrap_scoring(function))
        wrapped.append(name)
    if not wrapped:
        return wrapped
    original_init = trainer_cls.__init__
    if not getattr(original_init, "_unsloth_ref_offload", False):

        @functools.wraps(original_init)
        def init(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            install_reference_offload(self)

        init._unsloth_ref_offload = True
        trainer_cls.__init__ = init
    return wrapped
