# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""offload_layers = "auto" beside LoRA's int8 / fp8 base, which keeps the 16-bit weights of layers on the GPU in RAM."""

import contextlib

import torch


def _codes_on_gpu(module):
    """The base's state if the module's own weight waits in RAM while its codes train on the GPU."""
    state = module.__dict__.get("_unsloth_fp8_lora")
    if state is None or getattr(type(state), "_unsloth_int8_streamed", False):
        return None
    return state if state.offloaded and module.weight.device != state.device else None


def gpu_of_codes(layer):
    return next((s.device for s in map(_codes_on_gpu, layer.modules()) if s is not None), None)


def _shown(weight, device):
    return torch.empty(1, dtype = weight.dtype, device = device).expand(weight.shape)


def _move(weight, device):
    weight.data = weight.data.to(device)


@contextlib.contextmanager
def planner_view(model):
    """The block-swap planner skips a layer with a weight in RAM: show it on the GPU where its codes are."""
    held = []
    try:
        for module in model.modules():
            state = _codes_on_gpu(module)
            if state is not None:
                weight, host = module.weight, module.weight.data
                weight.data = _shown(host, state.device)
                held.append((weight, host))
        yield
    finally:
        for weight, host in held:
            weight.data = host


def beside_codes(plan, layers):
    """plan(more) -> (picks, rest) with `more` bytes asked on top: a layer frees only its codes, not the whole weights shown."""
    more = 0
    while True:
        picks, rest = plan(more)
        excess = 0
        for i in picks:
            for module in layers[i].modules():
                state = module.__dict__.get("_unsloth_fp8_lora")
                if state is not None and state.offloaded:
                    excess += max(0, module.weight.nbytes - state.resident_bytes()["fp8"])
        if excess <= more:
            return picks, rest, excess
        more = excess


def more_layers(swapper, layers, wanted, free):
    """swapper.more_layers, inside the planner view."""
    picks, room, excess = beside_codes(
        lambda more: swapper.more_layers(layers, wanted + more, free), layers
    )
    return picks, {device: left - excess for device, left in room.items()}


def _owner(model):
    get = getattr(model, "get_base_model", None)
    return get() if getattr(model, "peft_config", None) and callable(get) else model


def codes_in(layers, picks):
    """The bases in these layers that train on codes on the GPU, each with what it takes to make them again."""
    from ..kernels import fp8_lora, int8_lora

    found = []
    for i in picks:
        for module in layers[i].modules():
            state = module.__dict__.get("_unsloth_fp8_lora")
            if state is None or getattr(type(state), "_unsloth_int8_streamed", False):
                continue
            if getattr(type(state), "_unsloth_int8_nf4", False):
                attach = int8_lora.attach_int8_nf4_base
            elif isinstance(state, int8_lora.Int8LoRABaseState):
                attach = int8_lora.attach_int8_lora_base
            else:
                attach = fp8_lora.attach_fp8_lora_base
            found.append((i, module, attach, state.offloaded))
    return found


def _turned_off(owner):
    """The run left its int8 base after the move, as settle_int8_lora_auto does at the first step of small batches."""
    from .float8_training import INT8_LORA_NF4_OFF
    return (
        owner.__dict__.get("_unsloth_int8_lora_auto_small_batch") is not None
        or getattr(owner, "_unsloth_int8_lora_nf4", None) == INT8_LORA_NF4_OFF
    )


def _free_pinned_copies():
    """torch keeps the 16-bit copies page-locked after the swap took their weights."""
    empty = getattr(torch._C, "_host_emptyCache", None)
    if empty is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        empty()


def codes_again(model, codes):
    """For layers that are on the GPU after all. Without the memory for it they train in 16 bit."""
    from ..kernels.fp8_lora import detach_fp8_lora_base
    from ..out_of_memory import out_of_memory_errors
    from .float8_training import _frozen_base_lora_forward

    owner = _owner(model)
    if _turned_off(owner):
        return
    try:
        for _, module, attach, offloaded in codes:
            state = module.__dict__.get("_unsloth_fp8_lora")
            if state is not None:
                if not getattr(type(state), "_unsloth_int8_streamed", False):
                    continue
                detach_fp8_lora_base(module)  # codes made on each arrival from RAM
            attach(module, offload = offloaded)
            fused = _frozen_base_lora_forward()
            if fused is not None:
                module.__dict__["_unsloth_fused_lora_forward"] = fused
    except out_of_memory_errors():
        pass
    finally:
        bases = owner.__dict__.get("_unsloth_fp8_lora_bases") or ()
        known = {id(m) for m in bases}
        owner.__dict__["_unsloth_fp8_lora_bases"] = (
            *bases,
            *(m for _, m, *_ in codes if "_unsloth_fp8_lora" in m.__dict__ and id(m) not in known),
        )


@contextlib.contextmanager
def without_codes(
    model,
    layers,
    picks,
    home = None,
):
    """Layers that go to RAM train in 16 bit, so their codes go first. One that stays after all gets them back."""
    owner = _owner(model)
    bases = owner.__dict__.get("_unsloth_fp8_lora_bases") or ()
    inside = {id(module) for i in picks for module in layers[i].modules()} if bases else ()
    moving = [m for m in bases if id(m) in inside and "_unsloth_fp8_lora" in m.__dict__]
    if not moving:
        yield
        return
    from ..kernels.fp8_lora import detach_fp8_lora_base

    if home is None:
        home = torch.device("cuda", torch.cuda.current_device())
    in_ram, codes = {}, [c for c in codes_in(layers, picks) if any(c[1] is m for m in moving)]
    try:
        for module in moving:
            state = module.__dict__["_unsloth_fp8_lora"]
            nf4 = getattr(type(state), "_unsloth_int8_nf4", False)
            if state.offloaded and state.device == home and not nf4:
                # Straight from RAM into the swap: a tight GPU may not hold all of them at once.
                state.offloaded = False
                in_ram[id(module)] = state.device
            detach_fp8_lora_base(module)
            module.__dict__.pop("_unsloth_fused_lora_forward", None)
            del state  # it holds the codes
        yield
    finally:
        owner.__dict__["_unsloth_fp8_lora_bases"] = tuple(
            m for m in bases if "_unsloth_fp8_lora" in m.__dict__
        )
        # One by one: the GPU has room for their codes, not for all of their 16-bit weights.
        for code in codes:
            module = code[1]
            device = in_ram.get(id(module))
            # The swap leaves an empty tensor on the GPU in place of a weight it took.
            if device is not None and module.weight.device != device:
                _move(module.weight, device)
            if module.weight.numel():
                codes_again(model, [code])
        if in_ram:
            _free_pinned_copies()
