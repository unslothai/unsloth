# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import contextlib
import functools

import torch


class LayersLeftInRam(RuntimeError):
    """Layers whose weights the GPU could not take back: the model cannot run."""


def _no_room_for(n):
    return LayersLeftInRam(
        f"Unsloth: the GPU has no room to take {n} layers back from host RAM. Lower "
        "per_device_train_batch_size or max_seq_length, or offload more layers."
    )


def _tensors_of(weight):
    flatten = getattr(weight, "__tensor_flatten__", None)
    return [getattr(weight, name) for name in flatten()[0]] if flatten is not None else [weight]


def grow_swap(swapper, layers, picks):
    """swapper.extend(), which after an error can leave a layer without its weights on a full GPU: that stops."""
    before = {
        i: [(t, t.device.type) for p in layers[i].parameters() for t in _tensors_of(p) if t.numel()]
        for i in picks
    }
    try:
        return swapper.extend(layers, picks)
    except Exception as error:
        served = set(swapper.indices)
        lost = [
            i
            for i, tensors in before.items()
            if i not in served
            and any(
                not t.numel() or (was != "cpu" and t.device.type == "cpu") for t, was in tensors
            )
        ]
        if lost:
            raise _no_room_for(len(lost)) from error
        raise


def _codes_on_gpu(module):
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
    """plan(less) -> (picks, rest) with `less` {GPU: bytes} not counted as free: a layer frees only its codes."""
    less = {}
    while True:
        picks, rest = plan(less)
        excess = {}
        for i in picks:
            for module in layers[i].modules():
                state = module.__dict__.get("_unsloth_fp8_lora")
                if state is not None and state.offloaded:
                    extra = module.weight.nbytes - state.resident_bytes()["fp8"]
                    excess[state.device] = excess.get(state.device, 0) + max(0, extra)
        more = {device: n for device, n in excess.items() if n > less.get(device, 0)}
        if not more:
            return picks, rest, {device: n - excess.get(device, 0) for device, n in less.items()}
        less = {**less, **more}


def more_layers(swapper, layers, wanted, free):
    picks, room, unused = beside_codes(
        lambda less: swapper.more_layers(
            layers, wanted, {device: left - less.get(device, 0) for device, left in free.items()}
        ),
        layers,
    )
    return picks, {device: left + unused.get(device, 0) for device, left in room.items()}


def swap_indices(auto_swap_indices, layers, wanted, prefetch_depth, **free):
    """auto_swap_indices, inside the planner view."""

    def plan(less):
        if not less:
            return auto_swap_indices(layers, wanted, prefetch_depth, **free)
        from unsloth_zoo.block_swap import _free_device_bytes

        # Devices missing from `left` are measured by the planner itself.
        known = free.get("free_bytes") or {device: _free_device_bytes(device) for device in less}
        left = {device: n - less.get(device, 0) for device, n in known.items()}
        return auto_swap_indices(layers, wanted, prefetch_depth, free_bytes = left)

    return beside_codes(plan, layers)[:2]


def _owner(model):
    get = getattr(model, "get_base_model", None)
    return get() if getattr(model, "peft_config", None) and callable(get) else model


def codes_in(layers, picks):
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
    from .float8_training import INT8_LORA_NF4_OFF
    return (
        owner.__dict__.get("_unsloth_int8_lora_auto_small_batch") is not None
        or getattr(owner, "_unsloth_int8_lora_nf4", None) == INT8_LORA_NF4_OFF
    )


def _free_pinned_copies():
    empty = getattr(torch._C, "_host_emptyCache", None)
    if empty is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        empty()


def codes_again(model, codes):
    """Codes for layers back on the GPU; without memory for them, those layers train in 16 bit."""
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
                detach_fp8_lora_base(module)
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


def _on_the_gpu_again(model, code, in_ram):
    """The weight of one layer, or only its codes, back on the GPU; False if neither fits now."""
    from ..out_of_memory import out_of_memory_errors

    module = code[1]
    device = in_ram.get(id(module))
    # The swap leaves an empty tensor on the GPU in place of a weight it took.
    if device is not None and module.weight.device != device:
        try:
            _move(module.weight, device)
        except out_of_memory_errors():
            return _codes_from_ram(model, code, device)
    if module.weight.numel():
        codes_again(model, [code])
    return True


def _codes_from_ram(model, code, device):
    from ..kernels import int8_lora

    index, module, attach, _ = code
    torch.cuda.empty_cache()
    if attach is int8_lora.attach_int8_lora_base and not _turned_off(_owner(model)):
        # Small tiles from RAM: half the room of the 16-bit weight.
        codes_again(model, [(index, module, functools.partial(attach, device = device), True)])
    return "_unsloth_fp8_lora" in module.__dict__


@contextlib.contextmanager
def without_codes(
    model,
    layers,
    picks,
    home = None,
):
    """Layers that go to RAM train in 16 bit, so their codes go first; one that stays gets them back."""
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
        # One by one: the GPU has room for their codes, not for all their 16-bit weights.
        full = []
        for code in codes:
            if not _on_the_gpu_again(model, code, in_ram):
                full.append(code)
        # The others have given back what they needed only while they moved.
        full = [code for code in full if not _on_the_gpu_again(model, code, in_ram)]
        if in_ram:
            _free_pinned_copies()
        if full:
            raise _no_room_for(len(full))
