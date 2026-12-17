# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Onloads accelerate-offloaded weights for Unsloth's fast decoder paths.

A device_map that puts a decoder layer (or the final norm / lm_head) on "cpu" or "disk" makes accelerate park
each submodule's weights on meta and attach an AlignDevicesHook to that submodule, which copies the weights
onto the execution device only inside the submodule's own forward. Unsloth's fast paths read submodule
weights directly (fast_rms_layernorm(layer.input_layernorm, X), the q_norm / k_norm kernels, the fused LoRA
MLP / QKV / O kernels, fast_linear_forward and the decode loop, lm_head.weight for the fused cross entropy),
so those hooks never ran and the Triton kernels were handed a meta (null) pointer: an illegal memory access.

install_accelerate_onload(model) gives each owner (every decoder layer holding offloaded weights, and the
model itself for offloaded modules outside the layers) a forward pre-hook that onloads all of its offloaded
weights once, and a forward hook that parks them back on meta. While onloaded the submodule hooks are
switched to offload = False, so a submodule that is still called normally neither copies its weights twice
nor drops them mid-forward. Layers without offloaded weights get nothing, so the normal path is untouched.
Loops that call layer parts directly (the decode loops) use onload_offloaded / release_offloaded.
"""

import torch

__all__ = [
    "install_accelerate_onload",
    "onload_offloaded",
    "release_offloaded",
]

# owner.__dict__ keys: the offloaded (module, ...) tuple this owner onloads, and the stack of held hooks.
_MODULES = "_unsloth_accelerate_onload"
_HELD = "_unsloth_accelerate_onload_held"


def _hooks_of(module):
    hook = getattr(module, "__dict__", {}).get("_hf_hook")
    if hook is None:
        return ()
    hooks = getattr(hook, "hooks", None)
    return tuple(hooks) if hooks is not None else (hook,)


def _is_offloading(hook):
    # AlignDevicesHook with offload = True and a weights_map to restore from.
    return (
        getattr(hook, "offload", False) is True and getattr(hook, "weights_map", None) is not None
    )


def _offloaded_modules(root, skip = ()):
    """Modules under root (root included) whose accelerate hook offloads their weights, not descending into skip."""
    found = []
    skip_ids = {id(m) for m in skip}
    stack = [root]
    while stack:
        module = stack.pop()
        if id(module) in skip_ids:
            continue
        if any(_is_offloading(h) for h in _hooks_of(module)):
            found.append(module)
        stack.extend(reversed(list(module.children())))
    return tuple(found)


def onload_offloaded(owner):
    """Copy every offloaded weight under owner onto its execution device. Returns what release_offloaded needs,
    or None (one dict lookup) when owner has nothing offloaded."""
    modules = owner.__dict__.get(_MODULES)
    if not modules:
        return None
    held = []
    try:
        for module in modules:
            for hook in _hooks_of(module):
                # offload is False when an enclosing owner already onloaded this module.
                if not _is_offloading(hook):
                    continue
                if hasattr(hook, "_onload_weights"):
                    hook._onload_weights(module)
                else:
                    # accelerate before _onload_weights: pre_forward onloads, args are only moved.
                    hook.pre_forward(module)
                hook.offload = False
                held.append((module, hook))
    except BaseException:
        release_offloaded(held)
        raise
    return held


def release_offloaded(held):
    """Park the weights onload_offloaded brought in back on meta and re-arm their hooks."""
    if not held:
        return
    for module, hook in reversed(held):
        hook.offload = True
        if hasattr(hook, "_offload_weights"):
            hook._offload_weights(module)
        else:
            hook.post_forward(module, None)


def _pre_hook(owner, args):
    owner.__dict__.setdefault(_HELD, []).append(onload_offloaded(owner))


def _post_hook(owner, args, output):
    stack = owner.__dict__.get(_HELD)
    if stack:
        release_offloaded(stack.pop())


def _attach(owner, modules):
    if not modules:
        return False
    owner.__dict__[_MODULES] = modules
    if not owner.__dict__.get("_unsloth_accelerate_onload_hooked", False):
        owner.register_forward_pre_hook(_pre_hook)
        try:
            owner.register_forward_hook(_post_hook, always_call = True)
        except TypeError:
            # torch < 2.1 has no always_call; an exception then leaves the weights onloaded, never wrong.
            owner.register_forward_hook(_post_hook)
        owner.__dict__["_unsloth_accelerate_onload_hooked"] = True
    return True


def _decoder_layers(model):
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.ModuleList) and name.rsplit(".", 1)[-1] in (
            "layers",
            "h",
            "blocks",
        ):
            if len(module) > 0:
                return module
    return ()


def install_accelerate_onload(model):
    """Hook every owner that holds accelerate-offloaded weights. Returns how many owners were hooked (0 when
    nothing is offloaded, the usual case: then nothing is attached)."""
    if model is None or not any(_is_offloading(h) for m in model.modules() for h in _hooks_of(m)):
        return 0
    layers = _decoder_layers(model)
    hooked = 0
    for layer in layers:
        hooked += _attach(layer, _offloaded_modules(layer))
    # The final norm, lm_head, embeddings: onloaded for the model's whole forward, as the fused cross entropy and
    # the decode loop read them directly.
    hooked += _attach(model, _offloaded_modules(model, skip = tuple(layers)))
    return hooked
