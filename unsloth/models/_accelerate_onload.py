# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Onload accelerate-offloaded weights for fast paths; their hooks are disarmed while onloaded."""

import contextlib
import functools
import os

import torch

__all__ = [
    "adapters_on_execution_device",
    "call_tuned_model_with_its_hooks",
    "install_accelerate_onload",
    "keep_loaded_adapters_on_execution_device",
    "onloaded_call",
    "onload_offloaded",
    "refuse_training_offloaded_weights",
    "release_offloaded",
]

_MODULES = "_unsloth_accelerate_onload"
_HELD = "_unsloth_accelerate_onload_held"
_OPEN = "_unsloth_accelerate_onload_open"


def _hooks_of(module):
    hook = getattr(module, "__dict__", {}).get("_hf_hook")
    if hook is None:
        return ()
    hooks = getattr(hook, "hooks", None)
    return tuple(hooks) if hooks is not None else (hook,)


def _is_offloading(hook):
    return (
        getattr(hook, "offload", False) is True and getattr(hook, "weights_map", None) is not None
    )


def _offloaded_modules(root, skip = ()):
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


def _has_offloaded(model):
    return any(_is_offloading(h) for m in model.modules() for h in _hooks_of(m))


def _live_tied_halves(hook, key, weight):
    if key not in getattr(hook, "tied_params_names", ()):
        return []
    tied = hook.tied_params_map or {}
    return [h for halves in tied.values() for h in halves.values() if h.shape == weight.shape]


def _runs_on_its_tied_half(hook, key, weight):
    """accelerate runs a weight in RAM on its tied half where that one is on the GPU, so its gradient is kept."""
    if not _live_tied_halves(hook, key, weight):
        return False  # reading weights_map can load from disk
    value = hook.weights_map.get(key)
    if value is None or value is not hook.weights_map.get(key):
        return False  # each read from disk is a new tensor, whose address says nothing
    halves = hook.tied_params_map.get(value.data_ptr(), {})
    device = torch.empty(0, device = hook.execution_device).device
    return any(half.requires_grad and half.device == device for half in halves.values())


def refuse_training_offloaded_weights(model, optimizer = None):
    """Each forward runs on a temporary copy of an offloaded weight, so its gradient is lost and it never changes."""
    if os.environ.get("UNSLOTH_REFUSE_OFFLOADED_TRAINING", "1") == "0":
        return
    held = [p for group in getattr(optimizer, "param_groups", None) or () for p in group["params"]]
    held_ids = {id(p) for p in held}
    # Every forward replaces the meta weights, so those in the optimizer cannot be matched one by one.
    every_weight = not held or any(p.is_meta for p in held)

    def is_optimized(hook, key, weight):
        return every_weight or any(
            id(p) in held_ids for p in (weight, *_live_tied_halves(hook, key, weight))
        )

    names = [
        f"{name}.{key}" if name else key
        for name, module in model.named_modules()
        for hook in filter(_is_offloading, _hooks_of(module))
        for key, weight in module.named_parameters(recurse = hook.place_submodules)
        if weight.requires_grad
        and is_optimized(hook, key, weight)
        and not _runs_on_its_tied_half(hook, key, weight)
    ]
    if not names:
        return
    more = f" and {len(names) - 3} more" if len(names) > 3 else ""
    raise ValueError(
        "Unsloth: the device_map keeps these weights in system RAM or on disk, where training cannot change "
        f"them: {', '.join(names[:3])}{more}. Keep them on the GPU (device_map, max_memory or a smaller model), "
        "train with LoRA, which works on offloaded layers, or freeze them with requires_grad_(False)."
    )


@contextlib.contextmanager
def adapters_on_execution_device(model):
    """Onload offloaded targets while PEFT wraps them, so new adapters are created on the execution device, not meta."""
    if model is None or not _has_offloaded(model):
        yield
        return
    from peft.tuners.lora.model import LoraModel

    original = LoraModel.__dict__.get("_create_and_replace")
    if original is None:
        yield
        return

    def _create_and_replace(self, lora_config, adapter_name, target, *args, **kwargs):
        base = target.get_base_layer() if hasattr(target, "get_base_layer") else target
        held = _onload(_offloaded_modules(base))
        if not held:
            return original(self, lora_config, adapter_name, target, *args, **kwargs)
        # Keyed by (module, name), not dotted path: wrappers (Gemma4 ClippableLinear) rename paths in place.
        before = [
            (m, n, p.data_ptr())
            for m in base.modules()
            for n, p in m.named_parameters(recurse = False)
        ]
        try:
            original(self, lora_config, adapter_name, target, *args, **kwargs)
            rewritten = any(
                getattr(getattr(m, n, None), "data_ptr", lambda: None)() != ptr
                for m, n, ptr in before
            )
        finally:
            release_offloaded(held)
        if rewritten:
            raise ValueError(
                f"Unsloth: init_lora_weights = {lora_config.init_lora_weights!r} rewrites the base weights of its "
                "target layers, but this layer is offloaded by the device_map (cpu / disk), so the rewrite would be "
                "lost. Load those layers on the GPU or use the default init_lora_weights."
            )

    LoraModel._create_and_replace = _create_and_replace
    try:
        yield
    finally:
        LoraModel._create_and_replace = original


def keep_loaded_adapters_on_execution_device():
    """PEFT leaves offloaded layers' new LoRA on meta."""
    from peft import PeftModel

    if getattr(PeftModel.load_adapter, "_unsloth_keeps_adapters", False):
        return
    load, add = PeftModel.load_adapter, PeftModel.add_adapter

    @functools.wraps(load)
    def load_adapter(self, model_id, adapter_name, *args, **kwargs):
        device_map = getattr(self, "hf_device_map", None)
        places = {str(d) for d in device_map.values()} if isinstance(device_map, dict) else ()
        if not {"cpu", "disk"} & set(places):
            return load(self, model_id, adapter_name, *args, **kwargs)
        if _has_offloaded(self):
            # Already dispatched (resume, best model, a second adapter): only the adapter is new.
            own = {k: v for k, v in vars(self).items() if k == "hf_device_map"}
            self.hf_device_map = None
            try:
                return load(self, model_id, adapter_name, *args, **kwargs)
            finally:
                del self.hf_device_map
                vars(self).update(own)
        try:
            result = load(self, model_id, adapter_name, *args, **kwargs)
        except KeyError as error:
            if "disk" not in places:
                raise
            raise RuntimeError(
                "Unsloth: PEFT cannot load an adapter onto a model with layers on disk, where they are because "
                "neither the GPU nor the system RAM holds them. Free system RAM, or load with load_in_4bit = True "
                'or offload_layers = "auto".'
            ) from error
        from accelerate.hooks import remove_hook_from_module

        for name, module in self.named_modules():
            if "lora_" in name or ".modules_to_save." in name:
                for hook in filter(_is_offloading, _hooks_of(module)):
                    remove_hook_from_module(module)
                    module.to(hook.execution_device)
        base = self.get_base_model()
        if any(_MODULES in vars(module) for module in base.modules()):
            install_accelerate_onload(base)  # other layers may be offloaded now
        return result

    @functools.wraps(add)
    def add_adapter(self, *args, **kwargs):
        with adapters_on_execution_device(self):
            return add(self, *args, **kwargs)

    load_adapter._unsloth_keeps_adapters = True
    PeftModel.load_adapter, PeftModel.add_adapter = load_adapter, add_adapter


def call_tuned_model_with_its_hooks():
    """PEFT before 0.21 skips the hook that onloads lm_head."""
    from peft.tuners.tuners_utils import BaseTuner

    original = BaseTuner.forward
    if getattr(original, "_unsloth_calls_hooks", False):
        return

    @functools.wraps(original)
    def forward(self, *args, **kwargs):
        if _MODULES in vars(self.model):
            return self.model(*args, **kwargs)
        return original(self, *args, **kwargs)

    forward._unsloth_calls_hooks = True
    BaseTuner.forward = forward


def _onload(modules):
    held = []
    try:
        for module in modules:
            for hook in _hooks_of(module):
                if not _is_offloading(hook):
                    continue
                if hasattr(hook, "_onload_weights"):
                    hook._onload_weights(module)
                else:
                    # Older accelerate (no _onload_weights): pre_forward does the onload.
                    hook.pre_forward(module)
                hook.offload = False
                held.append((module, hook))
    except BaseException:
        release_offloaded(held)
        raise
    return held


def _close_stale(owner):
    # A decode step that raised (e.g. OOM) before release_offloaded left its window open.
    stale = owner.__dict__.get(_OPEN)
    if stale:
        release_offloaded(stale)


def onload_offloaded(owner):
    modules = owner.__dict__.get(_MODULES)
    if not modules:
        return None
    _close_stale(owner)
    held = owner.__dict__[_OPEN] = _onload(modules)
    return held


def release_offloaded(held):
    if not held:
        return
    for module, hook in reversed(held):
        hook.offload = True
        if hasattr(hook, "_offload_weights"):
            hook._offload_weights(module)
        else:
            hook.post_forward(module, None)
    held.clear()


def onloaded_call(owner, fn):
    """fn with owner's offloaded weights onloaded around it, for checkpoint replays that bypass the module hooks."""
    modules = owner.__dict__.get(_MODULES)
    if not modules:
        return fn

    def call(*args, **kwargs):
        # Empty in the first forward (the pre-hook already onloaded); the backward replay onloads here.
        held = _onload(modules)
        try:
            return fn(*args, **kwargs)
        finally:
            release_offloaded(held)

    return call


def _pre_hook(owner, args):
    _close_stale(owner)
    owner.__dict__.setdefault(_HELD, []).append(_onload(owner.__dict__[_MODULES]))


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
    if model is None or not _has_offloaded(model):
        return 0
    layers = _decoder_layers(model)
    hooked = 0
    for layer in layers:
        hooked += _attach(layer, _offloaded_modules(layer))
    # Fused CE and decode read final norm and lm_head weights directly.
    embeddings = tuple(m for m in model.modules() if isinstance(m, torch.nn.Embedding))
    hooked += _attach(model, _offloaded_modules(model, skip = (*layers, *embeddings)))
    return hooked


keep_loaded_adapters_on_execution_device()
call_tuned_model_with_its_hooks()
