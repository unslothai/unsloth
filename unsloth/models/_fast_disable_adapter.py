# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""PEFT's ``PeftModel.disable_adapter()`` walks the model three times per call: ``get_model_status`` builds a
status record for every adapter layer, then ``disable_adapter_layers`` and ``enable_adapter_layers`` toggle every
adapter weight's ``requires_grad`` (re-enabling goes through ``set_adapter``). That is about 20 ms of host time for
a 28-layer LoRA model, paid by every DPO / KTO / GRPO / RLOO reference forward, which is host-bound on fast GPUs.

For a LoRA model whose adapter state is exactly what PEFT's own round trip left behind last time, the round trip
is a fixed function of that state. It is then replayed from a snapshot: the same layers are disabled, the same
weights lose ``requires_grad`` inside the context, and on exit the flags PEFT itself produced come back. Anything
else runs PEFT's method unchanged and refreshes the snapshot: prompt learning, non-LoRA tuners, saved modules or
trainable tokens, FSDP / DTensor parameters, merged or already disabled layers, a non-"none" bias (PEFT warns),
or any change to the adapters, their ``requires_grad`` flags or the active adapter since the snapshot.
UNSLOTH_FAST_DISABLE_ADAPTER=0 turns it off.
Both paths score a residual LoRA init (PiSSA, OLoRA, ...) as its initial model (_initial_lora_reference.py)."""

import contextlib
import functools
import os
import weakref

import torch

from . import _initial_lora_reference as _initial

__all__ = ["patch_peft_disable_adapter"]

# PeftModel -> (key, weakrefs to the adapter parameters, their requires_grad flags, per-layer active adapter)
_SNAPSHOTS = weakref.WeakKeyDictionary()
STATS = {"fast": 0, "peft": 0, "peft_exit": 0}


def _fast_enabled():
    return os.environ.get("UNSLOTH_FAST_DISABLE_ADAPTER", "1") != "0"


def _wrapper_classes():
    from peft.utils import other
    return tuple(
        cls
        for cls in (
            getattr(other, "AuxiliaryTrainingWrapper", None),
            getattr(other, "ModulesToSaveWrapper", None),
        )
        if cls is not None
    )


def _scan(model):
    """(layers, params) for an unsharded LoRA-only model whose adapter layers are all enabled and unmerged,
    else None. params = every leaf weight PEFT's disable_adapter_layers sets requires_grad=False on."""
    from peft.tuners.lora import LoraLayer
    from peft.tuners.tuners_utils import BaseTunerLayer

    wrappers = _wrapper_classes()
    try:
        from torch.distributed.fsdp import FSDPModule
    except Exception:
        FSDPModule = ()
    layers = []
    for module in model.modules():
        if wrappers and isinstance(module, wrappers):
            return None
        if (FSDPModule and isinstance(module, FSDPModule)) or "FullyShardedDataParallel" in type(
            module
        ).__name__:
            return None
        if isinstance(module, BaseTunerLayer):
            if not isinstance(module, LoraLayer) or module.merged or module.disable_adapters:
                return None
            layers.append(module)
    if not layers:
        return None
    params = []
    for layer in layers:
        for layer_name in layer.adapter_layer_names:
            container = getattr(layer, layer_name, None)
            if container is None:
                continue
            for value in container.values():
                tensors = [value] if isinstance(value, torch.Tensor) else value.parameters()
                for p in tensors:
                    if type(p).__name__ == "DTensor":
                        return None
                    if p.is_leaf:
                        params.append(p)
    return layers, params


def _key(model, layers):
    return (
        tuple(model.base_model.active_adapters),
        tuple(model.peft_config),
        len(layers),
    )


def _eligible(model):
    if not _fast_enabled():
        return None
    try:
        config = model.peft_config[model.active_adapter]
        if getattr(config, "is_prompt_learning", False) or getattr(
            config, "is_adaption_prompt", False
        ):
            return None
        if getattr(model, "_adapters_disabled", False):
            return None
        for name in model.base_model.active_adapters:
            if getattr(model.peft_config[name], "bias", "none") != "none":
                return None
        return _scan(model)
    except Exception:
        return None


def _snapshot(model):
    scan = _eligible(model)
    if scan is None:
        _SNAPSHOTS.pop(model, None)
        return
    layers, params = scan
    _SNAPSHOTS[model] = (
        _key(model, layers),
        [weakref.ref(p) for p in params],
        [p.requires_grad for p in params],
        [layer._active_adapter for layer in layers],
    )


def _replay_plan(model):
    """(layers, params, flags) when the current state is the snapshot PEFT's last round trip left, else None."""
    snapshot = _SNAPSHOTS.get(model)
    if snapshot is None:
        return None
    scan = _eligible(model)
    if scan is None:
        return None
    layers, params = scan
    key, refs, flags, actives = snapshot
    if key != _key(model, layers) or len(refs) != len(params):
        return None
    if any(ref() is not p for ref, p in zip(refs, params)):
        return None
    if any(p.requires_grad != flag for p, flag in zip(params, flags)):
        return None
    if any(layer._active_adapter != active for layer, active in zip(layers, actives)):
        return None
    return layers, params, flags


def _untouched(model, layers, params, key, actives):
    """True when nothing inside a replayed context changed what PEFT's re-enable would act on."""
    try:
        if _key(model, layers) != key:
            return False
        if any(
            layer._active_adapter != active or not layer._disable_adapters
            for layer, active in zip(layers, actives)
        ):
            return False
        return not any(p.requires_grad for p in params)
    except Exception:
        return False


def patch_peft_disable_adapter():
    try:
        from peft import PeftModel
    except Exception:
        return False
    original = PeftModel.disable_adapter
    if getattr(original, "_unsloth_fast", False):
        return True

    @functools.wraps(original)
    @contextlib.contextmanager
    def disable_adapter(self):
        plan = _replay_plan(self)
        if plan is None:
            STATS["peft"] += 1
            with original(self):
                if _initial.wanted():
                    with _initial.swap_in_initial_lora(self):
                        yield
                else:
                    yield
            # Normal exit only: record the state PEFT's re-enable produced.
            _snapshot(self)
            return
        STATS["fast"] += 1
        layers, params, flags = plan
        key = _key(self, layers)
        actives = [layer._active_adapter for layer in layers]
        had_flag = "_adapters_disabled" in vars(self)
        was_disabled = getattr(self, "_adapters_disabled", False)
        for p in params:
            p.requires_grad_(False)
        for layer in layers:
            layer._disable_adapters = True
        if had_flag:
            self._adapters_disabled = True
        try:
            if _initial.wanted():
                with _initial.swap_in_initial_lora(self):
                    yield
            else:
                yield
        finally:
            untouched = _untouched(self, layers, params, key, actives)
            if untouched:
                for layer in layers:
                    layer._disable_adapters = False
                for p, flag in zip(params, flags):
                    p.requires_grad_(flag)
            else:
                # The context switched adapters or flags: PEFT's own exit (every layer re-enabled through
                # set_adapter with the now active adapter), then a fresh snapshot of what it leaves.
                STATS["peft_exit"] += 1
                self.base_model.enable_adapter_layers()
            if had_flag:
                self._adapters_disabled = was_disabled
            if not untouched:
                _snapshot(self)

    disable_adapter._unsloth_fast = True
    disable_adapter._unsloth_original = original
    PeftModel.disable_adapter = disable_adapter
    return True
