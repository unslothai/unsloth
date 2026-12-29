# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Replays PEFT's disable_adapter round trip from a snapshot while the adapter state is unchanged."""

import contextlib
import functools
import os
import warnings
import weakref

import torch

from .._module_walk import walk_modules
from . import _initial_lora_reference as _initial
from ._on_policy_distillation import neftune_off

__all__ = ["patch_peft_disable_adapter"]

# PeftModel -> (key, adapter parameter weakrefs, requires_grad flags, active adapter per layer)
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
    """params: every leaf weight PEFT's disable_adapter_layers sets requires_grad=False on."""
    from peft.tuners.lora import LoraLayer
    from peft.tuners.tuners_utils import BaseTunerLayer

    wrappers = _wrapper_classes()
    try:
        from torch.distributed.fsdp import FSDPModule
    except Exception:
        FSDPModule = ()
    layers = []
    for module in walk_modules(model):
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
    """None unless the current state is the snapshot PEFT's last round trip left."""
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


def _fsdp2_type():
    try:
        from torch.distributed.fsdp import FSDPModule
    except Exception:
        try:
            from torch.distributed._composable.fsdp import FSDPModule
        except Exception:
            return None
    return FSDPModule


def _flag_shards(model):
    """PEFT flags only the gathered copies; copy the flag onto the shards the optimizer reads."""
    if (
        not torch.distributed.is_available()
        or not torch.distributed.is_initialized()
        or os.environ.get("UNSLOTH_FSDP2_ADAPTER_FLAGS", "1") == "0"
    ):
        return
    fsdp2 = _fsdp2_type()
    if fsdp2 is None:
        return
    for module in walk_modules(model):
        if not isinstance(module, fsdp2):
            continue
        try:
            state = module._get_fsdp_state()
            groups = getattr(state, "_fsdp_param_groups", None)
            if groups is None:
                groups = [state._fsdp_param_group]
            for group in groups:
                for x in () if group is None else group.fsdp_params:
                    shard, info = x.sharded_param, x._module_info
                    live = info.module._parameters.get(info.param_name)
                    if live is not None and live.requires_grad != shard.requires_grad:
                        shard.requires_grad_(live.requires_grad)
        except AttributeError as e:
            warnings.warn(
                f"Unsloth: FSDP2 of torch {torch.__version__} has other internals ({e}), so LoRA layers can stay "
                "frozen after disable_adapter() or set_adapter(). PEFT 0.22.0 or newer avoids this."
            )
            return


def _patch_flag_setter(PeftModel, name):
    original = getattr(PeftModel, name, None)
    if original is None:
        return

    @functools.wraps(original)
    def setter(self, *args, **kwargs):
        try:
            return original(self, *args, **kwargs)
        finally:
            _flag_shards(self)

    setattr(PeftModel, name, setter)


def patch_peft_disable_adapter():
    try:
        from peft import PeftModel
    except Exception:
        return False
    original = PeftModel.disable_adapter
    if getattr(original, "_unsloth_fast", False):
        return True

    @contextlib.contextmanager
    def adapter_off(self):
        plan = _replay_plan(self)
        if plan is None:
            STATS["peft"] += 1
            try:
                with original(self):
                    if _initial.wanted():
                        with _initial.swap_in_initial_lora(self):
                            yield
                    else:
                        yield
            finally:
                _flag_shards(self)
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
                # The context switched adapters or flags, so PEFT's own exit must run.
                STATS["peft_exit"] += 1
                self.base_model.enable_adapter_layers()
            if had_flag:
                self._adapters_disabled = was_disabled
            if not untouched:
                _snapshot(self)

    @functools.wraps(original)
    @contextlib.contextmanager
    def disable_adapter(self):
        with adapter_off(self), neftune_off(self):
            yield

    disable_adapter._unsloth_fast = True
    disable_adapter._unsloth_original = original
    PeftModel.disable_adapter = disable_adapter
    for name in ("set_adapter", "set_requires_grad"):
        _patch_flag_setter(PeftModel, name)
    return True
