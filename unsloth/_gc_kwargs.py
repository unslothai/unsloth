# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Imports transformers lazily so the CPU import route avoids the GPU model stack."""

import functools
import inspect
import logging
import os

try:
    from ._module_walk import modules_with, walk_modules
except ImportError:  # loaded by its path, without the package

    def walk_modules(model):
        return list(model.modules())

    def modules_with(modules, names):
        return [m for m in modules if any(hasattr(m, name) for name in names)]


# The logger models/_utils.py warns through, looked up by name without importing unsloth_zoo.
logger = logging.getLogger("unsloth_zoo.log")


def _skip_aware_flag(cls):
    # for_training, gradient_checkpointing_enable and the trainer rewrite the flag; a marked layer keeps reading False.
    if cls.__dict__.get("_unsloth_skip_aware", False):
        return

    def _get(self):
        if self.__dict__.get("_unsloth_skip_checkpoint", False) or self.__dict__.get(
            "_unsloth_every_n_skip", False
        ):
            return False
        # Unmarked layers of the class still hold the flag in their own dict.
        return self.__dict__.get(
            "_unsloth_gc_flag", self.__dict__.get("gradient_checkpointing", False)
        )

    def _set(self, value):
        self.__dict__["_unsloth_gc_flag"] = value

    cls.gradient_checkpointing = property(_get, _set)
    cls._unsloth_skip_aware = True


def _gc_keep_layers_env():
    value = os.environ.get("UNSLOTH_GC_KEEP_LAYERS", "").strip().lower()
    if value == "":
        return None
    if value == "0":
        return 0
    if value in ("auto", "max"):
        return value
    try:
        return max(0, int(value))
    except ValueError:
        logger.warning(
            f"Unsloth: UNSLOTH_GC_KEEP_LAYERS = {value!r} is not K, max or auto; ignored."
        )
        return 0


def _apply_every_n_layers(model, every_n_layers):
    """Checkpoint GradientCheckpointingLayer 0, N, 2N...; held by the skip-aware flag so for_training keeps it."""
    try:
        from transformers.modeling_layers import GradientCheckpointingLayer
    except Exception:
        return []
    layers = [
        m
        for m in model.modules()
        if isinstance(m, GradientCheckpointingLayer)
        or "_unsloth_gradient_checkpointing_holder" in m.__dict__
    ]
    skipped = []
    for i, layer in enumerate(layers):
        if every_n_layers > 1 and i % every_n_layers != 0:
            if not isinstance(layer, GradientCheckpointingLayer):
                layer.__dict__["_unsloth_every_n_skip"] = True
                skipped.append(i)
                continue
            if not hasattr(layer, "gradient_checkpointing"):
                continue
            current = layer.__dict__.pop("gradient_checkpointing", None)
            _skip_aware_flag(type(layer))
            if current is not None:
                layer.__dict__["_unsloth_gc_flag"] = current
            layer.__dict__["_unsloth_every_n_skip"] = True
            skipped.append(i)
        else:
            layer.__dict__.pop("_unsloth_every_n_skip", None)
    return skipped


_OFFLOADING_CHECKPOINT_SHIMS = frozenset(
    {"unsloth_checkpoint", "unsloth_offloaded_gradient_checkpoint"}
)


def _checkpoint_offloads(fn):
    # Unsloth checkpoint functions that offload set `_unsloth_offloads`; the zoo shims are known by name.
    return bool(getattr(fn, "_unsloth_offloads", False)) or (
        getattr(fn, "__name__", "") in _OFFLOADING_CHECKPOINT_SHIMS
    )


_GC_KWARGS_WARNED = set()


def _gc_kwargs_note(key, message):
    if key not in _GC_KWARGS_WARNED:
        _GC_KWARGS_WARNED.add(key)
        print(message)


def _patch_checkpointing_flag_walk(PreTrainedModel):
    """transformers asks every module for the flag, and asking one without it raises inside torch. GRPO turns
    checkpointing off and on around each generate, so only the modules that have the flag are handed over."""
    original = getattr(PreTrainedModel, "_set_gradient_checkpointing", None)
    if original is None or getattr(original, "_unsloth_flag_walk", False):
        return
    try:
        source = inspect.getsource(original)
    except Exception:
        return
    asks = 'in self.modules():\n            if hasattr(module, "gradient_checkpointing"):'
    if asks not in source or source.count(".modules()") != 1:
        return

    @functools.wraps(original)
    def _set_gradient_checkpointing(self, *args, **kwargs):
        own = self.__dict__
        if "modules" in own:
            return original(self, *args, **kwargs)
        flagged = modules_with(walk_modules(self), ("gradient_checkpointing",))
        own["modules"] = lambda: iter(flagged)
        try:
            return original(self, *args, **kwargs)
        finally:
            own.pop("modules", None)

    _set_gradient_checkpointing._unsloth_flag_walk = True
    PreTrainedModel._set_gradient_checkpointing = _set_gradient_checkpointing


def patch_gradient_checkpointing_enable_kwargs():
    """Pop every_n_layers / offload from gradient_checkpointing_kwargs; offload under Unsloth's offloading shim would double-offload."""
    try:
        from transformers import PreTrainedModel
        import transformers.modeling_utils as hf_modeling_utils
    except Exception:
        return
    _patch_checkpointing_flag_walk(PreTrainedModel)
    # transformers >= 5.23: both public names and instance wrappers of the old one end here.
    name = next(
        (
            n
            for n in ("_activation_checkpointing_enable", "activation_checkpointing_enable")
            if hasattr(PreTrainedModel, n)
        ),
        "gradient_checkpointing_enable",
    )
    original = getattr(PreTrainedModel, name)
    if getattr(original, "_unsloth_gc_kwargs", False):
        return
    try:
        params = list(inspect.signature(original).parameters)
    except Exception:
        return
    kwargs_name = name.lstrip("_").replace("_enable", "_kwargs")
    positional = [p for p in params if p not in ("self", kwargs_name)]
    native_every = "every_n_layers" in params
    native_offload = "offload" in params
    # transformers >= 5.23 always passes the defaults (1, False) here, so they cannot override the dict.
    forwards_defaults = name == "_activation_checkpointing_enable"

    @functools.wraps(original)
    def gradient_checkpointing_enable(
        self,
        gradient_checkpointing_kwargs = None,
        *args,
        **kwargs,
    ):
        gradient_checkpointing_kwargs = kwargs.pop(kwargs_name, gradient_checkpointing_kwargs)
        kwargs.update(zip(positional, args))
        every = kwargs.pop("every_n_layers", None)
        offload = kwargs.pop("offload", None)
        if gradient_checkpointing_kwargs is not None:
            gc_kwargs = dict(gradient_checkpointing_kwargs)
            dict_every = gc_kwargs.pop("every_n_layers", None)
            dict_offload = gc_kwargs.pop("offload", None)
            if forwards_defaults:
                every = None if every == 1 else every
                offload = offload or None
            every = dict_every if every is None else every
            offload = dict_offload if offload is None else offload
            if len(gc_kwargs) != len(gradient_checkpointing_kwargs):
                gradient_checkpointing_kwargs = gc_kwargs or None
        every = 1 if every is None else int(every)
        if every < 1:
            raise ValueError(f"Unsloth: every_n_layers must be >= 1, got {every}.")
        if offload:
            shim = getattr(hf_modeling_utils, "checkpoint", None)
            if _checkpoint_offloads(shim):
                _gc_kwargs_note(
                    "offload",
                    "Unsloth: gradient checkpointing already offloads activations to host memory, "
                    "so transformers' offload=True is ignored.",
                )
                offload = False
            elif not native_offload:
                _gc_kwargs_note(
                    "offload_native",
                    "Unsloth: gradient checkpointing offload=True needs transformers >= 5.17; ignored. "
                    'use_gradient_checkpointing = "unsloth" offloads activations on any version.',
                )
                offload = False
        if native_offload and offload:
            kwargs["offload"] = True
        if native_every:
            kwargs["every_n_layers"] = 1
        out = original(self, gradient_checkpointing_kwargs, **kwargs)
        if every > 1 or any("_unsloth_every_n_skip" in m.__dict__ for m in walk_modules(self)):
            skipped = _apply_every_n_layers(self, every)
            if every > 1 and not skipped:
                _gc_kwargs_note(
                    "every_n_layers",
                    f"Unsloth: every_n_layers = {every} found no GradientCheckpointingLayer to skip; "
                    "every layer stays checkpointed.",
                )
        return out

    gradient_checkpointing_enable._unsloth_gc_kwargs = True
    setattr(PreTrainedModel, name, gradient_checkpointing_enable)
