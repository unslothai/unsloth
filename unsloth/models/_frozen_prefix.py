# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Skip the autograd graph of frozen bottom layers."""

import os
import weakref

import torch
import torch.nn as nn

__all__ = ["install_frozen_prefix_skip", "FROZEN_PREFIX_STATS"]

FROZEN_PREFIX_STATS = {"forwards": 0, "layers": 0}

# Modules after the decoder stack whose trainable parameters keep the cut valid.
_HEAD_NAMES = ("lm_head", "score", "classifier")


def _enabled():
    return os.environ.get("UNSLOTH_FROZEN_PREFIX_SKIP", "1") != "0"


def _layer_class():
    try:
        from transformers.modeling_layers import GradientCheckpointingLayer
    except Exception:
        return None
    return GradientCheckpointingLayer


def _decoder_stacks(model):
    layer_class = _layer_class()
    if layer_class is None:
        return []
    stacks = []
    for module in model.modules():
        if isinstance(module, nn.ModuleList) and len(module) > 1:
            if all(isinstance(layer, layer_class) for layer in module):
                stacks.append(module)
    return stacks


def _head_parameters(model):
    ids = set()
    for name, module in model.named_modules():
        if name.rsplit(".", 1)[-1] in _HEAD_NAMES:
            ids.update(id(p) for p in module.parameters())
    try:
        output = model.get_output_embeddings()
    except Exception:
        output = None
    if output is not None:
        ids.update(id(p) for p in output.parameters())
    # A tied head is the input embedding: training it needs the gradient below the cut.
    try:
        embedding = model.get_input_embeddings()
    except Exception:
        embedding = None
    if embedding is not None:
        ids.difference_update(id(p) for p in embedding.parameters())
    return ids


def _first_trainable(stack):
    for index, layer in enumerate(stack):
        if any(p.requires_grad for p in layer.parameters()):
            return index
    return None


def _plan(model, stacks, heads):
    """(stack, k) when the first k layers of one stack, and everything feeding them, hold nothing trainable."""
    if any(
        getattr(layer, "_unsloth_pipeline_stand_in", False) for stack in stacks for layer in stack
    ):
        # Pipeline parallel: later stages' first layers pass through, so the skip is off.
        return None
    for stack in stacks:
        k = _first_trainable(stack)
        if not k:
            continue
        trainable = {id(p) for p in model.parameters() if p.requires_grad}
        upper = {id(p) for layer in stack[k:] for p in layer.parameters() if p.requires_grad}
        if not trainable.issubset(upper | heads):
            return None
        if not stack[k].training:
            return None
        if any(getattr(layer, "_compiled_call_impl", None) is not None for layer in stack[:k]):
            return None  # hooks would sit inside a compiled call
        return stack, k
    return None


def _detach(value):
    if isinstance(value, torch.Tensor) and value.requires_grad:
        return value.detach()
    if isinstance(value, tuple) and any(
        isinstance(item, torch.Tensor) and item.requires_grad for item in value
    ):
        return tuple(_detach(item) for item in value)
    return value


def _detach_inputs(module, args, kwargs):
    return tuple(_detach(arg) for arg in args), {
        key: _detach(value) for key, value in kwargs.items()
    }


def _input_leaves(args, kwargs):
    # Nested too: transformers takes attention_mask as a {layer type: mask} mapping.
    try:
        from torch.utils._pytree import tree_leaves
    except Exception:
        return (*args, *kwargs.values())
    return tree_leaves((args, kwargs))


def _several_ranks():
    """Ranks may swap different layers and so choose different cuts, while a replay can hold collectives."""
    dist = torch.distributed
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def _leaf(hidden):
    """Not a leaf, so inter-layer code may write in place (Qwen3-VL DeepStack); x - zero is exact."""
    hidden = hidden.detach()
    zero = torch.zeros((), device = hidden.device, dtype = hidden.dtype, requires_grad = True)
    try:
        return hidden.sub_(zero)
    except RuntimeError:
        return hidden.clone().sub_(zero)


def _checkpointed(stack):
    return any(getattr(layer, "gradient_checkpointing", False) for layer in stack)


def _embedding_anchor_dropper(stack):
    def drop_embedding_anchor(module, args, output):
        # Read again: a later pre-hook (kept layers resized per batch) can turn checkpointing back on.
        if _checkpointed(stack):
            return None
        # enable_input_require_grads marks the frozen lookup as a leaf even without checkpointing.
        if isinstance(output, torch.Tensor) and output.is_leaf and output.requires_grad:
            return output.detach()

    return drop_embedding_anchor


def install_frozen_prefix_skip(model):
    if model is None or not hasattr(model, "register_forward_pre_hook"):
        return model
    if getattr(model, "_unsloth_frozen_prefix", None) is not None:
        return model
    state = {"stacks": None, "active": None, "disabled": False}
    model_ref = weakref.ref(model)

    def _cut_output(module, args, output):
        state["ran"] = True
        if isinstance(output, torch.Tensor):
            output = _leaf(output)
        elif isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
            output = type(output)((_leaf(output[0]), *output[1:]))
        else:
            return None
        state["cut"] = True
        # One cut per forward; looped models (Ouro) keep graph and checkpointing on later runs.
        _release(state["active"])
        return output

    def _release(active):
        if active is None:
            return
        for handle in active["handles"]:
            handle.remove()
        for layer, flag in active["flags"]:
            layer.gradient_checkpointing = flag

    def _restore():
        active = state["active"]
        state["active"] = None
        _release(active)

    def _pre(module, args, kwargs):
        if torch.compiler.is_compiling():
            return None  # inside the caller's torch.compile: hook registration cannot be traced
        _restore()
        if not torch.is_grad_enabled():
            return None  # builds no graph: keep the cut of one still waiting for its backward (DPO reference)
        outer = model_ref()
        swapper = getattr(outer, "_unsloth_block_swap", None)
        # Block swap ends its step at the lowest layer of the backward, so it must know the cut.
        end_backward_at = getattr(swapper, "end_backward_at", None)
        if end_backward_at is not None:
            end_backward_at(0)
        if state["disabled"] or not _enabled() or not module.training:
            return None
        if any(
            isinstance(x, torch.Tensor) and x.requires_grad for x in _input_leaves(args, kwargs)
        ):
            return None
        if outer is None or (swapper is not None and (end_backward_at is None or _several_ranks())):
            return None
        if state["stacks"] is None:
            state["stacks"] = _decoder_stacks(outer)
            state["heads"] = _head_parameters(outer)
        plan = _plan(outer, state["stacks"], state["heads"])
        if plan is None:
            return None
        stack, k = plan
        checkpointed = _checkpointed(stack)
        if swapper is not None and (
            not checkpointed
            or getattr(stack, "_unsloth_block_swap", None) is not swapper
            or not end_backward_at(k)
        ):
            return None
        if not checkpointed:
            # The input-grad hook stays for a later checkpointed step; layer k needs no input gradient here.
            if (
                getattr(outer, "_unsloth_gradient_checkpointing", None) is not False
                or len(state["stacks"]) != 1
            ):
                return None
            try:
                embedding = outer.get_input_embeddings()
            except (AttributeError, NotImplementedError):
                return None
            if type(embedding) is not nn.Embedding or embedding.weight.requires_grad:
                return None
            # A user hook may consume this gradient or supply a differentiable input.
            if (
                embedding._backward_hooks
                or embedding._backward_pre_hooks
                or not embedding._forward_hooks
                or any(
                    getattr(hook, "__name__", None)
                    not in ("make_inputs_require_grads", "make_inputs_require_grad")
                    for hook in embedding._forward_hooks.values()
                )
            ):
                return None
            handle = embedding.register_forward_hook(_embedding_anchor_dropper(stack))
            state["active"] = {"flags": [], "handles": [handle], "k": k}
            state["ran"] = False
            return None
        flags, handles = [], []
        for layer in stack[:k]:
            # A kept layer reads False: save the underlying flag so restoring does not disable checkpointing.
            raw = (
                layer.__dict__.get("_unsloth_gc_flag")
                if getattr(type(layer), "_unsloth_skip_aware", False)
                else None
            )
            flags.append((layer, layer.gradient_checkpointing if raw is None else raw))
            # Off: the hooks then run outside the checkpoint, and the layer runs once.
            layer.gradient_checkpointing = False
            handles.append(layer.register_forward_pre_hook(_detach_inputs, with_kwargs = True))
        handles.append(stack[k - 1].register_forward_hook(_cut_output))
        state["cut"] = state["ran"] = False
        state["active"] = {"flags": flags, "handles": handles, "k": k}
        return None

    def _post(module, args, output):
        if torch.compiler.is_compiling():
            return None
        active = state["active"]
        _restore()
        if active is None or output is None:
            return None  # also the always_call run after a forward that raised
        if not state["ran"]:
            return None
        if not state["cut"]:
            # Layer k would have had an input without grad: its adapters got no gradient this step.
            state["disabled"] = True
            raise RuntimeError(
                "Unsloth: the frozen-prefix skip could not mark the first trainable layer's input "
                "(unexpected layer output). Set UNSLOTH_FROZEN_PREFIX_SKIP=0 and rerun."
            )
        FROZEN_PREFIX_STATS["forwards"] += 1
        FROZEN_PREFIX_STATS["layers"] += active["k"]
        return None

    try:
        handles = (
            model.register_forward_pre_hook(_pre, with_kwargs = True, prepend = True),
            model.register_forward_hook(_post, always_call = True),
        )
    except Exception:
        return model
    try:
        model._unsloth_frozen_prefix = handles
    except Exception:
        for handle in handles:
            handle.remove()
    return model
