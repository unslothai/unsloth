# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A LoRA init that rewrites the base weights (PiSSA, OLoRA, CorDA, LoftQ, LoRA-GA) leaves W_res = W - s * B0 @ A0
in the base layer, so ``disable_adapter()`` scores the residual, a model that never existed. GRPO / RLOO / DPO /
KTO / Online DPO / distillation use ``disable_adapter()`` as the reference (Unsloth drops TRL's frozen "ref" adapter
copy for vLLM LoRA sync and MoE target_parameters). Inside ``disable_adapter()`` the layers holding an
``_unsloth_initial_lora`` snapshot are re-enabled with the snapshot factors swapped in (W_res + s * B0 @ A0, the
initial model, which is also what TRL's "ref" copy computes), their LoRA dropout off; the trained Parameters are put
back on exit. No in-place write, so a pending backward of an earlier policy forward is untouched.
A zero init (no snapshot) never enters here. UNSLOTH_REF_INITIAL_LORA=0 restores the plain adapters-off reference."""

import contextlib
import os
import weakref

import torch

__all__ = ["mark_snapshot", "swap_in_initial_lora", "wanted"]

# Bumped whenever any model gets a snapshot: False means no residual init in this process, so nothing to do.
_GENERATION = [0]
_PLANS = weakref.WeakKeyDictionary()
_WARNED = set()


def mark_snapshot():
    _GENERATION[0] += 1


def wanted():
    return _GENERATION[0] != 0 and os.environ.get("UNSLOTH_REF_INITIAL_LORA", "1") != "0"


def _sharded(model, modules):
    # FSDP / FSDP2 re-set the parameters they manage on every forward, undoing the swap (reference = policy, KL 0).
    for m in model.modules():
        name = type(m).__name__
        if name == "FullyShardedDataParallel" or name.startswith("FSDP"):
            return True
    # ZeRO-3 / DTensor sharding is model wide: one snapshot layer tells.
    return any(
        hasattr(p, "ds_id") or type(p).__name__ == "DTensor" for p in modules[0].parameters()
    )


def _plan(model):
    cached = _PLANS.get(model)
    if cached is not None and cached[0] == _GENERATION[0]:
        modules = cached[1]
    else:
        modules = [m for m in model.modules() if getattr(m, "_unsloth_initial_lora", None)]
    # Sharding can start after the first call (accelerator.prepare), so recheck until it is seen; it is permanent.
    if modules and _sharded(model, modules):
        modules = None
    try:
        _PLANS[model] = (_GENERATION[0], modules)
    except TypeError:
        pass
    return modules


def _warn_once(reason):
    if reason in _WARNED:
        return
    _WARNED.add(reason)
    from unsloth_zoo.log import logger

    logger.warning(
        f"Unsloth: the reference model of a residual LoRA init (PiSSA, OLoRA, ...) stays the residual base: {reason}."
    )


@contextlib.contextmanager
def swap_in_initial_lora(model):
    """Call inside disable_adapter(): re-enables the snapshot layers with their initial factors, then undoes it."""
    from unsloth.models._utils import _lora_factors

    modules = _plan(model)
    if modules is None:
        _warn_once("FSDP / DeepSpeed ZeRO-3 sharded parameters are not supported")
        modules = ()
    swapped = []  # (holder, attr, original Parameter)
    enabled = []  # layers re-enabled here
    dropouts = []  # dropout modules put in eval mode here
    try:
        for module in modules:
            initial = module._unsloth_initial_lora
            if getattr(module, "merged", False) or not getattr(module, "disable_adapters", False):
                continue
            active = getattr(module, "active_adapters", None)
            if active is None:
                continue
            active = [active] if isinstance(active, str) else list(active)
            if not active or any(k not in initial for k in active):
                _warn_once("an active adapter has no initial snapshot")
                continue
            if any(getattr(module, "use_dora", {}).get(k, False) for k in active):
                _warn_once("DoRA is not supported")
                continue
            if any(getattr(module, "lora_bias", {}).get(k, False) for k in active):
                _warn_once("lora_bias is not supported")
                continue
            if all(not initial[k][2] for k in active):
                continue  # lora_alpha = 0: the base rewrite was a no-op
            factors = [row for row in _lora_factors(module) if row[0] in active]
            for k, a, a_name, b, b_name in factors:
                A0, B0, _ = initial[k]
                for holder, attr, value in ((a, a_name, A0), (b, b_name, B0)):
                    live = getattr(holder, attr)
                    swapped.append((holder, attr, live))
                    setattr(holder, attr, torch.nn.Parameter(value.to(live), requires_grad = False))
                dropout = getattr(module, "lora_dropout", None)
                dropout = dropout[k] if dropout is not None and k in dropout else None
                if dropout is not None and dropout.training:
                    dropout.training = False
                    dropouts.append(dropout)
            module._disable_adapters = False
            enabled.append(module)
        yield
    finally:
        for module in enabled:
            module._disable_adapters = True
        for dropout in dropouts:
            dropout.training = True
        for holder, attr, live in reversed(swapped):
            setattr(holder, attr, live)
