# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Streamed denoiser: each block runs both guidance branches while its weights are on the card, so a step uploads
them once instead of once per branch. Every block call keeps its plain inputs and shapes, so outputs are
bit-identical. UNSLOTH_DIFFUSION_CFG_PAIR=0 streams each branch on its own; UNSLOTH_DIFFUSION_CFG_PAIR_Q21=0 only
Qwen-Image-2.1's; UNSLOTH_DIFFUSION_CFG_PAIR_WAN=0 only Wan's (a single streamed Wan then takes the doubled batch);
UNSLOTH_DIFFUSION_CFG_PAIR_HV15=0 only HunyuanVideo-1.5's (it then takes the padded, masked doubled batch)."""

from __future__ import annotations

import os
import threading
from typing import Any, Optional

CFG_PAIR_ENV = "UNSLOTH_DIFFUSION_CFG_PAIR"
CFG_PAIR_Q21_ENV = "UNSLOTH_DIFFUSION_CFG_PAIR_Q21"
CFG_PAIR_WAN_ENV = "UNSLOTH_DIFFUSION_CFG_PAIR_WAN"
CFG_PAIR_HV15_ENV = "UNSLOTH_DIFFUSION_CFG_PAIR_HV15"

# class -> (block list attr, where each block's output goes next: a kwarg name or a positional index)
PAIRED_CLASSES = {
    "QwenImageTransformer2DModel": (
        "transformer_blocks",
        ("encoder_hidden_states", "hidden_states"),
    ),
    "QwenImage21Transformer2DModel": ("transformer_blocks", ("hidden_states",)),
    # positional block args: index 0 is hidden_states (diffusers 0.36-0.42)
    "WanTransformer3DModel": ("blocks", (0,)),
    # positional block args (hidden_states, encoder_hidden_states, temb, attention_mask, freqs_cis), diffusers 0.36+
    "HunyuanVideo15Transformer3DModel": ("transformer_blocks", (0, 1)),
}

# Own kill switch per class. A single streamed Wan (2.1, 2.2 TI2V-5B) pairs too: its doubled batch picks other GEMM
# tiles, so a render's latents depended on whether that batch had room (free VRAM, CUDA graphs armed), not the seed.
# HunyuanVideo-1.5 pairs so each branch keeps its own trimmed prompt (the doubled batch pads one: masked attention).
CLASS_SWITCH = {
    "WanTransformer3DModel": CFG_PAIR_WAN_ENV,
    "HunyuanVideo15Transformer3DModel": CFG_PAIR_HV15_ENV,
}

# (attention submodule, flag attribute, reader): the second branch skips the pre-hook that sets the flag, so its value
# is read off its own trimmed inputs and set on each block around its call only.
BRANCH_FLAGS = {
    "HunyuanVideo15Transformer3DModel": (
        "attn",
        "_unsloth_null_attn_mask",
        "hunyuan_branch_null_mask",
    ),
}

# (cache kwarg, block entry kwarg, mode kwarg, pairing mode): decode steps only read their branch's prefix K/V; the
# prefill writes it and walks every block's processor, so it stays plain.
BRANCH_CACHES = {
    "QwenImage21Transformer2DModel": ("kv_cache", "layer_cache", "kv_cache_mode", "cached"),
}

# Prologue modules replayed from the first branch when both pass the same input objects: block-level offload hooks each
# child of a Sequential, so calling it again would upload it and step its prefetch chain. Modulation reads only those.
SHARED_PROLOGUE = {
    "QwenImage21Transformer2DModel": (("modulation",), ("timestep", "hidden_states")),
}

_OFF = ("0", "off", "false", "no", "disable", "disabled")

# Held while a denoiser's block list is swapped for the second branch's prologue / epilogue. A thread that walks the
# module tree by name meanwhile (the cast cache writes beside the render) takes it, or it sees a one-block list.
SWAP_LOCK = threading.RLock()


def cfg_pair_enabled() -> bool:
    return (os.environ.get(CFG_PAIR_ENV) or "").strip().lower() not in _OFF


class NotPairable(Exception):
    pass


class SkipStep(NotPairable):
    """This step stays plain; later steps of the shape may still pair."""


class _Captured(Exception):
    pass


def _bg() -> Any:
    from . import diffusion_block_graph as bg
    return bg


def _hook_refs(module: Any) -> list:
    return list(getattr(getattr(module, "_diffusers_hook", None), "_fn_refs", None) or ())


def below_hook_ref(block: Any) -> Any:
    """The offload hook reference whose ``forward`` is the block's own compute (compiled below the hook or not)."""
    bg = _bg()
    if bg._group_offload_hook(block) is None:
        return None
    refs = _hook_refs(block)
    target = getattr(block, "_unsloth_below_hook_ref", None)
    if any(r is target for r in refs):
        return target
    for r in refs:
        if bg._own_forward(getattr(r, "forward", None), block) is not None:
            return r
    return None


def root_forward(module: Any, fallback: Any = None) -> Any:
    """The forward below the denoiser's top-level offload hook, else ``fallback`` if that is the plain forward."""
    bg = _bg()
    for r in _hook_refs(module):
        fn = getattr(r, "forward", None)
        if bg._own_forward(fn, module) is not None:
            return fn
    if not _hook_refs(module) and bg._own_forward(fallback, module) is not None:
        return fallback
    return None


def _off(env: str) -> bool:
    return (os.environ.get(env) or "").strip().lower() in _OFF


def _spec(module: Any, expert: bool = False) -> Optional[tuple]:
    cls = type(module)
    if not cls.__module__.startswith("diffusers."):
        return None
    if cls.__name__ in BRANCH_CACHES and _off(CFG_PAIR_Q21_ENV):
        return None
    if cls.__name__ in CLASS_SWITCH and _off(CLASS_SWITCH[cls.__name__]):
        return None
    return PAIRED_CLASSES.get(cls.__name__)


def _streams_a_block(module: Any) -> bool:
    try:
        from .diffusion_memory import _offload_groups
        return any(
            not getattr(g, "_unsloth_resident", False)
            and getattr(g, "offload_leader", None) is not module
            for g in _offload_groups(module)
        )
    except Exception:  # noqa: BLE001 - unreadable layout: treat as streamed, the block checks still apply
        return True


def pair_decline(
    module: Any,
    fallback_forward: Any = None,
    expert: bool = False,
    placed: bool = True,
) -> Optional[str]:
    """Why the guidance branches cannot pair per streamed block, or None. ``placed=False`` (before the offload hooks
    exist) stops after the checks the placement does not decide."""
    if not cfg_pair_enabled():
        return f"{CFG_PAIR_ENV}=0"
    name = type(module).__name__
    if name in CLASS_SWITCH and _off(CLASS_SWITCH[name]):
        return f"{CLASS_SWITCH[name]}=0"
    spec = _spec(module, expert)
    if spec is None:
        return f"{name} has no paired block loop"
    import torch

    blocks = getattr(module, "_modules", {}).get(spec[0])
    if not isinstance(blocks, torch.nn.ModuleList) or not len(blocks):
        return "no block list"
    if not placed:
        return None
    if any(below_hook_ref(b) is None for b in blocks):
        return "a block runs without an offload hook to pair below"
    inside = {id(m) for b in blocks for m in b.modules()}
    for name in SHARED_PROLOGUE.get(type(module).__name__, ((), ()))[0]:
        shared = getattr(module, "_modules", {}).get(name)
        if isinstance(shared, torch.nn.Module):
            inside.update(id(m) for m in shared.modules())
    for name, sub in module.named_modules():
        if sub is module or id(sub) in inside:
            continue
        if (
            getattr(sub, "_diffusers_hook", None) is not None
            or getattr(sub, "_hf_hook", None) is not None
        ):
            return f"{name} carries its own hook"
    if root_forward(module, fallback_forward) is None:
        return "the denoiser's own forward is not reachable below its hooks"
    if not _streams_a_block(module):
        return "every block stays resident"
    return None


class _BlockFlag:
    """Sets one block's attention flag to the second branch's value for its call, then puts the first's back."""

    def __init__(self, block: Any, flag: tuple) -> None:
        self.attn = getattr(block, flag[0], None)
        self.attr, self.value = flag[1], flag[2]
        self.held = False

    def __enter__(self) -> None:
        if self.attn is not None:
            self.held = getattr(self.attn, self.attr, False)
            setattr(self.attn, self.attr, self.value)

    def __exit__(self, *_exc: Any) -> None:
        if self.attn is not None:
            setattr(self.attn, self.attr, self.held)


def _modules() -> tuple:
    import torch

    class _Probe(torch.nn.Module):
        call: Any = None

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            self.call = (args, kwargs)
            raise _Captured

    class _Inject(torch.nn.Module):
        out: Any = None

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            return self.out

    return _Probe, _Inject


def _replay(out: Any) -> Any:
    _, inject_cls = _modules()
    stand_in = inject_cls()
    stand_in.out = out
    return stand_in


class PairedForward:
    """Second branch rides the first's block calls; its prologue/epilogue run the stock forward on a one-block list."""

    def __init__(
        self,
        module: Any,
        expert: bool = False,
    ) -> None:
        import torch

        probe_cls, inject_cls = _modules()
        self.probe, self.inject = probe_cls(), inject_cls()
        self.probe_list = torch.nn.ModuleList([self.probe])
        self.inject_list = torch.nn.ModuleList([self.inject])
        self.blocks_attr, self.carry = _spec(module, expert)
        self.positional = any(isinstance(key, int) for key in self.carry)
        self.branch_cache = BRANCH_CACHES.get(type(module).__name__)

    def align(self, first: tuple, second: tuple) -> tuple:
        """The template was recorded on the prefill step; both branches share this step's cache mode."""
        if self.branch_cache is None:
            return second
        mode_kw = self.branch_cache[2]
        args2, kwargs2 = second
        if mode_kw not in kwargs2 or mode_kw not in first[1]:
            return second
        return args2, {**kwargs2, mode_kw: first[1][mode_kw]}

    @staticmethod
    def _branch_flag(module: Any, kwargs2: dict) -> Optional[tuple]:
        """(attention attr, flag attr, the second branch's value), or None when the class keeps no per-branch flag."""
        spec = BRANCH_FLAGS.get(type(module).__name__)
        if spec is None or getattr(module, "_unsloth_trim_hook", None) is None:
            return None
        from . import diffusion_attention

        attn_attr, flag_attr, reader = spec
        return attn_attr, flag_attr, bool(getattr(diffusion_attention, reader)(kwargs2))

    def run(self, module: Any, outer: Any, root_fn: Any, first: tuple, second: tuple) -> tuple:
        """(first output, second output). ``outer`` is the hooked forward a plain first-branch call goes through."""
        import torch

        (args1, kwargs1), (args2, kwargs2) = first, second
        if args1 or args2:
            raise NotPairable("positional arguments")
        for kw in (kwargs1, kwargs2):
            if kw.get("controlnet_block_samples") is not None:
                raise NotPairable("ControlNet residuals")
            att = kw.get("attention_kwargs") or {}
            if isinstance(att, dict) and att.get("scale", 1.0) != 1.0:
                raise NotPairable("a LoRA scale in attention_kwargs")
        shared_names, same_inputs = SHARED_PROLOGUE.get(type(module).__name__, ((), ()))
        if shared_names and any(kwargs2.get(k) is not kwargs1.get(k) for k in same_inputs):
            raise SkipStep("the branches do not share the prologue inputs")
        second_cache = None
        if self.branch_cache is not None:
            cache_kw, _entry_kw, mode_kw, mode = self.branch_cache
            if kwargs1.get(mode_kw) != mode or kwargs2.get(mode_kw) != mode:
                raise SkipStep(f"{mode_kw} is not {mode!r}")
            second_cache = kwargs2.get(cache_kw)
            if second_cache is None or second_cache is kwargs1.get(cache_kw):
                raise NotPairable("the branches do not own separate caches")
        flag = self._branch_flag(module, kwargs2)
        mods = module._modules
        blocks = mods[self.blocks_attr]
        refs = [below_hook_ref(b) for b in blocks]
        if any(r is None for r in refs):
            raise NotPairable("a block lost its offload hook")
        last = len(blocks) - 1
        state: dict = {}
        shared_out: dict = {}

        def nested(stand_in: Any) -> Any:
            saved = mods[self.blocks_attr]
            saved_shared = {name: mods[name] for name in shared_names}
            if set(shared_out) != set(shared_names):
                raise NotPairable("the first branch skipped a shared prologue module")
            with SWAP_LOCK:
                mods[self.blocks_attr] = stand_in
                for name in shared_names:
                    mods[name] = _replay(shared_out[name])
                try:
                    return root_fn(**kwargs2)
                finally:
                    mods[self.blocks_attr] = saved
                    mods.update(saved_shared)

        def paired(index: int, compute: Any) -> Any:
            def call(*a: Any, **k: Any) -> Any:
                out = compute(*a, **k)
                if index == 0:
                    try:
                        nested(self.probe_list)
                    except _Captured:
                        pass
                    p_args, p_kwargs = self.probe.call
                    self.probe.call = None
                    if p_args and not self.positional:
                        raise NotPairable("positional block arguments")
                    if self.positional and len(p_args) <= max(
                        k for k in self.carry if isinstance(k, int)
                    ):
                        raise NotPairable("a block call lacks its positional hidden states")
                    state["args"] = list(p_args)
                    state["kwargs"] = dict(p_kwargs)
                    if second_cache is not None and self.branch_cache[1] not in p_kwargs:
                        raise NotPairable("a block call carries no cache entry")
                if second_cache is not None:
                    from .diffusion_q21_host_prefix import onload
                    state["kwargs"][self.branch_cache[1]] = onload(second_cache.get_layer(index))
                if flag is None:
                    second_out = compute(*state["args"], **state["kwargs"])
                else:
                    with _BlockFlag(blocks[index], flag):
                        second_out = compute(*state["args"], **state["kwargs"])
                carried = (second_out,) if isinstance(second_out, torch.Tensor) else second_out
                for key, value in zip(self.carry, carried):
                    if isinstance(key, int):
                        state["args"][key] = value
                    else:
                        state["kwargs"][key] = value
                if index == last:
                    self.inject.out = second_out
                    try:
                        state["out"] = nested(self.inject_list)
                    finally:
                        self.inject.out = None
                return out

            return call

        saved = [r.forward for r in refs]
        handles = [
            mods[name].register_forward_hook(
                lambda _m, _a, out, _name = name: shared_out.__setitem__(_name, out)
            )
            for name in shared_names
        ]
        try:
            for i, r in enumerate(refs):
                r.forward = paired(i, saved[i])
            mine = outer(*args1, **kwargs1)
        finally:
            for r, fn in zip(refs, saved):
                r.forward = fn
            for handle in handles:
                handle.remove()
        if "out" not in state:
            raise NotPairable("the forward never reached its last block")
        return mine, state["out"]
