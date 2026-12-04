# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Optimizer state bytes per weight for the memory planners (optimizers/auto_fit.py, models/fsdp2_perf.py), for
the optimizers whose state is not torch AdamW's two moments in the weight's dtype."""

import importlib
import importlib.util
import os
import sys

__all__ = ["resolve_optim_name", "state_bytes_fn", "total_state_bytes"]


def _sibling(name):
    """unsloth.optimizers.<name>, or the file beside this one when this module was loaded by path (tests)."""
    if __package__:
        return importlib.import_module(f"{__package__}.{name}")
    key = f"_unsloth_state_size_{name}"
    module = sys.modules.get(key)
    if module is None:
        spec = importlib.util.spec_from_file_location(
            key, os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{name}.py")
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[key] = module
    return module


# torchao low-bit AdamW (optim = "adamw_torch_8bit" / "adamw_torch_4bit"): blocks of 256 / 128 elements, int8 or
# packed 4-bit codes plus one float32 scale per block and a float32 code map (256 / 16 entries), for each of the two
# moments. Weights under 4096 elements or not a whole number of blocks keep zeros_like(weight) moments
# (torchao.optim.adam._AdamBase._new_buffer).
_TORCHAO = {"adamw_torch_8bit": (256, 1.0, 256), "adamw_torch_4bit": (128, 0.5, 16)}
_TORCHAO_MIN = 4096
# optim = "adamw_4bit_unsloth" (optimizers/adamw_4bit.py): packed 4-bit m and v codes plus a float32 scale per 128
# elements each, and v's float32 column scale; others keep float32 moments.
_4BIT_BLOCK = 128
_4BIT_MIN = 4096


def resolve_optim_name(args):
    """TrainingArguments.optim, with the placeholder + optim_args marker optims (muon, adamw_4bit_unsloth) by name."""
    optim = getattr(args, "optim", "") or ""
    name = str(getattr(optim, "value", optim)).strip().lower()
    if _sibling("muon").is_muon_marked(args):
        return "muon"
    if _sibling("adamw_4bit").is_adamw_4bit_marked(args):
        return "adamw_4bit_unsloth"
    return name


def state_bytes_fn(name, model = None):
    """A function p -> optimizer state bytes for weight p, or None for optimizers priced elsewhere."""
    name = str(getattr(name, "value", name) or "").strip().lower()
    if name in _TORCHAO:
        block, code_bytes, qmap = _TORCHAO[name]

        def torchao(p):
            n = p.numel()
            if n >= _TORCHAO_MIN and n % block == 0:
                return int(2 * (n * code_bytes + (n // block) * 4 + qmap * 4))
            return 2 * n * p.element_size()

        return torchao
    if name == "adamw_4bit_unsloth":

        def adamw_4bit(p):
            n = p.numel()
            if n >= _4BIT_MIN and n % _4BIT_BLOCK == 0:
                cols = p.shape[-1] if p.dim() >= 2 and p.shape[-1] % _4BIT_BLOCK == 0 else 0
                return n + 2 * (n // _4BIT_BLOCK) * 4 + cols * 4
            return 8 * n

        return adamw_4bit
    if name == "muon":
        # UnslothMuon: one momentum buffer in the gradient's dtype for 2-D / 3-D hidden weights; embeddings,
        # lm_head, norms and biases take AdamW (two moments in the weight's dtype).
        adamw_ids = set(_sibling("muon").adamw_param_ids_for(model)) if model is not None else set()

        def muon(p):
            n = p.numel()
            if p.ndim in (2, 3) and id(p) not in adamw_ids:
                return n * p.element_size()
            return 2 * n * p.element_size()

        return muon
    return None


def total_state_bytes(
    name,
    params,
    model = None,
):
    fn = state_bytes_fn(name, model)
    if fn is None:
        return None
    return int(sum(fn(p) for p in params))
