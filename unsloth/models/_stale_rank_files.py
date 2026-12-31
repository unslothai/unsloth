# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Finds the rank files that an older run left in a checkpoint folder which a later run saved again."""

import os

import torch

__all__ = ["older_run_reason", "older_run_line", "older_run_refusal"]


def _positional_optimizer(checkpoint, subdir):
    """A one-GPU Trainer numbers optimizer.pt's parameters; the writers of rank files (with a list) name them."""
    from .portable_resume import PORTABLE_OPTIMIZER, _is_named
    from .tp_native import RANK_INVENTORY, _load_payload_mapped

    path = os.path.join(checkpoint, PORTABLE_OPTIMIZER)
    if not os.path.isfile(path) or not os.path.isfile(
        os.path.join(checkpoint, subdir, RANK_INVENTORY)
    ):
        return False
    state = _load_payload_mapped(path)
    groups = state.get("param_groups") if isinstance(state, dict) else None
    return bool(groups) and any(g.get("params") for g in groups) and not _is_named(state)


# Full finetuning: its smallest tensors are enough, every trained tensor changes at every step.
_WHOLE_MODEL_TENSORS = 32


def _root_weights(model, checkpoint, weights):
    """{parameter name: whole tensor} of the folder's own weights, only what is cheap to read."""
    from .fsdp2_native import checkpoint_state_by_name

    if isinstance(getattr(model, "peft_config", None), dict):
        return checkpoint_state_by_name(model, checkpoint)[0]
    import json

    try:
        from safetensors import safe_open
    except ImportError:
        return {}
    index = os.path.join(checkpoint, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index, encoding = "utf-8") as f:
            files = json.load(f)["weight_map"]
    else:
        files = dict.fromkeys(weights, "model.safetensors")
    out = {}
    for name in sorted(weights, key = lambda n: (weights[n].numel(), n)):
        path = os.path.join(checkpoint, files.get(name, ""))
        if name not in files or not os.path.isfile(path):
            continue
        with safe_open(path, framework = "pt") as f:
            if name in f.keys():
                out[name] = f.get_tensor(name)
        if len(out) == _WHOLE_MODEL_TENSORS:
            break
    return out


def _holds_only_copies(model):
    """A later tensor / expert parallel rank: its whole tensors are copies, and the folder holds the first rank's."""
    from .ep_native import _mesh
    from .tp_native import _tp_meshes

    return any(m is not None and m.get_local_rank() for m in (_tp_meshes(model)[0], _mesh(model)))


def _other_weights(model, checkpoint, weights):
    """Name of a rank file tensor that is not what the folder's own weights hold, else None."""
    from .portable_resume import _layouts_of, _shard_runs, _to_local
    from .tp_native import _is_dtensor

    whole, layouts = _root_weights(model, checkpoint, weights), _layouts_of(model)
    copies = _holds_only_copies(model)
    for name, p in model.named_parameters():
        saved, full = weights.get(name), whole.get(name)
        if saved is None or full is None or (copies and not _is_dtensor(p)):
            continue
        smap = None
        if tuple(full.shape) != tuple(saved.shape):
            smap = _shard_runs(p, layouts) if _is_dtensor(p) else None
            if smap is None or smap[0] != tuple(full.shape):
                continue  # an expert parallel slice, or a shard that only a gather can place
        mine = _to_local(name, full, smap, saved)
        if not torch.equal(mine.nan_to_num(), saved.to(mine.dtype).nan_to_num()):
            return name
    return None


def older_run_reason(model, checkpoint, subdir, weights):
    """Why this rank's `weights` belong to an older run than the folder's own files; None if they match."""
    try:
        if _positional_optimizer(checkpoint, subdir):
            return "a run on one GPU saved its optimizer there later"
        name = _other_weights(model, checkpoint, weights)
    except Exception:
        return None  # nothing to compare with (node-local storage, files of an older version)
    return None if name is None else f"its weights are not those of the rank files ({name})"


def older_run_line(checkpoint, subdir, reason):
    return (
        f"Unsloth: {checkpoint}/{subdir} was left by an older run: {reason}. Resuming from the checkpoint's 1-GPU "
        "adapter and optimizer state, resharded."
    )


def older_run_refusal(checkpoint, subdir, reason):
    return (
        f"Unsloth: {checkpoint} holds two runs: {subdir} was left by an older one ({reason}), and the later one "
        "saved no 1-GPU optimizer.pt to resume from. Resume from another checkpoint, or load this one with "
        "from_pretrained and start a new training."
    )
