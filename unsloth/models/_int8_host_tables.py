# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Embedding tables wait in host RAM while a 4-bit base trains in int8, if only that makes the int8 weights fit.

Gemma 4 E2B and E4B hold several GB of per-layer embeddings, of which a step reads one row per token.
UNSLOTH_INT8_LORA_HOST_TABLES=0 keeps them on the GPU.
"""

import os

import torch

__all__ = [
    "bring_tables_back",
    "keep_tables",
    "make_room_with_tables",
    "needed_tables",
    "note_steps_left",
    "was_too_short",
]

_MOVED = "_unsloth_int8_lora_host_tables"
_NEEDED = "_unsloth_int8_lora_needed_tables"
_KEEP = "_unsloth_int8_lora_keeps_tables"
_STEPS_LEFT = "_unsloth_int8_lora_steps_left"
_TOO_SHORT = "_unsloth_int8_lora_run_too_short"
# Moving the tables and making the int8 weights takes longer than fewer steps save.
_FEWEST_STEPS = 10


def keep_tables(owner):
    """For trainers that generate: a host lookup per new token would slow their rollouts."""
    owner.__dict__[_KEEP] = True


def needed_tables(owner):
    """Whether int8 fitted only with the tables in host RAM, so that attaching it again needs that too."""
    return bool(owner.__dict__.get(_NEEDED))


def note_steps_left(owner, steps):
    owner.__dict__[_STEPS_LEFT] = steps


def was_too_short(owner):
    """Whether only the length of this run kept the tables where they are: the next trainer asks again."""
    return bool(owner.__dict__.pop(_TOO_SHORT, False))


def _bytes(tables):
    return sum(table.weight.numel() * table.weight.element_size() for table in tables)


def _on(tables, device):
    return [table for table in tables if table.weight.device == device]


def make_room_with_tables(model, owner, bases, short):
    """Moves the frozen tables to host RAM if they free the `short` bytes that int8 lacks; whether it did."""
    from .float8_training import _host_ram_fits
    from ._utils import _shares_host_memory
    from .vision import offload_input_embedding, spare_embeddings

    off = os.environ.get("UNSLOTH_INT8_LORA_HOST_TABLES", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    )
    if (
        off
        or short <= 0
        or owner.__dict__.get(_KEEP)
        or getattr(model, "_unsloth_offload_embedding_mode", None) is False
    ):
        return False
    device = bases[0].weight.device
    if _shares_host_memory(device):
        return False
    tables = _on(spare_embeddings(model), device)
    room = _bytes(tables)
    # The 4-bit weights wait in host RAM too.
    if room < short or not _host_ram_fits(room + sum(base.weight.nbytes for base in bases)):
        return False
    steps = owner.__dict__.get(_STEPS_LEFT)
    if steps is not None and steps < _FEWEST_STEPS and not needed_tables(owner):
        owner.__dict__[_TOO_SHORT] = True
        return False
    offload_input_embedding(model, tables)
    owner.__dict__[_MOVED] = (tuple(tables), device)
    owner.__dict__[_NEEDED] = True
    return True


def bring_tables_back(
    model,
    owner,
    spare = 0,
):
    """Puts moved tables back on their GPU if `spare` bytes stay free there."""
    from .float8_training import _cuda_free_bytes, out_of_memory_errors

    tables, device = owner.__dict__.get(_MOVED, ((), None))
    tables = _on(tables, torch.device("cpu"))
    if not tables or _cuda_free_bytes(device) < _bytes(tables) + spare:
        return False
    if device.type == "cuda":
        torch.cuda.empty_cache()  # the int8 weights' memory is cached in pieces too small for a table
    try:
        for table in tables:
            table.to(device)
    except out_of_memory_errors():
        return False  # its hooks look a table up wherever it is
    del owner.__dict__[_MOVED]
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    base._unsloth_embedding_offloaded = False
    return True
