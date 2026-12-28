# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Which reference a DPO / KTO checkpoint was trained against. Imports nothing: tp_native and ep_native also run alone."""

import os

__all__ = ["BASE_REFERENCE_MARKER", "mark_base_reference", "refuse_other_reference"]

BASE_REFERENCE_MARKER = "unsloth_base_reference"


def mark_base_reference(trainer, folder):
    # transformers >= 5.23 calls _save on every rank.
    if not getattr(trainer.args, "should_save", True):
        return
    path = os.path.join(folder, BASE_REFERENCE_MARKER)
    if getattr(trainer, "_unsloth_base_reference", False):
        with open(path, "w", encoding = "utf-8") as f:
            f.write("1\n")
    elif os.path.isfile(path):
        os.remove(path)


def refuse_other_reference(trainer, checkpoint):
    was_base = getattr(trainer, "_unsloth_base_reference", None)
    if was_base is None or getattr(trainer, "ref_model", None) is not None:
        return
    marked = os.path.isfile(os.path.join(checkpoint, BASE_REFERENCE_MARKER))
    saved = os.path.isfile(os.path.join(checkpoint, "ref", "adapter_config.json"))
    if was_base and saved and not marked:
        raise ValueError(
            f"Unsloth: {checkpoint} was trained against the adapter in its ref/ folder, which this kind of parallel "
            "training cannot restore. Resume on one GPU, with DDP or with UNSLOTH_FSDP2=1."
        )
    if marked and not was_base:
        raise ValueError(
            f"Unsloth: {checkpoint} was trained against the base model, but this model starts from a trained "
            "adapter. Load the base model with a new LoRA, then resume."
        )
