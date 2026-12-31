# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Imports nothing, so the CPU route can use it too."""


def keep_rope_out_of_ddp(model):
    """Every rank keeps its own RoPE frequencies: DDP and FSDP1 copy rank 0's buffers by position, and transformers
    5.0 to 5.15 register one per layer type in set order, which differs per process.

    `_unsloth_fixed_buffers` names a module's buffers that never change, even if this rank keeps one elsewhere: DDP
    would send them at every step, and hang if the ranks' lists differ."""
    import os

    # The switch that makes DDP start every rank from rank 0's frozen weights covers these too.
    skip_fixed = os.environ.get("UNSLOTH_DDP_SYNC_FROZEN", "0") != "1"
    ignored = list(getattr(model, "_ddp_params_and_buffers_to_ignore", None) or [])
    for module_name, module in model.named_modules():
        names = [n for n, _ in module.named_buffers(recurse = False) if n.endswith("inv_freq")]
        if names != sorted(names):
            # FSDP1 reads no ignore list, and a later PEFT wrap renames the modules: a fixed order holds for both.
            for name in sorted(names):
                module._buffers[name] = module._buffers.pop(name)
        if skip_fixed:
            names += sorted(vars(module).get("_unsloth_fixed_buffers", ()))
        for name in names:
            fqn = f"{module_name}.{name}" if module_name else name
            if fqn not in ignored:
                ignored.append(fqn)
    if ignored:
        model._ddp_params_and_buffers_to_ignore = ignored
    return model
