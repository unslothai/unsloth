# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import torch


# Not in modeling.py: unsloth_zoo would compile it as a graph of its own, which makes every step slower.
def add_expert_lora(out, x, lora, counts, sizes):
    if lora is None:
        return out
    from .modeling import _count, _lora_grouped_mm

    first, second, scaling = lora
    grouped = _lora_grouped_mm()
    if grouped is not None:
        _count("expert_lora_grouped")
        offsets = torch.cumsum(counts, 0, dtype = torch.int32)
        delta = grouped(x, first.to(x.dtype), second.to(x.dtype), offsets, 1.0)
        return out + delta.float() * scaling
    _count("expert_lora_loop")
    deltas = []
    for expert_idx, rows in enumerate(torch.split(x, sizes)):
        if rows.shape[0]:
            deltas.append((rows @ first[expert_idx].to(x.dtype)) @ second[expert_idx].to(x.dtype))
    if not deltas:
        return out
    return out + torch.cat(deltas).float() * scaling
