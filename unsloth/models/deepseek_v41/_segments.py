# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import torch


# Not in modeling.py: unsloth_zoo compiles the functions of that file as whole graphs, and this one reads values.
def sequence_segments(position_ids, attention_mask, bsz, seqlen):
    """[(row, start, length)] of each sequence when rows are packed or left padded; None for the plain path."""
    pos = None
    if position_ids is not None and seqlen > 1:
        pos = position_ids if position_ids.dim() == 2 else position_ids.view(1, -1)
        if pos.shape[0] == 1 and bsz > 1:
            pos = pos.expand(bsz, -1)
    mask = (
        attention_mask.bool() if attention_mask is not None and attention_mask.dim() == 2 else None
    )
    if pos is None and mask is None:
        return None
    flags = []
    if pos is not None:
        flags.append((pos != torch.arange(seqlen, device = pos.device)).any())
    if mask is not None:
        flags.append((~mask[:, 0]).any() | (mask[:, 1:] & ~mask[:, :-1]).any())
    if not bool(torch.stack(flags).any()):
        return None
    pos_rows = pos.tolist() if pos is not None else None
    mask_rows = mask.tolist() if mask is not None else None
    segments = []
    for row in range(bsz):
        start = None
        for col in range(seqlen + 1):
            live = col < seqlen and (mask_rows is None or mask_rows[row][col])
            begins = live and (
                start is None
                or (pos_rows is not None and pos_rows[row][col] != pos_rows[row][col - 1] + 1)
            )
            if start is not None and (not live or begins):
                segments.append((row, start, col - start))
                start = None
            if begins:
                if pos_rows is not None and pos_rows[row][col] != 0:
                    raise NotImplementedError(
                        "Unsloth: DeepSeek-V4.1 needs every sequence's position_ids to start at 0 (packed sequences "
                        "and left padding are fine). Offset positions continue an earlier prefix, which needs the "
                        "compressor / engram state of that prefix; pass the whole sequence instead."
                    )
                start = col
    return segments
