# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Optional

import torch

__all__ = [
    "VarlenLayout",
    "build_varlen_layout",
    "varlen_packing_on",
    "varlen_model_eligible",
]

ENGAGED_COUNT = 0
LAST_VERIFY = None

_UNSAFE = "_unsloth_varlen_pack_unsafe"
_VERIFIED = "_unsloth_varlen_pack_verified"


def varlen_packing_on() -> bool:
    return os.environ.get("UNSLOTH_VARLEN_PACKING", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


@dataclass
class VarlenLayout:
    flat_ids: torch.Tensor
    position_ids: torch.Tensor
    lengths: torch.Tensor
    gather: torch.Tensor  # [rows * L] flat index per (row, col); pads read the nearest real token, which must stay finite
    rows: int
    L: int
    pad_fraction: float


def build_varlen_layout(
    input_ids,
    attention_mask,
    *,
    max_row_length = None,
    bucket = None,
):
    if not (isinstance(input_ids, torch.Tensor) and isinstance(attention_mask, torch.Tensor)):
        return None
    if input_ids.dim() != 2 or attention_mask.shape != input_ids.shape:
        return None
    if input_ids.is_floating_point() or input_ids.dtype == torch.bool:
        return None
    rows, L = input_ids.shape
    if rows < 2 or L < 2:
        return None
    device = input_ids.device
    keep = attention_mask.to(torch.bool)
    n = keep.sum(dim = 1)
    first = keep.to(torch.int8).argmax(dim = 1)
    ar = torch.arange(L, device = device)
    contiguous = (keep == ((ar >= first.unsqueeze(1)) & (ar < (first + n).unsqueeze(1)))).all()
    host = torch.cat([n.to(torch.long), contiguous.to(torch.long).view(1)]).tolist()
    n_list = host[:rows]
    if not host[-1] or min(n_list) < 1:
        return None
    if max_row_length is not None and max(n_list) > max_row_length:
        return None
    real = sum(n_list)
    flat = keep.reshape(-1).nonzero().squeeze(1)
    flat_ids = input_ids.reshape(-1).index_select(0, flat).unsqueeze(0)
    position_ids = (keep.cumsum(dim = 1) - 1).reshape(-1).index_select(0, flat).unsqueeze(0)
    lengths = n.to(torch.int32)
    extra = 0 if bucket is None else max(int(bucket(real)) - real, 0)
    if extra:
        flat_ids = torch.nn.functional.pad(flat_ids, (0, extra))
        tail = torch.arange(extra, device = device, dtype = position_ids.dtype).unsqueeze(0)
        position_ids = torch.cat([position_ids, tail], dim = 1)
        lengths = torch.nn.functional.pad(lengths, (0, 1), value = extra)
    offsets = n.cumsum(dim = 0) - n
    rank = (ar.unsqueeze(0) - first.unsqueeze(1)).clamp(min = 0)
    rank = torch.minimum(rank, (n - 1).unsqueeze(1))
    gather = (offsets.unsqueeze(1) + rank).reshape(-1)
    return VarlenLayout(
        flat_ids = flat_ids,
        position_ids = position_ids,
        lengths = lengths,
        gather = gather,
        rows = rows,
        L = L,
        pad_fraction = 1.0 - real / float(rows * L),
    )


def gather_back(hidden, layout):
    if not isinstance(hidden, torch.Tensor) or hidden.dim() != 3 or hidden.shape[0] != 1:
        return hidden
    if hidden.shape[1] != layout.flat_ids.shape[1]:
        raise RuntimeError(
            f"Unsloth: varlen packing got hidden states {tuple(hidden.shape)} for a "
            f"{tuple(layout.flat_ids.shape)} stream."
        )
    full = hidden[0].index_select(0, layout.gather.to(hidden.device))
    return full.view(layout.rows, layout.L, hidden.shape[-1])


def _fast_backbone(backbone) -> bool:
    try:
        from .llama import LlamaModel_fast_forward, runs_fast_forward
    except Exception:
        return False
    return bool(runs_fast_forward(backbone, LlamaModel_fast_forward))


def varlen_model_eligible(causal_lm, backbone, device) -> bool:
    if not varlen_packing_on() or backbone is None or getattr(backbone, _UNSAFE, False):
        return False
    if device is None or device.type != "cuda":
        return False
    cached = getattr(causal_lm, "_unsloth_varlen_pack_eligible", None)
    if cached is None:
        cached = False
        try:
            config = getattr(causal_lm, "config", None)
            text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
            from .dpo_prefix_share import _SSM_MOE_ATTRS, _length_dependent_rope

            cached = bool(
                config is not None
                and text_config is config
                and getattr(config, "vision_config", None) is None
                and not getattr(config, "is_encoder_decoder", False)
                # Gemma 2's softcapping attention without flash masks the whole row and ignores packing.
                and not getattr(config, "attn_logit_softcapping", None)
                and not getattr(config, "attention_dropout", 0)  # Granite: dense attention only
                and not any(getattr(config, a, None) is not None for a in _SSM_MOE_ATTRS)
                and not _length_dependent_rope(config)
                and not any(type(p).__name__ == "DTensor" for p in causal_lm.parameters())
                and _fast_backbone(backbone)
            )
        except Exception:
            cached = False
        try:
            causal_lm._unsloth_varlen_pack_eligible = cached
        except Exception:
            pass
    return cached


def packed_kwargs(kwargs, layout):
    new_kwargs = dict(kwargs)
    new_kwargs["input_ids"] = layout.flat_ids
    new_kwargs["position_ids"] = layout.position_ids
    new_kwargs["attention_mask"] = None
    new_kwargs["packed_seq_lengths"] = layout.lengths
    new_kwargs.pop("cache_position", None)
    return new_kwargs


# Rows run alone: one unpadded forward per row, so a layer's backward holds one row's activations, not the batch's.
# Only for batches that do not fit together: on an RTX 3070 a step took 4% longer with 2048 token answers, 14 to 21%
# with 1024 and 3 to 5 times as long with 256. Padding saved does not pay for it: every new row length is compiled.
ALONE_COUNT = 0
# [rows, L] tensors beside input_ids that are cut with it.
PER_ROW_KWARGS = ("token_type_ids", "mm_token_type_ids")
# On the trainer, in tokens: a batch this long ran out of memory with its rows together; (last, longest with gradients)
# of the forwards of this step that ran so; the longest one that worked.
ALONE_FROM = "_unsloth_rows_alone_from"
TOGETHER, LONGEST_TOGETHER = "_unsloth_rows_together", "_unsloth_rows_longest_together"
_SAID = "_unsloth_rows_alone_said"


def rows_alone_mode() -> str:
    """UNSLOTH_PREFERENCE_ROWS_ALONE: "auto" for batches whose rows do not fit together, "1" always, "0" never."""
    value = os.environ.get("UNSLOTH_PREFERENCE_ROWS_ALONE", "auto").strip().lower()
    if value in ("0", "false", "no", "off"):
        return "off"
    return "on" if value in ("1", "true", "yes", "on") else "auto"


def together_fits(causal_lm, tokens, device) -> bool:
    try:
        from unsloth_zoo.block_swap import training_step_bytes
        from ._utils import usable_cuda_bytes

        need = training_step_bytes(causal_lm.config, tokens, device = device)
        return need <= usable_cuda_bytes(device)
    except Exception:
        return True


def step_starts(trainer):
    """The step before this one worked, or its note would be gone: a batch fits only once its backward is done."""
    _, longest = trainer.__dict__.pop(TOGETHER, (0, 0))
    if longest:
        trainer.__dict__[LONGEST_TOGETHER] = max(longest, trainer.__dict__.get(LONGEST_TOGETHER, 0))


def rows_alone_wanted(
    layout,
    packs,
    trainer = None,
    fits = lambda tokens: True,
) -> bool:
    """`packs`: the alternative is one packed forward, else the padded batch."""
    mode = rows_alone_mode()
    if mode != "auto":
        return mode == "on"
    held = getattr(trainer, "__dict__", {})
    tokens = layout.real if packs else layout.padded
    if tokens >= held.get(ALONE_FROM, math.inf):
        return True
    grads = torch.is_grad_enabled()
    # Out of memory in the first micro-batch of a step is retried with the rows alone (_retry_step_on_oom). A later
    # one cannot be: a batch longer than all that worked runs alone unless it fits by the estimate and nothing failed.
    alone = (
        grads
        and held.get("_unsloth_step_adds_to_grads", False)
        and tokens > held.get(LONGEST_TOGETHER, 0)
        and (ALONE_FROM in held or not fits(tokens))
    )
    if not alone and trainer is not None:
        held[TOGETHER] = (tokens, max(tokens if grads else 0, held.get(TOGETHER, (0, 0))[1]))
    elif alone and _SAID not in held:  # the retry after a failure says it too
        held[_SAID] = True
        print(
            f"Unsloth: A batch of {tokens} tokens may not fit into the free GPU memory in one forward. Running such "
            "batches one answer at a time: same loss and gradients, less memory. UNSLOTH_PREFERENCE_ROWS_ALONE = 1 "
            "always does this, 0 never."
        )
    return alone


@dataclass
class RowsLayout:
    ids: list  # [1, n] per row
    ranks: list  # [L] per row: the column of the unpadded row each padded column reads
    spans: list  # (start, stop) of each row's real tokens
    kept: tuple  # the caller's tensors, so no id is reused
    real: int  # tokens without padding
    padded: int


def build_rows_layout(input_ids, attention_mask):
    if input_ids.dim() != 2 or attention_mask.shape != input_ids.shape or input_ids.shape[0] < 2:
        return None
    if input_ids.is_floating_point() or input_ids.dtype == torch.bool:
        return None
    keep = attention_mask.to(torch.bool)
    n = keep.sum(dim = 1)
    first = keep.to(torch.int8).argmax(dim = 1)
    ar = torch.arange(input_ids.shape[1], device = input_ids.device)
    contiguous = (keep == ((ar >= first.unsqueeze(1)) & (ar < (first + n).unsqueeze(1)))).all()
    host = torch.cat([n.to(torch.long), first.to(torch.long), contiguous.to(torch.long).view(1)])
    *host, contiguous = host.tolist()
    counts, starts = host[: len(host) // 2], host[len(host) // 2 :]
    if not contiguous or min(counts) < 1:
        return None
    return RowsLayout(
        ids = [input_ids[r : r + 1, s : s + c] for r, (s, c) in enumerate(zip(starts, counts))],
        ranks = [(ar - s).clamp(0, c - 1) for s, c in zip(starts, counts)],
        spans = [(s, s + c) for s, c in zip(starts, counts)],
        kept = (input_ids, attention_mask),
        real = sum(counts),
        padded = input_ids.numel(),
    )


def row_kwargs(kwargs, layout, row):
    new_kwargs = dict(kwargs)
    new_kwargs["input_ids"] = layout.ids[row]
    new_kwargs["attention_mask"] = None
    new_kwargs.pop("cache_position", None)
    start, stop = layout.spans[row]
    for name in PER_ROW_KWARGS:
        if new_kwargs.get(name) is not None:
            new_kwargs[name] = new_kwargs[name][row : row + 1, start:stop]
    return new_kwargs


def gather_rows(hidden, layout):
    return torch.stack(
        [h[0].index_select(0, rank.to(h.device)) for h, rank in zip(hidden, layout.ranks)]
    )


def rows_alone_eligible(causal_lm, device) -> bool:
    """Every row's hidden states depend on that row only, and a shorter row reads the same positions."""
    if rows_alone_mode() == "off" or device is None or device.type != "cuda":
        return False
    cached = getattr(causal_lm, "_unsloth_rows_alone_eligible", None)
    if cached is None:
        from .dpo_prefix_share import _length_dependent_rope

        config = getattr(causal_lm, "config", None)
        text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
        cached = bool(
            text_config is not None
            and not getattr(config, "is_encoder_decoder", False)
            and not _length_dependent_rope(text_config)
        )
        try:
            causal_lm._unsloth_rows_alone_eligible = cached
        except Exception:
            pass
    return cached
