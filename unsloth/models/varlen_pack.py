# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Padding-free backbone forward for the preference and distillation trainers.

DPO / ORPO / CPO / KTO / Distillation score padded ``[B, L]`` batches, and every pad token runs through
every decoder layer. With ``UNSLOTH_VARLEN_PACKING`` on (default), a padded batch on an Unsloth fast
decoder runs once as one ``[1, sum L]`` row with ``packed_seq_lengths`` (the SFT padding-free kernels), and
the hidden states are gathered back to ``[B, L, H]``. Everything after the backbone is unchanged.

The hooks live in ``dpo_prefix_share``: a DPO batch the shared-prefix forward declines runs packed instead.
Real tokens get the same hidden states (sequences attend only to themselves; RoPE depends on relative
positions only, so a left-padded row may restart at 0). Pad columns read their row's last real token, a
finite value every loss masks. The first packed forward of each backbone is compared with the padded one
(``UNSLOTH_DPO_PREFIX_SHARE_VERIFY``), and packing turns off for that backbone if they disagree.

While CUDA graphs may turn on, the packed row is extended to a bucket length by one more document, as SFT's
packed rows are. Where only padded rows can get graphs (T4, RTX 20), batches stay padded until the automatic
mode has turned graphs off: short rows of a small model replay faster padded than they run packed.

Env ``UNSLOTH_VARLEN_PACKING``: ``1`` (default) or ``0``.
"""

from __future__ import annotations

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
    """One ``[1, T]`` stream of the real tokens of ``rows`` padded rows, and the map back to ``[rows, L]``."""

    flat_ids: torch.Tensor  # [1, T]
    position_ids: torch.Tensor  # [1, T], restarting at 0 per row
    lengths: torch.Tensor  # [rows] int32, one more entry when the row was extended to a bucket
    gather: (
        torch.Tensor
    )  # [rows * L] flat index each padded (row, col) reads; pads read the row's last token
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
    """VarlenLayout for ``input_ids [rows, L]`` whose mask is one contiguous run per row (left or right
    padded), or None when the batch does not qualify. A batch without padding packs too, so that every batch
    runs the same compiled blocks. ``bucket`` gives the length to extend the row to."""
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
    """``[1, T, H]`` packed hidden states to ``[rows, L, H]``; other values pass through."""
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
    """Text-only Unsloth fast decoders on CUDA; cached per model. The distributed check stays with
    the caller (it can change after load)."""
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
