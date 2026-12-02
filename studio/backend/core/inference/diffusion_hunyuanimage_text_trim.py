# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""HunyuanImage-2.1 denoises against its valid text rows, not 1128 padded ones.

``HunyuanImagePipeline`` pads the Qwen2.5-VL prompt to 1000 rows and the ByT5 glyph text to 128 (all-masked zeros
when the prompt quotes no glyphs), and the transformer carries all of them through every dual- and single-stream
block beside 1024 image rows at 1024x1024 (4096 at 2048x2048). Padded rows are only ever masked keys: text has no
RoPE (only the image rows are rotated), the token refiner masks them as keys and pools over the mask, the stream merge
moves them after the valid rows, every block masks them out as keys, and their own outputs are sliced away. Dropping
them leaves every image row's math unchanged.

A forward pre-hook keeps the Qwen2.5-VL columns valid for any batch row, padded with masked columns up to a multiple of
``BUCKET`` (a few input shapes per load, and usually one length for a CFG pair), and drops the ByT5 stream when no row
has a glyph. The refiner always lets every query see key column 0, so a stream whose column 0 is padding in every row
runs untrimmed. The columns are read once per prompt (one host read of the mask); every step reuses the trimmed
tensors. Not bit-identical to the padded call (attention reduces over fewer keys, the single-stream GEMMs see fewer
rows), mathematically the same. ``UNSLOTH_DIFFUSION_HUNYUANIMAGE_TEXT_TRIM=0`` keeps the padded rows."""

from __future__ import annotations

import os
import weakref
from typing import Any, Optional

TEXT_TRIM_ENV = "UNSLOTH_DIFFUSION_HUNYUANIMAGE_TEXT_TRIM"
CLASS_NAME = "HunyuanImageTransformer2DModel"
BUCKET = 128
_HOOK_ATTR = "_unsloth_hunyuanimage_text_trim_hook"
_MEMO_ATTR = "_unsloth_hunyuanimage_text_trim_memo"
_GLYPH_ATTR = "_unsloth_hunyuanimage_text_trim_glyph"
_MEMO_MAX = 4  # the CFG branches of one render, and the last render's
_OFF = ("0", "off", "false", "no")
# forwards that ran on trimmed text, and the text rows they skipped
_CALLS = [0]
_ROWS_SKIPPED = [0]


def enabled() -> bool:
    return (os.environ.get(TEXT_TRIM_ENV) or "").strip().lower() not in _OFF


def call_count() -> int:
    return _CALLS[0]


def rows_skipped() -> int:
    return _ROWS_SKIPPED[0]


def bucket_length(valid: int, total: int) -> int:
    """Rows kept for ``valid`` valid columns of ``total``: the next multiple of ``BUCKET``, never more than ``total``."""
    return min(int(total), max(BUCKET, -(-int(valid) // BUCKET) * BUCKET))


def _version(t: Any) -> Any:
    # inference tensors have no version counter
    return "inference" if t.is_inference() else t._version


def _lookup(memo: list, srcs: tuple) -> Any:
    versions = tuple(_version(t) for t in srcs)
    for refs, held_versions, value in memo:
        if held_versions == versions and all(r() is t for r, t in zip(refs, srcs)):
            return value
    return _MISS


def _store(memo: list, srcs: tuple, value: Any) -> Any:
    memo.insert(0, (tuple(weakref.ref(t) for t in srcs), tuple(_version(t) for t in srcs), value))
    del memo[_MEMO_MAX:]
    return value


_MISS = object()


def _columns(mask: Any) -> Optional[Any]:
    """Sorted column index to keep (valid in any row, then masked columns up to the bucket), or None to run as given."""
    import torch

    mb = mask.bool()
    total = int(mb.shape[1])
    keep = mb.any(dim = 0)
    valid = int(keep.sum().item())
    rows = bucket_length(valid, total)
    if valid == 0 or rows >= total or not bool(keep[0].item()):
        # nothing to drop, or column 0 is padding everywhere: the refiner's forced key 0 must stay where it is
        return None
    index = keep.nonzero().squeeze(1)
    if rows > valid:
        # masked columns fill the bucket: masked keys, outputs sliced away, the same as the padding they replace
        index = torch.cat((index, (~keep).nonzero().squeeze(1)[: rows - valid]))
    return index.sort().values


def _qwen_plan(module: Any, mask: Any) -> Optional[Any]:
    memo = module.__dict__.setdefault(_MEMO_ATTR, [])
    hit = _lookup(memo, (mask,))
    if hit is not _MISS:
        return hit
    return _store(memo, (mask,), _columns(mask))


def _has_glyph(module: Any, mask: Any) -> bool:
    memo = module.__dict__.setdefault(_MEMO_ATTR + "_glyph", [])
    hit = _lookup(memo, (mask,))
    if hit is not _MISS:
        return hit
    return _store(memo, (mask,), bool(mask.bool().any().item()))


def _glyph_projection_is_dense(module: Any) -> bool:
    """A 0-row ByT5 stream goes through ``context_embedder_2``: dense ``F.linear`` takes 0 rows, a quantized one may not."""
    from torch import nn

    from .diffusion_quant_pad import is_quantized_linear

    proj = getattr(module, "context_embedder_2", None)
    if proj is None:
        return False
    for m in proj.modules():
        if isinstance(m, nn.Linear) and (is_quantized_linear(m) or type(m) is not nn.Linear):
            return False
    return True


def _drop_glyph_stream(module: Any, hidden: Any, mask: Any) -> bool:
    """Drop the ByT5 stream when no row quotes a glyph. The CFG branches of a step share the latents: once a branch of
    this step keeps it (the conditional one, first in diffusers' guider), the others keep it too, so the pair stacks."""
    glyph = _has_glyph(module, mask)
    held = module.__dict__.get(_GLYPH_ATTR)
    same_step = held is not None and held[0]() is hidden and held[1] == _version(hidden) and held[2]
    keep = glyph or same_step
    module.__dict__[_GLYPH_ATTR] = (weakref.ref(hidden), _version(hidden), keep)
    return not keep


def _pre_hook(module: Any, args: tuple, kwargs: dict) -> tuple:
    """Keyword calls only (the pipeline's): positional text would collide with the swapped keywords."""
    try:
        import torch

        if args or not enabled():
            return args, kwargs
        states = kwargs.get("encoder_hidden_states")
        mask = kwargs.get("encoder_attention_mask")
        hidden = kwargs.get("hidden_states")
        if not all(torch.is_tensor(t) for t in (states, mask, hidden)):
            return args, kwargs
        if states.dim() != 3 or mask.dim() != 2 or tuple(mask.shape) != tuple(states.shape[:2]):
            return args, kwargs
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return args, kwargs
        out = None
        skipped = 0
        index = _qwen_plan(module, mask)
        if index is not None:
            out = dict(kwargs)
            out["encoder_hidden_states"] = states.index_select(1, index)
            out["encoder_attention_mask"] = mask.index_select(1, index)
            skipped += int(states.shape[1]) - int(index.shape[0])
        states_2 = kwargs.get("encoder_hidden_states_2")
        mask_2 = kwargs.get("encoder_attention_mask_2")
        if (
            torch.is_tensor(states_2)
            and torch.is_tensor(mask_2)
            and states_2.dim() == 3
            and mask_2.dim() == 2
            and tuple(mask_2.shape) == tuple(states_2.shape[:2])
            and int(states_2.shape[1]) > 0
            and _glyph_projection_is_dense(module)
            and _drop_glyph_stream(module, hidden, mask_2)
        ):
            out = dict(kwargs) if out is None else out
            out["encoder_hidden_states_2"] = states_2[:, :0]
            out["encoder_attention_mask_2"] = mask_2[:, :0]
            skipped += int(states_2.shape[1])
        if out is None:
            return args, kwargs
        _CALLS[0] += 1
        _ROWS_SKIPPED[0] += skipped
        return args, out
    except Exception:  # noqa: BLE001 - optimisation only: the padded call still runs
        return args, kwargs


def installed(transformer: Any) -> bool:
    return getattr(transformer, _HOOK_ATTR, None) is not None


def uninstall(transformer: Any) -> None:
    handle = getattr(transformer, _HOOK_ATTR, None)
    if handle is not None:
        handle.remove()
        try:
            delattr(transformer, _HOOK_ATTR)
        except AttributeError:
            pass
    if transformer is not None:
        for attr in (_MEMO_ATTR, _MEMO_ATTR + "_glyph", _GLYPH_ATTR):
            transformer.__dict__.pop(attr, None)


def install_for_pipe(
    pipe: Any,
    logger: Any = None,
    explicit_off: bool = False,
) -> bool:
    """Per transformer instance (dies with the pipe). An explicit speed ``off`` load runs the padded rows."""
    transformer = getattr(pipe, "transformer", None)
    if type(transformer).__name__ != CLASS_NAME:
        return False
    if explicit_off or not enabled():
        uninstall(transformer)
        return False
    if installed(transformer):
        return True
    try:
        handle = transformer.register_forward_pre_hook(_pre_hook, with_kwargs = True)
    except Exception as exc:  # noqa: BLE001 - optimisation only
        if logger is not None:
            logger.warning("diffusion.hunyuanimage: text trim unavailable: %s", exc)
        return False
    object.__setattr__(transformer, _HOOK_ATTR, handle)
    if logger is not None:
        logger.info(
            "diffusion.hunyuanimage: text rows trimmed to the valid prompt (multiples of %d of 1000; the empty "
            "glyph stream dropped)",
            BUCKET,
        )
    return True
