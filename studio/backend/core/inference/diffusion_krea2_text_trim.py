# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Dropped pad rows are only masked keys at the rotary origin, so kept rows' math is unchanged."""

from __future__ import annotations

import os
import weakref
from typing import Any, Optional

TEXT_TRIM_ENV = "UNSLOTH_DIFFUSION_KREA2_TEXT_TRIM"
CLASS_NAME = "Krea2Transformer2DModel"
BUCKET = 128
_HOOK_ATTR = "_unsloth_krea2_text_trim_hook"
_POST_HOOK_ATTR = "_unsloth_krea2_text_trim_post_hook"
_MEMO_ATTR = "_unsloth_krea2_text_trim_memo"
_MEMO_MAX = 4  # the CFG branches of the last two renders
_OFF = ("0", "off", "false", "no")
_CALLS = [0]
_ROWS_SKIPPED = [0]


def enabled() -> bool:
    return (os.environ.get(TEXT_TRIM_ENV) or "").strip().lower() not in _OFF


def call_count() -> int:
    return _CALLS[0]


def rows_skipped() -> int:
    return _ROWS_SKIPPED[0]


def bucket_length(valid: int, total: int) -> int:
    return min(int(total), max(BUCKET, -(-int(valid) // BUCKET) * BUCKET))


def _version(t: Any) -> Any:
    # inference tensors have no version counter
    return "inference" if t.is_inference() else t._version


def _lookup(memo: list, srcs: tuple) -> Optional[Any]:
    versions = tuple(_version(t) for t in srcs)
    for refs, held_versions, value in memo:
        if held_versions == versions and all(r() is t for r, t in zip(refs, srcs)):
            return value
    return None


def _store(memo: list, srcs: tuple, value: Any) -> Any:
    memo.insert(0, (tuple(weakref.ref(t) for t in srcs), tuple(_version(t) for t in srcs), value))
    del memo[_MEMO_MAX:]
    return value


def _columns(
    mask: Any,
    text_len: int,
    floor: int = 0,
    prefix: bool = False,
) -> Optional[tuple]:
    """Returns (column index, all kept columns valid, key starts), or None when nothing would be dropped."""
    import torch

    mb = mask.bool()
    keep = mb.any(dim = 0)
    valid = int(keep.sum().item())
    rows = max(bucket_length(valid, text_len), int(floor))
    if valid == 0 or rows >= text_len:
        return None
    if prefix:
        counts = [int(c) for c in mb.sum(dim = 1).tolist()]
        index = torch.stack(
            [
                torch.cat(
                    (
                        (~mb[b]).nonzero().squeeze(1)[: rows - counts[b]],
                        mb[b].nonzero().squeeze(1),
                    )
                )
                for b in range(mb.shape[0])
            ]
        )
        starts = [rows - c for c in counts]
        return index, all(x == 0 for x in starts), starts
    index = keep.nonzero().squeeze(1)
    if rows > valid:
        # Masked columns fill the bucket; their outputs are sliced away.
        index = torch.cat((index, (~keep).nonzero().squeeze(1)[: rows - valid]))
    index = index.sort().values
    return index, bool(mb.index_select(1, index).all().item()), None


def _trim(
    module: Any, states: Any, mask: Any, position_ids: Any, image_len: int
) -> Optional[tuple]:
    """Calls sharing position_ids (CFG branches) keep one row count and mask choice so the router can stack them."""
    memo = module.__dict__.setdefault(_MEMO_ATTR, [])
    srcs = (states, mask, position_ids)
    pos_key = (position_ids,)
    pos_memo = module.__dict__.setdefault(_MEMO_ATTR + "_pos", [])
    held = _lookup(pos_memo, pos_key)
    if not isinstance(held, dict):
        held = _store(pos_memo, pos_key, {})
    text_len = int(states.shape[1])
    group = int(held.get("rows", 0))
    masked = bool(held.get("masked", False))
    hit = _lookup(memo, srcs)
    if hit is not None and hit[0] >= group and (hit[1] or not masked):
        return hit[2] or None
    plan = None
    prefix = _prefix_on(module)
    if group < text_len:
        plan = _columns(mask, text_len, group, prefix)
    if plan is not None and not bool((position_ids[:text_len] == 0).all().item()):
        plan = None  # text rows off the rotary origin: dropping one moves the others' phases
    if plan is None:
        held["rows"] = text_len
        _store(memo, srcs, (text_len, True, ()))
        return None
    index, all_valid, starts = plan
    rows = int(index.shape[-1])
    held["rows"] = max(group, rows)
    if not all_valid:
        held["masked"] = masked = True
    keep_mask = masked or not all_valid
    pos = held.get(rows)
    if pos is None:
        import torch
        pos = torch.cat((position_ids[:rows], position_ids[text_len:]))
        # The CFG router batches a pair passing this one object without a compare.
        held[rows] = pos
    if index.dim() == 2:
        import torch
        batch = torch.arange(index.shape[0], device = index.device)[:, None]
        kept_states, kept_mask = states[batch, index], mask[batch, index]
    else:
        kept_states, kept_mask = states.index_select(1, index), mask.index_select(1, index)
    out = (
        kept_states,
        kept_mask if keep_mask else None,
        pos,
        text_len - rows,
        list(starts) if starts is not None else None,
    )
    _store(memo, srcs, (rows, keep_mask, out))
    return out


def _prefix_on(module: Any) -> bool:
    from . import diffusion_krea2_prefix_kv as prefix_kv
    return prefix_kv.installed(module)


def _plan_prefix(module: Any, starts: Optional[list]) -> None:
    try:
        from . import diffusion_krea2_prefix_kv as prefix_kv
        prefix_kv.set_plan(module, starts if _prefix_on(module) else None)
    except Exception:  # noqa: BLE001
        pass


def _pre_hook(module: Any, args: tuple, kwargs: dict) -> tuple:
    """Keyword calls only: positional text would collide with the swapped keywords."""
    try:
        import torch

        _plan_prefix(module, None)
        if args or not enabled():
            return args, kwargs
        states = kwargs.get("encoder_hidden_states")
        mask = kwargs.get("encoder_attention_mask")
        pos = kwargs.get("position_ids")
        hidden = kwargs.get("hidden_states")
        if not all(torch.is_tensor(t) for t in (states, mask, pos, hidden)):
            return args, kwargs
        if (
            states.dim() != 4
            or mask.dim() != 2
            or pos.dim() != 2
            or tuple(mask.shape) != tuple(states.shape[:2])
            or pos.shape[0] != states.shape[1] + hidden.shape[1]
        ):
            return args, kwargs
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return args, kwargs
        out = _trim(module, states, mask, pos, int(hidden.shape[1]))
        if out is None:
            return args, kwargs
        kwargs = dict(kwargs)
        (
            kwargs["encoder_hidden_states"],
            kwargs["encoder_attention_mask"],
            kwargs["position_ids"],
            skipped,
            starts,
        ) = out
        _plan_prefix(module, starts)
        _CALLS[0] += 1
        _ROWS_SKIPPED[0] += int(skipped)
        return args, kwargs
    except Exception:  # noqa: BLE001 - optimisation only: the padded call still runs
        _plan_prefix(module, None)
        return args, kwargs


def _post_hook(module: Any, args: tuple, kwargs: dict, output: Any) -> None:
    """A later hook-less call (direct forward) must run masked."""
    _plan_prefix(module, None)


def installed(transformer: Any) -> bool:
    return getattr(transformer, _HOOK_ATTR, None) is not None


def uninstall(transformer: Any) -> None:
    for attr in (_HOOK_ATTR, _POST_HOOK_ATTR):
        handle = getattr(transformer, attr, None)
        if handle is not None:
            handle.remove()
            try:
                delattr(transformer, attr)
            except AttributeError:
                pass
    if transformer is not None:
        transformer.__dict__.pop(_MEMO_ATTR, None)
        transformer.__dict__.pop(_MEMO_ATTR + "_pos", None)


def install_for_pipe(
    pipe: Any,
    logger: Any = None,
    explicit_off: bool = False,
) -> bool:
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
            logger.warning("diffusion.krea2: text trim unavailable: %s", exc)
        return False
    object.__setattr__(transformer, _HOOK_ATTR, handle)
    try:
        post = transformer.register_forward_hook(_post_hook, with_kwargs = True, always_call = True)
        object.__setattr__(transformer, _POST_HOOK_ATTR, post)
    except Exception:  # noqa: BLE001
        pass
    if logger is not None:
        logger.info(
            "diffusion.krea2: text rows trimmed to the valid prompt (multiples of %d of 512)",
            BUCKET,
        )
    return True
