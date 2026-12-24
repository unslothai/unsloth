# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Two images at once on a tensor-parallel Qwen-Image-2.1 load, one whole image per card.

Tensor parallel (``diffusion_tp2``) runs half of every block on each card, so a second image waits for the first. Two
images need no split: each card can run one of them whole. The first pair builds whole-width blocks on both cards from
the shards already there (nothing is read from host memory); the shards' q / k / v and MLP input weights become views of
them. A single image keeps the tensor-parallel path. Each row runs at batch 1 with its own prompt length, RoPE and
prefix K/V, as its one-card render does. ``UNSLOTH_DIFFUSION_TP_ROW_PAIRS=0`` turns it off."""

from __future__ import annotations

import contextlib
import copy
import os
import time
import weakref
from collections import OrderedDict
from typing import Any, Iterator, Optional

from . import diffusion_tp2 as tp2

ENV = "UNSLOTH_DIFFUSION_TP_ROW_PAIRS"
_CLASS = "QwenImage21Transformer2DModel"
_STATE = "_row_pair_state"
_PAIR_TAG = "tensor-parallel pair"
# The first card also decodes: a 1024 px render's learned peak there is 3.1 GiB, twice the block activations plus this.
_DECODE_EXTRA_MIB = 1024

STATS = {"builds": 0, "pair_steps": 0, "releases": 0}


def disabled() -> bool:
    return (os.environ.get(ENV) or "").strip().lower() in ("0", "off", "false", "no")


def pair_key() -> tuple:
    """Coalesce key of requests that may pair: any two prompts, since each row keeps its own length."""
    return (_PAIR_TAG, ())


def is_pair_key(prompt_key: Any) -> bool:
    """A coalesce key whose call must run as a plain prompts list: its two rows render one per card."""
    return isinstance(prompt_key, tuple) and len(prompt_key) == 2 and prompt_key[0] == _PAIR_TAG


class _State:
    """Per load, on the TP stack: the whole blocks per card, the second card's thread, and why pairs are off."""

    def __init__(self) -> None:
        self.blocks: Optional[list] = None
        self.worker: Any = None
        self.failed: Optional[str] = None
        self.pairing = False


class RowCaches(list):
    """Per card, its row's prefix K/V for every block (``release_kv`` walks it as it walks the TP caches)."""


def _state(stack: Any) -> _State:
    # setdefault: a waiting request asks while another renders
    return stack.__dict__.get(_STATE) or stack.__dict__.setdefault(_STATE, _State())


def _qwen_stack(pipe: Any) -> Any:
    transformer = getattr(pipe, "transformer", None)
    if type(transformer).__name__ != _CLASS or not tp2.is_installed(transformer):
        return None
    return tp2._stack(transformer)


def _linears(block: Any) -> Iterator[tuple]:
    """(path, dim, shard linear) of one block's split layers; dim 0 = split by output rows, 1 = by input channels."""
    column, row = tp2._paths(block)
    for path in column:
        yield path, 0, tp2._get(block, path)
    for path in row:
        yield path, 1, tp2._get(block, path).inner


def _linear_refusal(lin: Any) -> Optional[str]:
    from torch import nn

    if lin.bias is not None:
        return "a split layer has a bias"
    if tp2._is_native(lin) or type(lin) is nn.Linear:
        return None
    return f"{type(lin).__name__} layers"


def _weight_mib(tensors: Any) -> int:
    return -(-sum(t.numel() * t.element_size() for t in tensors) // 2**20)


def _weight(lin: Any) -> Any:
    return lin.weight_q if tp2._is_native(lin) else lin.weight


def _extra_mib(card: list) -> int:
    """What the whole blocks add on one card: the other half of the row-split layers, all of the channel-split ones."""
    return _weight_mib(
        t for blk in card for _p, dim, lin in _linears(blk) for t in [_weight(lin)] * (1 + dim)
    )


def _room_refusal(pipe: Any, stack: Any, tokens: Optional[int]) -> Optional[str]:
    """Why a card has no room, from the card's size less the weights on it, so a render in progress does not count."""
    import torch

    from .diffusion_multigpu import _replica_reserve_mib, replica_activation_mib

    built = _state(stack).blocks
    working = replica_activation_mib(pipe.transformer, tokens)
    whole = [m for m in (getattr(pipe, "components", None) or {}).values() if hasattr(m, "buffers")]
    for c, device in enumerate(stack._devices):
        if getattr(device, "type", None) != "cuda":
            continue
        free, total = tp2._card_free_total_mib(device)
        held = [*stack.shards()[c], *(built[c] if built is not None else ()), *whole]
        resident = tp2._storage_mib(
            t for m in held for t in (*m.parameters(), *m.buffers()) if t.device == device
        )
        room = free + int(torch.cuda.memory_reserved(device) // 2**20) - resident
        need = working + _replica_reserve_mib(free, total)
        if c == 0:
            need += working + _DECODE_EXTRA_MIB
        if built is None:
            need += _extra_mib(stack.shards()[c])
        if room < need:
            return (
                f"{device} needs {need} MiB for a whole image beside its shards, {room} MiB there"
            )
    return None


def pair_refusal(pipe: Any, tokens: Optional[int] = None) -> Optional[str]:
    """Why two images of ``tokens`` image tokens each cannot run one per card on this load, or None."""
    if disabled():
        return f"{ENV}=0"
    stack = _qwen_stack(pipe)
    if stack is None:
        return "not a tensor-parallel Qwen-Image-2.1 denoiser"
    state = _state(stack)
    if state.failed is not None:
        return state.failed
    if stack.compiled:
        return "its per-card stages are compiled"
    if getattr(stack, "lora_layers", 0) or getattr(pipe.transformer, "peft_config", None):
        return "LoRA adapters run on the shards"
    for _path, _dim, lin in _linears(stack.shards()[0][0]):
        why = _linear_refusal(lin)
        if why is not None:
            return why
    try:
        return _room_refusal(pipe, stack, tokens)
    except Exception as exc:  # noqa: BLE001 - unreadable memory: today's path
        return f"free memory unreadable ({type(exc).__name__})"


def _whole_linear(parts: list, dim: int, card: int, device: Any) -> Any:
    """The unsplit layer on ``device`` from both cards' shards of it, and card ``card``'s row shard as a view of it."""
    import torch
    from torch import nn

    mine = parts[card]
    native = tp2._is_native(mine)
    whole = torch.cat([_weight(p).detach().to(device) for p in parts], dim = dim)
    outs = sum(int(p.out_features) for p in parts) if dim == 0 else int(mine.out_features)
    ins = int(mine.in_features) if dim == 0 else sum(int(p.in_features) for p in parts)
    k = whole.shape[0] // len(parts)
    rows = slice(card * k, (card + 1) * k)
    if not native:
        new = nn.Linear(ins, outs, bias = False, device = "meta", dtype = whole.dtype)
        new.weight = nn.Parameter(whole, requires_grad = False)
        if hasattr(mine, "_unsloth_compute_dtype"):
            new._unsloth_compute_dtype = mine._unsloth_compute_dtype
        if dim == 0:
            mine.weight = nn.Parameter(whole[rows], requires_grad = False)
        return new
    new = copy.copy(mine)
    new._parameters = OrderedDict(mine._parameters)
    new._buffers = OrderedDict(mine._buffers)
    new._modules = OrderedDict(mine._modules)
    new._forward_hooks = OrderedDict()
    new._forward_pre_hooks = OrderedDict()
    new._int8pack_scales = {}
    new._buffers["weight_q"] = whole
    new.in_features, new.out_features = ins, outs
    if dim == 0:
        new._buffers["weight_scale"] = torch.cat(
            [p.weight_scale.detach().to(device) for p in parts]
        )
        mine._buffers["weight_q"] = whole[rows]
    return new


def _whole_block(shards: list, card: int, device: Any) -> Any:
    """Block ``i`` at full width on ``device``; ``shards``: both cards' shard of it."""
    mine = shards[card]
    memo: dict = {}
    for _path, _dim, lin in _linears(mine):
        for t in (*lin.parameters(recurse = False), *lin.buffers(recurse = False)):
            memo[id(t)] = t
    proc = getattr(mine.attn, "processor", None)
    if proc is not None:
        memo[id(proc)] = proc  # configuration only, shared as the shards share it
    block = copy.deepcopy(mine, memo)
    pairs = zip(_linears(shards[0]), _linears(shards[1]))
    for (path, dim, first), (_path, _dim, second) in list(pairs):
        tp2._set(block, path, _whole_linear([first, second], dim, card, device))
    block.attn.heads = mine.attn.heads * len(shards)
    block.attn.inner_dim = mine.attn.inner_dim * len(shards)
    return block


def _detach_views(stack: Any) -> None:
    """Give the row shards their own storage again, one layer at a time, so the whole weights can go."""
    import torch
    from torch import nn

    with torch.inference_mode(False), torch.no_grad():
        for card in stack.shards():
            for blk in card:
                for _path, dim, lin in _linears(blk):
                    weight = _weight(lin)
                    if (
                        dim
                        or weight.untyped_storage().nbytes()
                        == weight.numel() * weight.element_size()
                    ):
                        continue
                    if tp2._is_native(lin):
                        lin._buffers["weight_q"] = weight.detach().clone()
                    else:
                        lin.weight = nn.Parameter(weight.detach().clone(), requires_grad = False)


def _drop(stack: Any) -> None:
    state = _state(stack)
    state.blocks = None
    _detach_views(stack)
    if state.worker is not None:
        state.worker.close()
        state.worker = None
    tp2._free_cards(stack._devices)


def release(
    pipe: Any,
    reason: str,
    *,
    for_good: bool = False,
    logger: Any = None,
) -> bool:
    """Free the whole blocks. ``for_good``: this load pairs no more (it ran out of memory)."""
    stack = _qwen_stack(pipe)
    state = stack.__dict__.get(_STATE) if stack is not None else None
    if state is None or state.blocks is None:
        return False
    if for_good:
        state.failed = reason
    _drop(stack)
    STATS["releases"] += 1
    if logger is not None:
        logger.info("diffusion.tp2: released the whole blocks for paired images (%s)", reason)
    return True


def make_room(
    pipe: Any,
    tokens: Optional[int],
    plain: bool,
    logger: Any = None,
) -> None:
    """Before a request that does not pair: whole blocks stay for a plain text-to-image render that fits beside them,
    and go for an edit or a larger canvas, which then has the memory it has without pairs."""
    stack = _qwen_stack(pipe)
    state = stack.__dict__.get(_STATE) if stack is not None else None
    if state is None or state.blocks is None:
        return
    if not plain:
        reason = "a request that is not plain text-to-image"
    else:
        try:
            reason = _room_refusal(pipe, stack, tokens)
        except Exception as exc:  # noqa: BLE001 - unreadable memory
            reason = f"free memory unreadable ({type(exc).__name__})"
    if reason is not None:
        release(pipe, reason, logger = logger)


def _ensure(stack: Any, logger: Any = None) -> Optional[list]:
    import torch

    state = _state(stack)
    if state.blocks is not None or state.failed is not None:
        return state.blocks
    from .diffusion_multigpu import _ReplicaWorker

    started = time.perf_counter()
    cards, devices = stack.shards(), stack._devices
    added = [_extra_mib(card) for card in cards]
    try:
        built: list = [[] for _ in devices]
        # weights outlive this render: not inference tensors
        with torch.inference_mode(False), torch.no_grad():
            for shards in zip(*cards):
                for c, device in enumerate(devices):
                    built[c].append(_whole_block(list(shards), c, device))
        state.worker = _ReplicaWorker(devices[1])
        weakref.finalize(stack, state.worker.close)
    except Exception as exc:  # noqa: BLE001 - the images render tensor parallel
        built = shards = None
        exc.__traceback__ = None  # its frames hold the half-built blocks
        state.failed = f"whole blocks not built ({type(exc).__name__})"
        _drop(stack)
        if logger is not None:
            logger.warning("diffusion.tp2: %s; images render tensor parallel", state.failed)
        return None
    state.blocks = built
    STATS["builds"] += 1
    if logger is not None:
        logger.info(
            "diffusion.tp2: whole blocks on both cards for paired images, built in %.1f s (+%s MiB)",
            time.perf_counter() - started,
            " / ".join(map(str, added)),
        )
    return built


@contextlib.contextmanager
def pair_render(
    pipe: Any,
    paired: bool,
    logger: Any = None,
) -> Iterator[None]:
    """Around one pipeline call: ``paired`` = its two rows are two single renders, so they run one per card."""
    stack = _qwen_stack(pipe) if paired else None
    if stack is None or _ensure(stack, logger) is None:
        yield
        return
    state = _state(stack)
    state.pairing = True
    try:
        yield
    finally:
        state.pairing = False


def _plan_rows(rotary_emb: Any, segments: Any, key_valid: Any, prefix_len: int) -> Optional[list]:
    """Per row ``(kept positions or None, segments, prefix length)``: the row without its padded prompt positions."""
    if key_valid is None:
        return [(None, segments, prefix_len)] * 2
    valid = key_valid.detach().bool().to("cpu")  # once per render, before the first block runs
    out = []
    for row in valid:
        if bool(row.all()):
            out.append((None, segments, prefix_len))
            continue
        if rotary_emb is None or rotary_emb.dim() != 3:
            return None  # one RoPE table for both rows: it holds the longer prompt's positions
        before = [0, *row.long().cumsum(0).tolist()]
        cut = [(before[s], before[e], text) for s, e, text in segments or ()]
        keep = row.nonzero(as_tuple = True)[0].to(key_valid.device)
        out.append((keep, [s for s in cut if s[1] > s[0]], before[prefix_len]))
    return out


def run(
    stack: Any,
    *,
    hidden_states: Any,
    modulation: Any,
    rotary_emb: Any,
    target_token_mask: Any,
    layer_cache: Any,
    kv_cache_mode: Optional[str],
    cache_write_slice: Any,
    segments: Any,
    key_valid: Any,
) -> Any:
    """The block loop of a marked pair, row ``c`` whole on card ``c``; None = not a pair, tensor parallel runs it."""
    import torch

    state = stack.__dict__.get(_STATE)
    if state is None or layer_cache is None:
        return None
    if kv_cache_mode == "cached":
        # decided at the prefill: these rows' prefix K/V exists only per row
        caches = stack._kv.get(layer_cache)
        if not isinstance(caches, RowCaches):
            return None
        if state.blocks is None:
            raise RuntimeError("the whole blocks of a paired render were released before it ended")
        rows = [(None, None, None)] * 2
    else:
        if (
            not state.pairing
            or state.blocks is None
            or kv_cache_mode != "extract"
            or cache_write_slice is None
            or int(hidden_states.shape[0]) != 2
        ):
            return None
        rows = _plan_rows(rotary_emb, segments, key_valid, int(cache_write_slice.stop))
        if rows is None:
            return None
        from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVLayerCache

        caches = RowCaches([QwenImage21KVLayerCache() for _ in card] for card in state.blocks)
        stack._kv[layer_cache] = caches
    devices = stack._devices
    compact = tp2._kv_compactor() if kv_cache_mode == "extract" else None
    calls = []
    # Every copy to the second card is queued before the first card gets its blocks, or it would wait behind them.
    for c, (keep, segs, prefix_len) in enumerate(rows):
        h = hidden_states[c : c + 1]
        rope = rotary_emb if rotary_emb is None or rotary_emb.dim() == 2 else rotary_emb[c]
        ttm = target_token_mask
        if keep is not None:
            h, rope = h[:, keep], rope[keep]
            ttm = ttm if ttm is None else ttm[keep]
        mod = modulation[c : c + 1]
        if ttm is not None:
            mod = torch.cat((mod, modulation[-1:]))  # the shared t = 0 row of the prompt tokens
        calls.append(
            (
                *(tp2._move(t, devices[c]) for t in (h, mod, rope, ttm)),
                segs,
                None if prefix_len is None else slice(0, prefix_len),
            )
        )

    def render(c: int) -> Any:
        h, mod, rope, ttm, segs, write = calls[c]
        with tp2._CardContext(devices[c]):
            for block, cache in zip(state.blocks[c], caches[c]):
                h = block(
                    hidden_states = h,
                    modulation = mod,
                    rotary_emb = rope,
                    attention_mask = None,
                    target_token_mask = ttm,
                    layer_cache = cache,
                    kv_cache_mode = kv_cache_mode,
                    cache_write_slice = write,
                    segments = segs,
                    key_valid = None,
                )
                if compact is not None:
                    compact(cache)
        return h

    second = state.worker.submit(lambda: render(1))
    try:
        first = render(0)
    finally:
        second["event"].wait()  # never leave the second card running behind a raised error
    try:
        outs = (first, state.worker.wait(second))
    finally:
        # the error's traceback holds ``second``: the cycle would keep a whole block and the prefix K/V on the card
        second.pop("error", None)
    home = hidden_states.device
    joined = []
    for (keep, _segs, _prefix), out in zip(rows, outs):
        out = tp2._move(out, home)
        if keep is not None:
            full = out.new_zeros(1, hidden_states.shape[1], out.shape[2])
            out = full.index_copy_(1, keep, out)
        joined.append(out)
    STATS["pair_steps"] += 1
    return torch.cat(joined)
