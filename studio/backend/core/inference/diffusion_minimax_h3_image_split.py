# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One MiniMax-H3-Image denoise step on two cards of the same model.

Each card runs every block on half of the packed rows. In attention the cards swap halves of the heads
(``diffusion_sequence_parallel._ulysses``): each attends over all rows for half of the heads, so the result is the
one-card one. Everything else in a block works row by row.

The second card holds no copy of the DiT, so host RAM does not grow: three block shells take the weights in turn, a
few blocks ahead of the compute, from the pinned host copies the first card streams from or from the first card."""

from __future__ import annotations

import concurrent.futures
import contextlib
import gc
import os
from typing import Any, Optional, Sequence

from loggers import get_logger

logger = get_logger(__name__)

SPLIT_ENV = "UNSLOTH_H3_IMAGE_SPLIT"
SPLIT_ATTR = "_unsloth_h3_split"
SHELLS = 3
# Second card's working set beside the shells. One card's grows by 0.30 GB per megapixel of rows (977 of them,
# STREAM_WORKING_GB_PER_MP); half the rows here, plus the swapped halves of Q, K, V and the output.
ROW_BYTES = 450_000
RESERVE_BYTES = 500_000_000
# Priced step time against one card a split must reach.
MIN_GAIN = 0.87
ROW_ALIGN = 64

STATS = {"steps": 0, "failures": 0}


def enabled() -> bool:
    return (os.environ.get(SPLIT_ENV) or "").strip().lower() not in ("0", "off", "false", "no")


def working_bytes(rows: int) -> int:
    return RESERVE_BYTES + ROW_BYTES * (int(rows) + 1) // 2


def card_unused_bytes(card: Any) -> int:
    from .rocm_card_room import mem_get_info
    return int(mem_get_info(card)[0])


def card_free_bytes(card: Any) -> int:
    """Free memory of ``card`` with the allocator's own cache."""
    import torch

    cached = torch.cuda.memory_reserved(card) - torch.cuda.memory_allocated(card)
    return card_unused_bytes(card) + max(0, int(cached))


class StepSplitError(RuntimeError):
    """A split step failed on either card; the step can run again on one card."""


def priced(*, rows: int, blocks: int, block_bytes: int, hidden: int, link: tuple) -> float:
    """Priced split step over one-card step (compute only: the streamed copies overlap it). ``link``: this load's
    measured (host to card GiB/s, block TOPS)."""
    from .diffusion_minimax_h3_image import BLOCK_PARAMS

    h2d_gib_s, block_tops = link
    if not h2d_gib_s or not block_tops:
        return float("inf")
    rate = float(h2d_gib_s) * 2**30
    one = blocks * 2.0 * BLOCK_PARAMS * rows / (float(block_tops) * 1e12)
    # per block and card: Q, K, V and the output, half of the rows by half of the heads, 16-bit
    swap = blocks * 4 * (rows / 2) * (hidden / 2) * 2 / rate
    return (max(one / 2, blocks * block_bytes / rate) + swap) / one


def _named_tensors(module: Any) -> list:
    return [
        *module.named_parameters(remove_duplicate = False),
        *module.named_buffers(remove_duplicate = False),
    ]


def _signature(block: Any) -> tuple:
    """What a shell must share with every block it stands in for: everything but the weights' values."""
    import torch

    from .diffusion_offload_prefetch import _plain_leaves

    subs = []
    for name, sub in block.named_modules():
        plain = tuple(
            sorted(
                # a tensor outside the parameters and buffers would keep the template's values
                (k, id(v) if isinstance(v, torch.Tensor) else v)
                for k, v in sub.__dict__.items()
                if isinstance(v, (bool, int, float, str, torch.Tensor)) and k != "training"
            )
        )
        forward = getattr(sub.__dict__.get("forward"), "__func__", None)
        proc = getattr(sub, "processor", None)
        subs.append((name, type(sub), forward, plain, type(proc)))
    leaves = tuple(
        (name, type(t), tuple((leaf.dtype, tuple(leaf.shape)) for leaf in _plain_leaves(t)))
        for name, t in _named_tensors(block)
    )
    return tuple(subs), leaves


def _sources(block: Any, group: Any) -> list:
    """The plain tensors ``block``'s weights live in: its pinned host copies when it streams, else its own."""
    from .diffusion_offload_prefetch import _plain_leaves

    host = group.cpu_param_dict if group is not None else None
    out = []
    for name, t in _named_tensors(block):
        if host is not None:
            if t not in host:
                raise StepSplitError(f"{name} has no pinned copy")
            t = host[t]
        out.extend(_plain_leaves(t))
    return out


class BlockFeeder:
    """Serves the blocks in turn on ``card``, each in a shell filled ahead of its turn on a copy stream."""

    def __init__(self, blocks: Sequence[Any], groups: dict, home: Any, card: Any) -> None:
        import torch

        from .diffusion_multigpu import build_replica
        from .diffusion_offload_prefetch import _plain_leaves

        self.home, self.card = home, card
        self.sources = [_sources(b, groups.get(id(b))) for b in blocks]
        template = next((b for b in blocks if id(b) not in groups), None)
        if template is None:
            raise StepSplitError("every block streams: none to copy the shells from")
        self.cuda = card.type == "cuda"
        # both ends of a card-to-card copy run on side streams, never behind either card's compute
        self.streams = [torch.cuda.Stream(device = d) for d in (home, card)] if self.cuda else []
        self.shells = [build_replica(template, card) for _ in range(min(SHELLS, len(blocks)))]
        self.leaves = [
            [leaf for _n, t in _named_tensors(shell) for leaf in _plain_leaves(t)]
            for shell in self.shells
        ]
        self.ready: list = [None] * len(self.shells)
        self.free: list = [None] * len(self.shells)

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for row in self.leaves for t in row)

    def _fill(self, i: int) -> None:
        if i >= len(self.sources):
            return
        n = i % len(self.shells)
        if not self.cuda:
            for dst, src in zip(self.leaves[n], self.sources[i]):
                dst.copy_(src)
            return
        import torch

        with torch.cuda.stream(self.streams[0]), torch.cuda.stream(self.streams[1]):
            if self.free[n] is not None:
                self.streams[1].wait_event(self.free[n])
                self.streams[0].wait_event(self.free[n])
            for dst, src in zip(self.leaves[n], self.sources[i]):
                dst.copy_(src, non_blocking = True)
            # a card-to-card copy runs on the source's stream; PyTorch makes the target's stream wait for it
            self.ready[n] = torch.cuda.Event()
            self.ready[n].record(self.streams[1])

    def begin(self) -> None:
        for i in range(len(self.shells)):
            self._fill(i)

    def take(self, i: int) -> Any:
        n = i % len(self.shells)
        if self.cuda:
            import torch
            torch.cuda.current_stream(self.card).wait_event(self.ready[n])
        return self.shells[n]

    def done(self, i: int) -> None:
        """Block ``i`` ran: its shell may take the block ``SHELLS`` turns later."""
        if self.cuda:
            import torch
            event = self.free[i % len(self.shells)] = torch.cuda.Event()
            event.record(torch.cuda.current_stream(self.card))
        self._fill(i + len(self.shells))

    def close(self) -> None:
        if self.cuda:
            import torch
            for d in (self.home, self.card):
                with contextlib.suppress(Exception):
                    torch.cuda.synchronize(d)
        self.shells, self.leaves, self.sources = [], [], []


class _Swap:
    """Set on one card's attention processors for a step: runs their attention as that card's half of the split."""

    def __init__(self, ctx: Any, home: Any) -> None:
        self.ctx = ctx
        self.home = home
        self.name = ""
        self.calls = 0

    def __call__(self, proc: Any, query: Any, key: Any, value: Any, kernel: Any) -> Any:
        import torch.nn.functional as F

        from .diffusion_int8_attention import card_floor
        from .diffusion_sdpa_pin import pinned_sdpa
        from .diffusion_sequence_parallel import _ulysses

        def attend(q: Any, k: Any, v: Any) -> Any:
            pin = kernel is not None and not proc._unsloth_native_kernel
            q, k, v = (x.permute(0, 2, 1, 3) for x in (q, k, v))
            out = pinned_sdpa(kernel, q, k, v) if pin else F.scaled_dot_product_attention(q, k, v)
            return out.permute(0, 2, 1, 3)

        self.calls += 1
        # the first card's INT8 floor decides for both
        int8 = (
            (card_floor(proc, self.home), proc._unsloth_int8_sinks) if proc._unsloth_int8 else None
        )
        return _ulysses(self.ctx, self.name, attend, (query, key, value), {}, int8)


def _route_refusal(proc: Any) -> Optional[str]:
    """Why this strided processor's calls would not reach :func:`_attend`'s kernels, or None."""
    from .video_minimax_h3_attn import _CUDNN, _FLASH, STRIDED_SAGE_BACKENDS, _backend_value

    backend = _backend_value(proc._attention_backend)
    for flag in ("_unsloth_stock_dispatch", "_unsloth_int8_exact", "_unsloth_gfx1151_video"):
        if getattr(proc, flag):
            return flag.removeprefix("_unsloth_")
    # ``_unsloth_sage`` alone only allows Sage: it runs with a sage backend picked
    if backend in STRIDED_SAGE_BACKENDS:
        return str(backend)
    if backend not in (_CUDNN, _FLASH) and not (proc._unsloth_native_default or proc._unsloth_int8):
        return f"stock dispatch ({backend})"
    return None


def block_refusal(blocks: Sequence[Any]) -> Optional[str]:
    """Why these blocks cannot be split, or None."""
    for block in blocks:
        proc = getattr(block.attn, "processor", None)
        if not hasattr(proc, "_unsloth_split"):
            return f"attention runs {type(proc).__name__}"
        why = _route_refusal(proc)
        if why is not None:
            return f"attention route not split: {why}"
        if block.attn.heads % 2:
            return f"{block.attn.heads} heads cannot be halved"
        if getattr(block, "_compiled_call_impl", None) is not None:
            return "compiled blocks"
    first = _signature(blocks[0])
    if any(_signature(b) != first for b in blocks[1:]):
        return "the blocks are not all alike"
    return None


class StepSplit:
    """The block stack of one transformer over ``home`` (its own card) and ``card``."""

    def __init__(self, transformer: Any, streamer: Any, home: Any, card: Any) -> None:
        self.blocks = list(transformer.transformer_blocks)
        self.home, self.card = home, card
        groups = {id(g.offload_leader): g for g in getattr(streamer, "groups", None) or ()}
        self.feeder = BlockFeeder(self.blocks, groups, home, card)
        self.streamer = streamer
        self.worker = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix = "h3-image-split")

    def fits(self, transformer: Any, streamer: Any) -> bool:
        return self.streamer is streamer and self.blocks == list(transformer.transformer_blocks)

    def close(self) -> None:
        self.worker.shutdown(wait = True)
        self.feeder.close()
        self.streamer = None

    @contextlib.contextmanager
    def _swapping(self, blocks: Sequence[Any], swap: _Swap) -> Any:
        procs = [b.attn.processor for b in blocks]
        for proc in procs:
            proc._unsloth_split = swap
        try:
            yield
        finally:
            for proc in procs:
                proc._unsloth_split = None

    def _own_half(self, states: list, swap: _Swap, gate: Any) -> None:
        last = len(states) - 1
        try:
            for i, block in enumerate(self.blocks):
                for j, state in enumerate(states):
                    if gate is not None:
                        gate.first, gate.last = j == 0, j == last
                    swap.name = f"{i}.{j}"
                    state[0] = block(state[0], state[1], state[2], state[3])
        finally:
            if gate is not None:
                gate.first = gate.last = True

    def _other_half(self, states: list, swap: _Swap) -> None:
        self.feeder.begin()
        for i in range(len(self.blocks)):
            shell = self.feeder.take(i)
            for j, state in enumerate(states):
                swap.name = f"{i}.{j}"
                state[0] = shell(state[0], state[1], state[2], state[3])
            self.feeder.done(i)

    def run(
        self,
        states: list,
        gate: Any = None,
    ) -> None:
        """Every image's block stack (``states[j][0]`` in place), as ``lockstep_blocks`` leaves it."""
        import torch

        from . import diffusion_sequence_parallel as sp

        store = sp._Store((self.home, self.card))
        swaps = [_Swap(sp._Rank(store, rank), self.home) for rank in (0, 1)]
        halves: tuple = ([], [])
        for hidden, temb, rows, rope in states:
            seq = int(hidden.shape[1])
            cut = max(1, min(seq - 1, -(-(seq // 2) // ROW_ALIGN) * ROW_ALIGN))
            halves[0].append([hidden[:, :cut], temb, rows[:cut], tuple(r[:cut] for r in rope)])
            halves[1].append(
                [
                    hidden[:, cut:].to(self.card),
                    temb.to(self.card),
                    rows[cut:].to(self.card),
                    tuple(r[cut:].to(self.card) for r in rope),
                ]
            )
        inference, grad = torch.is_inference_mode_enabled(), torch.is_grad_enabled()
        errors: list = [None, None]

        def second() -> None:
            try:
                on_card = (
                    torch.cuda.device(self.card) if self.feeder.cuda else contextlib.nullcontext()
                )
                with torch.inference_mode(inference), torch.set_grad_enabled(grad), on_card:
                    self._other_half(halves[1], swaps[1])
            except BaseException as exc:  # noqa: BLE001 - reported by the caller's thread
                errors[1] = exc
                store.fail(f"{type(exc).__name__}: {exc}")

        with self._swapping(self.blocks, swaps[0]), self._swapping(self.feeder.shells, swaps[1]):
            job = self.worker.submit(second)
            try:
                self._own_half(halves[0], swaps[0], gate)
            except BaseException as exc:  # noqa: BLE001 - re-raised below once the other card stopped
                errors[0] = exc
                store.fail(f"{type(exc).__name__}: {exc}")
            job.result()
        failed = [e for e in errors if e is not None]
        if failed:
            cause = next(
                (e for e in failed if not isinstance(e, sp.SequenceParallelError)), failed[0]
            )
            if not isinstance(cause, Exception):
                raise cause
            STATS["failures"] += 1
            raise StepSplitError(f"{type(cause).__name__}: {cause}"[:300])
        want = len(self.blocks) * len(states)
        if swaps[0].calls != want or swaps[1].calls != want:
            raise StepSplitError(
                f"{swaps[0].calls} and {swaps[1].calls} of {want} attentions were split"
            )
        for j, state in enumerate(states):
            state[0] = torch.cat((halves[0][j][0], halves[1][j][0].to(self.home)), dim = 1)
        if self.feeder.cuda:
            # what follows may empty the allocator's cache, which does not wait for work queued on another card; and a
            # fault there must show up in its own step
            torch.cuda.synchronize(self.card)
        STATS["steps"] += 1


def arm(pipe: Any, transformer: Any, jobs: Sequence[dict]) -> None:
    """Split this render's steps where the second card's free memory and the price allow it."""
    ordinal = pipe._unsloth_h3_split_card
    if ordinal is None:
        return
    try:
        why = _refusal(pipe, transformer, jobs, *_cards(pipe, ordinal))
        if why is None:
            transformer.__dict__[SPLIT_ATTR] = pipe._unsloth_h3_split
    except RuntimeError as exc:  # also StepSplitError and an out-of-memory error
        why = f"{type(exc).__name__}: {str(exc)[:200]}"
        _give_up(pipe)
    for job in jobs:
        job["stats"]["split"] = why or "on"
    logger.info(
        "diffusion.minimax_h3_image: h3_split %s",
        f"steps run on two cards, the second is cuda:{ordinal}"
        if why is None
        else f"off for this size: {why}",
    )


def _cards(pipe: Any, ordinal: int) -> tuple:
    import torch

    home = pipe._device()
    if home.index is None:
        home = torch.device("cuda", torch.cuda.current_device())
    return home, torch.device("cuda", int(ordinal))


def _refusal(
    pipe: Any, transformer: Any, jobs: Sequence[dict], home: Any, card: Any
) -> Optional[str]:
    from .diffusion_minimax_h3_image import ModuleListStreamer, _empty_cache

    if any("text_embeds" not in j["extra"] and "output_indices" not in j["extra"] for j in jobs):
        return "the stock forward runs"
    streamer = pipe._dit_streamer()
    if isinstance(streamer, ModuleListStreamer):
        return "the blocks stream from pageable memory"
    blocks = list(transformer.transformer_blocks)
    if pipe._unsloth_h3_split is not None and not pipe._unsloth_h3_split.fits(
        transformer, streamer
    ):
        drop(pipe)
    split = pipe._unsloth_h3_split
    block = int(float(pipe._unsloth_h3_plan.block_gb or 0.0) * 1e9)
    gain = priced(
        rows = min(j["seq"] for j in jobs),
        blocks = len(blocks),
        block_bytes = block,
        hidden = int(blocks[0].attn.heads) * int(blocks[0].attn.head_dim),
        link = pipe._unsloth_h3_link,
    )
    if gain > MIN_GAIN:
        return f"priced at {gain:.2f} of one card's step"
    # for every render: shells built for a small picture say nothing about a larger one
    work = working_bytes(max(j["seq"] for j in jobs))
    # the streamed blocks this render keeps come to the first card during its first step
    kept = int(pipe.__dict__.get("_unsloth_h3_keep_armed") or 0) * block
    fragments = False
    for on, need in ((card, work + (SHELLS * block if split is None else 0)), (home, work + kept)):
        free = card_free_bytes(on)
        if free < need:
            return f"{on} has {free / 1e9:.1f} GB free, {need / 1e9:.1f} GB needed"
        fragments = fragments or card_unused_bytes(on) < need
    if fragments:
        # Cached pieces may not fit what a step asks for. The allocator then gives them back in the middle of the
        # step, with copies between the cards under way: that has ended in "unspecified launch failure", after which
        # the process cannot use its cards again. Give them back now, with both cards idle.
        _empty_cache()
    if split is None:
        why = block_refusal(blocks)
        if why is not None:
            return why
        split = pipe._unsloth_h3_split = StepSplit(transformer, streamer, home, card)
        logger.info(
            "diffusion.minimax_h3_image: h3_split %.2f GB of block shells on %s, priced at %.2f of one card's step",
            split.feeder.nbytes / 1e9,
            card,
            gain,
        )
    return None


def drop(pipe: Any) -> None:
    from .diffusion_minimax_h3_image import _empty_cache

    split = pipe.__dict__.get("_unsloth_h3_split")
    if split is None:
        return
    pipe._unsloth_h3_split = None
    if pipe.transformer is not None:
        pipe.transformer.__dict__.pop(SPLIT_ATTR, None)
    split.close()
    del split
    gc.collect()
    _empty_cache()


def _give_up(pipe: Any) -> None:
    from .diffusion_minimax_h3_image_cards import record_again

    drop(pipe)
    pipe._unsloth_h3_split_card = None
    record_again(pipe)


def step(pipe: Any, transformer: Any, **inputs: Any) -> Any:
    from .video_vae_multigpu import sticky_cuda_error

    try:
        return transformer(**inputs)
    except StepSplitError as exc:
        if sticky_cuda_error(exc):
            raise  # the process has lost its cards: one card cannot finish the picture either
        # run this step again on one card, outside the handler: its traceback holds the failed step's tensors
        why = str(exc)
    logger.warning(
        "diffusion.minimax_h3_image: h3_split failed (%s): this and later steps run on one card",
        why,
    )
    _give_up(pipe)
    return transformer(**inputs)
