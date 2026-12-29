# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Each card runs every block on half of the packed rows; in attention the cards swap halves of the heads."""

from __future__ import annotations

import concurrent.futures
import contextlib
import gc
import os
from typing import Any, Optional, Sequence

from loggers import get_logger

from . import diffusion_card_trial as card_trial
from . import media_load_ids

logger = get_logger(__name__)

SPLIT_ENV = "UNSLOTH_H3_IMAGE_SPLIT"
SPLIT_ATTR = "_unsloth_h3_split"
TRIAL_ATTR = "_unsloth_h3_split_trial"
SHELLS = 3
# Second card's working set beside the shells: half the rows, plus swapped halves of Q, K, V and output.
ROW_BYTES = 450_000
# What a picture waiting its turn in a block holds.
STATE_ROW_BYTES = 12_000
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
    import torch
    cached = torch.cuda.memory_reserved(card) - torch.cuda.memory_allocated(card)
    return card_unused_bytes(card) + max(0, int(cached))


class StepSplitError(RuntimeError):
    """A split step failed on either card; the step can run again on one card."""


def priced(
    *,
    rows: int,
    blocks: int,
    block_bytes: int,
    hidden: int,
    link: tuple,
    whole_s: Optional[float] = None,
) -> float:
    """``link``: this load's measured (host to card GiB/s, block TOPS). ``whole_s``: a timed step of one card."""
    from .diffusion_minimax_h3_image import BLOCK_PARAMS

    h2d_gib_s, block_tops = link
    if not h2d_gib_s or not block_tops:
        return float("inf")
    rate = float(h2d_gib_s) * 2**30
    one = whole_s or blocks * 2.0 * BLOCK_PARAMS * rows / (float(block_tops) * 1e12)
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
    def __init__(self, transformer: Any, streamer: Any, home: Any, card: Any) -> None:
        self.blocks = list(transformer.transformer_blocks)
        self.home, self.card = home, card
        groups = {id(g.offload_leader): g for g in getattr(streamer, "groups", None) or ()}
        self.feeder = BlockFeeder(self.blocks, groups, home, card)
        self.streamer = streamer
        self.worker = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix = "h3-image-split")
        # When the first card had half of its blocks done in the first step, which also warms the second card up.
        self.steps, self.half_t = 0, None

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
                if self.steps == 0 and i == len(self.blocks) // 2:
                    self.half_t = card_trial.finished(self.home)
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
        import torch
        try:
            self._run(states, gate)
        except torch.OutOfMemoryError as exc:  # while the halves were handed over or fetched back
            STATS["failures"] += 1
            raise StepSplitError(f"{type(exc).__name__}: {exc}"[:300]) from None

    def _run(self, states: list, gate: Any) -> None:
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
            # Later code may empty the allocator's cache, which does not wait for work queued on another card.
            torch.cuda.synchronize(self.card)
        self.steps += 1
        STATS["steps"] += 1

    def step_seconds(self, begin: float, end: float) -> float:
        """The last step's time; the first one's is twice its second half."""
        if self.steps == 1 and self.half_t is not None:
            blocks = len(self.blocks)
            return (end - self.half_t) * blocks / (blocks - blocks // 2)
        return end - begin


class _Trial:
    """One render's steps: which way each of them runs, timed until this size has its answer."""

    def __init__(self, pipe: Any, transformer: Any, split: Any, jobs: Sequence[dict]) -> None:
        self.times, self.key, self.split = _times(pipe), _key(jobs), split
        self.rows = _rows(jobs)
        self.stats = [job["stats"] for job in jobs]
        # asked again once a step was timed: the timed step replaces the calculated one
        self.price = lambda: _price(pipe, transformer, jobs)

    def shares(self) -> bool:
        times, key = self.times, self.key
        if self.split is None or not times.share_next(key):
            return False
        return bool(times.wins(key)) or self.price() <= MIN_GAIN

    def say(self, text: str) -> None:
        for stats in self.stats:
            stats["split"] = text


def arm(pipe: Any, transformer: Any, jobs: Sequence[dict]) -> None:
    disarm(transformer)
    ordinal = pipe._unsloth_h3_split_card
    if ordinal is None:
        return
    home, card = _cards(pipe, ordinal)
    try:
        why = _refusal(pipe, transformer, jobs, home, card)
    except RuntimeError as exc:  # also StepSplitError and an out-of-memory error
        why = f"{type(exc).__name__}: {str(exc)[:200]}"
        _give_up(pipe)
        media_load_ids.forget_key("diffusion")  # so Load again tries the second card again
    split = pipe._unsloth_h3_split if why is None else None
    times, key = _times(pipe), _key(jobs)
    if (
        card_trial.applies(home)
        and pipe._unsloth_h3_split_card is not None
        and (split is not None or times.whole_s(key) is None)
    ):
        transformer.__dict__[TRIAL_ATTR] = _Trial(pipe, transformer, split, jobs)
        if split is not None and times.wins(key) is None:
            why = "one step on one card, one on two: the faster way stays"
    elif split is not None:
        transformer.__dict__[SPLIT_ATTR] = split
    for job in jobs:
        job["stats"]["split"] = why or "on"
    logger.info(
        "diffusion.minimax_h3_image: h3_split %s",
        f"steps run on two cards, the second is cuda:{ordinal}"
        if why is None
        else f"tried for this size: {why}"
        if split is not None
        else f"off for this size: {why}",
    )


def disarm(transformer: Any) -> None:
    for name in (SPLIT_ATTR, TRIAL_ATTR):
        transformer.__dict__.pop(name, None)


def _times(pipe: Any) -> Any:
    """Kept with the pipe: another load has other weights, another placement or a LoRA."""
    times = pipe.__dict__.get("_unsloth_h3_split_times")
    if times is None:
        times = pipe.__dict__["_unsloth_h3_split_times"] = card_trial.StepTrial()
    return times


def _rows(jobs: Sequence[dict]) -> int:
    return sum(int(job["seq"]) for job in jobs)


def _key(jobs: Sequence[dict]) -> tuple:
    return len(jobs), card_trial.near(_rows(jobs))


def _price(pipe: Any, transformer: Any, jobs: Sequence[dict]) -> float:
    blocks = transformer.transformer_blocks
    return priced(
        rows = _rows(jobs),
        blocks = len(blocks),
        block_bytes = int(float(pipe._unsloth_h3_plan.block_gb or 0.0) * 1e9),
        hidden = int(blocks[0].attn.heads) * int(blocks[0].attn.head_dim),
        link = pipe._unsloth_h3_link,
        whole_s = _times(pipe).whole_s(_key(jobs), _rows(jobs)),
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
    rows, largest = _rows(jobs), max(j["seq"] for j in jobs)
    gain = _price(pipe, transformer, jobs)
    if gain > MIN_GAIN and not _times(pipe).wins(_key(jobs)):
        return f"priced at {gain:.2f} of one card's step"
    why = _times(pipe).refusal(_key(jobs), rows)
    if why is not None:
        return why
    # for every render: shells built for a small picture say nothing about a larger one
    work = working_bytes(largest) + STATE_ROW_BYTES * (rows - largest) // 2
    kept = int(pipe.__dict__.get("_unsloth_h3_keep_armed") or 0) * block
    fragments = False
    for on, need in ((card, work + (SHELLS * block if split is None else 0)), (home, work + kept)):
        free = card_free_bytes(on)
        if free < need:
            return f"{on} has {free / 1e9:.1f} GB free, {need / 1e9:.1f} GB needed"
        fragments = fragments or card_unused_bytes(on) < need
    if fragments:
        # Cache freed mid-step under card copies has caused unrecoverable launch failures: free it now, cards idle.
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
        disarm(pipe.transformer)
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
    from .diffusion_minimax_h3_image import _check_te_stop

    trial = transformer.__dict__.get(TRIAL_ATTR)
    if trial is None:
        return _step(pipe, transformer, inputs)
    times, key, split = trial.times, trial.key, trial.split
    share = trial.shares()
    # Neither a load's first step (it warms the card up) nor a timed size needs the clock on one card.
    timed = share or (times.whole_s(key) is None and pipe.__dict__.get("_unsloth_h3_warm", False))
    if share:
        transformer.__dict__[SPLIT_ATTR] = split
    home = pipe._device()
    begin = card_trial.finished(home) if timed else 0.0
    try:
        out = _step(pipe, transformer, inputs)
    finally:
        transformer.__dict__.pop(SPLIT_ATTR, None)
    pipe.__dict__["_unsloth_h3_warm"] = True
    if not timed or TRIAL_ATTR not in transformer.__dict__:  # a failed split step ends the trial
        return out
    end = card_trial.finished(home)
    if not share:
        times.note_whole(key, end - begin, trial.rows)
        if split is not None and trial.price() > MIN_GAIN:
            trial.say(f"priced at {trial.price():.2f} of one card's step")
        return out
    known = times.wins(key)
    times.note_shared(key, split.step_seconds(begin, end), trial.rows)
    if times.wins(key) != known:
        why = times.refusal(key)
        trial.say(why or "on")
        logger.info(
            "diffusion.minimax_h3_image: h3_split timed at this size: %s",
            why or f"two cards stay, {times.speeds(key)}",
        )
        if why is not None:
            drop(pipe)  # the second card's memory goes back
            if known is None:
                # Two cards may round differently: the picture stays the one a single card makes.
                del out
                _check_te_stop()
                return _step(pipe, transformer, inputs)
    return out


def _step(pipe: Any, transformer: Any, inputs: dict) -> Any:
    from .video_vae_multigpu import sticky_cuda_error

    try:
        return transformer(**inputs)
    except StepSplitError as exc:
        if sticky_cuda_error(exc):
            raise  # the process lost its cards: one card cannot finish the picture either
        # retry outside the handler: its traceback holds the failed step's tensors
        why = str(exc)
    logger.warning(
        "diffusion.minimax_h3_image: h3_split failed (%s): this and later steps run on one card",
        why,
    )
    _give_up(pipe)
    media_load_ids.forget_key("diffusion")
    return transformer(**inputs)
