# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One sd-server per card; extra servers start only once a request waits on a busy primary."""

from __future__ import annotations

import collections
import dataclasses
import functools
import os
import threading
import time
from typing import Any, Callable, Optional

from core.inference import media_load_ids
from loggers import get_logger

logger = get_logger(__name__)

REPLICAS_ENV = "UNSLOTH_SD_CPP_REPLICAS"
# "0": a request for several pictures runs on one server.
BATCH_SPLIT_ENV = "UNSLOTH_SD_CPP_BATCH_SPLIT"
# Host RAM in MiB that an sd-server process holds beside its weights.
PROCESS_HOST_MIB = 1536

_OFF = ("0", "1", "off", "false", "no", "disable", "disabled", "none")
_AUTO = ("", "auto", "on", "true", "yes")

PRIMARY = "primary"


def replica_setting() -> tuple[str, Optional[int]]:
    """ "auto" means one server per usable card; "count" means at most N servers."""
    raw = (os.environ.get(REPLICAS_ENV) or "").strip().lower()
    if raw in _OFF:
        return "off", None
    if raw in _AUTO:
        return "auto", None
    try:
        count = int(raw)
    except ValueError:
        logger.warning("%s=%r is not off, auto or a server count; using auto", REPLICAS_ENV, raw)
        return "auto", None
    return ("off", None) if count <= 1 else ("count", count)


def host_spill_mib(
    diffusion_mib: int, text_encoder_mib: int, vae_mib: int, limit_mib: int
) -> Optional[int]:
    """MiB auto-fit leaves on the host for a one-card load; None when the diffusion model does not fit."""
    from .sd_cpp_multigpu import DENOISE_HEADROOM_MIB

    if diffusion_mib <= 0 or diffusion_mib + DENOISE_HEADROOM_MIB > limit_mib:
        return None
    if diffusion_mib + text_encoder_mib + vae_mib + DENOISE_HEADROOM_MIB <= limit_mib:
        return 0
    if diffusion_mib + vae_mib + DENOISE_HEADROOM_MIB <= limit_mib:
        return text_encoder_mib
    return text_encoder_mib + vae_mib


def replica_host_mib(spill_mib: int, mmap: bool) -> int:
    """--mmap shares the spill via the page cache; without it the spill is pinned per server."""
    return PROCESS_HOST_MIB + (0 if mmap else int(spill_mib))


@dataclasses.dataclass(frozen = True)
class ReplicaPrice:
    ordinal: int
    fits: bool
    mmap: bool = False
    spill_mib: int = 0
    host_mib: int = 0
    reason: str = ""


def price_replica(
    *,
    ordinal: int,
    limit_mib: Optional[int],
    diffusion_mib: int,
    text_encoder_mib: int,
    vae_mib: int,
    host_room_mib: Optional[int],
    weights_in_ram: bool = False,
    cache_room_mib: Optional[int] = None,
) -> ReplicaPrice:
    """Pinned if the host holds the spill, else ``--mmap``, else refused. ``weights_in_ram`` (--offload-to-cpu): each
    picture reads the whole model from there, so it is mapped only if ``cache_room_mib`` keeps the file in RAM."""
    card = f"cuda:{ordinal}"
    if limit_mib is None:
        return ReplicaPrice(ordinal, False, reason = f"free memory of {card} is unknown")
    spill = host_spill_mib(diffusion_mib, text_encoder_mib, vae_mib, int(limit_mib))
    if spill is None:
        return ReplicaPrice(
            ordinal,
            False,
            reason = f"the diffusion model ({diffusion_mib} MiB) does not fit {card} ({limit_mib} MiB)",
        )
    if weights_in_ram:
        spill = diffusion_mib + text_encoder_mib + vae_mib
    if host_room_mib is None:
        return ReplicaPrice(ordinal, False, spill_mib = spill, reason = "host RAM is unknown")
    pinned = replica_host_mib(spill, False)
    if pinned <= host_room_mib:
        return ReplicaPrice(
            ordinal,
            True,
            spill_mib = spill,
            host_mib = pinned,
            reason = f"{card}: {spill} MiB on the host, {pinned} of {host_room_mib} MiB host RAM",
        )
    mapped = replica_host_mib(spill, True)
    may_map = not weights_in_ram or pinned <= (cache_room_mib or 0)
    if spill and may_map and mapped <= host_room_mib:
        return ReplicaPrice(
            ordinal,
            True,
            mmap = True,
            spill_mib = spill,
            host_mib = mapped,
            reason = (
                f"{card}: --mmap, host RAM holds {host_room_mib} MiB, not the {pinned} MiB a pinned "
                f"copy of the {spill} MiB spill needs"
            ),
        )
    return ReplicaPrice(
        ordinal,
        False,
        spill_mib = spill,
        reason = f"host RAM: {card} needs {mapped if spill and may_map else pinned} MiB, {host_room_mib} MiB free",
    )


def model_sizes(files: Any) -> tuple[int, int, int]:
    from .sd_cpp_multigpu import TEXT_ENCODER_FIELDS, file_mib
    return (
        file_mib(getattr(files, "diffusion_model", None)),
        sum(file_mib(getattr(files, f, None)) for f in TEXT_ENCODER_FIELDS),
        file_mib(getattr(files, "vae", None)),
    )


def host_room_mib() -> Optional[int]:
    from .diffusion_small_host import host_ram_mib, host_reserve_mib

    total, available = host_ram_mib()
    if available is None:
        return None
    return int(available) - host_reserve_mib(total)


def accelerator_ok(binary: Optional[str]) -> bool:
    """CUDA builds only: the per-card mask is CUDA_VISIBLE_DEVICES."""
    from .sd_cpp_engine import binary_accelerator
    return binary_accelerator(binary) == "cuda"


def plan_covers(own: Any, wanted: Any) -> bool:
    """A card's own offload flags put the same parts on it as ``wanted``, with tiles at least as large."""

    def parts(flags: Any) -> tuple[list[str], int]:
        rest, tile = [f for f in flags if f != "--mmap"], 0
        if "--vae-tile-size" in rest:
            at = rest.index("--vae-tile-size")
            tile = int(rest[at + 1])
            del rest[at : at + 2]
        return rest, tile

    (mine, room), (theirs, tile) = parts(own), parts(wanted)
    return mine == theirs and room >= tile


def torchless_selection(primary: Optional[int], same_plan: Callable[[int], bool]) -> Any:
    """Without PyTorch: the card that draws and the other cards of its model for which Studio would make the same plan.
    Ordinals are rows of nvidia-smi. None keeps one server, also beside other loaded models, as with PyTorch."""
    from utils.hardware import hardware as hw

    from .diffusion_device import torchless_cuda_cards
    from .diffusion_multigpu import MultiGpuSelection, models_kept_loaded, multigpu_mode

    if (
        multigpu_mode() == "off"
        or os.environ.get("CUDA_VISIBLE_DEVICES") is not None
        or not hw._cuda_order_matches_smi()
        or models_kept_loaded()
    ):
        return None
    cards = torchless_cuda_cards() or []
    # The engine takes the first card when none is pinned and the weights wait in RAM.
    first = int(primary or 0)
    if len(cards) < 2 or first >= len(cards) or [c["index"] for c in cards] != [*range(len(cards))]:
        return None
    kind = (cards[first].get("name"), cards[first].get("memory_total_gb"))
    twins = tuple(
        o
        for o, card in enumerate(cards)
        if o != first
        and None not in kind
        and (card.get("name"), card.get("memory_total_gb")) == kind
        and same_plan(o)
    )
    return MultiGpuSelection(primary = first, secondaries = twins, automatic = True) if twins else None


def cuda_mask_entry(ordinal: int) -> str:
    """The parent's CUDA_VISIBLE_DEVICES entry (index or UUID) for a torch ordinal."""
    raw = (os.environ.get("CUDA_VISIBLE_DEVICES") or "").strip()
    entries = [e.strip() for e in raw.split(",") if e.strip()] if raw else []
    if entries:
        return entries[int(ordinal)] if 0 <= int(ordinal) < len(entries) else str(ordinal)
    return str(int(ordinal))


@dataclasses.dataclass(frozen = True)
class ReplicaLoadPlan:
    primary: int
    cards: tuple[int, ...]
    drop_split: bool
    mode: str
    reason: str


def plan_for_load(
    files: Any,
    *,
    primary: Optional[int],
    offload: Any,
    split: Any,
    binary: Optional[str],
    device: str,
    off_torch: Any,
    server_mode: bool,
    limit_of: Optional[Callable[[int], Optional[int]]] = None,
    host_room: Optional[Callable[[], Optional[int]]] = None,
    without_torch: Any = None,
) -> Optional[ReplicaLoadPlan]:
    """An explicit count may drop a companion split if the host has room; a block split always stays.
    ``without_torch``: the cards of a load whose weights wait in RAM, from ``torchless_selection``."""
    from .diffusion_multigpu import current_selection, multigpu_all_enabled, peer_selection

    mode, cap = replica_setting()
    if mode == "off" or not server_mode or device != "cuda" or off_torch is not None:
        return None
    if list(offload or ()) and without_torch is None:
        return None
    selection = without_torch or peer_selection(current_selection())
    if selection is None or not multigpu_all_enabled() or not selection.secondaries:
        return None
    if mode == "auto" and not selection.automatic:
        return None
    if primary is None and selection.automatic:
        primary = selection.primary
    if primary is None or int(primary) != int(selection.primary):
        return None
    if split is not None and getattr(split, "layer", False):
        logger.info("sd_cpp.replicas: one server (the diffusion model is cut across cards)")
        return None
    if not accelerator_ok(binary):
        return None
    if limit_of is None:
        from .sd_cpp_multigpu import card_limit_mib
        limit_of = functools.partial(card_limit_mib, capped = True)
    host_room = host_room or host_room_mib
    diffusion, encoders, vae = model_sizes(files)
    cards = [int(o) for o in selection.secondaries if int(o) != int(primary)]
    if cap is not None:
        cards = cards[: max(0, cap - 1)]
    limits = {o: limit_of(o) for o in (int(primary), *cards)}
    fitting = [
        o
        for o in cards
        if limits[o] is not None and host_spill_mib(diffusion, encoders, vae, limits[o]) is not None
    ]
    if not fitting:
        logger.info("sd_cpp.replicas: one server (no other card holds the diffusion model)")
        return None
    drop = False
    if split is not None and mode != "count":
        # One-card servers cost host RAM at N=1, so dropping the companion split is opt-in.
        logger.info(
            "sd_cpp.replicas: keeping the companion split (one-card servers need %s=N)",
            REPLICAS_ENV,
        )
        return None
    if split is not None:
        room = host_room()
        own = price_replica(
            ordinal = int(primary),
            limit_mib = limits[int(primary)],
            diffusion_mib = diffusion,
            text_encoder_mib = encoders,
            vae_mib = vae,
            host_room_mib = room,
        )
        # The primary runs as a one-card Studio would (no --mmap), so its spill must fit pinned.
        if not own.fits or own.mmap:
            logger.info("sd_cpp.replicas: keeping the split (%s)", own.reason)
            return None
        first = price_replica(
            ordinal = fitting[0],
            limit_mib = limits[fitting[0]],
            diffusion_mib = diffusion,
            text_encoder_mib = encoders,
            vae_mib = vae,
            host_room_mib = None if room is None else room - own.host_mib,
        )
        if not first.fits:
            logger.info("sd_cpp.replicas: keeping the split (%s)", first.reason)
            return None
        drop = True
    reason = (
        f"one sd-server per card under load: cuda:{primary} + "
        + ", ".join(f"cuda:{o}" for o in fitting)
        + (" (instead of the companion split)" if drop else "")
    )
    logger.info("sd_cpp.replicas: %s", reason)
    return ReplicaLoadPlan(
        primary = int(primary), cards = tuple(fitting), drop_split = drop, mode = mode, reason = reason
    )


@dataclasses.dataclass
class _Lane:
    ordinal: int
    status: str = "planned"  # planned | spawning | ready | dead | refused
    reason: str = ""
    mmap: bool = False
    host_mib: int = 0
    server: Any = None
    backend: Any = None
    busy: bool = False
    dispatched: int = 0


def _replica_failure(exc: BaseException, server: Any) -> bool:
    """The replica died, timed out or ran out of memory; any other error would fail the same on every server."""
    from . import sd_cpp_args
    from .diffusion_families import DIFFUSION_CANCELLED_MSG, DiffusionModelReplacedError

    if not isinstance(exc, RuntimeError) or isinstance(exc, DiffusionModelReplacedError):
        return False
    text = str(exc)
    if DIFFUSION_CANCELLED_MSG in text:
        return False
    if server is None or not server.is_alive():
        return True
    try:
        from .sd_cpp_backend import output_shows_capacity_failure
        return bool(sd_cpp_args.is_vram_refusal_text(text) or output_shows_capacity_failure(text))
    except Exception:  # noqa: BLE001 -- unknown keeps the request's own error
        return False


def split_size(kwargs: dict[str, Any]) -> int:
    """Pictures of a plain text-to-image request that the servers may share, else 0."""
    if (os.environ.get(BATCH_SPLIT_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return 0
    total = kwargs.get("batch_size", 1)
    if not isinstance(total, int) or isinstance(total, bool) or total < 2:
        return 0
    conditioned = (
        "init_image",
        "mask_image",
        "reference_images",
        "workflow",
        "reference_resolution",
        "localized_edit",
        "prompts",
        "seeds",
        "controlnet",
        "upscale",
    )
    return 0 if any(kwargs.get(name) for name in conditioned) else total


class _Split:
    def __init__(self, total: int, account: Optional[str], seed: int) -> None:
        from core.inference import finished_images
        from core.inference.generation_ticket import GenerationTicket, TicketStopEvent

        self.total = total
        self.account = account
        self.seed = seed
        self.finished = finished_images.current()
        self.ticket = GenerationTicket()
        self.stop = TicketStopEvent(self.ticket)
        self.lock = threading.Lock()
        self.next = 0
        self.results: list[Any] = [None] * total
        self.error: Optional[BaseException] = None
        self.running: dict[int, Any] = {}
        self.renderer: dict[int, Any] = {}
        self.part_steps = 0
        self.top = 0
        self.first_step_at = 0.0
        self.preview: Optional[str] = None
        self.preview_seq = 0
        self.previewed: dict[int, int] = {}

    def take(self) -> Optional[int]:
        with self.lock:
            if self.error is not None or self.ticket.cancelled() or self.next >= self.total:
                return None
            self.next += 1
            return self.next - 1

    def started(self, part: int, backend: Any) -> None:
        with self.lock:
            self.running[part] = self.renderer[part] = backend

    def part_ticket(self) -> Any:
        """Ends with the request's Stop; a part cancelled alone does not end the others."""
        from core.inference.generation_ticket import GenerationTicket, TicketStopEvent

        ticket = GenerationTicket()
        self.ticket.bind(TicketStopEvent(ticket))
        return ticket

    def finish(self, part: int, result: Any, error: Optional[BaseException]) -> None:
        with self.lock:
            self.running.pop(part, None)
            if error is None:
                self.results[part] = result
                # In order: a finished picture waits for every earlier one.
                done = next((i for i, r in enumerate(self.results) if r is None), self.total - 1)
                if self.finished is not None and done:
                    self._offer(self.results[:done])
            elif self.error is None:
                self.error = error
        if error is not None:
            self.ticket.stop()

    def _offer(self, parts: list) -> None:
        ready = self.merged(parts)
        self.finished.offer(ready["images"], lambda: ready)

    def offer_rest(self) -> None:
        """After a Stop or an error: also the pictures that waited for an earlier one."""
        if self.finished is not None and any(self.results):
            self._offer(self.results)

    def merged(self, parts: list) -> dict[str, Any]:
        """A missing part leaves None in place of its pictures."""
        out = dict(next(r for r in parts if r is not None))
        gap = [None] * len(out["images"])
        out["images"] = [image for r in parts for image in (r["images"] if r else gap)]
        out["seeds"] = [s for r in parts for s in (r["seeds"] if r else gap)]
        out["seed"] = self.seed
        return out

    def live_preview(self) -> dict[str, Any]:
        """The newest preview any of this request's running parts drew, and how many there were."""
        with self.lock:
            for part, backend in self.running.items():
                gen = getattr(backend, "_gen", None)
                drawn = getattr(gen, "preview_seq", 0)
                if drawn and self.previewed.get(part) != drawn:
                    self.previewed[part] = drawn
                    self.preview, self.preview_seq = gen.preview, self.preview_seq + 1
            return {"preview": self.preview, "preview_seq": self.preview_seq}

    def progress(self) -> tuple[int, int, float]:
        """(steps done, steps in all, when the first one ran) over every part; it never goes back."""
        with self.lock:
            gens = [getattr(b, "_gen", None) for b in self.running.values()]
            gens = [g for g in gens if g is not None and g.total_steps > 0]
            self.part_steps = max([self.part_steps, *(g.total_steps for g in gens)])
            done = sum(r is not None for r in self.results) * self.part_steps
            done += sum(min(g.step, self.part_steps) for g in gens)
            self.top = max(self.top, done)
            if self.top and not self.first_step_at:
                began = [g.first_step_at for g in gens if g.first_step_at]
                self.first_step_at = min(began, default = time.time())
            return self.top, self.part_steps * self.total, self.first_step_at


class ReplicaPool:
    """Extra servers and the FIFO line for all; owner provides _generate_impl, _start_replica and _stop_server."""

    LOG_NAME = "sd_cpp.replicas"
    _splits: Any = ()

    def __init__(self, owner: Any, state: Any, plan: ReplicaLoadPlan, token: int) -> None:
        self._owner = owner
        self.state = state
        self.plan = plan
        self.token = token
        self._cond = threading.Condition()
        self._line: collections.deque = collections.deque()
        self._primary_busy = False
        self._primary_dispatched = 0
        self._failovers = 0
        self._price_lock = threading.Lock()
        self._waiting_cancels: dict[threading.Event, Optional[str]] = {}
        self._splits: list[_Split] = []
        self.closed = False
        self.lanes = [_Lane(int(o)) for o in plan.cards]

    def run(
        self,
        kwargs: dict[str, Any],
        *,
        primary_only: bool = False,
        on_start: Optional[Callable[[Any], None]] = None,
    ) -> Any:
        """``primary_only`` requests still keep their place in the line; ``on_start`` runs again on a retry."""
        from core.inference.generation_ticket import bind_generation_cancel

        waiting = threading.Event()
        bind_generation_cancel(waiting)
        front = False
        retried = False
        while True:
            target = (
                self._acquire(waiting, front, primary_only = True)
                if primary_only
                else self._acquire(waiting, front)
            )
            if on_start is not None:
                on_start(self._owner if target in (None, PRIMARY) else target.backend)
            if target is None:
                return self._owner._generate_impl(**kwargs)
            if target == PRIMARY:
                try:
                    return self._owner._generate_impl(**kwargs)
                finally:
                    self._release(PRIMARY)
            lane = target
            server = lane.server
            try:
                return lane.backend._generate_impl(**kwargs)
            except BaseException as exc:
                if self.closed or waiting.is_set() or not self._is_replica_failure(exc, server):
                    raise
                # Retired even past the one retry, so later requests stop landing on a server that failed.
                self._retire(lane, f"failed a render: {str(exc)[:300]}")
                media_load_ids.forget_key("diffusion")
                if retried:
                    raise
                with self._cond:
                    self._failovers += 1
                logger.warning(
                    "%s: cuda:%s failed a render (%s); retrying it on another server",
                    self.LOG_NAME,
                    lane.ordinal,
                    str(exc).splitlines()[0][:200] if str(exc) else type(exc).__name__,
                )
                retried = True
                front = True
                primary_only = primary_only or self._retry_on_primary(exc)
            finally:
                self._release(lane)

    def _split_servers(self) -> int:
        with self._cond:
            if self.closed:
                return 1
            lanes = [lane for lane in self.lanes if lane.status in ("planned", "spawning", "ready")]
        if any(lane.status != "planned" for lane in lanes):
            return 1 + sum(lane.status != "planned" for lane in lanes)
        room = host_room_mib() if lanes else None
        return 1 + sum(self._price_lane(lane, room).fits for lane in lanes)

    def run_batch(self, kwargs: dict[str, Any]) -> Any:
        """Shares a batch across servers per picture; sd.cpp seeds picture n with seed + n, so each renders the same."""
        import contextvars

        from core.inference.generation_ticket import bind_generation_cancel, generation_ticket
        from utils.account_context import current_account_id
        from .diffusion_families import DIFFUSION_CANCELLED_MSG

        total = split_size(kwargs)
        servers = min(total, self._split_servers()) if total else 1
        if servers < 2:
            return self.run(kwargs)
        seed = kwargs.get("seed")
        seed = int.from_bytes(os.urandom(6), "big") & ((1 << 53) - 1) if seed is None else int(seed)
        split = _Split(total, current_account_id(), seed)
        bind_generation_cancel(split.stop)
        with self._cond:
            self._splits.append(split)
            warm = any(lane.status == "ready" for lane in self.lanes)

        def unloaded() -> bool:
            return self.closed and self._owner._load_token != self.token

        def render(part: int) -> Any:
            call = {**kwargs, "seed": (seed + part) & ((1 << 63) - 1), "batch_size": 1}
            while True:
                if unloaded():
                    raise RuntimeError(DIFFUSION_CANCELLED_MSG)
                try:
                    with generation_ticket(split.part_ticket()):
                        return self.run(call, on_start = lambda b: split.started(part, b))
                except BaseException:
                    # The primary restarted, which ends the other servers but not the load: it renders this part too.
                    lane_part = split.renderer.get(part) not in (None, self._owner)
                    if not (self.closed and lane_part) or split.stop.is_set() or unloaded():
                        raise

        def work() -> None:
            while (part := split.take()) is not None:
                result = error = None
                try:
                    result = render(part)
                except BaseException as exc:  # noqa: BLE001 -- re-raised on the caller's thread
                    error = exc
                split.finish(part, result, error)

        def help_out() -> None:
            # A server is only started for a request that renders: a refused one fails before its first step.
            while not warm and not split.progress()[0]:
                if split.stop.wait(0.1) or split.error is not None or split.next >= split.total:
                    return
            work()

        try:
            helpers = [
                threading.Thread(
                    target = contextvars.copy_context().run,
                    args = (help_out,),
                    name = f"sd-server-batch-{n}",
                    daemon = True,
                )
                for n in range(1, servers)
            ]
            for helper in helpers:
                helper.start()
            work()
            for helper in helpers:
                helper.join()
        finally:
            # with the line's lock, so a Stop that found this request always ends it
            with self._cond:
                self._splits.remove(split)
                stopped = split.stop.is_set()
        if split.error is not None or stopped or any(r is None for r in split.results):
            split.offer_rest()
            raise split.error or RuntimeError(DIFFUSION_CANCELLED_MSG)
        return split.merged(split.results)

    def split_progress(self) -> Optional[tuple[int, int, float, dict]]:
        """Covers the caller's oldest split request, never another account's."""
        from utils.account_context import current_account_id

        splits = list(self._splits)  # no lock: a progress poll never waits for the line
        account = current_account_id() if splits else None
        split = next((s for s in splits if s.account == account), None)
        return None if split is None else (*split.progress(), split.live_preview())

    def _is_replica_failure(self, exc: BaseException, server: Any) -> bool:
        return _replica_failure(exc, server)

    def _retry_on_primary(self, exc: BaseException) -> bool:
        return False

    def _acquire(
        self,
        waiting: threading.Event,
        front: bool,
        primary_only: bool = False,
    ) -> Any:
        from utils.account_context import current_account_id
        from .diffusion_families import DIFFUSION_CANCELLED_MSG

        account = current_account_id()
        with self._cond:
            if waiting.is_set():
                raise RuntimeError(DIFFUSION_CANCELLED_MSG)
            if self.closed:
                return None
            if not front and not self._line and not self._primary_busy:
                return self._take_primary_locked()
            ticket = object()
            if front:
                self._line.appendleft(ticket)
            else:
                self._line.append(ticket)
            waiting_cancels = getattr(self, "_waiting_cancels", None)
            if waiting_cancels is not None:
                waiting_cancels[waiting] = account
            self._spawn_planned_locked()
            try:
                while True:
                    if waiting.is_set():
                        raise RuntimeError(DIFFUSION_CANCELLED_MSG)
                    if self.closed:
                        return None
                    if self._line[0] is ticket:
                        if not self._primary_busy:
                            return self._take_primary_locked()
                        lane = None if primary_only else self._free_lane_locked()
                        if lane is not None:
                            lane.busy = True
                            lane.dispatched += 1
                            return lane
                    # Timed: ticket cancels and idle replica deaths are polled; pool cancels notify _cond.
                    self._cond.wait(timeout = 0.1)
            finally:
                if waiting_cancels is not None:
                    waiting_cancels.pop(waiting, None)
                try:
                    self._line.remove(ticket)
                except ValueError:
                    pass
                self._cond.notify_all()

    def has_waiting(self) -> bool:
        return bool(getattr(self, "_waiting_cancels", None) or self._splits)

    def has_waiting_account(self, account_id: str) -> bool:
        with self._cond:
            return any(account == account_id for _event, account in self._cancels_locked())

    def has_foreign_waiting(self, expected_account: str) -> bool:
        with self._cond:
            return any(
                account not in (None, expected_account)
                for _event, account in self._cancels_locked()
            )

    def _cancels_locked(self) -> list[tuple[threading.Event, Optional[str]]]:
        """Includes split requests, which stay cancellable between two of their parts."""
        waiting = getattr(self, "_waiting_cancels", None) or {}
        return [*waiting.items(), *((s.stop, s.account) for s in self._splits)]

    def cancel_waiting(self, expected_account: Optional[str] = None) -> bool:
        with self._cond:
            matched = [
                event
                for event, account in self._cancels_locked()
                if expected_account is None or account == expected_account
            ]
            if not matched:
                return False
            for event in matched:
                event.set()
            self._cond.notify_all()
            return True

    def _take_primary_locked(self) -> str:
        self._primary_busy = True
        self._primary_dispatched += 1
        return PRIMARY

    def _free_lane_locked(self) -> Optional[_Lane]:
        for lane in self.lanes:
            if lane.status != "ready" or lane.busy:
                continue
            server = lane.server
            if server is None or not server.is_alive():
                self._mark_dead_locked(lane, "the server exited while idle")
                if server is not None:
                    # Already exited: only its client, scratch dir and atexit hook are left to release.
                    threading.Thread(
                        target = self._owner._stop_server, args = (server,), daemon = True
                    ).start()
                continue
            return lane
        return None

    def lost_a_server(self) -> bool:
        with self._cond:
            if self.closed:
                return False
            lost = [
                lane
                for lane in self.lanes
                if lane.status in ("refused", "dead")
                or lane.status == "ready"
                and (lane.server is None or not lane.server.is_alive())
            ]
        return any(
            self._room_is_back(lane) and self._price_lane(lane, host_room_mib()).fits
            for lane in lost
        )

    def _room_is_back(self, lane: Any) -> bool:
        return True

    def _release(self, target: Any) -> None:
        with self._cond:
            if target == PRIMARY:
                self._primary_busy = False
            else:
                target.busy = False
            self._cond.notify_all()

    def _spawn_planned_locked(self) -> None:
        for lane in self.lanes:
            if lane.status == "planned":
                lane.status = "spawning"
                threading.Thread(
                    target = self._spawn,
                    args = (lane,),
                    name = f"sd-server-replica-{lane.ordinal}",
                    daemon = True,
                ).start()

    def _spawn(self, lane: _Lane) -> None:
        try:
            # Serialised: a replica still loading has not charged the host yet.
            with self._price_lock:
                room = host_room_mib()
                with self._cond:
                    pending = sum(
                        other.host_mib
                        for other in self.lanes
                        if other is not lane and other.status == "spawning"
                    )
                price = self._price_lane(lane, None if room is None else room - pending)
                with self._cond:
                    if not price.fits:
                        lane.status, lane.reason = "refused", price.reason
                        logger.info(
                            "%s: no server on cuda:%s (%s)",
                            self.LOG_NAME,
                            lane.ordinal,
                            price.reason,
                        )
                        return
                    lane.mmap, lane.host_mib, lane.reason = price.mmap, price.host_mib, price.reason
            backend = self._owner._start_replica(self, lane, price.mmap)
        except Exception as exc:  # noqa: BLE001 -- a replica that cannot start leaves the primary serving
            server = lane.server
            if server is not None:
                # Reserved before it leaves the lane, so the tree never reads idle while it may still run.
                self._owner._reserve_replica_stop()
            with self._cond:
                if lane.server is server:
                    lane.server = None
                if lane.status == "spawning":
                    lane.status, lane.reason = "dead", f"failed to start: {str(exc)[:300]}"
                self._cond.notify_all()
            if not self.closed:
                logger.warning("%s: cuda:%s failed to start: %s", self.LOG_NAME, lane.ordinal, exc)
            if server is not None:
                self._owner._stop_reserved(server)
            return
        with self._cond:
            if self.closed or lane.status != "spawning":
                stale = backend
            else:
                stale = None
                lane.backend = backend
                lane.status = "ready"
                logger.info(
                    "%s: cuda:%s ready%s",
                    self.LOG_NAME,
                    lane.ordinal,
                    " (--mmap)" if lane.mmap else "",
                )
            self._cond.notify_all()
        if stale is not None and lane.server is not None:
            self._owner._stop_server(lane.server)

    def _price_lane(self, lane: _Lane, host_room: Optional[int]) -> ReplicaPrice:
        from .sd_cpp_multigpu import card_limit_mib

        diffusion, encoders, vae = model_sizes(self.state.files)
        flags = tuple(getattr(self.state, "offload_flags", None) or ())
        weights_in_ram, cache_room = "--offload-to-cpu" in flags, None
        if weights_in_ram and host_room is not None:
            from .diffusion_small_host import host_ram_mib, host_reserve_mib
            from .sd_cpp_args import gpu_offload_maps_weights
            if gpu_offload_maps_weights(getattr(self.state.server, "binary", None), flags):
                cache_room = host_room + host_reserve_mib(host_ram_mib()[0])
        return price_replica(
            ordinal = lane.ordinal,
            # The load's own budget, as in its server's --max-vram: the slider may have moved since.
            limit_mib = card_limit_mib(
                lane.ordinal, capped = True, fraction = getattr(self.state, "vram_fraction", None)
            ),
            diffusion_mib = diffusion,
            text_encoder_mib = encoders,
            vae_mib = vae,
            host_room_mib = host_room,
            weights_in_ram = weights_in_ram,
            cache_room_mib = cache_room,
        )

    def publish_server(self, lane: _Lane, server: Any) -> bool:
        """Call before ``server.start``, so a close during the load stops it. False once closed."""
        with self._cond:
            if self.closed:
                return False
            lane.server = server
            return True

    def _mark_dead_locked(self, lane: _Lane, reason: str) -> Any:
        server = lane.server
        lane.status, lane.reason = "dead", reason
        lane.server = None
        return server

    def _retire(self, lane: _Lane, reason: str) -> None:
        server = lane.server
        if server is not None:
            # Reserved before it leaves the lane, and never under _cond: the owner's lock comes first.
            self._owner._reserve_replica_stop()
        with self._cond:
            if lane.server is server:
                self._mark_dead_locked(lane, reason)
            elif lane.status in ("ready", "spawning"):
                lane.status, lane.reason = "dead", reason
            self._cond.notify_all()
        if server is not None:
            threading.Thread(
                target = self._owner._stop_reserved,
                args = (server,),
                name = f"sd-server-replica-stop-{lane.ordinal}",
                daemon = True,
            ).start()

    def close(self) -> list[Any]:
        """Stop dispatching and cancel replica renders; returns the replica servers for the caller to stop."""
        with self._cond:
            self.closed = True
            servers = []
            for lane in self.lanes:
                if lane.server is not None:
                    servers.append(lane.server)
                    lane.server = None
                if lane.status in ("planned", "spawning", "ready"):
                    lane.status, lane.reason = "dead", "unloaded"
            self._cond.notify_all()
        for lane in self.lanes:
            backend = lane.backend
            cancel = getattr(backend, "_active_generate_cancel", None)
            if cancel is not None:
                cancel.set()
        return servers

    def wait_idle(self) -> None:
        for lane in self.lanes:
            lock = getattr(lane.backend, "_generate_lock", None)
            if lock is not None:
                with lock:
                    pass

    def may_serve_on_a_replica(self) -> bool:
        with self._cond:
            return not self.closed and any(
                lane.status in ("planned", "spawning", "ready") for lane in self.lanes
            )

    def holds_server(self) -> bool:
        return any(lane.server is not None for lane in self.lanes)

    def lane_backends(self) -> list[Any]:
        return [lane.backend for lane in self.lanes if lane.backend is not None]

    def describe(self) -> dict[str, Any]:
        with self._cond:
            cards = [
                {
                    "card": f"cuda:{self.plan.primary}",
                    "role": "primary",
                    "status": "busy" if self._primary_busy else "ready",
                    "dispatched": self._primary_dispatched,
                }
            ]
            for lane in self.lanes:
                cards.append(
                    {
                        "card": f"cuda:{lane.ordinal}",
                        "role": "replica",
                        "status": "busy" if lane.busy and lane.status == "ready" else lane.status,
                        "mmap": lane.mmap,
                        "host_mib": lane.host_mib or None,
                        "dispatched": lane.dispatched,
                        "reason": lane.reason or None,
                    }
                )
            ready = 1 + sum(1 for lane in self.lanes if lane.status == "ready")
            return {
                "mode": self.plan.mode,
                "active": ready > 1,
                "servers": ready,
                "waiting": len(self._line),
                "in_flight": int(self._primary_busy)
                + sum(1 for lane in self.lanes if lane.busy and lane.status == "ready"),
                "failovers": self._failovers,
                "replaced_split": self.plan.drop_split,
                "cards": cards,
                "summary": self.plan.reason,
            }
