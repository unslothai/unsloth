# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One whole image pipeline per card on a multi-card host (diffusers engine): a one-card copy of the loaded model in
a child process on another card serves the next queued request while the primary renders.

It engages only when Automatic placement left the denoiser on one card (one card, or a companion split that moves
only the encoders / VAE) and a measured footprint of the whole model fits every card with the reserve. That measure is
taken on a normal Automatic load (the first render's peak on every card it used) and stored per model, quant and card
pair. The next load of that model keeps Automatic placement unchanged until a request waits on a busy primary; only
then, between two renders, the primary takes back what Automatic placed on the other card (a companion split's
encoders / VAE) and a replica starts there. One request at a time never changes the placement. Off:
``UNSLOTH_STUDIO_IMAGE_REPLICAS=off``; ``on`` skips the measured verdict (testing)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from loggers import get_logger

from .sd_cpp_replicas import ReplicaPool, ReplicaPrice, cuda_mask_entry, host_room_mib

logger = get_logger(__name__)

REPLICAS_ENV = "UNSLOTH_STUDIO_IMAGE_REPLICAS"
WORKER_ADDRESS_ENV = "UNSLOTH_IMAGE_REPLICA_ADDRESS"
WORKER_KEY_ENV = "UNSLOTH_IMAGE_REPLICA_KEY"
LOG_NAME = "diffusion.replicas"

MODE_OFF = "off"
MODE_AUTO = "auto"
MODE_ON = "on"
_OFF = ("0", "off", "false", "no", "disable", "disabled", "none")
_ON = ("1", "on", "true", "yes", "force")

# A second process' CUDA context, cuBLAS workspace and allocator slack above the torch reserved peaks it is priced from.
PROCESS_CONTEXT_MIB = 768
# Host RAM a replica's load stages through (safetensors reads, pinned upload buffers) beside the primary.
REPLICA_HOST_MIB = 6144
# A replica load reads weights the primary already fetched; this bounds a first compile on a slow host.
LOAD_TIMEOUT_S = 1800.0
CONNECT_TIMEOUT_S = 300.0
# Placements that leave the whole denoiser on the primary card: a copy per card loses no per-request split.
ONE_CARD_DENOISER = ("one_card", "companion_split")
_VERDICT_VERSION = 1
# Request arguments a replica serves: plain text-to-image. Conditioned, adapter, upscale and hires requests keep their
# place in the line but render on the primary, where their resources resolve.
_PRIMARY_ONLY_ARGS = (
    "init_image",
    "mask_image",
    "reference_images",
    "controlnet",
    "localized_edit",
    "upscale_model",
    "hires",
    "_hires_pass",
)
# Load arguments that change the build, and so the verdict.
_KEY_ARGS = (
    "repo_id",
    "gguf_filename",
    "base_repo",
    "family_override",
    "model_kind",
    "cpu_offload",
    "memory_mode",
    "speed_mode",
    "text_encoder_quant",
    "transformer_quant",
    "transformer_quant_fast_accum",
    "transformer_prequant_path",
    "attention_backend",
    "transformer_cache",
    "transformer_cache_threshold",
    "loras",
    "text_encoder_files",
    "vae_file",
    "int8_attention",
    "lora_fuse",
)
# begin_load arguments a replica load does not take: the card is the child's only device, the token and callback are
# the parent's, and the child resolves its own NVFP4 route from the same request.
_CHILD_DROPPED_ARGS = ("gpu_ids", "gpu_ordinal", "_load_token", "on_load_ready", "nvfp4_route")


def replica_mode() -> str:
    raw = (os.environ.get(REPLICAS_ENV) or "").strip().lower()
    if raw in _OFF:
        return MODE_OFF
    if raw in _ON:
        return MODE_ON
    if raw not in ("", MODE_AUTO):
        logger.warning("%s=%r is not auto, on or off; using auto", REPLICAS_ENV, raw)
    return MODE_AUTO


# ---------------------------------------------------------------------------------------------------------- verdict


@dataclasses.dataclass(frozen = True)
class Verdict:
    eligible: bool
    reason: str
    chosen: Optional[str] = None
    need_mib: Optional[int] = None
    limit_mib: Optional[int] = None

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def card_reserve_mib(total_mib: int) -> int:
    """The reserve a card keeps below its total: the one the sd.cpp replicas and splits use, or the VRAM Budget's."""
    from .sd_cpp_multigpu import CARD_RESERVE_MIB

    try:
        from .diffusion_memory import _user_budget_reserve_mib
        budget = int(_user_budget_reserve_mib(int(total_mib)) or 0)
    except Exception:  # noqa: BLE001 -- the flat reserve still holds
        budget = 0
    return max(int(CARD_RESERVE_MIB), budget)


def price_one_card(
    chosen: Optional[str],
    peaks_mib: Mapping[int, int],
    totals_mib: Mapping[int, int],
    reserve_of: Callable[[int], int] = card_reserve_mib,
) -> Verdict:
    """Pure: whether a one-card copy of a load fits every card. ``chosen`` is Automatic placement's decision for the
    measured load, ``peaks_mib`` the torch reserved peak of each card it used (their sum bounds one card holding it
    all, as the phases do not peak together), ``totals_mib`` the total of every card that would hold a copy."""
    if chosen not in ONE_CARD_DENOISER:
        why = (
            "Automatic placement splits the denoiser across cards per request"
            if chosen in ("cfg_replica", "layer_split", "tensor_parallel")
            else f"placement '{chosen}' does not hold the whole model on one card"
        )
        return Verdict(False, why, chosen)
    if not peaks_mib or not totals_mib:
        return Verdict(False, "no measured peak", chosen)
    need = int(sum(int(v) for v in peaks_mib.values())) + PROCESS_CONTEXT_MIB
    limit = min(int(t) - int(reserve_of(int(t))) for t in totals_mib.values())
    if need > limit:
        return Verdict(
            False,
            f"one card would need {need} MiB, {limit} MiB fits a card after the reserve",
            chosen,
            need,
            limit,
        )
    return Verdict(
        True,
        f"the whole model fits one card ({need} of {limit} MiB measured on '{chosen}')",
        chosen,
        need,
        limit,
    )


def _card_signature(ordinals: Sequence[int]) -> list[list[Any]]:
    import torch

    out = []
    for o in ordinals:
        props = torch.cuda.get_device_properties(int(o))
        out.append([str(props.name), int(props.total_memory) // (1 << 20)])
    return out


def load_key(load_kwargs: Mapping[str, Any], cards: Sequence[Sequence[Any]]) -> str:
    def plain(value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            return [plain(v) for v in value]
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        return repr(value)

    payload = {
        "v": _VERDICT_VERSION,
        "load": {k: plain(load_kwargs.get(k)) for k in _KEY_ARGS},
        "cards": sorted([str(n), int(t)] for n, t in cards),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys = True).encode()).hexdigest()[:32]


_STORE_LOCK = threading.Lock()


def _store_path() -> Path:
    from utils.paths.storage_roots import cache_root
    return cache_root() / "diffusion" / "image_card_replicas.json"


def read_verdict(key: str) -> Optional[Verdict]:
    try:
        with _STORE_LOCK:
            data = json.loads(_store_path().read_text())
        entry = data.get(key)
        if not isinstance(entry, dict):
            return None
        return Verdict(
            bool(entry.get("eligible")),
            str(entry.get("reason") or ""),
            entry.get("chosen"),
            entry.get("need_mib"),
            entry.get("limit_mib"),
        )
    except Exception:  # noqa: BLE001 -- unreadable reads as never measured
        return None


def write_verdict(key: str, verdict: Verdict) -> None:
    try:
        path = _store_path()
        with _STORE_LOCK:
            path.parent.mkdir(parents = True, exist_ok = True)
            try:
                data = json.loads(path.read_text())
                if not isinstance(data, dict):
                    data = {}
            except Exception:  # noqa: BLE001
                data = {}
            data[key] = {**verdict.as_dict(), "measured_at": time.time()}
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(data, indent = 1, sort_keys = True))
            os.replace(tmp, path)
    except Exception as exc:  # noqa: BLE001 -- a lost verdict only means another measured load
        logger.debug("%s: verdict not stored (%s)", LOG_NAME, exc)


# ------------------------------------------------------------------------------------------------------------- plan


@dataclasses.dataclass(frozen = True)
class ReplicaLoadPlan:
    primary: int
    cards: tuple[int, ...]
    mode: str
    reason: str
    key: Optional[str] = None
    need_mib: Optional[int] = None
    drop_split: bool = False


@dataclasses.dataclass
class LoadReplicas:
    """What begin_load decided for one load: a plan (the load runs on one card) or a pending measurement."""

    token: int
    child_kwargs: dict[str, Any]
    plan: Optional[ReplicaLoadPlan] = None
    measure_key: Optional[str] = None
    measured: Optional[Verdict] = None
    note: Optional[str] = None


def plan_for_load(
    load_kwargs: Mapping[str, Any],
    selection: Any,
    *,
    kept_loaded: bool,
    same_model: Callable[[Any], Sequence[int]],
    signature: Callable[[Sequence[int]], Sequence[Sequence[Any]]] = _card_signature,
    verdict_of: Callable[[str], Optional[Verdict]] = read_verdict,
) -> tuple[Optional[ReplicaLoadPlan], Optional[str], Optional[str]]:
    """(plan, key to measure under, note). A plan only for an Automatic multi-card selection whose other cards are the
    primary's card model, with no models kept loaded beside it; ``auto`` also needs a stored eligible verdict."""
    mode = replica_mode()
    if mode == MODE_OFF or selection is None or not getattr(selection, "secondaries", ()):
        return None, None, None
    if not getattr(selection, "automatic", False):
        return None, None, None
    if kept_loaded:
        return None, None, "one pipeline: Keep multiple models loaded shares the other cards"
    cards = tuple(int(o) for o in same_model(selection))
    if not cards:
        return None, None, "one pipeline: no other card of the primary's model"
    primary = int(selection.primary)
    try:
        key = load_key(load_kwargs, signature((primary, *cards)))
    except Exception as exc:  # noqa: BLE001 -- unreadable cards keep today's placement
        return None, None, f"one pipeline: cards unreadable ({type(exc).__name__})"
    lanes = ", ".join(f"cuda:{o}" for o in cards)
    if mode == MODE_ON:
        reason = f"one pipeline per card: cuda:{primary} + {lanes} ({REPLICAS_ENV}=on)"
        return ReplicaLoadPlan(primary, cards, mode, reason, key), None, reason
    verdict = verdict_of(key)
    if verdict is None:
        return None, key, "Automatic placement; measuring whether one card holds the whole model"
    if not verdict.eligible:
        return None, None, f"one pipeline: {verdict.reason}"
    reason = f"one pipeline per card: cuda:{primary} + {lanes}, each started once a request waits ({verdict.reason})"
    return (
        ReplicaLoadPlan(
            primary,
            cards,
            mode,
            reason,
            key,
            verdict.need_mib,
            drop_split = verdict.chosen == "companion_split",
        ),
        None,
        reason,
    )


def child_load_kwargs(begin_kwargs: Mapping[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in begin_kwargs.items() if k not in _CHILD_DROPPED_ARGS}
    # The primary already fetched every file; a replica never downloads.
    out["local_files_only"] = True
    return out


def measure_verdict(
    pipe: Any, chosen_of: Callable[[Any], Any], placed_of: Callable[[Any], Any]
) -> Optional[Verdict]:
    """The verdict of a measured Automatic load, after a render: placement decision plus each used card's peak."""
    import torch

    decision = chosen_of(pipe)
    if decision is None or decision.primary is None:
        return None
    chosen = str(decision.chosen)
    cards = [int(decision.primary)]
    info = placed_of(pipe) or {}
    secondary = info.get("secondary") if isinstance(info, dict) else None
    if chosen == "companion_split" and secondary:
        cards.append(int(str(secondary).split(":")[-1]))
    peaks = {o: int(torch.cuda.max_memory_reserved(o)) // (1 << 20) for o in cards}
    selection_cards = sorted(set(cards) | set(range(int(torch.cuda.device_count()))))
    totals = {
        o: int(torch.cuda.get_device_properties(o).total_memory) // (1 << 20)
        for o in selection_cards
    }
    return price_one_card(chosen, peaks, totals)


def reset_card_peaks() -> None:
    """Peaks are per process; without this a verdict would carry an earlier model's peak and decline for good."""
    import torch
    for o in range(int(torch.cuda.device_count())):
        torch.cuda.reset_peak_memory_stats(o)


def replica_serves(kwargs: Mapping[str, Any]) -> bool:
    """A plain text-to-image request: no source image, adapter, ControlNet, upscale or hires pass."""
    for name in _PRIMARY_ONLY_ARGS:
        if kwargs.get(name):
            return False
    upscale = kwargs.get("upscale")
    try:
        if upscale is not None and float(upscale) > 1:
            return False
    except (TypeError, ValueError):
        return False
    for entry in kwargs.get("loras") or ():
        weight = getattr(entry, "weight", None)
        if weight is None:
            try:
                _lid, weight = entry
            except (TypeError, ValueError):
                return False
        try:
            if float(weight) != 0:
                return False
        except (TypeError, ValueError):
            return False
    return True


def collapse_split_onto_primary(pipe: Any, ordinal: int) -> list[str]:
    """Move whatever Automatic placement put on ``cuda:<ordinal>`` (a companion split's encoders / VAE) back to the
    primary and drop the split's boundaries, so the card is free for a replica. Returns the moved component names
    (empty when nothing of ``pipe`` is on that card). Raises on a failed move."""
    import torch

    from . import diffusion_multigpu as mg

    try:
        info = mg._PLACEMENTS.get(pipe) if pipe is not None else None
    except TypeError:
        info = None
    if not info:
        return []
    secondary = str(info.get("secondary") or "")
    if not secondary or int(secondary.split(":")[-1]) != int(ordinal):
        return []
    primary = torch.device(str(info.get("primary")))
    moved = [str(n) for n in info.get("moved") or ()]
    components = getattr(pipe, "components", {}) or {}
    mg.undo_split(pipe)
    from .diffusion_fast_load import fast_upload

    for name in moved:
        module = components.get(name)
        if isinstance(module, torch.nn.Module):
            with fast_upload([module], primary, logger = logger):
                module.to(primary)
    torch.cuda.synchronize(primary)
    with torch.cuda.device(int(ordinal)):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return moved


# ---------------------------------------------------------------------------------------------------- child process


def backend_dir() -> Path:
    return Path(__file__).resolve().parent.parent.parent


class ReplicaFailure(RuntimeError):
    """The replica itself failed (process exit, out of memory, a crash in its render): retried on another server."""


class ReplicaProcess:
    """One child process (core.inference.diffusion_replica_worker) masked to one card, over an authenticated local
    connection. ``is_alive`` / ``stop`` are what the pool reads; ``call`` runs one request at a time."""

    def __init__(self, ordinal: int) -> None:
        self.ordinal = int(ordinal)
        self.process: Optional[subprocess.Popen] = None
        self.conn: Any = None
        self.info: dict[str, Any] = {}
        self._io_lock = threading.Lock()
        self._stopped = threading.Event()

    def is_alive(self) -> bool:
        process = self.process
        return process is not None and process.poll() is None and not self._stopped.is_set()

    def _env(self, address: tuple[str, int], key: bytes) -> dict[str, str]:
        try:
            from utils.hf_cache_settings import get_hf_cache_paths
            env = get_hf_cache_paths().child_env()
        except Exception:  # noqa: BLE001 -- the parent's environment
            env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = cuda_mask_entry(self.ordinal)
        env[REPLICAS_ENV] = MODE_OFF
        env[WORKER_ADDRESS_ENV] = f"{address[0]}:{address[1]}"
        env[WORKER_KEY_ENV] = key.hex()
        cwd = str(backend_dir())
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{cwd}{os.pathsep}{existing}" if existing else cwd
        return env

    def start(self, load_kwargs: Mapping[str, Any], closed: Callable[[], bool]) -> dict[str, Any]:
        from multiprocessing.connection import Listener

        key = secrets.token_bytes(32)
        listener = Listener(("127.0.0.1", 0), authkey = key)
        try:
            env = self._env(listener.address, key)
            try:
                from utils.process_lifetime import child_popen_kwargs, spawn_on_lifetime_thread
                popen_kwargs = child_popen_kwargs()
            except Exception:  # noqa: BLE001
                popen_kwargs, spawn_on_lifetime_thread = {}, None

            def _spawn() -> subprocess.Popen:
                return subprocess.Popen(
                    [sys.executable, "-m", "core.inference.diffusion_replica_worker"],
                    env = env,
                    cwd = str(backend_dir()),
                    stdin = subprocess.DEVNULL,
                    **popen_kwargs,
                )

            # PDEATHSIG fires when the forking thread exits, and the pool starts a replica on a short-lived thread:
            # fork from the process-lifetime spawner, or the replica dies as soon as it is ready.
            self.process = (
                spawn_on_lifetime_thread(_spawn) if spawn_on_lifetime_thread else _spawn()
            )
            try:
                from utils.process_lifetime import adopt_pid
                adopt_pid(self.process.pid)
            except Exception:  # noqa: BLE001 -- PDEATHSIG still ends it with Studio
                pass
            accepted: dict[str, Any] = {}

            def _accept() -> None:
                try:
                    accepted["conn"] = listener.accept()
                except Exception as exc:  # noqa: BLE001
                    accepted["error"] = exc

            waiter = threading.Thread(
                target = _accept, name = f"image-replica-accept-{self.ordinal}", daemon = True
            )
            waiter.start()
            deadline = time.monotonic() + CONNECT_TIMEOUT_S
            while waiter.is_alive():
                waiter.join(0.2)
                if not waiter.is_alive():
                    break
                if closed() or self.process.poll() is not None or time.monotonic() > deadline:
                    raise ReplicaFailure(
                        "the replica process exited before it connected"
                        if self.process.poll() is not None
                        else "the replica process did not connect"
                    )
            if "conn" not in accepted:
                raise ReplicaFailure(f"the replica connection failed: {accepted.get('error')}")
            self.conn = accepted["conn"]
        finally:
            listener.close()
        self.conn.send(("load", dict(load_kwargs)))
        reply = self._wait_reply(None, LOAD_TIMEOUT_S, closed)
        if reply[0] != "loaded":
            raise ReplicaFailure(
                f"the replica load failed: {reply[1] if len(reply) > 1 else reply[0]}"
            )
        self.info = dict(reply[1] or {})
        return self.info

    def _wait_reply(
        self,
        cancel: Optional[threading.Event],
        timeout_s: Optional[float],
        closed: Callable[[], bool],
    ) -> tuple:
        deadline = None if timeout_s is None else time.monotonic() + float(timeout_s)
        sent_cancel = False
        while True:
            if self._stopped.is_set() or closed():
                raise ReplicaFailure("the replica was stopped")
            try:
                ready = self.conn.poll(0.1)
            except (EOFError, OSError) as exc:
                raise ReplicaFailure(f"the replica connection broke: {exc}") from exc
            if ready:
                try:
                    return self.conn.recv()
                except (EOFError, OSError) as exc:
                    raise ReplicaFailure(f"the replica connection broke: {exc}") from exc
            if self.process is not None and self.process.poll() is not None:
                raise ReplicaFailure(f"the replica process exited (code {self.process.returncode})")
            if cancel is not None and cancel.is_set() and not sent_cancel:
                sent_cancel = True
                with self._io_lock:
                    self.conn.send(("cancel",))
            if deadline is not None and time.monotonic() > deadline:
                raise ReplicaFailure("the replica did not answer in time")

    def call(
        self, kwargs: Mapping[str, Any], cancel: threading.Event, closed: Callable[[], bool]
    ) -> Any:
        from utils.account_context import current_account

        # The child renders as the requesting account (embeddings, LoRA visibility), not its default owner.
        account = dataclasses.asdict(current_account())
        with self._io_lock:
            self.conn.send(("generate", dict(kwargs), account))
        reply = self._wait_reply(cancel, None, closed)
        kind = reply[0]
        if kind == "ok":
            return reply[1]
        name, message = (reply[1], reply[2]) if len(reply) >= 3 else ("RuntimeError", str(reply))
        from .diffusion_families import DIFFUSION_CANCELLED_MSG

        if name == "ValueError":
            raise ValueError(message)
        if DIFFUSION_CANCELLED_MSG in str(message) or name == "cancelled":
            raise RuntimeError(DIFFUSION_CANCELLED_MSG)
        raise ReplicaFailure(f"{name}: {message}")

    def stop(self) -> None:
        self._stopped.set()
        conn = self.conn
        if conn is not None:
            try:
                with self._io_lock:
                    conn.send(("stop",))
            except Exception:  # noqa: BLE001
                pass
        process = self.process
        if process is not None and process.poll() is None:
            try:
                process.wait(timeout = 10)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout = 10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout = 10)
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass


class ReplicaLaneBackend:
    """The pool's view of one replica: ``_generate_impl`` sends the request to the child and waits for its images."""

    def __init__(self, server: ReplicaProcess, closed: Callable[[], bool]) -> None:
        self.server = server
        self._closed = closed
        self._generate_lock = threading.Lock()
        self._active_generate_cancel: Optional[threading.Event] = None
        self.renders = 0

    def _generate_impl(self, **kwargs: Any) -> Any:
        from core.inference.generation_ticket import bind_generation_cancel
        with self._generate_lock:
            cancel = threading.Event()
            bind_generation_cancel(cancel)
            self._active_generate_cancel = cancel
            try:
                # Previews stream from the primary's process only.
                call = {**kwargs, "live_preview": False}
                result = self.server.call(call, cancel, self._closed)
                self.renders += 1
                if isinstance(result, dict):
                    result["image_card"] = f"cuda:{self.server.ordinal}"
                return result
            finally:
                self._active_generate_cancel = None


class _PrimaryOwner:
    """The ReplicaPool owner protocol over a diffusers backend: the primary renders in this process."""

    def __init__(
        self,
        primary: Callable[..., Any],
        load_kwargs: Mapping[str, Any],
        free_card: Optional[Callable[[int], list[str]]] = None,
    ) -> None:
        self._primary = primary
        self._load_kwargs = dict(load_kwargs)
        self._free_card = free_card
        # Retired servers still stopping: teardown waits for them too, so their card is free before the next load.
        self._stopping_lock = threading.Lock()
        self._stopping: list[Any] = []

    def _generate_impl(self, **kwargs: Any) -> Any:
        return self._primary(**kwargs)

    def _start_replica(self, pool: "ImageReplicaPool", lane: Any, mmap: bool) -> ReplicaLaneBackend:
        server = ReplicaProcess(lane.ordinal)
        if not pool.publish_server(lane, server):
            raise RuntimeError("the load was unloaded before the replica started")
        if self._free_card is not None:
            # Between two primary renders: the line is held while Automatic's parts leave this card.
            with pool.hold_primary():
                moved = self._free_card(lane.ordinal)
            if moved:
                pool.note_collapsed(lane.ordinal, moved)
                logger.info(
                    "%s: %s moved from cuda:%s to the primary for the replica",
                    LOG_NAME,
                    ", ".join(moved),
                    lane.ordinal,
                )
        need = pool.plan.need_mib
        if need is not None:
            from .sd_cpp_multigpu import card_limit_mib
            limit = card_limit_mib(lane.ordinal)
            if limit is None or int(need) > int(limit):
                raise RuntimeError(
                    f"cuda:{lane.ordinal}: {limit} MiB free after the reserve, the copy needs {need} MiB"
                )
        logger.info("%s: starting a one-card copy on cuda:%s", LOG_NAME, lane.ordinal)
        started = time.monotonic()
        info = server.start(self._load_kwargs, lambda: pool.closed)
        pool.note_started(lane.ordinal, time.monotonic() - started, info)
        return ReplicaLaneBackend(server, lambda: pool.closed)

    def _stop_server(self, server: Any) -> None:
        server.stop()

    def _reserve_replica_stop(self) -> None:
        return None

    def _stop_reserved(self, server: Any) -> None:
        with self._stopping_lock:
            self._stopping.append(server)
        try:
            server.stop()
        finally:
            with self._stopping_lock:
                self._stopping.remove(server)

    def stopping(self) -> list[Any]:
        with self._stopping_lock:
            return list(self._stopping)


class ImageReplicaPool(ReplicaPool):
    """The sd.cpp FIFO line in front of every card (an idle primary takes a request at once, a waiting request starts
    the replicas, the head of the line takes the first free card) over one-card diffusers processes."""

    LOG_NAME = LOG_NAME

    def __init__(
        self,
        primary: Callable[..., Any],
        state: Any,
        plan: ReplicaLoadPlan,
        load_kwargs: Mapping[str, Any],
        token: int,
        free_card: Optional[Callable[[int], list[str]]] = None,
    ) -> None:
        super().__init__(_PrimaryOwner(primary, load_kwargs, free_card), state, plan, token)
        self.started: dict[int, dict[str, Any]] = {}
        self.collapsed: dict[int, list[str]] = {}

    def note_collapsed(self, ordinal: int, names: Sequence[str]) -> None:
        with self._cond:
            self.collapsed[int(ordinal)] = list(names)

    def hold_primary(self) -> Any:
        """Context: wait for the running primary render to end and keep the primary from the line meanwhile (a
        ticket at the head of the line, so waiting requests stay behind it in order)."""
        import contextlib

        @contextlib.contextmanager
        def _hold():
            ticket = object()
            with self._cond:
                self._line.appendleft(ticket)
                try:
                    while self._primary_busy or self._line[0] is not ticket:
                        if self.closed:
                            raise RuntimeError("the load was unloaded before the replica started")
                        self._cond.wait(timeout = 0.1)
                    self._primary_busy = True
                finally:
                    try:
                        self._line.remove(ticket)
                    except ValueError:
                        pass
            try:
                yield
            finally:
                with self._cond:
                    self._primary_busy = False
                    self._cond.notify_all()

        return _hold()

    def note_started(self, ordinal: int, seconds: float, info: Mapping[str, Any]) -> None:
        with self._cond:
            self.started[int(ordinal)] = {"load_s": round(float(seconds), 1), **dict(info or {})}

    def run_request(self, kwargs: dict[str, Any]) -> Any:
        return self.run(kwargs, primary_only = not replica_serves(kwargs))

    def _is_replica_failure(self, exc: BaseException, server: Any) -> bool:
        if isinstance(exc, ReplicaFailure):
            return True
        return server is not None and not server.is_alive()

    def _price_lane(self, lane: Any, host_room: Optional[int]) -> ReplicaPrice:
        from .sd_cpp_multigpu import card_limit_mib

        card = f"cuda:{lane.ordinal}"
        need = self.plan.need_mib
        # The card may still hold Automatic's companions; its memory is checked once they left (_start_replica).
        if need is not None and card_limit_mib(lane.ordinal) is None:
            return ReplicaPrice(lane.ordinal, False, reason = f"free memory of {card} is unknown")
        if host_room is not None and host_room < REPLICA_HOST_MIB:
            return ReplicaPrice(
                lane.ordinal,
                False,
                reason = f"host RAM: {host_room} MiB free, a replica load needs {REPLICA_HOST_MIB} MiB",
            )
        return ReplicaPrice(
            lane.ordinal,
            True,
            host_mib = REPLICA_HOST_MIB,
            reason = f"{card}: one-card copy" + (f" ({need} MiB measured)" if need else ""),
        )

    def describe(self) -> dict[str, Any]:
        out = super().describe()
        with self._cond:
            out["started"] = {f"cuda:{o}": dict(v) for o, v in self.started.items()}
            out["moved_to_primary"] = {f"cuda:{o}": list(v) for o, v in self.collapsed.items()}
            out["renders"] = {
                f"cuda:{lane.ordinal}": int(getattr(lane.backend, "renders", 0) or 0)
                for lane in self.lanes
            }
        return out


def stop_pool(pool: Optional[ImageReplicaPool]) -> None:
    """Close ``pool`` and stop its processes (they free their cards before this returns)."""
    if pool is None:
        return
    servers = pool.close()
    owner = getattr(pool, "_owner", None)
    for server in owner.stopping() if hasattr(owner, "stopping") else ():
        if server not in servers:
            servers.append(server)
    for server in servers:
        try:
            server.stop()
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s: a replica did not stop cleanly: %s", LOG_NAME, exc)


__all__ = [
    "REPLICAS_ENV",
    "ImageReplicaPool",
    "LoadReplicas",
    "ReplicaLoadPlan",
    "Verdict",
    "child_load_kwargs",
    "host_room_mib",
    "load_key",
    "measure_verdict",
    "plan_for_load",
    "price_one_card",
    "read_verdict",
    "replica_mode",
    "replica_serves",
    "reset_card_peaks",
    "stop_pool",
    "write_verdict",
]
