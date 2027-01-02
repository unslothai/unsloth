# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One-card model copies serve requests waiting on a busy primary; UNSLOTH_STUDIO_IMAGE_REPLICAS=off disables."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from loggers import get_logger
from utils.hf_cache_settings import current_media_hub_cache, media_hub_cache

from .sd_cpp_replicas import ReplicaPool, ReplicaPrice, cuda_mask_entry, host_room_mib

logger = get_logger(__name__)

REPLICAS_ENV = "UNSLOTH_STUDIO_IMAGE_REPLICAS"
WORKER_ADDRESS_ENV = "UNSLOTH_IMAGE_REPLICA_ADDRESS"
WORKER_KEY_ENV = "UNSLOTH_IMAGE_REPLICA_KEY"
LOG_NAME = "diffusion.replicas"
STOP_WAIT_S = 60.0

MODE_OFF = "off"
MODE_AUTO = "auto"
MODE_ON = "on"
_OFF = ("0", "off", "false", "no", "disable", "disabled", "none")
_ON = ("1", "on", "true", "yes", "force")

# CUDA context, cuBLAS workspace and allocator slack of a second process, above the torch peaks.
PROCESS_CONTEXT_MIB = 768
REPLICA_HOST_MIB = 6144
LOAD_TIMEOUT_S = 1800.0
CONNECT_TIMEOUT_S = 300.0
ONE_CARD_DENOISER = ("one_card", "companion_split")
_VERDICT_VERSION = 1
# Requests with these arguments render on the primary, but keep their place in the line.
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
    """The summed peaks of the used cards must fit the smallest card after its reserve."""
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
            data = json.loads(_store_path().read_text(encoding = "utf-8"))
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
                data = json.loads(path.read_text(encoding = "utf-8"))
                if not isinstance(data, dict):
                    data = {}
            except Exception:  # noqa: BLE001
                data = {}
            data[key] = {**verdict.as_dict(), "measured_at": time.time()}
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(data, indent = 1, sort_keys = True), encoding = "utf-8")
            os.replace(tmp, path)
    except Exception as exc:  # noqa: BLE001 -- a lost verdict only means another measured load
        logger.debug("%s: verdict not stored (%s)", LOG_NAME, exc)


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
    token: int
    child_kwargs: dict[str, Any]
    plan: Optional[ReplicaLoadPlan] = None
    measure_key: Optional[str] = None
    measured: Optional[Verdict] = None
    note: Optional[str] = None
    # The primary and its same-model cards: the only cards the verdict's key covers.
    measure_cards: tuple[int, ...] = ()
    load_account: Optional[dict[str, Any]] = None
    # A copy starts at a render, after the load that chose the folder.
    hub_cache: Optional[Path] = dataclasses.field(default_factory = current_media_hub_cache)


def plan_for_load(
    load_kwargs: Mapping[str, Any],
    selection: Any,
    *,
    kept_loaded: bool,
    same_model: Callable[[Any], Sequence[int]],
    signature: Callable[[Sequence[int]], Sequence[Sequence[Any]]] = _card_signature,
    verdict_of: Callable[[str], Optional[Verdict]] = read_verdict,
) -> tuple[Optional[ReplicaLoadPlan], Optional[str], Optional[str]]:
    mode = replica_mode()
    if mode == MODE_OFF or selection is None or not getattr(selection, "secondaries", ()):
        return None, None, None
    if not getattr(selection, "automatic", False):
        return None, None, None
    if _rocm() and os.environ.get("GPU_DEVICE_ORDINAL", "").strip():
        # It renumbers HIP devices after the masks, so no one mask entry names a card for the child.
        return None, None, "one pipeline: GPU_DEVICE_ORDINAL renumbers the ROCm cards"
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
    pipe: Any,
    chosen_of: Callable[[Any], Any],
    placed_of: Callable[[Any], Any],
    eligible: Sequence[int] = (),
) -> Optional[Verdict]:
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
    others = eligible or range(int(torch.cuda.device_count()))
    selection_cards = sorted(set(cards) | {int(o) for o in others})
    totals = {
        o: int(torch.cuda.get_device_properties(o).total_memory) // (1 << 20)
        for o in selection_cards
    }
    return price_one_card(chosen, peaks, totals)


def reset_card_peaks() -> None:
    """Peaks are per process: without this, an earlier model's peak would decline this verdict for good."""
    import torch
    for o in range(int(torch.cuda.device_count())):
        torch.cuda.reset_peak_memory_stats(o)


def _active_lora_signature(loras: Any) -> Optional[tuple[tuple[str, float], ...]]:
    out: list[tuple[str, float]] = []
    seen: set[str] = set()
    for entry in loras or ():
        if isinstance(entry, Mapping):
            lora_id = entry.get("id")
            weight = entry.get("weight")
        else:
            weight = getattr(entry, "weight", None)
            if weight is not None:
                lora_id = getattr(entry, "id", None)
            else:
                try:
                    lora_id, weight = entry
                except (TypeError, ValueError):
                    return None
        try:
            w = float(weight)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(w):
            return None
        if w == 0.0:
            continue
        lid = str(lora_id or "")
        if not lid or lid in seen:
            return None
        seen.add(lid)
        out.append((lid, w))
    return tuple(out)


def replica_serves(kwargs: Mapping[str, Any], load_loras: Sequence[Any] = ()) -> bool:
    for name in _PRIMARY_ONLY_ARGS:
        if kwargs.get(name):
            return False
    upscale = kwargs.get("upscale")
    try:
        if upscale is not None and float(upscale) > 1:
            return False
    except (TypeError, ValueError):
        return False
    req_sig = _active_lora_signature(kwargs.get("loras"))
    if req_sig is None:
        return False
    expected_sig = _active_lora_signature(load_loras)
    if expected_sig is None:
        return False
    return req_sig == expected_sig


def collapse_split_onto_primary(pipe: Any, ordinal: int) -> list[str]:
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
    from .diffusion_fast_load import fast_upload

    # Weights move before the boundaries come off: a failed move puts them back and the split keeps working.
    touched = []
    try:
        for name in moved:
            module = components.get(name)
            if isinstance(module, torch.nn.Module):
                touched.append(module)
                with fast_upload([module], primary, logger = logger):
                    module.to(primary)
        torch.cuda.synchronize(primary)
    except BaseException:
        home = torch.device(secondary)
        for module in touched:
            try:
                module.to(home)
            except Exception as exc:  # noqa: BLE001 -- the original error is the one raised
                logger.warning(
                    "%s: %s not moved back to %s: %s", LOG_NAME, type(module).__name__, home, exc
                )
        torch.cuda.empty_cache()
        raise
    mg.undo_split(pipe)
    with torch.cuda.device(int(ordinal)):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return moved


def restore_split_onto_secondary(
    pipe: Any, primary: Any, ordinal: int, moved: Sequence[str]
) -> bool:
    """Undo collapse_split_onto_primary once no replica uses the card; a failure returns parts to primary, raises."""
    import torch

    from . import diffusion_multigpu as mg

    names = [str(n) for n in moved or ()]
    if pipe is None or not names or mg.is_split(pipe):
        return False
    components = getattr(pipe, "components", {}) or {}
    home = torch.device(f"cuda:{int(ordinal)}")
    primary_dev = torch.device(str(primary))
    from .diffusion_fast_load import fast_upload

    touched = []
    try:
        for name in names:
            module = components.get(name)
            if isinstance(module, torch.nn.Module):
                touched.append(module)
                with fast_upload([module], home, logger = logger):
                    module.to(home)
        torch.cuda.synchronize(home)
    except BaseException:
        for module in touched:
            try:
                module.to(primary_dev)
            except Exception as exc:  # noqa: BLE001 -- the original error is the one raised
                logger.warning(
                    "%s: %s not moved back to %s: %s",
                    LOG_NAME,
                    type(module).__name__,
                    primary_dev,
                    exc,
                )
        torch.cuda.empty_cache()
        raise
    # The parts already sit where the split wants them: this only puts the boundaries and the record back.
    mg.place_split(
        pipe, primary = primary_dev, secondary_ordinal = int(ordinal), names = names, logger = logger
    )
    return True


def backend_dir() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def _rocm() -> bool:
    try:
        from .diffusion_multigpu import _rocm_torch
        return bool(_rocm_torch())
    except Exception:  # noqa: BLE001
        return False


def card_mask_env(ordinal: int) -> dict[str, str]:
    """On ROCm both masks are set: HIP reads HIP_VISIBLE_DEVICES ahead of CUDA_VISIBLE_DEVICES."""
    if not _rocm():
        return {"CUDA_VISIBLE_DEVICES": cuda_mask_entry(ordinal)}
    hip = os.environ.get("HIP_VISIBLE_DEVICES")
    # An empty HIP mask does not shadow CUDA's; clr keeps the first of a repeated entry.
    layer = hip if (hip or "").strip() else os.environ.get("CUDA_VISIBLE_DEVICES")
    entries = list(dict.fromkeys(e.strip() for e in (layer or "").split(",") if e.strip()))
    o = int(ordinal)
    entry = entries[o] if 0 <= o < len(entries) else str(o)
    return {"HIP_VISIBLE_DEVICES": entry, "CUDA_VISIBLE_DEVICES": entry}


def replica_card_limit_mib(ordinal: int) -> Optional[int]:
    """Free MiB after the card reserve, read without a context on the card; None when unreadable."""
    from .sd_cpp_multigpu import CARD_RESERVE_MIB, card_limit_mib

    limit = card_limit_mib(int(ordinal))
    if limit is not None or not _rocm():
        return limit
    try:
        import torch

        from utils.hardware.hardware import rocm_linux_kernel_free_mib

        from .diffusion_memory import _user_budget_reserve_mib

        total = int(torch.cuda.get_device_properties(int(ordinal)).total_memory)
        free = rocm_linux_kernel_free_mib(int(ordinal), total_bytes = total)
        if free is None:
            return None
        reserve = max(CARD_RESERVE_MIB, int(_user_budget_reserve_mib(total >> 20) or 0))
        return max(0, int(free) - reserve)
    except Exception:  # noqa: BLE001 -- unreadable: one pipeline
        return None


class ReplicaFailure(RuntimeError):
    """The replica itself failed, not the request: retried on another server."""


REQUEST_ERRORS_ENV = "UNSLOTH_IMAGE_REPLICA_REQUEST_ERRORS"


def request_errors_enabled() -> bool:
    return (os.environ.get(REQUEST_ERRORS_ENV) or "").strip().lower() not in _OFF


def _typed_request_error(name: str):
    # The route tags these types with a refusal header. No importlib: lint_risky_loaders.py flags dynamic imports.
    if name == "ImageActivationShortfallError":
        from .diffusion_memory import ImageActivationShortfallError
        return ImageActivationShortfallError
    if name == "LoraReloadRequiredError":
        from .diffusion_lora import LoraReloadRequiredError
        return LoraReloadRequiredError
    return None


def _request_error(name: str, message: str) -> ValueError:
    try:
        cls = _typed_request_error(name)
    except Exception:  # noqa: BLE001
        cls = None
    return cls(message) if cls is not None else ValueError(message)


class ReplicaProcess:
    def __init__(self, ordinal: int) -> None:
        self.ordinal = int(ordinal)
        self.process: Optional[subprocess.Popen] = None
        self.conn: Any = None
        self.info: dict[str, Any] = {}
        self._io_lock = threading.Lock()
        # Spawn and stop take it, so a stop either prevents the spawn or sees the process.
        self._spawn_lock = threading.Lock()
        self._stopped = threading.Event()

    def is_alive(self) -> bool:
        process = self.process
        return process is not None and process.poll() is None and not self._stopped.is_set()

    def _env(self, address: tuple[str, int], key: bytes) -> dict[str, str]:
        try:
            from utils.hf_cache_settings import models_folder_paths
            env = models_folder_paths().child_env()
        except Exception:  # noqa: BLE001 -- the parent's environment
            env = dict(os.environ)
        env.update(card_mask_env(self.ordinal))
        env[REPLICAS_ENV] = MODE_OFF
        env[WORKER_ADDRESS_ENV] = f"{address[0]}:{address[1]}"
        env[WORKER_KEY_ENV] = key.hex()
        cwd = str(backend_dir())
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{cwd}{os.pathsep}{existing}" if existing else cwd
        return env

    def start(
        self,
        load_kwargs: Mapping[str, Any],
        closed: Callable[[], bool],
        account: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        try:
            return self._start(load_kwargs, closed, account = account)
        except BaseException:
            # Cancelled mid-start: the lane is already cleared, so nobody else stops this child.
            if self._stopped.is_set() or closed():
                self.stop()
            raise

    def _start(
        self,
        load_kwargs: Mapping[str, Any],
        closed: Callable[[], bool],
        account: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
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
            try:
                from utils.process_lifetime import adopt_pid, forget_pid, is_process_shutting_down
            except Exception:  # noqa: BLE001
                adopt_pid, forget_pid, is_process_shutting_down = None, None, lambda: False

            def _spawn() -> subprocess.Popen:
                return subprocess.Popen(
                    [sys.executable, "-m", "core.inference.diffusion_replica_worker"],
                    env = env,
                    cwd = str(backend_dir()),
                    stdin = subprocess.DEVNULL,
                    **popen_kwargs,
                )

            # PDEATHSIG fires when the forking thread exits: fork from the lifetime spawner, not the pool's thread.
            with self._spawn_lock:
                if self._stopped.is_set():
                    raise ReplicaFailure("the replica was stopped")
                # The shutdown sweep reaps adopted children only; a replica started after it began is never reaped.
                if is_process_shutting_down():
                    raise ReplicaFailure("Unsloth is shutting down; not starting an image replica")
                self.process = (
                    spawn_on_lifetime_thread(_spawn) if spawn_on_lifetime_thread else _spawn()
                )
            try:
                if adopt_pid is not None:
                    adopt_pid(self.process.pid)
            except Exception:  # noqa: BLE001 -- PDEATHSIG still ends it with Studio
                pass
            # Recheck after adopting: covers a shutdown that began between the gate and adopt_pid.
            if is_process_shutting_down():
                try:
                    self.process.kill()
                    self.process.wait(timeout = 5)
                    if forget_pid is not None and self.process.poll() is not None:
                        forget_pid(self.process.pid)
                except Exception:  # noqa: BLE001 -- the reap is best-effort; PDEATHSIG backs it up
                    pass
                raise ReplicaFailure("Unsloth began shutting down while an image replica started")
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
        self.conn.send(
            (
                "load",
                dict(load_kwargs),
                dict(account) if account is not None else None,
                current_media_hub_cache(),
            )
        )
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

        from .diffusion_lora import _CACHE_ONLY

        account = dataclasses.asdict(current_account())
        with self._io_lock:
            self.conn.send(("generate", dict(kwargs), account, _CACHE_ONLY.get()))
        reply = self._wait_reply(cancel, None, closed)
        kind = reply[0]
        if kind == "ok":
            return reply[1]
        name, message = (reply[1], reply[2]) if len(reply) >= 3 else ("RuntimeError", str(reply))
        kinds = tuple(reply[3]) if len(reply) >= 4 and isinstance(reply[3], (list, tuple)) else ()
        from .diffusion_families import DIFFUSION_CANCELLED_MSG

        if name == "ValueError":
            raise ValueError(message)
        if "ValueError" in kinds and request_errors_enabled():
            # Refusals are not broken replicas: retiring the copy would serialise later requests on the primary.
            raise _request_error(name, message)
        if DIFFUSION_CANCELLED_MSG in str(message) or name == "cancelled":
            raise RuntimeError(DIFFUSION_CANCELLED_MSG)
        raise ReplicaFailure(f"{name}: {message}")

    def stop(self) -> None:
        with self._spawn_lock:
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
    def __init__(
        self,
        server: ReplicaProcess,
        closed: Callable[[], bool],
        check: Optional[Callable[[Mapping[str, Any]], None]] = None,
        track_cancel: Optional[Callable[[threading.Event], Callable[[], None]]] = None,
    ) -> None:
        self.server = server
        self._closed = closed
        # check refuses mismatched requests; track_cancel registers the render with Stop, returns the unregister.
        self._check = check
        self._track_cancel = track_cancel
        self._generate_lock = threading.Lock()
        self._active_generate_cancel: Optional[threading.Event] = None
        self.renders = 0

    def _generate_impl(self, **kwargs: Any) -> Any:
        from core.inference.generation_ticket import bind_generation_cancel
        if self._check is not None:
            self._check(kwargs)
            # The child may still hold the LoRAs from before a change on the primary: its render puts these on.
            kwargs.pop("expected_load_loras", None)
        with self._generate_lock:
            cancel = threading.Event()
            bind_generation_cancel(cancel)
            self._active_generate_cancel = cancel
            untrack = self._track_cancel(cancel) if self._track_cancel is not None else None
            try:
                call = {**kwargs, "live_preview": False}
                result = self.server.call(call, cancel, self._closed)
                self.renders += 1
                if isinstance(result, dict):
                    result["image_card"] = f"cuda:{self.server.ordinal}"
                return result
            finally:
                self._active_generate_cancel = None
                if untrack is not None:
                    untrack()


class _PrimaryOwner:
    def __init__(
        self,
        primary: Callable[..., Any],
        load_kwargs: Mapping[str, Any],
        free_card: Optional[Callable[[int], list[str]]] = None,
        track_cancel: Optional[Callable[[threading.Event], Callable[[], None]]] = None,
        restore_card: Optional[Callable[[int, list[str]], Any]] = None,
        load_account: Optional[Mapping[str, Any]] = None,
        hub_cache: Optional[Path] = None,
    ) -> None:
        self._primary = primary
        self._hub_cache = hub_cache
        self._load_kwargs = dict(load_kwargs)
        self._free_card = free_card
        self._track_cancel = track_cancel
        self._restore_card = restore_card
        self._load_account = dict(load_account) if load_account is not None else None
        # Reserved before a retired server leaves its lane, so teardown waits for its card to be free.
        self._stopping_cond = threading.Condition()
        self._stopping: list[Any] = []
        self._pending_stops = 0

    def _generate_impl(self, **kwargs: Any) -> Any:
        return self._primary(**kwargs)

    def _start_replica(self, pool: "ImageReplicaPool", lane: Any, mmap: bool) -> ReplicaLaneBackend:
        server = ReplicaProcess(lane.ordinal)
        if not pool.publish_server(lane, server):
            raise RuntimeError("the load was unloaded before the replica started")
        moved: list[str] = []
        if self._free_card is not None:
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
        short = 0
        try:
            need = pool.plan.need_mib
            if need is not None:
                limit = replica_card_limit_mib(lane.ordinal)
                if limit is None or int(need) > int(limit):
                    short = int(need) - int(limit or 0)
                    raise RuntimeError(
                        f"cuda:{lane.ordinal}: {limit} MiB free after the reserve, the copy needs {need} MiB"
                    )
            logger.info("%s: starting a one-card copy on cuda:%s", LOG_NAME, lane.ordinal)
            started = time.monotonic()
            load_kwargs = pool.current_load_kwargs(self._load_kwargs)
            with media_hub_cache(self._hub_cache):
                info = (
                    server.start(load_kwargs, lambda: pool.closed, account = self._load_account)
                    if self._load_account is not None
                    else server.start(load_kwargs, lambda: pool.closed)
                )
        except BaseException:
            if moved:
                self._restore_after_failed_start(pool, lane, server, moved)
            if short:
                pool.short[lane.ordinal] = (short, replica_card_limit_mib(lane.ordinal) or 0)
            raise
        pool.note_started(lane.ordinal, time.monotonic() - started, info)
        return ReplicaLaneBackend(
            server, lambda: pool.closed, pool.check_dispatch, self._track_cancel
        )

    def _restore_after_failed_start(
        self, pool: "ImageReplicaPool", lane: Any, server: Any, moved: list[str]
    ) -> None:
        if self._restore_card is None or pool.closed:
            return
        try:
            # The child may still hold the card; it must be gone before the parts go back.
            server.stop()
            with pool.hold_primary():
                self._restore_card(lane.ordinal, list(moved))
            pool.note_collapsed(lane.ordinal, ())
            logger.info(
                "%s: %s moved back to cuda:%s (the replica did not start)",
                LOG_NAME,
                ", ".join(moved),
                lane.ordinal,
            )
        except Exception as exc:  # noqa: BLE001 -- the collapsed placement keeps serving
            logger.warning(
                "%s: %s stay on the primary, cuda:%s not restored: %s",
                LOG_NAME,
                ", ".join(moved),
                lane.ordinal,
                exc,
            )

    def _stop_server(self, server: Any) -> None:
        server.stop()

    def _reserve_replica_stop(self) -> None:
        with self._stopping_cond:
            self._pending_stops += 1

    def _stop_reserved(self, server: Any) -> None:
        with self._stopping_cond:
            self._stopping.append(server)
        try:
            server.stop()
        finally:
            with self._stopping_cond:
                self._stopping.remove(server)
                self._pending_stops = max(0, self._pending_stops - 1)
                self._stopping_cond.notify_all()

    def stopping(self) -> list[Any]:
        with self._stopping_cond:
            return list(self._stopping)

    def wait_stops(self, timeout: float) -> bool:
        with self._stopping_cond:
            return self._stopping_cond.wait_for(lambda: self._pending_stops == 0, timeout)


class ImageReplicaPool(ReplicaPool):
    LOG_NAME = LOG_NAME

    def __init__(
        self,
        primary: Callable[..., Any],
        state: Any,
        plan: ReplicaLoadPlan,
        load_kwargs: Mapping[str, Any],
        token: int,
        free_card: Optional[Callable[[int], list[str]]] = None,
        track_cancel: Optional[Callable[[threading.Event], Callable[[], None]]] = None,
        restore_card: Optional[Callable[[int, list[str]], Any]] = None,
        load_account: Optional[Mapping[str, Any]] = None,
        hub_cache: Optional[Path] = None,
    ) -> None:
        super().__init__(
            _PrimaryOwner(
                primary,
                load_kwargs,
                free_card,
                track_cancel,
                restore_card,
                load_account = load_account,
                hub_cache = hub_cache,
            ),
            state,
            plan,
            token,
        )
        self.started: dict[int, dict[str, Any]] = {}
        self.collapsed: dict[int, list[str]] = {}
        # card -> (MiB the copy missed, MiB free after the reserve with the model's own parts back)
        self.short: dict[int, tuple[int, int]] = {}

    def _pinned_load_lora_signature(self) -> tuple[tuple[str, float], ...]:
        from core.inference.diffusion import _load_lora_specs
        from core.inference.diffusion_families import load_lora_signature
        return load_lora_signature(
            _load_lora_specs(getattr(getattr(self, "state", None), "pipe", None))
        )

    def _default_lora_signature(self) -> tuple[tuple[str, float], ...]:
        from core.inference.diffusion import _default_lora_specs
        from core.inference.diffusion_families import load_lora_signature
        return load_lora_signature(_default_lora_specs(getattr(self.state, "pipe", None)))

    def _served_lora_signature(self) -> tuple[tuple[str, float], ...]:
        # Speed=Auto compiles a dense load adapter-free, so only adapter-free requests may use a replica.
        state = getattr(self, "state", None)
        pipe = getattr(state, "pipe", None)
        if (
            pipe is not None
            and not getattr(pipe, "_unsloth_loras_baked", False)
            and not getattr(pipe, "_unsloth_quant_file_loras_baked", False)
            and "compiled" in (getattr(state, "speed_optims", ()) or ())
        ):
            return ()
        return self._pinned_load_lora_signature()

    def current_load_kwargs(self, load_kwargs: Mapping[str, Any]) -> dict[str, Any]:
        """A copy started after a LoRA change loads the new set where the change equals a load with it (LoRAs merged into
        the weights). LoRAs beside the weights keep the shapes of the first set, so there the copy starts with that one."""
        from .diffusion_lora_quant_merge import merged

        out = dict(load_kwargs)
        now = self._pinned_load_lora_signature()
        if merged(getattr(self.state, "pipe", None)) and now != _active_lora_signature(
            out.get("loras")
        ):
            out["loras"] = list(now)
        return out

    def check_dispatch(self, kwargs: Mapping[str, Any]) -> None:
        """The child sees neither the checkpoint pin nor a parent reload, so both are checked here."""
        from .diffusion_families import (
            DiffusionModelReplacedError,
            load_identity,
            require_pinned_checkpoint,
        )

        state = self.state
        loaded_id = load_identity(state.repo_id, state.base_repo, state.family.name)
        expected = kwargs.get("expected_load")
        if expected is not None and expected != loaded_id:
            raise DiffusionModelReplacedError(expected, loaded_id)
        expected_loras = kwargs.get("expected_load_loras")
        if expected_loras is not None and tuple(expected_loras) != self._default_lora_signature():
            raise DiffusionModelReplacedError(expected or loaded_id, loaded_id)
        require_pinned_checkpoint(loaded_id, getattr(state, "gguf_filename", None))

    def note_collapsed(self, ordinal: int, names: Sequence[str]) -> None:
        with self._cond:
            if names:
                self.collapsed[int(ordinal)] = list(names)
            else:
                self.collapsed.pop(int(ordinal), None)

    def hold_primary(self) -> Any:
        """Wait for the running primary render to end; the ticket at the head keeps waiting requests behind it."""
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
        served = self._served_lora_signature()
        # The load's own LoRAs too, while the first card holds those of one request.
        on_copy = replica_serves(kwargs, served) or (
            bool(served) and replica_serves(kwargs, self._default_lora_signature())
        )
        return self.run(kwargs, primary_only = not on_copy)

    def _is_replica_failure(self, exc: BaseException, server: Any) -> bool:
        from .diffusion_lora import LoraReloadRequiredError

        # A copy only gets the LoRAs that the primary holds: when it cannot take them, the primary renders on.
        if isinstance(exc, (ReplicaFailure, LoraReloadRequiredError)):
            return True
        return server is not None and not server.is_alive()

    def _retry_on_primary(self, exc: BaseException) -> bool:
        from .diffusion_lora import LoraReloadRequiredError

        # Another copy would refuse for the same reason.
        return isinstance(exc, LoraReloadRequiredError)

    def _room_is_back(self, lane: Any) -> bool:
        limit = replica_card_limit_mib(lane.ordinal) or 0
        if lane.ordinal in self.started:  # its start moved the model's own parts off the card
            return limit >= (self.plan.need_mib or 0)
        short, then = self.short.get(lane.ordinal, (0, 0))
        return not short or limit - then >= short

    def _price_lane(self, lane: Any, host_room: Optional[int]) -> ReplicaPrice:
        card = f"cuda:{lane.ordinal}"
        need = self.plan.need_mib
        from .diffusion_layer_split_plan import applied_layer_split

        split = applied_layer_split(getattr(self.state, "pipe", None))
        if split is not None and lane.ordinal in split.cards:
            # Freeing the card would undo the split and leave its blocks there, so every primary render would fail.
            return ReplicaPrice(
                lane.ordinal,
                False,
                reason = f"the model is split layer by layer and needs {card}",
            )
        # The card may still hold Automatic's companions; its memory is checked once they left (_start_replica).
        if need is not None and replica_card_limit_mib(lane.ordinal) is None:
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
    # A stop is 30 s at most (ReplicaProcess.stop); the bound only covers a stop thread that never started.
    if hasattr(owner, "wait_stops") and not owner.wait_stops(STOP_WAIT_S):
        logger.warning("%s: a retired replica was still stopping after %ss", LOG_NAME, STOP_WAIT_S)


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
