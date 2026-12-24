# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Torch image generation in a child process (UNSLOTH_DIFFUSION_WORKER=1).

The child runs the real ``DiffusionBackend``; the server holds a proxy that forwards every
attribute and call over length-prefixed pickle frames on the child's stdin/stdout. The child is a
plain ``python -m`` run, not multiprocessing, so its interpreter can come from another venv
(``python_executable`` / UNSLOTH_DIFFUSION_WORKER_PYTHON)."""

from __future__ import annotations

import atexit
import collections
import contextvars
import dataclasses
import importlib
import inspect
import itertools
import os
import pickle
import struct
import subprocess
import sys
import threading
import time
import traceback
import uuid
import weakref
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Optional

_BACKEND_PATH = str(Path(__file__).resolve().parent.parent.parent)
_ENABLE_TOKENS = frozenset({"1", "on", "true", "yes"})
_CHILD_ENV = "UNSLOTH_DIFFUSION_WORKER_CHILD"
_DEFAULT_TARGET = "core.inference.diffusion_worker:child_backend"
# Protocol 4 so a child on an older Python in another venv can still read the frames.
_PICKLE_PROTOCOL = 4
_HEADER = struct.Struct(">Q")
_READY_TIMEOUT_SECONDS = 120.0
_SHUTDOWN_TIMEOUT_SECONDS = 10.0
_STDERR_TAIL_LINES = 40
_CALLABLE = "__diffusion_worker_callable__"
_LOCK = "__diffusion_worker_lock__"
_LOCK_TYPE = type(threading.Lock())
# Callbacks the child fires without waiting, at most once.
_CALLBACK_ARGS = ("on_load_ready",)
# Callbacks answered while the child's call waits, under the locks it holds.
_GUARD_ARGS = ("only_if",)
# These hand live objects to the caller (a turn token, a listener). Without them batching polls the holder.
_NOT_FORWARDED = frozenset({"reserve_slot_turn", "add_slot_listener"})
# Polled with nothing loaded: an unloaded backend in the server answers, so a poll never waits for a worker to start.
_IDLE_METHODS = frozenset(
    {
        "status",
        "load_progress",
        "generate_progress",
        "loading_repo_ids",
        "draining_repo_ids",
        "cancel_generate",
        "stop_waiting_work",
        "card_replicas_serving",
        "request_batching",
    }
)
_MISSING = object()
_REF_FIELDS = ("placed_ordinal",)
# Server state the backend reads or restores; in the child these ask the server.
_SERVER_CALLS = (
    ("core.inference.diffusion_gguf_int8", "_training"),
    ("core.inference.gpu_arbiter", "restore_media_need"),
    ("core.inference.gpu_arbiter", "restore_owner_account"),
    ("hub.services.models.account_access", "foreign_slot_holders"),
    ("hub.services.models.account_access", "require_resident_control"),
    ("hub.services.models.account_access", "restore_resident_metadata"),
)
_HUB_ENV = (
    "HF_ENDPOINT",
    "HF_DATASETS_SERVER",
    "UNSLOTH_STUDIO_HUB_SOURCE",
    "NO_PROXY",
    "no_proxy",
)
# A flush can be slow on a busy card, so small caches stay.
_IDLE_CACHE_BYTES = 256 << 20
# Request scopes the backend reads during a call: (module, ContextVar).
_CONTEXT_VARS = (
    ("core.inference.diffusion_families", "_pinned_checkpoint"),
    ("core.inference.diffusion_batched", "_OOM_SPLIT_BLOCKED"),
    ("core.inference.diffusion_cuda_graph", "_BATCH_ROWS"),
    ("core.inference.diffusion", "_SLOT_FOLLOW_UP"),
    ("core.inference.diffusion_lora", "_CACHE_ONLY"),
    ("core.inference.diffusion_bg_compile", "_AUXILIARY"),
    ("core.inference.diffusion_bg_compile", "_FORCE_EAGER"),
    ("core.inference.diffusion_bg_compile", "_NO_RECORD"),
    ("core.inference.diffusion_device", "_PLANNED_ORDINAL"),
    ("core.inference.diffusion_memory", "_UNIFIED_OVERSIZE_REQUESTED"),
    ("core.inference.diffusion_memory", "_UPCOMING_LOAD_FRACTION"),
)
# Idle-time work yields to the server's requests, which the child cannot see.
_IDLE_WORK_OFF = {
    "UNSLOTH_STUDIO_IMAGE_BATCH_IDLE_RACE": "0",
    "UNSLOTH_DIFFUSION_COMPILE_AFTER_LOAD": "0",
}


class DiffusionWorkerError(RuntimeError):
    """The image worker failed in a way that is not the backend's own error."""


class DiffusionWorkerCrashed(DiffusionWorkerError):
    """The image worker exited while a call was in flight."""


def worker_enabled() -> bool:
    if os.environ.get(_CHILD_ENV):
        return False
    return os.environ.get("UNSLOTH_DIFFUSION_WORKER", "").strip().lower() in _ENABLE_TOKENS


def _request_context() -> dict[tuple[str, str], Any]:
    """The set ``_CONTEXT_VARS``. A module not imported here cannot have set one."""
    found = {}
    context = contextvars.copy_context()
    for module_name, name in _CONTEXT_VARS:
        var = getattr(sys.modules.get(module_name), name, None)
        # Membership, not truth: a pinned None (keep the current card) is a choice too.
        if var is not None and var in context:
            found[(module_name, name)] = context[var]
    return found


def _enter_context(context: dict[tuple[str, str], Any]) -> None:
    """Never reset: each call runs on its own thread."""
    for (module_name, name), value in context.items():
        getattr(importlib.import_module(module_name), name).set(value)


def _account_fields(account: Any) -> Optional[dict]:
    """The account as plain values: its class pickles differently on Python 3.9, which the child may run."""
    return None if account is None else dataclasses.asdict(account)


def _run_as(account: Optional[dict], fn: Callable[[], Any]) -> Any:
    if account is None:
        return fn()
    from utils.account_context import AccountContext, run_as
    return run_as(AccountContext(**account), fn)


def _hub_env() -> dict[str, Optional[str]]:
    from utils.hf_cache_settings import get_hf_cache_paths

    paths = get_hf_cache_paths()
    env = {name: os.environ.get(name) for name in _HUB_ENV}
    return {**env, "HF_HUB_CACHE": str(paths.hub_cache), "HF_XET_CACHE": str(paths.xet_cache)}


_hub_env_lock = threading.Lock()


def _enter_hub_env(env: dict[str, Optional[str]]) -> None:
    with _hub_env_lock:
        if all(os.environ.get(name) == value for name, value in env.items()):
            return
        for name, value in env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        from utils import hf_cache_settings, hub_settings
        from utils.utils import reset_hf_reachability_cache

        # This process took the paths it started with as fixed by the environment.
        for name in ("HF_HUB_CACHE", "HF_XET_CACHE"):
            hf_cache_settings._EXPLICIT_CACHE_ENV[name] = env[name]
        hf_cache_settings._invalidate_cache_views()
        hub_settings._refresh_imported_hub_libraries()
        reset_hf_reachability_cache()


def _server_notes() -> tuple[dict, dict, list[str]]:
    """What the routes noted for the backend: checkpoint headers read, previews watched (as ages, not clock values)
    and private paths to redact from its messages."""
    from utils import native_path_leases

    now = time.monotonic()
    evidence = sys.modules.get("core.inference.diffusion_hub_evidence")
    preview = sys.modules.get("core.inference.diffusion_preview")
    verdicts, watched = {}, {}
    if evidence is not None:
        with evidence._LOCK:
            verdicts = {k: (now - at, fam) for k, (at, fam) in evidence._HEADER_VERDICTS.items()}
    if preview is not None:
        watched = {kind: now - at for kind, at in dict(preview._last_watch).items()}
    return verdicts, watched, list(native_path_leases._NATIVE_PATH_REDACTIONS)


def _server_activity() -> tuple[bool, float]:
    """Whether the server works for a user, and the seconds since its last request: the child sees no requests."""
    from core.inference import diffusion_vae_fold_race as idle
    from core.rag.conversation_archive import inference_holders

    busy = idle.studio_busy() or inference_holders() > 0
    return busy, time.monotonic() - idle._last_request()


def _enter_server_notes(verdicts: dict, watched: dict, private_paths: list[str]) -> None:
    now = time.monotonic()
    if verdicts:
        from core.inference import diffusion_hub_evidence as evidence
        with evidence._LOCK:
            evidence._HEADER_VERDICTS.update(
                {key: (now - age, family) for key, (age, family) in verdicts.items()}
            )
    if watched:
        from core.inference.diffusion_preview import note_preview_watch
        for kind, age in watched.items():
            note_preview_watch(kind, now - age)
    if private_paths:
        from utils import native_path_leases
        with native_path_leases._REDACTION_LOCK:
            native_path_leases._NATIVE_PATH_REDACTIONS[:] = private_paths


def _write_frame(stream, lock: threading.Lock, message: Any) -> None:
    data = pickle.dumps(message, protocol = _PICKLE_PROTOCOL)
    with lock:
        stream.write(_HEADER.pack(len(data)) + data)
        stream.flush()


def _read_exact(stream, size: int) -> Optional[bytes]:
    chunks = []
    while size:
        chunk = stream.read(size)
        if not chunk:
            return None
        chunks.append(chunk)
        size -= len(chunk)
    return b"".join(chunks)


def _read_frame(stream) -> Any:
    header = _read_exact(stream, _HEADER.size)
    if header is None:
        raise EOFError
    body = _read_exact(stream, _HEADER.unpack(header)[0])
    if body is None:
        raise EOFError
    return pickle.loads(body)


class _RemoteRef:
    """A child attribute that cannot cross: the same object while the child holds the same one, for identity checks."""

    def __init__(self, name: str, ident: str) -> None:
        self.name = name
        self.ident = ident

    def __repr__(self) -> str:
        return f"<remote {self.name} {self.ident}>"


class _Pending:
    __slots__ = ("event", "ok", "value", "session", "context")

    def __init__(self, session: Any = None) -> None:
        self.event = threading.Event()
        self.ok = False
        self.value: Any = None
        self.session = session
        # The caller's, for what the child asks the server during this call.
        self.context = contextvars.copy_context()


class _Session:
    """One child process and the calls waiting on it; ``dead`` is set once, under ``lock``."""

    def __init__(self, proc: subprocess.Popen) -> None:
        self.proc = proc
        self.lock = threading.Lock()
        self.pending: dict[int, _Pending] = {}
        self.callbacks: dict[int, dict[str, Callable[..., Any]]] = {}
        self.slots: dict[str, Any] = {}
        self.dead: Optional[str] = None
        self.ready = threading.Event()


class DiffusionWorkerClient:
    """Owns the image worker. A crash fails the calls in flight; the next call starts a new child."""

    def __init__(
        self,
        *,
        python_executable: Optional[str] = None,
        target: str = _DEFAULT_TARGET,
        env: Optional[dict[str, str]] = None,
        ready_timeout: float = _READY_TIMEOUT_SECONDS,
    ) -> None:
        self.python_executable = python_executable or sys.executable
        self.target = target
        self._env = env
        self._ready_timeout = ready_timeout
        self._lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._session: Optional[_Session] = None
        self._ids = itertools.count(1)
        self._stderr_tail: collections.deque = collections.deque(maxlen = _STDERR_TAIL_LINES)

    @property
    def pid(self) -> Optional[int]:
        session = self._session
        return session.proc.pid if session is not None and session.dead is None else None

    @property
    def ready(self) -> Optional[_Session]:
        """The running worker, None while there is none or it is still starting."""
        session = self._session
        if session is None or session.dead is not None or not session.ready.is_set():
            return None
        return session

    def _child_env(self) -> dict[str, str]:
        from utils.hf_cache_settings import get_hf_cache_paths
        from utils.native_path_leases import LEASE_SECRET_ENV

        # Not a plain copy: an offline guard open now would keep the worker offline for life.
        env = get_hf_cache_paths().child_env(self._env)
        # It signs the desktop app's file grants, which only the server checks.
        env.pop(LEASE_SECRET_ENV, None)
        env[_CHILD_ENV] = "1"
        env.pop("UNSLOTH_DIFFUSION_WORKER", None)
        env["PYTHONPATH"] = os.pathsep.join(
            p for p in (_BACKEND_PATH, env.get("PYTHONPATH", "")) if p
        )
        env.setdefault("PYTHONUNBUFFERED", "1")
        env.update(_IDLE_WORK_OFF)
        return env

    def _ensure_started(self) -> _Session:
        from utils.subprocess_compat import windows_hidden_subprocess_kwargs

        with self._lock:
            session = self._session
            if session is None or session.dead is not None:
                self._stderr_tail.clear()
                try:
                    proc = subprocess.Popen(
                        [
                            self.python_executable,
                            "-m",
                            "core.inference.diffusion_worker",
                            self.target,
                        ],
                        stdin = subprocess.PIPE,
                        stdout = subprocess.PIPE,
                        stderr = subprocess.PIPE,
                        cwd = _BACKEND_PATH,
                        env = self._child_env(),
                        **windows_hidden_subprocess_kwargs(),
                    )
                except OSError as exc:
                    raise DiffusionWorkerError(
                        f"Could not start the image worker with {self.python_executable}: {exc}"
                    ) from exc
                session = self._session = _Session(proc)
                threading.Thread(
                    target = self._drain_stderr,
                    args = (proc,),
                    daemon = True,
                    name = "diffusion-worker-stderr",
                ).start()
                threading.Thread(
                    target = self._read_loop,
                    args = (session,),
                    daemon = True,
                    name = "diffusion-worker-reader",
                ).start()
        if not session.ready.wait(self._ready_timeout) or session.dead is not None:
            self._kill(session.proc)
            self._mark_dead(session, "did not start")
            raise DiffusionWorkerError(session.dead)
        return session

    def _drain_stderr(self, proc: subprocess.Popen) -> None:
        for raw in iter(proc.stderr.readline, b""):
            line = raw.decode("utf-8", "replace")
            self._stderr_tail.append(line.rstrip("\n"))
            try:
                sys.stderr.write(line)
            except Exception:  # noqa: BLE001 - a closed server stderr must not stop the drain
                pass

    def _read_loop(self, session: _Session) -> None:
        proc = session.proc
        try:
            while True:
                message = _read_frame(proc.stdout)
                if message[0] == "ready":
                    session.ready.set()
                    continue
                if message[0] == "callback":
                    self._run_callback(session, *message[1:])
                    continue
                if message[0] == "ask":
                    # Off the reader thread: the answer may need the worker, or a lock held by a call to it.
                    threading.Thread(
                        target = self._answer,
                        args = (session, *message[1:]),
                        daemon = True,
                        name = "diffusion-worker-answer",
                    ).start()
                    continue
                if message[0] == "gpu_memory":
                    from utils.gpu_memory_events import invalidate_gpu_memory
                    invalidate_gpu_memory("image worker")
                    continue
                with session.lock:
                    pending = session.pending.pop(message[1], None)
                if pending is None:
                    continue
                if message[0] == "result":
                    try:
                        pending.value, pending.ok = pickle.loads(message[2]), True
                    except Exception as exc:  # noqa: BLE001 - a result class this side cannot import
                        pending.value = DiffusionWorkerError(
                            f"Could not read the image worker's result: {exc}"
                        )
                else:
                    pending.value = self._rebuild_error(message)
                pending.event.set()
        except Exception:  # noqa: BLE001 - EOF or a torn frame both mean the child is gone
            pass
        try:
            proc.wait(timeout = 5)
        except subprocess.TimeoutExpired:
            self._kill(proc)
        # Let the stderr drain catch up so the error carries the child's last words.
        time.sleep(0.1)
        self._mark_dead(session, "exited")

    @staticmethod
    def _run_callback(session: _Session, call_id: int, name: str, body: bytes) -> None:
        with session.lock:
            callback = session.callbacks.pop(call_id, {}).get(name)
        if callback is None:
            return

        def run() -> None:
            try:
                callback(*pickle.loads(body))
            except Exception as exc:  # noqa: BLE001 - the load it reports on has already succeeded
                sys.stderr.write(f"image worker: {name} failed: {exc}\n")

        # Off the reader thread, so a callback may itself call the worker.
        threading.Thread(target = run, daemon = True, name = "diffusion-worker-callback").start()

    def _answer(
        self, session: _Session, ask_id: int, call_id: Optional[int], name: str, body: bytes
    ) -> None:
        with session.lock:
            call = session.pending.get(call_id)
            guard = session.callbacks.get(call_id, {}).get(name)

        def answer() -> Any:
            account, args, kwargs = pickle.loads(body)
            if name == "slot_enter":
                fn = lambda *slot: self._enter_slot(session, *slot)
            elif name == "slot_exit":
                fn = lambda token: self._exit_slot(session, token)
            elif name == "finished_images":
                from core.inference import finished_images
                fn = lambda result: finished_images.current().offer(
                    result["images"], lambda: result
                )
            elif guard is not None:
                fn = guard
            else:
                module_name, _, attr = name.partition(":")
                fn = getattr(importlib.import_module(module_name), attr)
            return _run_as(account, lambda: fn(*args, **kwargs))

        context = call.context.copy() if call is not None else contextvars.Context()
        try:
            value = context.run(answer)
            frame = ("answer", ask_id, pickle.dumps(value, protocol = _PICKLE_PROTOCOL), None)
        except Exception as exc:  # noqa: BLE001 - raised where the child asked
            frame = ("answer", ask_id, None, _error_frame(ask_id, exc))
        try:
            _write_frame(session.proc.stdin, self._send_lock, frame)
        except (OSError, ValueError):
            pass

    @staticmethod
    def _enter_slot(session: _Session, token: str, modality: str) -> None:
        from hub.services.models.account_access import media_generation_slot

        slot = media_generation_slot(modality)
        slot.__enter__()
        with session.lock:
            if session.dead is None:
                session.slots[token] = slot
                return
        slot.__exit__(None, None, None)

    @staticmethod
    def _exit_slot(session: _Session, token: str) -> None:
        with session.lock:
            slot = session.slots.pop(token, None)
        if slot is not None:
            slot.__exit__(None, None, None)

    def _mark_dead(self, session: _Session, what: str) -> None:
        with session.lock:
            if session.dead is None:
                code = session.proc.poll()
                tail = "\n".join(list(self._stderr_tail)[-10:])
                message = f"The image worker {what} (exit code {code})."
                session.dead = f"{message}\n{tail}" if tail else message
            pending, session.pending = session.pending, {}
            session.callbacks = {}
            slots, session.slots = session.slots, {}
        for slot in slots.values():
            slot.__exit__(None, None, None)
        session.ready.set()
        for item in pending.values():
            item.value = DiffusionWorkerCrashed(session.dead)
            item.event.set()

    @staticmethod
    def _rebuild_error(message: tuple) -> BaseException:
        _, _, payload, type_name, text, child_tb = message
        if payload is not None:
            try:
                exc = pickle.loads(payload)
                if isinstance(exc, BaseException):
                    exc.__cause__ = DiffusionWorkerError(f"in the image worker:\n{child_tb}")
                    return exc
            except Exception:  # noqa: BLE001 - an error class the server cannot rebuild
                pass
        return DiffusionWorkerError(f"{type_name}: {text}")

    def submit(
        self,
        op: str,
        *payload: Any,
        account: Any = None,
        callbacks: Optional[dict[str, Callable[..., Any]]] = None,
        session: Optional[_Session] = None,
    ) -> tuple[int, _Pending]:
        """``session``: only that child will do; a dead one raises instead of starting another."""
        # Pickled here, so an argument that cannot cross fails this call alone.
        body = pickle.dumps(
            (
                _account_fields(account),
                (_request_context(), _hub_env(), _server_notes()),
                *payload,
            ),
            protocol = _PICKLE_PROTOCOL,
        )
        session = session or self._ensure_started()
        call_id = next(self._ids)
        pending = _Pending(session)
        with session.lock:
            if session.dead is not None:
                raise DiffusionWorkerCrashed(session.dead)
            session.pending[call_id] = pending
            if callbacks:
                session.callbacks[call_id] = callbacks
        try:
            _write_frame(session.proc.stdin, self._send_lock, (op, call_id, body))
        except (OSError, ValueError) as exc:
            with session.lock:
                session.pending.pop(call_id, None)
                session.callbacks.pop(call_id, None)
            raise DiffusionWorkerCrashed("The image worker is unreachable.") from exc
        return call_id, pending

    def cancel(self, call_id: int, pending: _Pending) -> None:
        session = pending.session
        if session.dead is not None:
            return
        try:
            _write_frame(session.proc.stdin, self._send_lock, ("cancel", call_id))
        except (OSError, ValueError):
            pass

    @staticmethod
    def result(pending: _Pending) -> Any:
        pending.event.wait()
        if pending.ok:
            return pending.value
        raise pending.value

    def call(
        self,
        method: str,
        *args: Any,
        account: Any = None,
        **kwargs: Any,
    ) -> Any:
        callbacks = {
            name: kwargs.pop(name)
            for name in _CALLBACK_ARGS + _GUARD_ARGS
            if callable(kwargs.get(name))
        }
        call_id, pending = self.submit(
            "call", method, args, kwargs, tuple(callbacks), account = account, callbacks = callbacks
        )
        try:
            return self.result(pending)
        finally:
            # A load's callback outlives the call that started it, until another load is accepted.
            if callbacks:
                kept = pending.session.callbacks
                loads = pending.ok and callbacks.keys() & set(_CALLBACK_ARGS)
                with pending.session.lock:
                    for old in [
                        k for k in kept if k < call_id and loads and loads & kept[k].keys()
                    ]:
                        del kept[old]
                    if not loads:
                        kept.pop(call_id, None)

    def getattr(
        self,
        name: str,
        session: Optional[_Session] = None,
    ) -> Any:
        _, pending = self.submit("getattr", name, session = session)
        return self.result(pending)

    def shutdown(self, timeout: float = _SHUTDOWN_TIMEOUT_SECONDS) -> None:
        with self._lock:
            session, self._session = self._session, None
        if session is None or session.dead is not None:
            return
        try:
            _write_frame(session.proc.stdin, self._send_lock, ("shutdown", 0))
            session.proc.stdin.close()
        except (OSError, ValueError):
            pass
        try:
            session.proc.wait(timeout = timeout)
        except subprocess.TimeoutExpired:
            self._kill(session.proc)
        self._mark_dead(session, "was shut down")

    @staticmethod
    def _kill(proc: subprocess.Popen) -> None:
        if proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout = 5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout = 5)


class _RemoteLock:
    """One per lookup: a holder whose worker died must not release the lock of the worker that replaced it."""

    def __init__(self, client: DiffusionWorkerClient, name: str) -> None:
        self._client = client
        self._name = name
        self._held: Optional[_Session] = None

    def acquire(
        self,
        blocking: bool = True,
        timeout: float = -1,
    ) -> bool:
        _, pending = self._client.submit("lock", self._name, blocking, timeout)
        if not self._client.result(pending):
            return False
        self._held = pending.session
        return True

    def release(self) -> None:
        held, self._held = self._held, None
        if held is None:
            raise RuntimeError("release unlocked lock")
        try:
            self._client.result(self._client.submit("unlock", self._name, session = held)[1])
        except DiffusionWorkerCrashed:
            # The lock went with its worker.
            pass

    def locked(self) -> bool:
        return self._client.result(self._client.submit("locked", self._name)[1])

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *exc: Any) -> None:
        self.release()


class _StopEvent(threading.Event):
    """A cancel event that also calls ``relay`` when set, so a Stop is passed on at once."""

    relay: Optional[Callable[[], Any]] = None

    def set(self) -> None:
        super().set()
        if self.relay is not None:
            self.relay()


class DiffusionWorkerBackend:
    """Drop-in for ``DiffusionBackend``; anything not defined here is read from, or called on, the child's."""

    def __init__(
        self,
        client: Optional[DiffusionWorkerClient] = None,
        idle: Any = None,
    ) -> None:
        """``idle``: an unloaded backend of the same class, for signatures and for answers with no worker running."""
        if client is None and idle is None:
            from core.inference.diffusion import DiffusionBackend
            idle = DiffusionBackend()
        object.__setattr__(self, "_idle", idle)
        object.__setattr__(
            self,
            "_client",
            client
            or DiffusionWorkerClient(
                python_executable = os.environ.get("UNSLOTH_DIFFUSION_WORKER_PYTHON") or None
            ),
        )
        object.__setattr__(self, "_refs", {})
        object.__setattr__(self, "_signatures", {})
        object.__setattr__(self, "_local_lock", threading.Lock())
        object.__setattr__(self, "_in_flight", 0)
        object.__setattr__(self, "_holders", [])

    @staticmethod
    def _account() -> Any:
        from utils.account_context import current_account
        return current_account()

    def _method(self, name: str, signature: inspect.Signature) -> Callable[..., Any]:
        def forward(*args: Any, **kwargs: Any) -> Any:
            if name in _IDLE_METHODS and self._idle is not None and self._client.ready is None:
                return getattr(self._idle, name)(*args, **kwargs)
            if name == "begin_load":
                _release_cached_vram()
            return self._client.call(name, *args, account = self._account(), **kwargs)

        forward.__name__ = name
        # The routes probe the engine's signature to decide which options it takes.
        forward.__signature__ = signature
        if name == "begin_load":
            from core.inference.inference_gate import pauses_background_embedding
            return pauses_background_embedding(forward)
        return forward

    def _wrap(self, name: str, value: Any) -> Any:
        if isinstance(value, tuple) and len(value) == 3 and value[0] == _CALLABLE:
            return self._method(name, _rebuild_signature(value[2]))
        if isinstance(value, tuple) and len(value) == 2 and value[0] == _LOCK:
            return _RemoteLock(self._client, value[1])
        if isinstance(value, tuple) and len(value) == 4 and value[0] == _RemoteRef.__name__:
            ref = self._refs.setdefault(value[2], _RemoteRef(value[1], value[2]))
            ref.__dict__.update(value[3])
            return ref
        return value

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name in _NOT_FORWARDED:
            raise AttributeError(name)
        if self._idle is None:
            return self._wrap(name, self._client.getattr(name))
        # Only values are read from the worker, and only from a running one: routes look these up on the event loop.
        local = getattr(self._idle, name, _MISSING)
        if callable(local) and not isinstance(local, type):
            return self._method(name, inspect.signature(local))
        if isinstance(local, _LOCK_TYPE):
            return _RemoteLock(self._client, name)
        value = self._from_running(lambda session: self._client.getattr(name, session), _MISSING)
        if value is not _MISSING:
            return self._wrap(name, value)
        if local is _MISSING:
            raise AttributeError(name)
        return local

    def _from_running(self, read: Callable[[_Session], Any], otherwise: Any) -> Any:
        """``read`` from the worker; ``otherwise`` when none is ready, which must not start one."""
        session = self._client.ready
        if session is None:
            return otherwise
        try:
            return read(session)
        except DiffusionWorkerCrashed:
            return otherwise

    def _measure(
        self,
        what: str,
        ordinal: Optional[int] = None,
    ) -> Any:
        return self._from_running(
            lambda session: self._client.result(
                self._client.submit("measure", what, ordinal, session = session)[1]
            ),
            0,
        )

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"{name} lives in the image worker and cannot be set from the server")

    @property
    def is_loaded(self) -> bool:
        return self._from_running(lambda session: self._client.getattr("is_loaded", session), False)

    def generation_in_flight(self) -> bool:
        return self._in_flight > 0

    def device_memory_reserved(self) -> list[int]:
        """Bytes the worker's allocator holds on each device it sees."""
        return self._measure("reserved") or []

    def resident_host_mib(self) -> int:
        """Host RAM an unload of the worker's model gives back."""
        return self._measure("host_mib")

    def resident_device_mib(self, ordinal: Optional[int] = None) -> int:
        """Device memory the worker's model holds on ``ordinal`` (or every card)."""
        return self._measure("device_mib", ordinal)

    def reusable_cache_bytes(self, ordinal: int) -> int:
        """Bytes free for reuse in the worker's allocator on ``ordinal``, without what only its graphs reuse."""
        return self._measure("reusable_cache", ordinal)

    def generation_holder(self) -> Optional[object]:
        with self._local_lock:
            return self._holders[0] if self._holders else None

    def serves_account(self, account_id: str) -> bool:
        """The router's account check, run where the backend's queues live."""
        return self._from_running(
            lambda session: self._client.result(
                self._client.submit("serves_account", account_id, session = session)[1]
            ),
            False,
        )

    def generation_waiter(self, cancel: threading.Event):
        return self._registered("generation_waiter", cancel)

    def generation_rider(self, cancel: threading.Event):
        return self._registered("generation_rider", cancel)

    def jump_slot_queue(self):
        return self._registered("jump_slot_queue", None)

    @contextmanager
    def _registered(self, scope: str, cancel: Optional[threading.Event]):
        # Waited for, so a Stop sent after this already sees it.
        entered_id, entered = self._client.submit(
            "enter", scope, cancel is not None, account = self._account()
        )
        self._client.result(entered)
        call_id, pending = self._client.submit("waiter", entered_id, session = entered.session)

        def relay() -> None:
            pending.event.wait()
            if pending.ok and pending.value:
                cancel.set()

        if cancel is not None:
            threading.Thread(target = relay, daemon = True, name = "diffusion-worker-waiter").start()
        try:
            yield
        finally:
            self._client.cancel(call_id, pending)
            # A Stop that matched the waiter before it left must show once this returns.
            pending.event.wait()
            if cancel is not None and pending.ok and pending.value:
                cancel.set()

    @property
    def generate(self) -> Callable[..., dict[str, Any]]:
        signature = self._signatures.get("generate")
        if signature is None:
            if self._idle is not None:
                signature = inspect.signature(self._idle.generate)
            else:
                signature = _rebuild_signature(self._client.getattr("generate")[2])
            self._signatures["generate"] = signature

        from core.inference.inference_gate import holds_inference

        @holds_inference
        def generate(**kwargs: Any) -> dict[str, Any]:
            return self._generate(**kwargs)

        generate.__signature__ = signature
        return generate

    def _generate(self, **kwargs: Any) -> dict[str, Any]:
        from core.inference import finished_images
        from core.inference.generation_ticket import bind_generation_cancel

        cancel = _StopEvent()
        bind_generation_cancel(cancel)
        with self._local_lock:
            object.__setattr__(self, "_in_flight", self._in_flight + 1)
            self._holders.append(cancel)
        try:
            _release_cached_vram()
            call_id, pending = self._client.submit(
                "generate",
                kwargs,
                finished_images.current() is not None,
                cancel.is_set(),
                account = self._account(),
            )
            # The parent's ticket (Stop, a superseding load) sets ``cancel``; the child stops only this call.
            cancel.relay = lambda: self._client.cancel(call_id, pending)
            if cancel.is_set():
                cancel.relay()
            return self._client.result(pending)
        finally:
            with self._local_lock:
                object.__setattr__(self, "_in_flight", self._in_flight - 1)
                self._holders.remove(cancel)

    def shutdown(self) -> None:
        self._client.shutdown()


_worker_backend: Optional[DiffusionWorkerBackend] = None
_worker_lock = threading.Lock()


def get_diffusion_worker_backend() -> DiffusionWorkerBackend:
    global _worker_backend
    with _worker_lock:
        if _worker_backend is None:
            _worker_backend = DiffusionWorkerBackend()
            atexit.register(_worker_backend.shutdown)
        return _worker_backend


def shutdown_diffusion_worker() -> None:
    backend = _worker_backend
    if backend is not None:
        backend.shutdown()


def generation_in_flight() -> bool:
    backend = _worker_backend
    return backend is not None and backend.generation_in_flight()


_call_id: contextvars.ContextVar[Optional[int]] = contextvars.ContextVar(
    "diffusion_worker_call", default = None
)
_server: Optional["_Server"] = None


class _Server:
    """The child's line to the server: ``ask`` waits for an answer, ``send`` does not."""

    def __init__(self, stdout, lock: threading.Lock) -> None:
        self._stdout = stdout
        self._lock = lock
        self._ids = itertools.count(1)
        self._asked: dict[int, _Pending] = {}

    def send(self, *message: Any) -> None:
        _write_frame(self._stdout, self._lock, message)

    def ask(self, name: str, *args: Any, **kwargs: Any) -> Any:
        from utils.account_context import current_account

        body = pickle.dumps(
            (_account_fields(current_account()), args, kwargs), protocol = _PICKLE_PROTOCOL
        )
        ask_id, pending = next(self._ids), _Pending()
        self._asked[ask_id] = pending
        self.send("ask", ask_id, _call_id.get(), name, body)
        pending.event.wait()
        value, error = pending.value
        if error is not None:
            raise DiffusionWorkerClient._rebuild_error(error)
        return pickle.loads(value)

    def answered(self, ask_id: int, *answer: Any) -> None:
        pending = self._asked.pop(ask_id)
        pending.value = answer
        pending.event.set()


class _FinishedImages:
    """The child's end of ``finished_images``: each image crosses once, for the server to save."""

    def __init__(self) -> None:
        self._offered = 0

    def offer(self, images: list, describe: Callable[[], dict]) -> None:
        try:
            new = [None] * self._offered + images[self._offered :]
            _server.ask("finished_images", {**describe(), "images": new})
        except Exception as exc:  # noqa: BLE001 - the request saves them at its end
            sys.stderr.write(f"image worker: finished images not saved early: {exc}\n")
            return
        self._offered = len(images)


# A collected handle takes its directory off the search path.
_dll_handles: list = []


def _bootstrap() -> None:
    """What main.py and run.py install per process; the rest of their setup is environment."""
    import _platform_compat  # noqa: F401
    from utils.cpu_threads import install_openblas_runtime_cap
    from utils.happy_eyeballs import activate_happy_eyeballs
    from utils.meta_init import install_on_import
    from utils.native_tls import activate_native_tls
    from utils.sentencepiece_guard import disable_sentencepiece_on_windows
    from utils.torch_device_probe import _rocm_dll_directories

    for directory in _rocm_dll_directories():
        try:
            _dll_handles.append(os.add_dll_directory(directory))
        except OSError:
            pass
    activate_native_tls()
    activate_happy_eyeballs()
    install_on_import()
    disable_sentencepiece_on_windows()
    install_openblas_runtime_cap()


def child_backend() -> Any:
    from core.inference import gpu_residency
    from core.inference.diffusion import get_diffusion_backend
    from hub.services.models import account_access
    from utils import gpu_memory_events

    def asking(name: str) -> Callable[..., Any]:
        return lambda *args, **kwargs: _server.ask(name, *args, **kwargs)

    for module_name, attr in _SERVER_CALLS:
        setattr(importlib.import_module(module_name), attr, asking(f"{module_name}:{attr}"))

    from core.inference import diffusion_vae_fold_race

    activity = asking("core.inference.diffusion_worker:_server_activity")
    busy_here = diffusion_vae_fold_race.studio_busy
    diffusion_vae_fold_race.studio_busy = lambda: busy_here() or activity()[0]
    diffusion_vae_fold_race._last_request = lambda: time.monotonic() - activity()[1]

    outgoing = asking("core.inference.gpu_residency:outgoing_host_mib")
    # Without the pipeline: the staging pool it stands for is this process' own.
    gpu_residency.outgoing_host_mib = lambda own_pipe = None, **kwargs: outgoing(**kwargs)

    @contextmanager
    def media_generation_slot(modality: str):
        token = uuid.uuid4().hex
        _server.ask("slot_enter", token, modality)
        try:
            yield
        finally:
            _server.ask("slot_exit", token)

    account_access.media_generation_slot = media_generation_slot

    invalidate = gpu_memory_events.invalidate_gpu_memory

    def invalidate_gpu_memory(reason: str = "") -> int:
        _server.send("gpu_memory")
        return invalidate(reason)

    gpu_memory_events.invalidate_gpu_memory = invalidate_gpu_memory
    return get_diffusion_backend()


def _load_target(spec: str) -> Any:
    module_name, _, attr = spec.partition(":")
    return getattr(importlib.import_module(module_name), attr)()


def _encode_signature(fn: Any) -> Optional[list]:
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return None
    encoded = []
    for param in params:
        default = param.default
        try:
            pickle.dumps(default, protocol = _PICKLE_PROTOCOL)
        except Exception:  # noqa: BLE001 - the name and kind are what callers read
            default = None
        encoded.append((param.name, int(param.kind), param.default is param.empty, default))
    return encoded


def _rebuild_signature(encoded: Optional[list]) -> inspect.Signature:
    if encoded is None:
        return inspect.Signature(
            [
                inspect.Parameter("args", inspect.Parameter.VAR_POSITIONAL),
                inspect.Parameter("kwargs", inspect.Parameter.VAR_KEYWORD),
            ]
        )
    return inspect.Signature(
        [
            inspect.Parameter(
                name,
                inspect._ParameterKind(kind),
                default = inspect.Parameter.empty if no_default else default,
            )
            for name, kind, no_default, default in encoded
        ]
    )


_ref_lock = threading.Lock()
_ref_idents: dict[str, tuple[Callable[[], Any], str]] = {}


def _ref_ident(name: str, value: Any) -> str:
    """One id per object, never reused (``id()`` is), without keeping the object alive."""
    with _ref_lock:
        held = _ref_idents.get(name)
        if held is not None and held[0]() is value:
            return held[1]
        ident = uuid.uuid4().hex
        try:
            _ref_idents[name] = (weakref.ref(value), ident)
        except TypeError:
            pass
        return ident


def _memory_stat(stat: str) -> list[int]:
    torch = sys.modules.get("torch")
    for name in ("cuda", "xpu"):
        device = getattr(torch, name, None)
        if device is not None and device.is_available():
            return [int(getattr(device, stat)(i)) for i in range(device.device_count())]
    return []


def _measure(target: Any, what: str, ordinal: Optional[int]) -> Any:
    if what == "reserved":
        return _memory_reserved()
    from core.inference import diffusion_memory, gpu_residency

    if what == "reusable_cache":
        torch = sys.modules.get("torch")
        if torch is None or not torch.cuda.is_initialized():
            return 0
        return diffusion_memory.cuda_reusable_cache_bytes(ordinal)
    # An unload in this process waits for this lock before it empties the cache.
    with gpu_residency._sizing_lock:
        pipe = getattr(target._state, "pipe", None)
        if what == "host_mib":
            return diffusion_memory.pipeline_host_mib(pipe)
        from core.inference.video import _pipeline_device_mib

        return _pipeline_device_mib(pipe, ordinal)


def _memory_reserved() -> list[int]:
    return _memory_stat("memory_reserved")


def _idle_cache_bytes() -> int:
    """The most this process's allocator keeps unused on one device."""
    torch = sys.modules.get("torch")
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    if mps is not None and mps.is_available():
        return int(torch.mps.driver_allocated_memory()) - int(torch.mps.current_allocated_memory())
    pairs = zip(_memory_reserved(), _memory_stat("memory_allocated"))
    return max((reserved - used for reserved, used in pairs), default = 0)


def _release_cached_vram() -> None:
    """The other process is about to run a model and cannot reuse this allocator's cache."""
    try:
        if _idle_cache_bytes() >= _IDLE_CACHE_BYTES:
            from utils.hardware import clear_gpu_cache
            clear_gpu_cache()
    except Exception as exc:  # noqa: BLE001 - the run may still fit
        sys.stderr.write(f"image worker: could not release cached VRAM: {exc}\n")


def _encode_attr(name: str, value: Any) -> Any:
    if isinstance(value, _LOCK_TYPE):
        return (_LOCK, name)
    if callable(value) and not isinstance(value, type):
        return (_CALLABLE, name, _encode_signature(value))
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    if name == "_loading" and dataclasses.is_dataclass(value):
        # Its callbacks cannot cross; the server reads whether the load is running or failed.
        hooks = [f.name for f in dataclasses.fields(value) if callable(getattr(value, f.name))]
        value = dataclasses.replace(value, **dict.fromkeys(hooks))
    # Not even tried for the pipeline: pickling copies its tensors before it can fail.
    if name != "_state":
        try:
            pickle.dumps(value, protocol = _PICKLE_PROTOCOL)
            return value
        except Exception:  # noqa: BLE001 - live objects (an Event) go back as a ref
            pass
    fields = {f: getattr(value, f) for f in _REF_FIELDS if hasattr(value, f)}
    return (_RemoteRef.__name__, name, _ref_ident(name, value), fields)


def _restore_error(cls: type, args: tuple, state: dict) -> BaseException:
    exc = cls.__new__(cls, *args)
    exc.__dict__.update(state)
    return exc


class _ErrorParts:
    """Pickles an exception whose ``__init__`` does not take its own ``args`` (DiffusionModelReplacedError)."""

    def __init__(self, exc: BaseException) -> None:
        self.exc = exc

    def __reduce__(self):
        return _restore_error, (type(self.exc), self.exc.args, self.exc.__dict__)


def _error_frame(call_id: int, exc: BaseException) -> tuple:
    payload = None
    for form in (exc, _ErrorParts(exc)):
        try:
            data = pickle.dumps(form, protocol = _PICKLE_PROTOCOL)
            pickle.loads(data)
        except Exception:  # noqa: BLE001 - the next form, else its name and message
            continue
        payload = data
        break
    return ("error", call_id, payload, type(exc).__name__, str(exc), traceback.format_exc())


def serve(target: Any, stdin, stdout) -> None:
    global _server
    from core.inference.generation_ticket import GenerationTicket, generation_ticket

    send_lock = threading.Lock()
    server = _server = _Server(stdout, send_lock)
    tickets: dict[int, GenerationTicket] = {}
    tickets_lock = threading.Lock()
    entered: dict[int, tuple[Any, threading.Event]] = {}

    def callback(call_id: int, name: str) -> Callable[..., Any]:
        if name in _GUARD_ARGS:
            return lambda *args: server.ask(name, *args)

        def send(*args: Any) -> None:
            body = pickle.dumps(args, protocol = _PICKLE_PROTOCOL)
            _write_frame(stdout, send_lock, ("callback", call_id, name, body))

        return send

    def run(op: str, call_id: int, body: bytes, ticket: GenerationTicket) -> None:
        try:
            account, (context, hub_env, notes), *payload = pickle.loads(body)
            _call_id.set(call_id)
            if op == "enter":
                scope, signals = payload
                waited = _StopEvent()
                manager = getattr(target, scope)(*((waited,) if signals else ()))
                _run_as(account, manager.__enter__)
                entered[call_id] = manager, waited
                value = None
            elif op == "waiter":
                manager, waited = entered.pop(payload[0])
                over = threading.Event()
                ticket.bind(over)
                waited.relay = over.set
                if waited.is_set():
                    over.set()
                try:
                    over.wait()
                finally:
                    manager.__exit__(None, None, None)
                value = waited.is_set()
            elif op == "getattr":
                value = _encode_attr(payload[0], getattr(target, payload[0]))
            elif op == "serves_account":
                from core.inference.diffusion_engine_router import _engine_serves_account
                value = _engine_serves_account(target, payload[0])
            elif op == "lock":
                name, blocking, timeout = payload
                value = getattr(target, name).acquire(blocking, timeout)
                if value and name == "_generate_lock":
                    _release_cached_vram()
            elif op == "unlock":
                value = getattr(target, payload[0]).release()
            elif op == "locked":
                value = getattr(target, payload[0]).locked()
            elif op == "measure":
                value = _measure(target, *payload)
            else:
                if op == "generate":
                    from core.inference import finished_images

                    kwargs, collects, stopped = payload
                    if stopped:
                        ticket.stop()
                    method, args, callbacks = op, (), ()
                    finished_images._CURRENT.set(_FinishedImages() if collects else None)
                else:
                    method, args, kwargs, callbacks = payload
                _enter_context(context)
                _enter_hub_env(hub_env)
                _enter_server_notes(*notes)
                kwargs.update({name: callback(call_id, name) for name in callbacks})
                fn = getattr(target, method)

                def invoke() -> Any:
                    with generation_ticket(ticket):
                        return fn(*args, **kwargs)

                value = _run_as(account, invoke)
            frame = ("result", call_id, pickle.dumps(value, protocol = _PICKLE_PROTOCOL))
        except BaseException as exc:  # noqa: BLE001 - every failure goes back to the caller
            frame = _error_frame(call_id, exc)
        finally:
            with tickets_lock:
                tickets.pop(call_id, None)
        _write_frame(stdout, send_lock, frame)

    _write_frame(stdout, send_lock, ("ready", os.getpid()))
    while True:
        try:
            message = _read_frame(stdin)
        except EOFError:
            return
        op = message[0]
        if op == "shutdown":
            return
        if op == "cancel":
            with tickets_lock:
                ticket = tickets.get(message[1])
            if ticket is not None:
                ticket.stop()
            continue
        if op == "answer":
            server.answered(*message[1:])
            continue
        # Registered before the thread starts, so a Stop sent right behind the call is not lost.
        ticket = GenerationTicket()
        with tickets_lock:
            tickets[message[1]] = ticket
        threading.Thread(
            target = run,
            args = (*message, ticket),
            daemon = True,
            name = f"diffusion-worker-{op}",
        ).start()


def main(argv: list[str]) -> None:
    if _BACKEND_PATH not in sys.path:
        sys.path.insert(0, _BACKEND_PATH)
    # The frames own fd 0 and 1; anything a library prints goes to stderr instead.
    stdin = os.fdopen(os.dup(0), "rb", buffering = 0)
    stdout = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    # A process the backend starts must not read the frames.
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)
    os.close(devnull)
    sys.stdout = sys.stderr
    _bootstrap()
    target = _load_target(argv[0] if argv else _DEFAULT_TARGET)
    try:
        serve(target, stdin, stdout)
    finally:
        # Exit without waiting on daemon threads still inside a render; the device is freed with the process.
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    # By its real name, so what it pickles resolves in the server too.
    importlib.import_module("core.inference.diffusion_worker").main(sys.argv[1:])
