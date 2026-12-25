# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Torch image generation in a child process (UNSLOTH_DIFFUSION_WORKER=1).

The child runs the real ``DiffusionBackend``; the server's proxy talks to it in pickle frames over stdin/stdout.
The contract is closed: the proxy offers the backend's public methods and the private names listed here, each call
carries what the server knows for it (``_request_state``), and the child asks the server for the rest
(``_SERVER_CALLS``). Any other name raises.
A plain ``python -m`` run, not multiprocessing, so UNSLOTH_DIFFUSION_WORKER_PYTHON can name another venv's Python."""

from __future__ import annotations

import atexit
import collections
import contextvars
import dataclasses
import functools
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
# Callbacks answered while the call waits. A load's callback comes later, once its pipeline is up.
_GUARD_ARGS = ("only_if",)
_CALLBACK_ARGS = ("on_load_ready", *_GUARD_ARGS)
# The private names the server uses, besides ``_state`` and ``_loading``.
_LOCKS = frozenset({"_generate_lock", "_lock"})
_PRIVATE_METHODS = frozenset({"_target_for_ordinal", "_pipeline_planned_denoiser_scheme"})
# These hand live objects to the caller (a turn token, a listener). Without them batching polls the holder.
_NOT_OFFERED = frozenset({"reserve_slot_turn", "add_slot_listener"})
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
# Server state the backend reads or restores; in the child these ask the server.
_SERVER_CALLS = (
    ("core.inference.diffusion_gguf_int8", "_training"),
    ("core.inference.gpu_residency", "media_load_frees_vram_mib"),
    ("core.inference.gpu_residency", "shared_metal_headroom_bytes"),
    ("core.inference.gpu_arbiter", "restore_media_need"),
    ("core.inference.gpu_arbiter", "restore_owner_account"),
    ("core.inference.image_request_batching", "collecting"),
    ("core.inference.windows_free_pages", "models_in_use"),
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
_NO_MEMORY = {"host_mib": 0, "device_mib": 0, "reusable_cache_mib": 0, "reserved_bytes": []}
# A flush can be slow on a busy card, so small caches stay.
_IDLE_CACHE_BYTES = 256 << 20
# A context variable set in one of these is a scope around the backend's own call.
_SCOPE_MODULES = "core.inference.diffusion"
# These two scope the server's side: which engine to use, and this module's own calls.
_SERVER_MODULES = ("core.inference.diffusion_engine_router", "core.inference.diffusion_worker")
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


_scope_names: dict[contextvars.ContextVar, Optional[tuple[str, str]]] = {}


def _scope_name(var: contextvars.ContextVar) -> Optional[tuple[str, str]]:
    """(module, attribute) of a scope the backend reads, else None."""
    if var not in _scope_names:
        _scope_names[var] = next(
            (
                (module_name, attr)
                for module_name, module in list(sys.modules.items())
                if module_name.startswith(_SCOPE_MODULES) and module_name not in _SERVER_MODULES
                for attr, value in list(vars(module).items())
                if value is var
            ),
            None,
        )
    return _scope_names[var]


def _request_scopes() -> dict[tuple[str, str], Any]:
    """Every scope the caller set, a pinned None included. One that cannot be pickled fails the call."""
    context = contextvars.copy_context()
    return {name: context[var] for var in context if (name := _scope_name(var)) is not None}


def _request_state() -> tuple:
    """What the server knows for one call. ``_enter_request`` puts it in place in the child."""
    from core.inference import finished_images
    from utils.account_context import current_account

    collects = finished_images.current() is not None
    account = _account_fields(current_account())
    return account, _request_scopes(), collects, _hub_env(), _server_notes()


def _enter_request(
    scopes: dict, collects: bool, hub_env: dict, notes: tuple, replay: Optional[dict]
) -> None:
    """Never reset: each call runs on its own thread."""
    from core.inference import finished_images

    for (module_name, name), value in scopes.items():
        getattr(importlib.import_module(module_name), name).set(value)
    finished_images._CURRENT.set(_FinishedImages() if collects else None)
    _enter_hub_env(hub_env)
    _enter_server_notes(*notes)
    if replay is not None:
        _enter_hub_replay(**replay)


def _hub_replay() -> Optional[dict]:
    """The Hub answers recorded for the load or plan this call belongs to."""
    from core.inference import hub_replay

    session = hub_replay._mine.get(None)
    if session is None or session.ended:
        return None
    with session.lock:
        answers = dict(session.answers)
    return {
        "key": session.key,
        "token": session.token,
        "replaying": session.replaying,
        "answers": answers,
        "loads": session is hub_replay._active,
    }


def _enter_hub_replay(
    key: str, token: Optional[str], replaying: bool, answers: dict, loads: bool
) -> None:
    from core.inference import hub_replay
    if hub_replay._install():
        session = hub_replay._Session(key, token, None)
        session.replaying, session.answers = replaying, answers
        hub_replay._mine.set(session)
        if loads:
            # For the loaders' pool threads, which carry no context.
            hub_replay._active = session


def _leave_hub_replay(known: Optional[dict]) -> None:
    """A load that started keeps the session and records it at its end. Any other call reports what it asked."""
    from core.inference import hub_replay

    session = hub_replay._mine.get(None)
    if known is None or session is None or session.handed_over:
        return
    session.ended = True
    if hub_replay._active is session:
        hub_replay._active = None
    with session.lock:
        asked = session.asked
        new = {key: answer for key, answer in session.answers.items() if key not in known}
    if asked:
        _server.ask(f"{__name__}:_note_hub_answers", new, asked)


def _hand_over_hub_replay() -> None:
    """The load now running in the worker holds the session, so no later call may carry it."""
    from core.inference import hub_replay

    session = hub_replay._mine.get(None)
    if session is not None:
        session.ended = True


def _note_hub_answers(answers: dict, asked: int) -> None:
    from core.inference import hub_replay
    session = hub_replay._mine.get(None)
    if session is not None:
        with session.lock:
            session.answers.update(answers)
            session.asked += asked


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
    """What the routes noted in memory for the backend. Times cross as ages, not clock values."""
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


class _RemoteState:
    """The child's loaded state: one object per load, for the server's identity checks."""

    placed_ordinal: Optional[int] = None


@dataclasses.dataclass(frozen = True)
class _RemoteLoad:
    error: Optional[str]


class _Pending:
    __slots__ = ("event", "ok", "value", "session", "context")

    def __init__(self, session: Any = None) -> None:
        self.event = threading.Event()
        self.ok = False
        self.value: Any = None
        self.session = session
        self.context = contextvars.copy_context()


class _Session:
    """One child process and the calls waiting on it; ``dead`` is set once, under ``lock``."""

    def __init__(self, proc: subprocess.Popen) -> None:
        self.proc = proc
        self.lock = threading.Lock()
        self.pending: dict[int, _Pending] = {}
        self.callbacks: dict[str, Callable[..., Any]] = {}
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
                            os.getcwd(),
                        ],
                        stdin = subprocess.PIPE,
                        stdout = subprocess.PIPE,
                        stderr = subprocess.PIPE,
                        # Where ``-m`` looks for modules first. ``main`` then moves to the server's directory.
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
                if message[0] == "ask":
                    # Off the reader thread: the answer may need the worker, or a lock held by a call to it.
                    threading.Thread(
                        target = self._answer,
                        args = (session, *message[1:]),
                        daemon = True,
                        name = "diffusion-worker-answer",
                    ).start()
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
        time.sleep(0.1)
        self._mark_dead(session, "exited")

    def _answer(
        self, session: _Session, ask_id: int, call_id: Optional[int], name: str, body: bytes
    ) -> None:
        with session.lock:
            call = session.pending.get(call_id)
            callback = session.callbacks.get(name)
            if not name.endswith(_GUARD_ARGS):
                session.callbacks.pop(name, None)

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
            elif callback is not None:
                fn = callback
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
        method: str,
        args: tuple = (),
        kwargs: Optional[dict[str, Any]] = None,
        session: Optional[_Session] = None,
    ) -> tuple[int, _Pending]:
        """``op``: "call" for a method of the backend, "own" for one of ``_Child``.
        ``session``: only that child will do; a dead one raises instead of starting another."""
        call_id, kwargs = next(self._ids), dict(kwargs or {})
        callbacks = {
            f"{call_id}:{name}": kwargs.pop(name)
            for name in _CALLBACK_ARGS
            if callable(kwargs.get(name))
        }
        # Pickled here, so an argument that cannot cross fails this call alone.
        body = pickle.dumps(
            (
                (*_request_state(), _hub_replay() if op == "call" else None),
                method,
                args,
                kwargs,
                tuple(callbacks),
            ),
            protocol = _PICKLE_PROTOCOL,
        )
        session = session or self._ensure_started()
        pending = _Pending(session)
        with session.lock:
            if session.dead is not None:
                raise DiffusionWorkerCrashed(session.dead)
            session.pending[call_id] = pending
            session.callbacks.update(callbacks)
        try:
            _write_frame(session.proc.stdin, self._send_lock, (op, call_id, body))
        except (OSError, ValueError) as exc:
            with session.lock:
                session.pending.pop(call_id, None)
            self._drop_callbacks(session, call_id, _CALLBACK_ARGS)
            raise DiffusionWorkerCrashed("The image worker is unreachable.") from exc
        return call_id, pending

    @staticmethod
    def _drop_callbacks(session: _Session, call_id: int, names: tuple[str, ...]) -> None:
        with session.lock:
            for name in names:
                session.callbacks.pop(f"{call_id}:{name}", None)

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

    def call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        call_id, pending = self.submit("call", method, args, kwargs)
        try:
            return self.result(pending)
        finally:
            names = _GUARD_ARGS if pending.ok else _CALLBACK_ARGS
            self._drop_callbacks(pending.session, call_id, names)

    def own(
        self,
        method: str,
        *args: Any,
        session: Optional[_Session] = None,
    ) -> Any:
        return self.result(self.submit("own", method, args, session = session)[1])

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
        _, pending = self._client.submit("own", "acquire", (self._name, blocking, timeout))
        if not self._client.result(pending):
            return False
        self._held = pending.session
        return True

    def release(self) -> None:
        held, self._held = self._held, None
        if held is None:
            raise RuntimeError("release unlocked lock")
        try:
            self._client.own("release", self._name, session = held)
        except DiffusionWorkerCrashed:
            pass

    def locked(self) -> bool:
        return self._client.own("locked", self._name)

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


def _signed_like(local: Callable[..., Any], fn: Callable[..., Any]) -> Callable[..., Any]:
    """``fn`` with ``local``'s signature: the routes read from it which options the engine takes."""
    fn.__name__ = local.__name__
    fn.__signature__ = inspect.signature(local)
    return fn


class DiffusionWorkerBackend:
    """Drop-in for ``DiffusionBackend`` in the server."""

    # No other attribute can be set: a value kept here would never reach the backend.
    __slots__ = ("_client", "_idle", "_holders", "_states", "_local_lock", "__weakref__")

    def __init__(
        self,
        client: Optional[DiffusionWorkerClient] = None,
        idle: Any = None,
    ) -> None:
        """``idle``: an unloaded backend. It says which methods exist and answers polls while no worker runs."""
        if idle is None:
            from core.inference.diffusion import DiffusionBackend
            idle = DiffusionBackend()
        self._idle = idle
        self._client = client or DiffusionWorkerClient(
            python_executable = os.environ.get("UNSLOTH_DIFFUSION_WORKER_PYTHON") or None
        )
        self._holders: list[threading.Event] = []
        self._states: dict[str, _RemoteState] = {}
        self._local_lock = threading.Lock()

    def __getattr__(self, name: str) -> Any:
        if name in _LOCKS:
            return _RemoteLock(self._client, name)
        if name in _NOT_OFFERED or (name.startswith("_") and name not in _PRIVATE_METHODS):
            raise AttributeError(name)
        local = getattr(self._idle, name)
        if not callable(local):
            raise AttributeError(name)

        def forward(*args: Any, **kwargs: Any) -> Any:
            if name in _IDLE_METHODS and self._client.ready is None:
                return local(*args, **kwargs)
            return self._client.call(name, *args, **kwargs)

        return _signed_like(local, forward)

    def _read(
        self,
        method: str,
        *args: Any,
        otherwise: Any = None,
    ) -> Any:
        """A value from the worker; ``otherwise`` when none is ready. Never starts one: routes read on the event loop."""
        session = self._client.ready
        if session is None:
            return otherwise
        try:
            return self._client.own(method, *args, session = session)
        except DiffusionWorkerCrashed:
            return otherwise

    @property
    def is_loaded(self) -> bool:
        return self._read("is_loaded", otherwise = False)

    @property
    def _state(self) -> Optional[_RemoteState]:
        found = self._read("state")
        if found is None:
            return None
        ident, ordinal = found
        state = self._states.setdefault(ident, _RemoteState())
        state.placed_ordinal = ordinal
        return state

    @property
    def _loading(self) -> Optional[_RemoteLoad]:
        found = self._read("loading")
        return None if found is None else _RemoteLoad(*found)

    def worker_memory(self, ordinal: Optional[int] = None) -> dict[str, Any]:
        """What the loaded model and the allocator hold in the worker, where this process cannot measure it."""
        return self._read("memory", ordinal, otherwise = _NO_MEMORY)

    def serves_account(self, account_id: str) -> bool:
        return self._read("serves_account", account_id, otherwise = False)

    def generation_in_flight(self) -> bool:
        return bool(self._holders)

    def generation_holder(self) -> Optional[object]:
        with self._local_lock:
            return self._holders[0] if self._holders else None

    def generation_waiter(self, cancel: threading.Event):
        return self._registered("generation_waiter", cancel)

    def generation_rider(self, cancel: threading.Event):
        return self._registered("generation_rider", cancel)

    def jump_slot_queue(self):
        return self._registered("jump_slot_queue", None)

    @contextmanager
    def _registered(self, scope: str, cancel: Optional[threading.Event]):
        # Waited for, so a Stop sent after this already sees it.
        _, entered = self._client.submit("own", "enter", (scope, cancel is not None))
        key = self._client.result(entered)
        call_id, pending = self._client.submit("own", "stay", (key,), session = entered.session)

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
    def begin_load(self) -> Callable[..., Any]:
        from core.inference.inference_gate import pauses_background_embedding
        def begin_load(*args: Any, **kwargs: Any) -> Any:
            _release_cached_vram()
            started = self._client.call("begin_load", *args, **kwargs)
            _hand_over_hub_replay()
            return started

        return pauses_background_embedding(_signed_like(self._idle.begin_load, begin_load))

    @property
    def generate(self) -> Callable[..., dict[str, Any]]:
        from core.inference.inference_gate import holds_inference
        def generate(**kwargs: Any) -> dict[str, Any]:
            return self._generate(**kwargs)

        return holds_inference(_signed_like(self._idle.generate, generate))

    @property
    def batch_race(self) -> Callable[..., dict]:
        from core.inference.inference_gate import holds_inference

        def batch_race(**kwargs: Any) -> dict:
            _release_cached_vram()
            return self._client.call("batch_race", **kwargs)

        return holds_inference(_signed_like(self._idle.batch_race, batch_race))

    def _generate(self, **kwargs: Any) -> dict[str, Any]:
        from core.inference.diffusion_families import DIFFUSION_CANCELLED_MSG
        from core.inference.generation_ticket import bind_generation_cancel

        cancel = _StopEvent()
        bind_generation_cancel(cancel)
        if cancel.is_set():
            raise RuntimeError(DIFFUSION_CANCELLED_MSG)
        with self._local_lock:
            self._holders.append(cancel)
        try:
            _release_cached_vram()
            call_id, pending = self._client.submit("call", "generate", (), kwargs)
            # The parent's ticket (Stop, a superseding load) sets ``cancel``; the child stops only this call.
            cancel.relay = lambda: self._client.cancel(call_id, pending)
            if cancel.is_set():
                cancel.relay()
            return self._client.result(pending)
        finally:
            with self._local_lock:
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
    from core.inference import gpu_residency, page_read_ahead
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
    invalidate_server = asking("utils.gpu_memory_events:invalidate_gpu_memory")

    def invalidate_gpu_memory(reason: str = "") -> int:
        invalidate_server(reason)
        return invalidate(reason)

    gpu_memory_events.invalidate_gpu_memory = invalidate_gpu_memory

    load_started = page_read_ahead.load_started
    load_started_in_server = asking("core.inference.page_read_ahead:load_started")

    def media_load_started(kind: str) -> None:
        # The server's page reader makes way for the load; the list of files is kept here.
        load_started_in_server(kind)
        load_started(kind)

    page_read_ahead.load_started = media_load_started
    return get_diffusion_backend()


def _load_target(spec: str) -> Any:
    module_name, _, attr = spec.partition(":")
    return getattr(importlib.import_module(module_name), attr)()


class _Child:
    """What the proxy asks for besides the backend's own methods."""

    def __init__(self, target: Any) -> None:
        self._target = target
        self._state_lock = threading.Lock()
        self._state: Callable[[], Any] = lambda: None
        self._state_ident = ""
        self._entered: dict[str, tuple[Any, _StopEvent]] = {}

    def is_loaded(self) -> bool:
        return self._target.is_loaded

    def state(self) -> Optional[tuple[str, Optional[int]]]:
        state = self._target._state
        if state is None:
            return None
        with self._state_lock:
            # Not ``id()``, which Python reuses, and held weakly, so an unloaded pipeline is freed.
            if self._state() is not state:
                self._state, self._state_ident = weakref.ref(state), uuid.uuid4().hex
            return self._state_ident, getattr(state, "placed_ordinal", None)

    def loading(self) -> Optional[tuple[Optional[str]]]:
        loading = self._target._loading
        return None if loading is None else (loading.error,)

    def serves_account(self, account_id: str) -> bool:
        from core.inference.diffusion_engine_router import _engine_serves_account
        return _engine_serves_account(self._target, account_id)

    def acquire(self, name: str, blocking: bool, timeout: float) -> bool:
        got = getattr(self._target, name).acquire(blocking, timeout)
        if got and name == "_generate_lock":
            _release_cached_vram()
        return got

    def release(self, name: str) -> None:
        getattr(self._target, name).release()

    def locked(self, name: str) -> bool:
        return getattr(self._target, name).locked()

    def enter(self, scope: str, signals: bool) -> str:
        stopped, key = _StopEvent(), uuid.uuid4().hex
        manager = getattr(self._target, scope)(*((stopped,) if signals else ()))
        manager.__enter__()
        self._entered[key] = manager, stopped
        return key

    def stay(self, key: str) -> bool:
        """Until the server leaves the scope or a Stop reaches it; whether a Stop did."""
        from core.inference.generation_ticket import bind_generation_cancel

        manager, stopped = self._entered.pop(key)
        over = threading.Event()
        bind_generation_cancel(over)
        stopped.relay = over.set
        if stopped.is_set():
            over.set()
        try:
            over.wait()
        finally:
            manager.__exit__(None, None, None)
        return stopped.is_set()

    def memory(self, ordinal: Optional[int]) -> dict[str, Any]:
        from core.inference import diffusion_memory, gpu_residency
        from core.inference.video import _pipeline_device_mib

        torch = sys.modules.get("torch")
        cuda = torch is not None and torch.cuda.is_initialized()
        reusable = diffusion_memory.cuda_reusable_cache_bytes(ordinal) if cuda else 0
        # An unload in this process waits for this lock before it empties the cache.
        with gpu_residency._sizing_lock:
            pipe = getattr(self._target._state, "pipe", None)
            return {
                "host_mib": diffusion_memory.pipeline_host_mib(pipe),
                "device_mib": _pipeline_device_mib(pipe, ordinal),
                "reusable_cache_mib": reusable >> 20,
                "reserved_bytes": _memory_stat("memory_reserved"),
            }


def _memory_stat(stat: str) -> list[int]:
    torch = sys.modules.get("torch")
    for name in ("cuda", "xpu"):
        device = getattr(torch, name, None)
        if device is not None and device.is_available():
            return [int(getattr(device, stat)(i)) for i in range(device.device_count())]
    return []


def _idle_cache_bytes() -> int:
    torch = sys.modules.get("torch")
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    if mps is not None and mps.is_available():
        return int(torch.mps.driver_allocated_memory()) - int(torch.mps.current_allocated_memory())
    pairs = zip(_memory_stat("memory_reserved"), _memory_stat("memory_allocated"))
    return max((reserved - used for reserved, used in pairs), default = 0)


def _release_cached_vram() -> None:
    """The other process is about to run a model and cannot reuse this allocator's cache."""
    try:
        if _idle_cache_bytes() >= _IDLE_CACHE_BYTES:
            from utils.hardware import clear_gpu_cache
            clear_gpu_cache()
    except Exception as exc:  # noqa: BLE001 - the run may still fit
        sys.stderr.write(f"image worker: could not release cached VRAM: {exc}\n")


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
    child = _Child(target)

    def run(op: str, call_id: int, body: bytes, ticket: GenerationTicket) -> None:
        try:
            (account, *state), method, args, kwargs, callbacks = pickle.loads(body)
            _call_id.set(call_id)
            _enter_request(*state)
            for key in callbacks:
                kwargs[key.partition(":")[2]] = functools.partial(server.ask, key)
            fn = getattr(child if op == "own" else target, method)

            known = None if state[-1] is None else dict(state[-1]["answers"])

            def invoke() -> Any:
                try:
                    with generation_ticket(ticket):
                        return fn(*args, **kwargs)
                finally:
                    _leave_hub_replay(known)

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
    target, directory = argv
    # A relative model path means the same file as in the server.
    os.chdir(directory)
    target = _load_target(target)
    try:
        serve(target, stdin, stdout)
    finally:
        # Exit without waiting on daemon threads still inside a render; the device is freed with the process.
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    # By its real name, so what it pickles resolves in the server too.
    importlib.import_module("core.inference.diffusion_worker").main(sys.argv[1:])
