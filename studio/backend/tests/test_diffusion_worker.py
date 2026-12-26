# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Torch image generation behind a process boundary: spawn, calls, cancel, crash, shutdown."""

import ast
import dataclasses
import importlib
import importlib.util
import inspect
import os
import re
import sys
import sysconfig
import textwrap
import threading
import time
import types
from pathlib import Path

import pytest

from core.inference import diffusion_worker
from core.inference.diffusion_conditioning import LocalizedEdit
from core.inference.diffusion_worker import (
    DiffusionWorkerBackend,
    DiffusionWorkerClient,
    DiffusionWorkerCrashed,
)
from core.inference.generation_ticket import GenerationTicket, generation_ticket
from utils.account_context import AccountContext, bind_account, reset_account

_FAKE = textwrap.dedent(
    """
    import contextlib
    import dataclasses
    import os
    import sys
    import threading
    import time

    from core.inference.generation_ticket import bind_generation_cancel
    from utils.account_context import current_account_id


    class Unpicklable(Exception):
        def __init__(self, a, b):
            super().__init__(f"{a}/{b}")


    @dataclasses.dataclass
    class Loading:
        repo_id: str
        on_load_ready: object = None
        error: object = None


    class Pipe:
        def __init__(self):
            import torch

            # 64 MiB that an unload gives back.
            self.components = {"vae": torch.nn.Linear(4096, 4096, bias=False)}


    class State:
        def __init__(self):
            self.placed_ordinal = 1

        def __reduce__(self):
            raise RuntimeError("pickled the pipeline")


    class Fake:
        def __init__(self):
            self._state = State()
            self._generate_lock = threading.Lock()
            self._generation_cancel_lock = threading.Lock()
            self._load_token = 1
            self._active_generate_account = None
            self._gen_cancel = None
            self.unloads = 0
            self.transition = False
            self.waiters = {}
            self.riders = {}
            self._replica_generate_cancels = {}
            self._loading = None

        @property
        def is_loaded(self):
            return True

        def status(self):
            return {"loaded": True, "pid": os.getpid(), "executable": sys.executable}

        def echo(self, *args, **kwargs):
            return args, kwargs

        def batch_race(self, **kwargs):
            return kwargs

        def boom(self):
            raise ValueError("bad request")

        def odd(self):
            raise Unpicklable(1, 2)

        def replaced(self):
            from core.inference.diffusion_families import DiffusionModelReplacedError, load_identity

            raise DiffusionModelReplacedError(load_identity("a", "b", "c"), load_identity("d", "e", "f"))

        def crash(self):
            sys.stderr.write("worker fell over\\n")
            sys.stderr.flush()
            os._exit(3)

        def offload(self):
            self._state.pipe = Pipe()

        def swap_state(self):
            # The old one is freed first, so the new one may take its address.
            self._state = None
            self._state = State()

        def generate(self, *, steps=200, sampler=None, shift=None, **_):
            from core.inference import finished_images

            cancel = threading.Event()
            bind_generation_cancel(cancel)
            if cancel.is_set():
                raise RuntimeError("Generation cancelled.")
            self._gen_cancel = cancel
            self._active_generate_account = current_account_id()
            try:
                finished = finished_images.current()
                if finished is not None:
                    for done in (["a"], ["a", "b"]):
                        finished.offer(done, lambda: {"images": list(done), "seeds": [1, 2, 3]})
                for step in range(steps):
                    if cancel.wait(0.01):
                        raise RuntimeError("Generation cancelled.")
                return {"images": ["ok"], "account": current_account_id()}
            finally:
                self._active_generate_account = None
                self._gen_cancel = None

        def cancel_generate(self, expected_account=None):
            cancel = self._gen_cancel
            if cancel is not None:
                cancel.set()
                return True
            # Mirrors DiffusionBackend: during a load or unload, Stop signals the queued waiters.
            if not self.transition or not self.waiters:
                return False
            for waiter in list(self.waiters):
                waiter.set()
            return True

        @contextlib.contextmanager
        def generation_waiter(self, cancel):
            with self._generation_cancel_lock:
                self.waiters[cancel] = current_account_id()
            try:
                yield
            finally:
                self.waiters.pop(cancel)

        @contextlib.contextmanager
        def generation_rider(self, cancel):
            self.riders[cancel] = current_account_id()
            try:
                yield
            finally:
                self.riders.pop(cancel)

        def stop_waiting_work(self, account=None):
            hit = [c for pool in (self.waiters, self.riders) for c, a in pool.items() if a == account]
            for cancel in hit:
                cancel.set()
            return bool(hit)

        def begin_load(self, repo_id, *, on_load_ready=None):
            self._loading = Loading(repo_id, on_load_ready)
            if repo_id == "bad":
                self._loading.error = "no such repo"
            elif on_load_ready is not None:
                on_load_ready("family-of-" + repo_id)
            return {"loaded": False}

        def resolved(self, path):
            return os.path.realpath(path)

        def running(self):
            return self._active_generate_account

        def is_jumped(self):
            return self.jumped

        def unload_count(self):
            return self.unloads

        def load_token(self):
            return self._load_token

        def unloading(self):
            return self._generation_cancel_lock.locked()

        def queue_for(self, account):
            self._replica_generate_cancels[threading.Event()] = account

        def scopes(self):
            from core.inference.diffusion_batched import oom_split_blocked
            from core.inference.diffusion_cuda_graph import current_batch_rows
            from core.inference.diffusion_families import _pinned_checkpoint

            return _pinned_checkpoint.get(), oom_split_blocked(), current_batch_rows()

        def account_values(self):
            from utils.account_context import current_account

            return dataclasses.asdict(current_account())

        def network(self):
            import socket
            import ssl

            return ssl.SSLContext.__module__, socket.create_connection.__module__

        def notes(self, repo_id, filename):
            from core.inference.diffusion_hub_evidence import cached_family
            from core.inference.diffusion_preview import preview_watched

            now = time.monotonic()
            return cached_family(repo_id, filename), preview_watched("image", now - 60, now)

        def redact(self, text):
            from utils.native_path_leases import redact_native_paths

            return redact_native_paths(text)

        def cache_only(self):
            from core.inference.diffusion_lora import _CACHE_ONLY

            return _CACHE_ONLY.get()

        def hub(self):
            from utils.hf_cache_settings import get_hf_cache_paths

            offline = [os.environ.get(n) for n in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")]
            return str(get_hf_cache_paths().hub_cache), offline

        def planned_ordinal(self):
            from core.inference.diffusion_device import _PLANNED_ORDINAL, _UNPLANNED

            planned = _PLANNED_ORDINAL.get()
            return "unplanned" if planned is _UNPLANNED else planned

        def reserve_slot_turn(self):
            return object()

        def set_transition(self, value):
            self.transition = value

        def waiter_count(self):
            return len(self.waiters)

        @contextlib.contextmanager
        def jump_slot_queue(self):
            self.jumped = True
            try:
                yield
            finally:
                self.jumped = False

        def unload(self, *, only_if=None, **kwargs):
            with self._generation_cancel_lock:
                if only_if is not None and not only_if():
                    return None
                self.unloads += 1
                return {"unloads": self.unloads, **kwargs}


    def make():
        return Fake()
    """
)


@pytest.fixture
def fake_dir(tmp_path):
    (tmp_path / "fake_diffusion_target.py").write_text(_FAKE)
    return tmp_path


def _client(fake_dir, **kwargs):
    env = dict(os.environ)
    # The packages too, for an interpreter that is not in this venv.
    env["PYTHONPATH"] = os.pathsep.join([str(fake_dir), sysconfig.get_paths()["purelib"]])
    return DiffusionWorkerClient(target = "fake_diffusion_target:make", env = env, **kwargs)


def _proxy(fake_dir, **kwargs):
    """A proxy whose worker is up: until then ``idle`` answers the polls."""
    spec = importlib.util.spec_from_file_location(
        "fake_diffusion_idle", fake_dir / "fake_diffusion_target.py"
    )
    fake = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fake)
    proxy = DiffusionWorkerBackend(_client(fake_dir, **kwargs), idle = fake.make())
    proxy._client.call("status")
    return proxy


@pytest.fixture
def backend(fake_dir, monkeypatch):
    # Dataclasses look their module up by name.
    monkeypatch.setitem(sys.modules, "fake_diffusion_idle", types.ModuleType("fake_diffusion_idle"))
    proxy = _proxy(fake_dir)
    yield proxy
    proxy.shutdown()


def _wait_dead(pid, timeout = 10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except OSError:
            return True
        time.sleep(0.05)
    return False


def test_calls_run_in_a_separate_process(backend):
    status = backend.status()
    assert status["loaded"] is True
    assert status["pid"] != os.getpid()
    assert backend.is_loaded is True


def test_worker_uses_the_given_python(fake_dir, tmp_path):
    if sys.platform == "win32":
        pytest.skip("symlinked interpreter")
    link = tmp_path / "other-venv-python"
    link.symlink_to(sys.executable)
    proxy = _proxy(fake_dir, python_executable = str(link))
    try:
        assert proxy.status()["executable"] == str(link)
    finally:
        proxy.shutdown()


def test_arguments_and_results_cross_the_boundary(backend):
    from PIL import Image

    image = Image.new("RGB", (8, 4), (10, 20, 30))
    edit = LocalizedEdit(mode = "mask", image = "abc")
    args, kwargs = backend.echo(image, localized_edit = edit)
    assert args[0].size == (8, 4) and args[0].getpixel((0, 0)) == (10, 20, 30)
    assert kwargs["localized_edit"] == edit


class _OnlyHere:
    pass


def test_an_argument_the_worker_cannot_import_fails_only_that_call(backend):
    pid = backend.status()["pid"]
    with pytest.raises(Exception, match = "No module named|_OnlyHere"):
        backend.echo(_OnlyHere())
    with pytest.raises(Exception):
        backend.echo(lambda: None)
    assert backend.status()["pid"] == pid


def test_backend_errors_keep_their_type(backend):
    with pytest.raises(ValueError, match = "bad request"):
        backend.boom()
    with pytest.raises(RuntimeError, match = "Unpicklable: 1/2"):
        backend.odd()


def test_a_replaced_model_error_keeps_its_type(backend):
    from core.inference.diffusion_families import DiffusionModelReplacedError

    # The image routes retry or answer 409 on this class.
    with pytest.raises(DiffusionModelReplacedError, match = "expected 'a', loaded 'd'"):
        backend.replaced()


def test_live_state_comes_back_as_a_stable_reference(backend):
    seen = [backend._state]
    assert seen[0] and backend._state is seen[0]
    # /images/segment and the prompt enhancer pin their work to this card.
    assert seen[0].placed_ordinal == 1
    for _ in range(20):
        backend.swap_state()
        assert all(backend._state is not old for old in seen)
        seen.append(backend._state)


def test_forwarded_methods_keep_the_backend_signature(backend):
    # routes/inference.py offers sampler, shift and friends only when the engine's signature names them.
    params = inspect.signature(backend.generate).parameters
    assert {"steps", "sampler", "shift"} <= set(params)
    assert params["steps"].default == 200
    assert list(inspect.signature(backend.cancel_generate).parameters) == ["expected_account"]


def test_generation_runs_as_the_calling_account(backend):
    token = bind_account(AccountContext("acct-7", "seven"))
    try:
        result = backend.generate(steps = 1)
    finally:
        reset_account(token)
    assert result == {"images": ["ok"], "account": "acct-7"}


def _start_generate(backend, ticket = None):
    out = {}

    def run():
        try:
            if ticket is None:
                out["result"] = backend.generate(steps = 2000)
            else:
                with generation_ticket(ticket):
                    out["result"] = backend.generate(steps = 2000)
        except BaseException as exc:  # noqa: BLE001
            out["error"] = exc

    thread = threading.Thread(target = run)
    thread.start()
    deadline = time.monotonic() + 10
    while not backend.generation_in_flight() and time.monotonic() < deadline:
        time.sleep(0.01)
    while backend.running() is None and time.monotonic() < deadline:
        time.sleep(0.01)
    return thread, out


def test_accounts_cross_as_plain_values(backend, monkeypatch):
    # The class has slots on Python 3.10+ only, and its pickle then does not load on the other side.
    monkeypatch.setattr(
        AccountContext,
        "__reduce_ex__",
        lambda self, protocol: pytest.fail("pickled the class"),
        raising = False,
    )
    account = AccountContext("acct-7", "seven", load_policy = "loaded", key_id = 3)
    token = bind_account(account)
    try:
        assert backend.generate(steps = 1)["account"] == "acct-7"
        assert backend.account_values() == dataclasses.asdict(account)
    finally:
        reset_account(token)


def test_stop_ticket_cancels_the_generation_in_the_worker(backend):
    ticket = GenerationTicket()
    thread, out = _start_generate(backend, ticket)
    assert backend.generation_holder() is not None
    ticket.stop()
    thread.join(10)
    assert not thread.is_alive()
    assert "cancelled" in str(out.get("error"))
    assert not backend.generation_in_flight()
    assert backend.generation_holder() is None


def test_a_ticket_stopped_before_the_render_stops_it(backend):
    # The first call is slow enough to hide a Stop that arrives late.
    backend.generate(steps = 0)
    ticket = GenerationTicket()
    ticket.stop()
    with generation_ticket(ticket), pytest.raises(RuntimeError, match = "cancelled"):
        backend.generate(steps = 0)


def test_the_worker_uses_the_servers_network_setup(fake_dir, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_NATIVE_TLS", "1")
    proxy = _proxy(fake_dir)
    try:
        tls, connect = proxy.network()
    finally:
        proxy.shutdown()
    assert tls.startswith("truststore")
    assert connect == "utils.happy_eyeballs"


def test_a_relative_path_names_the_same_file_in_the_worker(fake_dir, tmp_path, monkeypatch):
    # A folder that would hide the backend's modules, if the worker imported from here.
    (tmp_path / "work" / "core").mkdir(parents = True)
    (tmp_path / "work" / "core" / "__init__.py").write_text("raise ImportError('wrong core')")
    (tmp_path / "work" / "model.safetensors").write_text("weights")
    monkeypatch.chdir(tmp_path / "work")
    proxy = _proxy(fake_dir)
    try:
        assert proxy.resolved("model.safetensors") == str(Path("model.safetensors").resolve())
    finally:
        proxy.shutdown()


def test_cancel_generate_reaches_the_worker(backend):
    thread, out = _start_generate(backend)
    assert backend.cancel_generate() is True
    thread.join(10)
    assert "cancelled" in str(out.get("error"))


def test_stop_during_a_transition_reaches_a_queued_waiter(backend):
    stopped = threading.Event()
    with backend.generation_waiter(stopped):
        assert backend.waiter_count() == 1
        backend.set_transition(True)
        assert backend.cancel_generate() is True
        assert stopped.wait(5)
    deadline = time.monotonic() + 5
    while backend.waiter_count() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert backend.waiter_count() == 0


def test_leaving_a_waiter_unregisters_it_without_signalling(backend):
    stopped = threading.Event()
    with backend.generation_waiter(stopped):
        pass
    deadline = time.monotonic() + 5
    while backend.waiter_count() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert backend.waiter_count() == 0
    backend.set_transition(True)
    assert backend.cancel_generate() is False
    assert not stopped.is_set()


def test_a_stop_before_leaving_a_waiter_shows_on_return(backend):
    backend.set_transition(True)
    for _ in range(20):
        stopped = threading.Event()
        with backend.generation_waiter(stopped):
            assert backend.cancel_generate() is True
        assert stopped.is_set()
        assert backend.waiter_count() == 0


def test_a_waiter_and_a_rider_belong_to_the_calling_account(backend):
    for scope in (backend.generation_waiter, backend.generation_rider):
        stopped = threading.Event()
        token = bind_account(AccountContext("acct-7", "seven"))
        try:
            with scope(stopped):
                assert backend.stop_waiting_work("someone-else") is False
                assert backend.stop_waiting_work("acct-7") is True
                assert stopped.wait(5)
        finally:
            reset_account(token)


def test_load_ready_callback_runs_in_the_server(backend):
    seen, done = [], threading.Event()

    def ready(family):
        seen.append((family, os.getpid()))
        done.set()

    assert backend.begin_load("repo", on_load_ready = ready) == {"loaded": False}
    assert done.wait(5)
    assert seen == [("family-of-repo", os.getpid())]
    assert backend._client._session.callbacks == {}


def test_a_failed_load_with_a_callback_still_reports_its_error(backend, fake_dir, monkeypatch):
    monkeypatch.syspath_prepend(str(fake_dir))
    backend.begin_load("bad", on_load_ready = lambda family: None)
    assert backend._loading.error == "no such repo"
    backend.begin_load("bad", on_load_ready = lambda family: None)


def test_request_scopes_reach_the_worker(backend):
    from core.inference.diffusion_batched import no_oom_split
    from core.inference.diffusion_cuda_graph import batch_rows
    from core.inference.diffusion_families import pin_checkpoint

    with pin_checkpoint("model-Q4.gguf"), no_oom_split(), batch_rows(2):
        assert backend.scopes() == (("model-Q4.gguf",), True, (2, False))
    assert backend.scopes() == (None, False, None)


def test_a_card_pinned_to_none_is_not_unplanned(backend):
    from core.inference.diffusion_device import _PLANNED_ORDINAL

    assert backend.planned_ordinal() == "unplanned"
    token = _PLANNED_ORDINAL.set(None)
    try:
        assert backend.planned_ordinal() is None
    finally:
        _PLANNED_ORDINAL.reset(token)


def test_what_the_routes_noted_reaches_the_worker(backend, monkeypatch):
    from core.inference import diffusion_hub_evidence, diffusion_preview

    monkeypatch.setattr(diffusion_hub_evidence, "_HEADER_VERDICTS", {})
    monkeypatch.setattr(diffusion_preview, "_last_watch", {})
    pick = ("owner/finetune", "model.safetensors")
    assert backend.notes(*pick) == (None, False)
    diffusion_hub_evidence._remember(*pick, "sdxl")
    diffusion_preview.note_preview_watch("image")
    assert backend.notes(*pick) == ("sdxl", True)
    diffusion_preview.note_preview_watch("image", now = time.monotonic() - 30)
    assert backend.notes(*pick) == ("sdxl", False)


def test_the_worker_redacts_the_servers_private_paths(backend, monkeypatch):
    from utils import native_path_leases
    monkeypatch.setattr(native_path_leases, "_NATIVE_PATH_REDACTIONS", ["/home/someone/model"])
    assert backend.redact("no such file: /home/someone/model") == "no such file: <native_path>"


def test_cached_only_loras_reach_the_worker(backend):
    from core.inference.diffusion_lora import cache_only_loras
    with cache_only_loras():
        assert backend.cache_only() is True
    assert backend.cache_only() is False


def test_a_changed_cache_folder_reaches_a_running_worker(backend, monkeypatch, tmp_path):
    from utils import hf_cache_settings

    pid = backend.status()["pid"]
    for name in ("one", "two"):
        hub = tmp_path / name / "hub"
        monkeypatch.setitem(hf_cache_settings._EXPLICIT_CACHE_ENV, "HF_HUB_CACHE", str(hub))
        hf_cache_settings._invalidate_cache_views()
        assert backend.hub()[0] == str(hub.resolve())
    assert backend.status()["pid"] == pid


def test_a_worker_started_in_an_offline_guard_is_not_offline_for_life(fake_dir, monkeypatch):
    from utils.utils import force_hf_offline
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(name, raising = False)
    with force_hf_offline():
        proxy = _proxy(fake_dir)
        try:
            assert proxy.hub()[1] == [None, None]
        finally:
            proxy.shutdown()


@pytest.mark.parametrize("reserved, flushes", [(2 << 30, 2), (64 << 20, 0)])
def test_the_servers_unused_vram_is_released_first(backend, monkeypatch, reserved, flushes):
    import utils.hardware

    stats = {"memory_reserved": [reserved], "memory_allocated": [0]}
    monkeypatch.setattr(diffusion_worker, "_memory_stat", stats.__getitem__)
    flushed = []
    monkeypatch.setattr(utils.hardware, "clear_gpu_cache", lambda: flushed.append(True))
    backend.generate(steps = 1)
    backend.begin_load("repo")
    assert len(flushed) == flushes


@pytest.mark.parametrize("driver, flushes", [(3 << 30, 1), ((1 << 30) + (64 << 20), 0)])
def test_unused_metal_memory_is_released_too(monkeypatch, driver, flushes):
    torch = pytest.importorskip("torch")
    import utils.hardware

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: driver)
    monkeypatch.setattr(torch.mps, "current_allocated_memory", lambda: 1 << 30)
    flushed = []
    monkeypatch.setattr(utils.hardware, "clear_gpu_cache", lambda: flushed.append(True))
    diffusion_worker._release_cached_vram()
    assert len(flushed) == flushes


def test_images_finished_before_a_stop_are_saved_by_the_server(backend):
    from core.inference import finished_images

    saved = []

    def save(result, indices, seconds):
        for index in indices:
            saved.append((index, result["images"][index], result["seeds"][index]))
            if len(saved) == 2:
                ticket.stop()
            yield {"id": str(index)}

    finished, ticket = finished_images.FinishedImages(save, None), GenerationTicket()
    with finished_images.collecting(finished), generation_ticket(ticket):
        with pytest.raises(RuntimeError, match = "cancelled"):
            backend.generate(steps = 2000)
    finished.wait()
    assert saved == [(0, "a", 1), (1, "b", 2)]


def test_loads_and_renders_pause_the_servers_embedding(backend, monkeypatch):
    from core.rag import conversation_archive

    paused = []
    monkeypatch.setattr(conversation_archive, "_pause_prewarm", lambda: paused.append(True))
    backend.generate(steps = 1)
    assert len(paused) == 1
    backend.begin_load("repo")
    assert len(paused) == 2


def test_account_check_reads_the_worker_queues(backend):
    from core.inference.diffusion_engine_router import _engine_serves_account

    assert _engine_serves_account(backend, "acct-7") is False
    backend.queue_for("acct-7")
    assert _engine_serves_account(backend, "acct-7") is True
    assert _engine_serves_account(backend, "someone-else") is False


def test_live_turn_tokens_are_not_offered(backend):
    # routes/inference.py then polls generation_holder() instead of reserving a turn.
    assert getattr(backend, "reserve_slot_turn", None) is None


def test_crash_fails_the_call_and_the_next_call_respawns(backend):
    first_pid = backend.status()["pid"]
    thread, out = _start_generate(backend)
    with pytest.raises(DiffusionWorkerCrashed, match = "exit code 3") as info:
        backend.crash()
    assert "worker fell over" in str(info.value)
    thread.join(10)
    assert isinstance(out.get("error"), DiffusionWorkerCrashed)
    assert not backend.generation_in_flight()
    assert backend.status()["pid"] != first_pid


def test_shutdown_kills_the_worker_and_fails_waiting_calls(backend):
    pid = backend.status()["pid"]
    thread, out = _start_generate(backend)
    backend.shutdown()
    thread.join(10)
    assert isinstance(out.get("error"), DiffusionWorkerCrashed)
    assert _wait_dead(pid)


def test_worker_exits_when_the_server_goes_away(fake_dir):
    client = _client(fake_dir)
    pid = client.call("status")["pid"]
    # The server dying closes the pipe; the worker must not outlive it.
    client._session.proc.stdin.close()
    assert _wait_dead(pid)


def test_unload_guard_runs_under_the_workers_locks(backend):
    entered, joined = threading.Event(), threading.Event()

    def join_queue():
        entered.wait(10)
        # Blocks in the worker on the lock the unload holds, and must not block the guard's own reads.
        with backend.generation_waiter(threading.Event()):
            joined.set()

    waiter = threading.Thread(target = join_queue)
    waiter.start()

    def guard():
        entered.set()
        assert not joined.wait(0.5)
        assert backend.unloading()
        return backend.load_token() == 1

    assert backend.unload(only_if = guard, expected_account = "a")["unloads"] == 1
    waiter.join(10)
    assert joined.is_set()
    assert backend.unload(only_if = lambda: False) is None
    assert backend.unload_count() == 1
    assert backend._client._session.callbacks == {}


def test_an_error_in_the_unload_guard_reaches_the_caller(backend):
    def guard():
        raise ValueError("not yours")

    with pytest.raises(ValueError, match = "not yours"):
        backend.unload(only_if = guard)
    assert backend.unload_count() == 0


def test_the_generation_lock_is_the_workers(backend):
    lock = backend._generate_lock
    assert lock.acquire(blocking = False)
    assert not backend._generate_lock.acquire(blocking = False)
    assert not lock.acquire(timeout = 0.05)
    lock.release()
    with lock:
        assert lock.locked()
    assert not lock.locked()


def test_releasing_a_crashed_workers_lock_is_a_no_op(backend):
    lock = backend._generate_lock
    assert lock.acquire()
    with pytest.raises(DiffusionWorkerCrashed):
        backend.crash()
    lock.release()
    assert backend._client.pid is None


def test_a_follow_up_pass_jumps_the_workers_queue(backend):
    with backend.jump_slot_queue():
        assert backend.is_jumped() is True
    assert backend.is_jumped() is False


def test_the_workers_model_is_sized_in_the_worker(backend):
    pytest.importorskip("torch")
    assert backend.worker_memory()["host_mib"] == 0
    backend.offload()
    memory = backend.worker_memory(0)
    assert memory["host_mib"] == 64 and memory["device_mib"] == 0
    assert set(memory) == set(diffusion_worker._NO_MEMORY)


def test_rocm_dll_directories_are_registered_and_kept(monkeypatch):
    from utils import cpu_threads, happy_eyeballs, meta_init, native_tls, sentencepiece_guard
    from utils import torch_device_probe

    for module, name in (
        (native_tls, "activate_native_tls"),
        (happy_eyeballs, "activate_happy_eyeballs"),
        (meta_init, "install_on_import"),
        (sentencepiece_guard, "disable_sentencepiece_on_windows"),
        (cpu_threads, "install_openblas_runtime_cap"),
    ):
        monkeypatch.setattr(module, name, lambda: None)
    monkeypatch.setattr(torch_device_probe, "_rocm_dll_directories", lambda: ["a", "gone", "b"])
    monkeypatch.setattr(diffusion_worker, "_dll_handles", [])

    def add(directory):
        if directory == "gone":
            raise OSError(directory)
        return f"handle-{directory}"

    monkeypatch.setattr(os, "add_dll_directory", add, raising = False)
    diffusion_worker._bootstrap()
    assert diffusion_worker._dll_handles == ["handle-a", "handle-b"]


def test_the_worker_does_not_get_the_file_grant_secret(fake_dir, monkeypatch):
    from utils.native_path_leases import LEASE_SECRET_ENV
    monkeypatch.setenv(LEASE_SECRET_ENV, "secret")
    assert LEASE_SECRET_ENV not in _client(fake_dir)._child_env()


def test_lookups_and_idle_polls_do_not_wait_for_a_worker(fake_dir):
    from core.inference.diffusion import DiffusionBackend
    from core.inference.diffusion_engine_router import _engine_serves_account

    # Slow to start, so anything that waits for the worker shows.
    (fake_dir / "slow_target.py").write_text(
        "import time\n"
        "import fake_diffusion_target\n"
        "def make():\n"
        "    time.sleep(3)\n"
        "    return fake_diffusion_target.make()\n"
    )
    env = {**os.environ, "PYTHONPATH": str(fake_dir)}
    client = DiffusionWorkerClient(target = "slow_target:make", env = env)
    proxy = DiffusionWorkerBackend(client, idle = DiffusionBackend())

    def poll():
        assert not proxy.is_loaded
        assert proxy._state is None and proxy._loading is None
        assert proxy.status()["loaded"] is False
        assert proxy.load_progress()["phase"] is None
        assert proxy.generate_progress()["active"] is False
        assert tuple(proxy.loading_repo_ids()) == ()
        assert proxy.cancel_generate(expected_account = "a") is False
        assert not _engine_serves_account(proxy, "a")
        assert proxy.worker_memory(0) == diffusion_worker._NO_MEMORY
        assert "prompt" in inspect.signature(proxy.generate).parameters
        assert "on_load_ready" in inspect.signature(proxy.begin_load).parameters
        assert callable(proxy._generate_lock.acquire)
        with pytest.raises(AttributeError):
            proxy.no_such_thing

    try:
        poll()
        assert client.pid is None
        starting = threading.Thread(target = proxy._client.call, args = ("echo",))
        starting.start()
        while client.pid is None:
            time.sleep(0.01)
        started = time.monotonic()
        poll()
        assert client.ready is None and time.monotonic() - started < 2
        starting.join(30)
        assert proxy.is_loaded and proxy.status()["loaded"] is True
    finally:
        proxy.shutdown()


def test_a_dead_workers_holder_leaves_the_new_workers_lock_alone(backend):
    old = backend._generate_lock
    assert old.acquire()
    with pytest.raises(DiffusionWorkerCrashed):
        backend.crash()
    new = backend._generate_lock
    assert new.acquire()
    old.release()
    assert new.locked()
    new.release()
    assert not new.locked()


def test_get_diffusion_backend_returns_the_worker_proxy(monkeypatch):
    import core.inference.diffusion as diffusion
    import core.inference.diffusion_worker as worker

    monkeypatch.setenv("UNSLOTH_DIFFUSION_WORKER", "1")
    monkeypatch.setattr(worker, "_worker_backend", None)
    proxy = diffusion.get_diffusion_backend()
    try:
        assert type(proxy).__name__ == "DiffusionWorkerBackend"
        assert diffusion.get_diffusion_backend() is proxy
        assert proxy.is_loaded is False
        idle = proxy.status()
        assert idle["loaded"] is False and proxy._client.pid is None
        assert proxy._client.call("status") == idle
        assert proxy.status() == idle
        assert {"sampler", "sd_controls", "shift", "live_preview", "mask_blur"} <= set(
            inspect.signature(proxy.generate).parameters
        )
        assert proxy._client.pid not in (None, os.getpid())
    finally:
        proxy.shutdown()
        monkeypatch.setattr(worker, "_worker_backend", None)


@pytest.fixture
def real_backend(monkeypatch):
    import core.inference.diffusion as diffusion
    import core.inference.diffusion_worker as worker

    monkeypatch.setenv("UNSLOTH_DIFFUSION_WORKER", "1")
    monkeypatch.setattr(worker, "_worker_backend", None)
    proxy = diffusion.get_diffusion_backend()
    yield proxy
    proxy.shutdown()


def test_unload_checks_the_servers_accounts(real_backend, monkeypatch):
    from core.inference.gpu_arbiter import GpuBusyForAnotherAccountError
    from hub.services.models import account_access

    checked = []
    monkeypatch.setattr(
        account_access,
        "require_resident_control",
        lambda modality, reference = None: checked.append(
            (modality, account_access.current_account_id())
        ),
    )
    token = bind_account(AccountContext("acct-7", "seven"))
    try:
        assert real_backend.unload(expected_account = "acct-7")["loaded"] is False
        assert checked == [("diffusion", "acct-7")]
        monkeypatch.setattr(account_access, "foreign_slot_holders", lambda *_: True)
        with pytest.raises(GpuBusyForAnotherAccountError):
            real_backend.unload(expected_account = "acct-7")
    finally:
        reset_account(token)


def test_a_running_generation_holds_the_servers_slot(real_backend):
    from hub.services.models import account_access

    real_backend._client.call("status")
    session = real_backend._client._session
    riders = [("rider", lambda: False)]
    with account_access.slot_riders(riders):
        real_backend._client._enter_slot(session, "t", "diffusion")
    me = account_access.current_account_id()
    assert account_access.foreign_slot_holders("diffusion", me)
    # A worker that dies mid-render leaves no holder behind.
    real_backend.shutdown()
    assert not account_access.foreign_slot_holders("diffusion", me)
    assert not account_access._generation_holders.get("diffusion")


def test_idle_probes_see_the_servers_activity(tmp_path):
    from core.inference import diffusion_gc_settle

    (tmp_path / "idle_target.py").write_text(
        textwrap.dedent(
            """
            import time

            from core.inference import diffusion_vae_fold_race as race
            from core.inference.diffusion_worker import child_backend


            class Idle:
                def idle_look(self):
                    return race.studio_busy(), time.monotonic() - race._last_request()


            def make():
                child_backend()
                return Idle()
            """
        )
    )
    client = DiffusionWorkerClient(
        target = "idle_target:make", env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    )
    proxy = DiffusionWorkerBackend(client)
    try:
        assert proxy._client.call("idle_look")[0] is False
        diffusion_gc_settle._work_begin()
        try:
            busy, quiet = proxy._client.call("idle_look")
        finally:
            diffusion_gc_settle._work_end()
        assert busy is True and quiet < 5
        assert proxy._client.call("idle_look")[0] is False
    finally:
        proxy.shutdown()


def test_every_public_method_is_offered_with_its_signature():
    from core.inference.diffusion import DiffusionBackend

    local, proxy = DiffusionBackend(), DiffusionWorkerBackend()
    for name in dir(local):
        if name.startswith("_") or name in diffusion_worker._NOT_OFFERED:
            continue
        if callable(getattr(local, name)) and name not in vars(DiffusionWorkerBackend):
            assert inspect.signature(getattr(proxy, name)) == inspect.signature(
                getattr(local, name)
            )
    for name in ("generate", "begin_load", *diffusion_worker._PRIVATE_METHODS):
        assert inspect.signature(getattr(proxy, name)) == inspect.signature(getattr(local, name))
    assert proxy._client.pid is None


# Files whose ``backend`` or ``engine`` is not the proxy: they run in the worker or hold another engine.
_NOT_THE_PROXY = {
    "diffusion.py",
    "diffusion_batch_idle_race.py",
    "diffusion_batch_quality.py",
    "diffusion_hires.py",
    "diffusion_minimax_h3_image_batch_race.py",
    "diffusion_replica_worker.py",
    "diffusion_vae_fold_race.py",
    "diffusion_worker.py",
    "hub_replay.py",
    "mlx_diffusion_backend.py",
    "sd_cpp_backend.py",
    "sd_cpp_replicas.py",
}


def _private_reads(tree):
    """(receiver, name) of each ``x._name`` and ``getattr(x, "_name")``."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            yield ast.unparse(node.value), node.attr
        elif (
            isinstance(node, ast.Call)
            and getattr(node.func, "id", None) in ("getattr", "hasattr")
            and [type(a) for a in node.args[1:2]] == [ast.Constant]
        ):
            yield ast.unparse(node.args[0]), node.args[1].value


def test_the_server_uses_no_private_name_the_proxy_does_not_offer():
    from core.inference.diffusion import DiffusionBackend

    # A name that is not offered often reads as "nothing there": the readers use a default or catch the error.
    offered = {"_state", "_loading"} | diffusion_worker._LOCKS | diffusion_worker._PRIVATE_METHODS
    receivers = re.compile(
        r"engine|backend|media_backend|get_diffusion_backend\(\)|get_active_diffusion_engine\(\)"
        r"|_media_engine\(.*\)|engine_if_imported\(.*\)"
    )
    local, used = DiffusionBackend(), {}
    root = Path(diffusion_worker._BACKEND_PATH)
    for folder in ("core", "hub", "routes", "utils"):
        for path in (root / folder).rglob("*.py"):
            source = path.read_text(encoding = "utf-8")
            if path.name in _NOT_THE_PROXY or "tests" in path.parts or "iffusion" not in source:
                continue
            for receiver, name in _private_reads(ast.parse(source)):
                if (
                    re.match("_[a-z]", name)
                    and hasattr(local, name)
                    and receivers.fullmatch(receiver)
                ):
                    used.setdefault(name, set()).add(path.name)
    # ``_engine_serves_account`` reads this one in the worker, through ``serves_account``.
    assert used.pop("_active_generate_account") == {"diffusion_engine_router.py"}
    assert used.keys() == offered, used


def test_any_scope_of_the_backends_modules_crosses():
    import contextvars

    from core.inference import diffusion_bg_compile, diffusion_memory, diffusion_prequant
    from core.inference import diffusion_engine_router

    scopes = {
        ("core.inference.diffusion_bg_compile", "_AUXILIARY"): diffusion_bg_compile._AUXILIARY,
        ("core.inference.diffusion_memory", "_BUDGET_SCOPE"): diffusion_memory._BUDGET_SCOPE,
        ("core.inference.diffusion_prequant", "_LOCAL_FILES_ONLY"): (
            diffusion_prequant._LOCAL_FILES_ONLY
        ),
    }

    def collect():
        assert diffusion_worker._request_scopes() == {}
        for var in scopes.values():
            var.set(None)
        diffusion_engine_router.before_engine_switch.set(lambda: None)
        return diffusion_worker._request_scopes()

    assert contextvars.Context().run(collect) == dict.fromkeys(scopes)


def test_what_a_load_asks_about_the_other_models_is_answered_by_the_server(tmp_path, monkeypatch):
    from core.inference import gpu_residency, page_read_ahead, windows_free_pages

    (tmp_path / "asking_target.py").write_text(
        textwrap.dedent(
            """
            from core.inference import diffusion_device, page_read_ahead, windows_free_pages
            from core.inference import diffusion_gguf_dense_cache as cache
            from core.inference.diffusion_worker import child_backend


            class Asking:
                def headroom(self):
                    return cache._chat_headroom_bytes()

                def freed(self):
                    return diffusion_device._outgoing_vram_bytes()

                def in_use(self):
                    return windows_free_pages.models_in_use()

                def load_started(self):
                    page_read_ahead.load_started("images")
                    return page_read_ahead._latest.kind


            def make():
                child_backend()
                return Asking()
            """
        )
    )
    monkeypatch.setattr(gpu_residency, "shared_metal_headroom_bytes", lambda: 5 << 30)
    monkeypatch.setattr(gpu_residency, "media_load_frees_vram_mib", lambda: {1: 2048})
    monkeypatch.setattr(windows_free_pages, "models_in_use", lambda: ["chat/model"])
    monkeypatch.setattr(page_read_ahead, "_latest", None)
    monkeypatch.setattr(page_read_ahead, "_reader", None)
    client = DiffusionWorkerClient(
        target = "asking_target:make", env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    )
    try:
        assert client.call("headroom") == 5 << 30
        assert client.call("freed") == {1: 2048 << 20}
        assert client.call("in_use") == ["chat/model"]
        assert client.call("load_started") == "images"
        assert page_read_ahead._latest.kind == "images"
    finally:
        client.shutdown()


def test_the_backend_reads_no_server_state_nobody_sorted():
    # What these modules keep in memory is the server's. A read is asked of the server, or safe in the worker.
    asked = {name for _, name in diffusion_worker._SERVER_CALLS} | {
        "outgoing_host_mib",
        "media_generation_slot",
    }
    safe = {
        "DIFFUSION",
        "GpuBusyForAnotherAccountError",
        "managed_account",  # the account of the call
        "model_visible",  # the database
        "current_policy",  # the database
        "wait_for_sizing",  # this process' own sizing reads
        "inference_holders",  # its idle work is off, or asks ``studio_busy`` too
        "batch_max",  # the environment
        "_split",
        "_drop_tracebacks",
    }
    modules = {
        "gpu_arbiter",
        "gpu_residency",
        "account_access",
        "conversation_archive",
        "image_request_batching",
    }
    in_the_server = {
        "diffusion_detailer.py",
        "diffusion_engine_router.py",
        "diffusion_segment.py",
        "diffusion_worker.py",
    }
    read = set()
    for path in (Path(diffusion_worker._BACKEND_PATH) / "core" / "inference").glob("diffusion*.py"):
        if path.name in in_the_server:
            continue
        tree, aliases = ast.parse(path.read_text(encoding = "utf-8")), set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if (node.module or "").rpartition(".")[2] in modules:
                    read |= {name.name for name in node.names}
                aliases |= {n.asname or n.name for n in node.names if n.name in modules}
        read |= {
            node.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and getattr(node.value, "id", None) in aliases
        }
    assert {"shared_metal_headroom_bytes", "collecting"} <= read
    assert read <= asked | safe


def test_every_method_that_renders_or_loads_pauses_the_servers_embedding():
    # The gate on the backend's own method holds in the worker only, and embedding runs in the server.
    path = Path(diffusion_worker._BACKEND_PATH) / "core" / "inference" / "diffusion.py"
    tree = ast.parse(path.read_text(encoding = "utf-8"))
    backend = next(n for n in tree.body if getattr(n, "name", "") == "DiffusionBackend")
    gates = {"holds_inference", "pauses_background_embedding"}
    gated = {
        method.name
        for method in backend.body
        if isinstance(method, ast.FunctionDef)
        and not method.name.startswith("_")
        and (
            gates & {getattr(decorator, "id", None) for decorator in method.decorator_list}
            or any(ast.unparse(n) == "self.generate" for n in ast.walk(method))
        )
    }
    assert {"begin_load", "generate", "batch_race"} <= gated
    assert "UNSLOTH_DIFFUSION_COMPILE_AFTER_LOAD" in diffusion_worker._IDLE_WORK_OFF
    assert gated - {"after_load_pass"} <= set(vars(DiffusionWorkerBackend))


def test_a_batching_race_holds_the_servers_inference_gate(backend, monkeypatch):
    from core.rag import conversation_archive

    held = []
    call = backend._client.call

    def recorded(name, *args, **kwargs):
        held.append((name, conversation_archive.inference_holders()))
        return call(name, *args, **kwargs)

    monkeypatch.setattr(backend._client, "call", recorded)
    before = conversation_archive.inference_holders()
    assert backend.batch_race(width = 64, height = 64) == {"width": 64, "height": 64}
    assert held == [("batch_race", before + 1)]
    assert conversation_archive.inference_holders() == before


def test_no_helper_of_the_backend_looks_for_a_server_model_nobody_sorted():
    # A helper that finds another engine in ``sys.modules`` finds none in the worker.
    asked = {name for _, name in diffusion_worker._SERVER_CALLS}
    safe = {
        "_chat_needs_the_pc",  # the page reader, which runs in the server
        "_training_needs_the_pc",
    }
    engines = re.compile(
        r"(core\.inference\.)?(llama_cpp|orchestrator|model_slots)"
        r"|routes\.inference|core\.training\.(training|diffusion_training_service)"
    )
    # Asked about as a whole by the scan above.
    sorted_by_name = {"gpu_arbiter", "gpu_residency"}
    folder = Path(diffusion_worker._BACKEND_PATH) / "core" / "inference"
    trees = {path.stem: ast.parse(path.read_text(encoding = "utf-8")) for path in folder.glob("*.py")}
    server = {
        "diffusion_detailer",
        "diffusion_engine_router",
        "diffusion_segment",
        "diffusion_worker",
    }
    backend = {name for name in trees if name.startswith("diffusion")} - server
    helpers = {
        name
        for module in backend
        for node in ast.walk(trees[module])
        if isinstance(node, ast.ImportFrom)
        for name in ((node.module or "").rpartition(".")[2], *(alias.name for alias in node.names))
    }
    found = {
        function.name
        for module in backend | (helpers & set(trees)) - sorted_by_name - server
        for function in ast.walk(trees[module])
        if isinstance(function, ast.FunctionDef)
        and "sys.modules" in ast.unparse(function)
        and any(
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and engines.fullmatch(node.value)
            for node in ast.walk(function)
        )
    }
    assert "models_in_use" in found
    assert found <= asked | safe


_HUB_TARGET = textwrap.dedent(
    """
    import threading

    from core.inference import hub_replay
    from utils.account_context import account_thread


    class HubBackend:
        def __init__(self):
            self._loading, self._state = None, None

        def ask(self):
            from huggingface_hub import HfApi

            return HfApi().model_info("org/model", token = False).sha

        def begin_load(self):
            self._loading, self._state = object(), None
            account_thread(target = hub_replay.carry(self._run_load)).start()

        def _run_load(self):
            shas = [self.ask()]
            # The loaders' own pool threads carry no context.
            pool = threading.Thread(target = lambda: shas.append(self.ask()))
            pool.start()
            pool.join()
            self._loading, self._state = None, shas

        def loaded(self):
            # Once the record is settled, not only the load.
            return None if hub_replay._active is not None else self._state


    def make():
        return HubBackend()
    """
)


def test_the_hub_answers_of_a_load_are_kept_and_replayed_in_the_worker(tmp_path, monkeypatch):
    import http.server
    import json

    from core.inference import hub_replay
    from models.inference import DiffusionLoadRequest

    seen, sha = [], "a" * 40

    class Hub(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            # Not huggingface_hub's own telemetry.
            if self.path.startswith("/api/models/"):
                seen.append(self.path)
            body = json.dumps({"id": "org/model", "sha": sha, "siblings": []}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    hub = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub)
    threading.Thread(target = hub.serve_forever, daemon = True).start()
    monkeypatch.setenv("HF_ENDPOINT", f"http://127.0.0.1:{hub.server_port}")
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    for name in ("HF_TOKEN", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", hub_replay.ENV):
        monkeypatch.delenv(name, raising = False)
    (tmp_path / "hub_target.py").write_text(_HUB_TARGET)
    (tmp_path / "idle_hub_target.py").write_text(_HUB_TARGET)
    monkeypatch.syspath_prepend(str(tmp_path))
    client = DiffusionWorkerClient(
        target = "hub_target:make", env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    )
    proxy = DiffusionWorkerBackend(client, idle = importlib.import_module("idle_hub_target").make())

    def load():
        seen.clear()
        with hub_replay.load_request("image", DiffusionLoadRequest(model_path = "org/model")):
            assert proxy.ask() == sha
            proxy.begin_load()
        deadline = time.monotonic() + 10
        while (shas := proxy.loaded()) is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert shas == [sha, sha]
        assert hub_replay._active is None
        return len(seen)

    try:
        assert load() == 3
        assert load() == 0
    finally:
        proxy.shutdown()
        hub.shutdown()


def test_default_stays_in_process(monkeypatch):
    import core.inference.diffusion as diffusion
    monkeypatch.delenv("UNSLOTH_DIFFUSION_WORKER", raising = False)
    assert type(diffusion.get_diffusion_backend()).__name__ == "DiffusionBackend"
