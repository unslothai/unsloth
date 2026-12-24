# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import ctypes
from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from core.inference import mxc_adapter, mxc_ffi_backend as ffi, mxc_policy, mxc_probe, mxc_runtime


@pytest.mark.parametrize(
    ("options", "supported"),
    [
        ({"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT}, True),
        ({"stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "stdin": subprocess.DEVNULL}, True),
        ({"stdout": None, "stderr": subprocess.STDOUT}, False),
        ({"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "stdin": subprocess.PIPE}, False),
        (
            {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "start_new_session": True},
            False,
        ),
        ({"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "creationflags": 0x10}, False),
    ],
)
def test_only_supported_tool_launch_options_use_ffi(options, supported):
    assert ffi.supports_options(options) is supported


@pytest.mark.parametrize(
    ("status", "message", "supported"),
    [
        (1, "unknown stdio mode", False),
        (1, "EOF while parsing an object at line 1 column 1", True),
        (12, "backend error at line 1 column 1", False),
        (0, "", False),
    ],
)
def test_merged_support_requires_a_parser_rejection(status, message, supported):
    payload = ctypes.create_string_buffer(message.encode())

    def spawn(_json, _experimental, mode, _handle, detail):
        assert mode == 2 and _json == b"{"
        detail._obj.message = ctypes.cast(payload, ctypes.c_void_p)
        return status

    lib = SimpleNamespace(
        mxc_spawn_extended_json = spawn,
        mxc_error_detail_free = lambda _detail: None,
    )
    assert ffi._bind_merged_stdio(lib) is supported
    assert not ffi._bind_merged_stdio(SimpleNamespace())


def _request():
    config = {"fallback": {"allowDaclMutation": False}, "ui": {"disable": False}}
    return {
        "config": config,
        "configBytes": mxc_policy.canonical_config_bytes(config),
        "policyHash": mxc_policy.compute_policy_hash(config),
    }


@pytest.mark.parametrize("outcome", ["ffi", "unavailable", "refused", "unexpected"])
def test_adapter_falls_back_only_before_native_dispatch(monkeypatch, tmp_path, outcome):
    info = SimpleNamespace(path = tmp_path / "wxc-exec.exe")
    events = []
    lease = SimpleNamespace(info = info, release = lambda: events.append("released"))
    monkeypatch.setattr(mxc_runtime, "acquire_runtime", lambda: lease)
    monkeypatch.setattr(mxc_policy, "verify_launch_identities", lambda _request: None)
    monkeypatch.setattr(ffi, "enabled", lambda: True)

    def spawn(*_args):
        events.append("ffi")
        if outcome == "unavailable":
            raise mxc_runtime.MxcRuntimeUnavailable("no merged pipes")
        if outcome == "refused":
            raise ffi.FfiSpawnError("policy refused")
        if outcome == "unexpected":
            raise RuntimeError("can't start new thread")
        return SimpleNamespace()

    monkeypatch.setattr(ffi, "spawn", spawn)
    monkeypatch.setattr(
        mxc_adapter.subprocess,
        "Popen",
        lambda *_args, **_kwargs: events.append("cli") or SimpleNamespace(),
    )
    if outcome in {"refused", "unexpected"}:
        with pytest.raises(mxc_adapter.MxcAdapterError) as error:
            mxc_adapter.spawn(
                _request(), popen_kwargs = {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT}
            )
        assert error.value.stage == "engine" and error.value.may_have_started
        assert events == ["ffi", "released"]
    else:
        proc = mxc_adapter.spawn(
            _request(), popen_kwargs = {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT}
        )
        assert proc._mxc_dispatched
        mxc_adapter.release_runtime(proc)
        assert events == (
            ["ffi", "cli", "released"] if outcome == "unavailable" else ["ffi", "released"]
        )


class _ProcessLibrary:
    def __init__(
        self,
        *,
        running = False,
        status = 0,
        exit_code = 7,
    ):
        self.running, self.status = running, status
        self.exit_code = exit_code
        self.events = []

    def mxc_sandbox_try_wait(self, _sandbox, code, running, timed_out):
        code._obj.value = self.exit_code
        running._obj.value = int(self.running)
        timed_out._obj.value = 0
        return self.status

    def mxc_sandbox_kill(self, _sandbox):
        self.events.append("kill")
        self.running = False
        return self.status

    def mxc_sandbox_kill_for_timeout(self, _sandbox):
        self.events.append("timeout")
        self.running = False
        return self.status

    def mxc_sandbox_free(self, _sandbox):
        self.events.append("free")


def _process(lib, stream = None):
    return ffi.FfiProcess(lib, ctypes.c_void_p(1), 123, None, [stream or io.BytesIO(b"output")])


def _join_cleanup(proc):
    proc.release()
    if proc._cleanup_future is not None:
        proc._cleanup_future.result(timeout = 5)


def test_root_exit_kills_descendants_before_teardown_is_deferred(monkeypatch):
    lib = _ProcessLibrary()
    entered, finish = threading.Event(), threading.Event()

    def free(_sandbox):
        lib.events.append("free")
        entered.set()
        assert finish.wait(5)

    monkeypatch.setattr(lib, "mxc_sandbox_free", free)
    proc = _process(lib)
    try:
        assert proc.poll() == 7
        assert lib.events == ["kill"]
        proc.release()
        assert entered.wait(2)
        assert not proc._cleanup_future.done()
        proc.release()
    finally:
        finish.set()
        _join_cleanup(proc)
    assert lib.events == ["kill", "free"]
    assert proc.poll() == 7


def test_blocked_teardown_does_not_delay_another_container(monkeypatch):
    entered, finish = threading.Event(), threading.Event()
    blocked_lib, independent_lib = _ProcessLibrary(), _ProcessLibrary()
    blocked, independent = _process(blocked_lib), _process(independent_lib)

    def free(_sandbox):
        entered.set()
        assert finish.wait(5)

    monkeypatch.setattr(blocked_lib, "mxc_sandbox_free", free)
    try:
        blocked.release()
        assert entered.wait(2)
        independent.release()
        independent._cleanup_future.result(timeout = 2)
        assert independent_lib.events == ["kill", "free"]
        assert not blocked._cleanup_future.done()
    finally:
        finish.set()
        _join_cleanup(blocked)
        _join_cleanup(independent)


@pytest.mark.parametrize("release_path", ["running", "context", "finalizer"])
def test_release_stops_workloads_without_waiting_for_destruction(monkeypatch, release_path):
    lib = _ProcessLibrary(running = release_path == "running")
    entered, finish = threading.Event(), threading.Event()

    def free(_sandbox):
        entered.set()
        assert finish.wait(5)
        lib.events.append("free")

    monkeypatch.setattr(lib, "mxc_sandbox_free", free)
    proc = _process(lib)
    try:
        if release_path == "context":
            with proc:
                pass
        elif release_path == "finalizer":
            proc.__del__()
        else:
            proc.release()
        assert proc.returncode == 7
        assert entered.wait(2)
        assert not proc._cleanup_future.done()
        assert lib.events == (["kill", "kill"] if release_path == "running" else ["kill"])
        proc.release()
    finally:
        finish.set()
        _join_cleanup(proc)
    assert lib.events[-1] == "free"


def test_native_wait_and_kill_errors_are_not_reported_as_running_or_success():
    lib = _ProcessLibrary(status = 12)
    proc = _process(lib)
    try:
        with pytest.raises(OSError, match = "try_wait.*12"):
            proc.poll()
        with pytest.raises(OSError, match = "kill.*12"):
            proc.kill()
    finally:
        proc._free()


@pytest.mark.parametrize("exit_code, available", [(0, True), (7, False)])
def test_probe_returns_while_native_destruction_is_blocked(
    monkeypatch, tmp_path, exit_code, available
):
    lib = _ProcessLibrary(exit_code = exit_code)
    entered, finish, returned = threading.Event(), threading.Event(), threading.Event()

    def free(_sandbox):
        entered.set()
        assert finish.wait(5)

    monkeypatch.setattr(lib, "mxc_sandbox_free", free)
    controls = dict.fromkeys(
        ("workdir", "import", "subprocess", "outside_read_denied", "outside_write_denied"), True
    )
    proc = _process(lib, io.StringIO("UNSLOTH_MXC_PROBE=" + json.dumps(controls) + "\n"))
    proc._mxc_dispatched = True
    monkeypatch.setattr(mxc_probe.sys, "platform", "win32")
    monkeypatch.setattr(
        mxc_probe.sys, "getwindowsversion", lambda: SimpleNamespace(build = 26100), raising = False
    )
    monkeypatch.setattr(mxc_runtime, "wxc_path", lambda: tmp_path / "wxc-exec.exe")
    monkeypatch.setattr(mxc_policy, "build_launch_request", lambda _plan: {})
    # The real answer builds this test's settings database inside the waits below.
    monkeypatch.setattr(mxc_policy, "dacl_fallback_enabled", lambda: False)
    monkeypatch.setattr(mxc_adapter, "spawn", lambda *_args, **_kwargs: proc)
    monkeypatch.setattr(mxc_probe.mxc_read_grants, "hold_before_build", lambda: (None, False))
    monkeypatch.setattr(
        mxc_probe.mxc_read_grants, "hold_for_request", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(mxc_probe.subprocess, "CREATE_NO_WINDOW", 0, raising = False)
    result = []

    def probe():
        try:
            result.append(mxc_probe._probe(sys.executable, "python"))
        finally:
            returned.set()

    worker = threading.Thread(target = probe, daemon = True)
    try:
        worker.start()
        assert entered.wait(2)
        assert returned.wait(2)
        assert result[0][0] is available, result
        assert not proc._cleanup_future.done()
    finally:
        finish.set()
        worker.join(timeout = 5)
        _join_cleanup(proc)


def test_native_cleanup_failure_still_releases_the_runtime_and_drive_alias(monkeypatch):
    lib = _ProcessLibrary(status = 12)
    entered, finish = threading.Event(), threading.Event()

    def free(_sandbox):
        entered.set()
        assert finish.wait(5)
        lib.events.append("free")

    monkeypatch.setattr(lib, "mxc_sandbox_free", free)
    proc = _process(lib)
    proc._mxc_runtime_lease = SimpleNamespace(release = lambda: lib.events.append("runtime"))
    proc._mxc_drive_alias = SimpleNamespace(release = lambda: lib.events.append("alias"))
    try:
        with pytest.raises(OSError, match = "try_wait"):
            mxc_adapter.release_runtime(proc)
        assert entered.wait(2)
        assert not proc._cleanup_future.done()
        assert lib.events == ["runtime", "alias"]
    finally:
        finish.set()
        _join_cleanup(proc)
    assert lib.events == ["runtime", "alias", "free"]


def test_failed_spawn_defers_container_destruction(monkeypatch):
    entered, finish = threading.Event(), threading.Event()
    events, futures = [], []

    def spawn(_json, _experimental, _mode, sandbox, _detail):
        sandbox._obj.value = 1
        return 0

    def free(_sandbox):
        entered.set()
        assert finish.wait(5)
        events.append("free")

    lib = SimpleNamespace(
        mxc_spawn_extended_json = spawn,
        mxc_sandbox_take_native_stdio = lambda *_args: 12,
        mxc_sandbox_kill = lambda _sandbox: events.append("kill") or 0,
        mxc_sandbox_free = free,
        mxc_error_detail_free = lambda _detail: None,
    )
    monkeypatch.setattr(ffi, "_library", lambda _runtime: (lib, True))
    defer = ffi._defer_cleanup
    monkeypatch.setattr(
        ffi, "_defer_cleanup", lambda cleanup: futures.append(defer(cleanup)) or futures[-1]
    )
    try:
        with pytest.raises(ffi.FfiSpawnError, match = "stdio transfer failed"):
            ffi.spawn(b"{}", {"stderr": subprocess.STDOUT}, None)
        assert entered.wait(2)
        assert not futures[0].done()
        assert events == ["kill"]
    finally:
        finish.set()
        for future in futures:
            future.result(timeout = 5)
    assert events == ["kill", "free"]


def test_interpreter_exit_does_not_wait_for_container_destruction():
    backend = str(Path(__file__).resolve().parents[1])
    script = (
        "import sys, threading\n"
        f"sys.path.insert(0, {backend!r})\n"
        "from core.inference import mxc_ffi_backend as ffi\n"
        "entered, finish = threading.Event(), threading.Event()\n"
        "def cleanup():\n"
        "    entered.set()\n"
        "    finish.wait()\n"
        "ffi._defer_cleanup(cleanup)\n"
        "assert entered.wait(5)\n"
        "print('cleanup-still-pending')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output = True, text = True, timeout = 10
    )
    assert result.returncode == 0, result.stderr
    assert "cleanup-still-pending" in result.stdout


def test_native_timeout_is_reported_as_timeout_not_an_ordinary_exit():
    lib = _ProcessLibrary(running = True)
    proc = _process(lib)
    try:
        proc._timeout()
        assert proc.wait() == -1 and proc.timed_out
        assert lib.events == ["timeout", "kill"]
    finally:
        _join_cleanup(proc)


def test_communicate_propagates_output_errors():
    class BrokenOutput(io.BytesIO):
        def read(self, *_args):
            raise OSError("pipe failed")

    proc = _process(_ProcessLibrary(), BrokenOutput(b"payload"))
    try:
        with pytest.raises(OSError, match = "pipe failed"):
            proc.communicate()
    finally:
        _join_cleanup(proc)


@pytest.fixture
def local_runtime(monkeypatch, tmp_path_factory):
    """Explicit test-only trust in a caller-supplied build; production pins stay unchanged."""
    value = os.environ.get("UNSLOTH_MXC_TEST_RUNTIME_DIR")
    if sys.platform != "win32":
        pytest.skip(reason = "native MXC FFI qualification is Windows-only")
    if not value:
        pin = mxc_runtime.selected_pin()
        architecture = mxc_runtime._expected_architecture()
        if (architecture, "ffi") not in pin.artifacts:
            pytest.skip(
                reason = "the selected production pin does not yet declare an approved FFI DLL"
            )
        installed = os.environ.get("UNSLOTH_MXC_NATIVE_PACKAGE")
        root = mxc_runtime.selected_runtime(
            package_root = Path(installed) if installed else None
        ).path.parent
        monkeypatch.setattr(mxc_runtime, "_installed_package_root", lambda: root)
        monkeypatch.setenv("UNSLOTH_MXC_BACKEND", "ffi")
        return root
    source = Path(value).resolve(strict = True)
    root = tmp_path_factory.mktemp("mxc-ffi-runtime")
    artifacts = {}
    architecture = mxc_runtime._expected_architecture()
    folder = "x64" if architecture == "x86_64" else "arm64"
    for kind, name in (("exec", "wxc-exec.exe"), ("ffi", "mxc_ffi.dll")):
        # Cargo hard-links its binaries; use an ordinary installation, as the real installer does.
        shutil.copy2(source / name, root / name)
        path = root / name
        artifacts[(architecture, kind)] = (
            f"package/bin/{folder}/{name}",
            path.stat().st_size,
            hashlib.sha256(path.read_bytes()).hexdigest(),
        )
    pin = replace(mxc_runtime.PRIMARY_PIN, artifacts = artifacts)
    monkeypatch.setattr(mxc_runtime, "selected_pin", lambda: pin)
    monkeypatch.setattr(mxc_runtime, "_installed_package_root", lambda: root)
    monkeypatch.setenv("UNSLOTH_MXC_BACKEND", "ffi")
    return root


@pytest.mark.native_mxc
def test_native_ffi_python_tool_records_the_released_runtime(local_runtime, monkeypatch):
    from core.inference import tools

    dispatched = []
    spawn = ffi.spawn

    def track_spawn(*args):
        proc = spawn(*args)
        dispatched.append(proc)
        return proc

    monkeypatch.setattr(ffi, "spawn", track_spawn)
    output = tools._python_exec(
        "import sys; print('ffi-stdout', flush=True); "
        "print('ffi-stderr', file=sys.stderr, flush=True)",
        None,
        30,
        "__LOCALID_native_mxc_ffi",
        tool_execution_mode = "required",
    )
    try:
        assert "ffi-stdout" in output and "ffi-stderr" in output, output
        assert dispatched and all(isinstance(proc, ffi.FfiProcess) for proc in dispatched)
        record = tools._last_tool_execution_record
        assert record.backend == "mxc-processcontainer"
        assert record.execution_status == "completed"
        assert record.completion_status == "finished"
        assert record.cleanup_status == "deferred"
        assert record.runtime_revision == mxc_runtime.selected_pin().revision
        assert record.runtime_artifact_digest == f"sha256:{mxc_runtime.artifact('exec')[2]}"
    finally:
        for proc in dispatched:
            _join_cleanup(proc)


@pytest.mark.native_mxc
@pytest.mark.parametrize(
    "mode", ["merged", "separate", "stdin", "descendant", "timeout", "cancel", "refusal"]
)
def test_native_ffi_through_unsloth_adapter(local_runtime, monkeypatch, tmp_path, mode):
    workdir = str(tmp_path.resolve())
    command = str(Path(os.environ["SYSTEMROOT"]) / "System32" / "cmd.exe")
    script = "&".join(f"echo out-{n}&echo err-{n} 1>&2" for n in range(32)) + "&exit /b 7"
    if mode in {"timeout", "cancel"}:
        script = "for /l %i in (1,1,1000000000) do @rem"
    if mode == "stdin":
        script = "more & echo stdin-eof"
    if mode == "descendant":
        script = (
            f'start "" /b "{command}" /d /c '
            '"echo started>child-started & for /l %i in (1,1,1000000000) do @rem"'
            " & for /l %j in (1,1,1000000000) do @if exist child-started exit /b 7"
        )
    config = {
        "version": mxc_runtime.MXC_SCHEMA_VERSION,
        "containment": "processcontainer",
        "process": {
            "commandLine": mxc_policy.cmd_command_line(command, script),
            "cwd": workdir,
            "env": [f"LOCALAPPDATA={workdir}", f"SYSTEMROOT={os.environ['SYSTEMROOT']}"],
            "timeout": 100 if mode == "timeout" else 10_000,
        },
        "filesystem": {
            "readwritePaths": [workdir],
            "readonlyPaths": [os.environ["SYSTEMROOT"]],
        },
        "network": {
            "egress": {"default": "allow"},
            "ingress": {"default": "allow", "hostLoopback": "deny"},
        },
        "ui": mxc_policy._studio_ui_policy()["ui"],
        "processContainer": {
            "leastPrivilege": False,
            "ui": mxc_policy._studio_ui_policy()["processContainer"]["ui"],
        },
        "fallback": {"allowDaclMutation": False},
    }
    if mode == "refusal":
        config["containment"] = "bubblewrap"
    request = {
        "config": config,
        "configBytes": mxc_policy.canonical_config_bytes(config),
        "policyHash": mxc_policy.compute_policy_hash(config),
        "runtimePath": command,
        "runtimeIdentity": mxc_policy._object_identity(command, directory = False),
        "cwd": workdir,
        "workdirIdentity": mxc_policy._object_identity(workdir, directory = True),
        "requireCompleteScan": True,
    }
    monkeypatch.setattr(
        mxc_adapter.subprocess,
        "Popen",
        lambda *_args, **_kwargs: pytest.fail(
            "the FFI launch started wxc-exec.exe or replayed on host"
        ),
    )
    options = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE if mode == "separate" else subprocess.STDOUT,
        "text": True,
    }
    if mode == "refusal":
        with pytest.raises(mxc_adapter.MxcAdapterError) as error:
            mxc_adapter.spawn(request, popen_kwargs = options)
        assert error.value.stage == "engine"
        return
    proc = mxc_adapter.spawn(request, popen_kwargs = options)
    try:
        assert isinstance(proc, ffi.FfiProcess)
        if mode == "cancel":
            proc.terminate()
        if mode == "merged":
            from core.inference import tools

            group = tools._capture_process_group(proc)
            tools._cap_tool_memory(proc, group, True)
            output, timed_out, omitted = tools._drain_process_output(proc, 15, None, pgid = group)
            assert not timed_out and omitted == (0, 0)
            stderr = None
        else:
            output, stderr = proc.communicate(timeout = 15)
        if mode == "timeout":
            assert proc.timed_out, (proc.returncode, output, stderr)
        if mode == "stdin":
            assert "stdin-eof" in output and proc.returncode == 0
        if mode == "descendant":
            assert (tmp_path / "child-started").exists() and proc.returncode == 7
        if mode in {"merged", "separate"}:
            assert proc.returncode == 7
            expected = [entry for n in range(32) for entry in (f"out-{n}", f"err-{n}")]
            if mode == "merged":
                assert [line.strip() for line in output.splitlines()] == expected
                assert stderr is None
            else:
                assert [line.strip() for line in output.splitlines()] == expected[::2]
                assert [line.strip() for line in stderr.splitlines()] == expected[1::2]
        proc._unsloth_completion_reason = "cancelled" if mode == "cancel" else "finished"
        from core.inference import os_sandbox

        prepared = os_sandbox.PreparedSandboxLaunch(
            argv = (command,),
            workdir = workdir,
            env = {},
            preexec_fn = None,
            backend = "mxc-processcontainer",
            execution_record = os_sandbox.ToolExecutionRecord(
                requested_mode = "required",
                effective_mode = "os_sandbox",
                environment = "win32",
                backend = "mxc-processcontainer",
                profile_id = mxc_runtime.PROFILE_ID,
                probe_generation = "test",
                os_isolation = True,
                retained_safeguards = (),
            ),
        )
        completion = os_sandbox.verify_prepared_completion(prepared, proc)
        assert completion["cleanup"] == "deferred"
        assert completion["timedOut"] is (mode == "timeout")
        assert prepared.execution_record.cleanup_status == "deferred"
    finally:
        mxc_adapter.release_runtime(proc)
        _join_cleanup(proc)


@pytest.mark.native_mxc
def test_native_ffi_tool_call_is_not_slower_than_cli(local_runtime, monkeypatch):
    import statistics

    from core.inference import tools

    timings = {"cli": [], "ffi": []}
    for round_ in range(7):
        for backend in ("cli", "ffi") if round_ % 2 else ("ffi", "cli"):
            monkeypatch.setenv("UNSLOTH_MXC_BACKEND", backend)
            start = time.perf_counter()
            output = tools._python_exec(
                "print('bench-ok')",
                None,
                60,
                f"__LOCALID_ffi_bench_{backend}",
                tool_execution_mode = "required",
            )
            timings[backend].append(time.perf_counter() - start)
            assert "bench-ok" in output, output
    # The first round warms imports and the DLL load.
    cli, ffi_ = (statistics.median(timings[b][1:]) for b in ("cli", "ffi"))
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding = "utf-8") as handle:
            handle.write(
                f"\nMXC tool call median: CLI {cli * 1000:.0f} ms, FFI {ffi_ * 1000:.0f} ms\n"
            )
    assert ffi_ <= cli * 1.25 + 0.05, timings
