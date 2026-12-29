# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Named runtime-specific flag/version caches (all probe responses are fake)."""

from types import SimpleNamespace
import pytest

from test_llama_runtime_profiles import registry_db, signed_owner
from test_gguf_runtime_planning import _register, _resolve


def test_selected_help_and_version_caches_isolate_two_identical_version_strings(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from core.inference.llama_cpp import LlamaCppBackend as backend

    aid, _ = _register(tmp_path, "A")
    bid, _ = _register(tmp_path, "B")
    a, b = backend.resolve_selected_runtime(aid), backend.resolve_selected_runtime(bid)
    calls = []
    monkeypatch.setattr(
        backend,
        "_find_llama_server_binary",
        staticmethod(lambda: pytest.fail("Default discovery used")),
    )

    def fake(runtime, args):
        calls.append((runtime.key.profile_id, tuple(args)))
        if args == ("--version",):
            stdout = "version: 12345\n"
        else:
            stdout = (
                "--reasoning-budget N  set budget\n"
                if runtime.key.profile_id == aid
                else "--threads N  set threads\n"
            )
        return SimpleNamespace(returncode = 0, stdout = stdout, stderr = "")

    monkeypatch.setattr(backend, "_run_selected_probe", staticmethod(fake))
    caps_b = backend.probe_server_capabilities(runtime = b)
    caps_a = backend.probe_server_capabilities(runtime = a)
    assert caps_a["supports_reasoning_budget"] and not caps_b["supports_reasoning_budget"]
    assert backend.probe_build_number(runtime = a) == 12345
    assert backend.probe_build_number(runtime = b) == 12345
    assert backend.probe_server_capabilities(runtime = a)["supports_reasoning_budget"]
    assert backend.probe_build_number(runtime = b) == 12345
    assert calls == [
        (bid, ("--help",)),
        (aid, ("--help",)),
        (aid, ("--version",)),
        (bid, ("--version",)),
    ]


def test_inflight_probe_revocation_does_not_publish_result(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from core.inference.llama_cpp import LlamaCppBackend as backend
    from utils import llama_runtime_profiles as profiles

    pid, _ = _register(tmp_path)
    runtime = backend.resolve_selected_runtime(pid)

    def fake(snapshot, args):
        profiles.LocalRuntimeApprovals().unregister(pid, 1)
        return SimpleNamespace(returncode = 0, stdout = "--reasoning-budget N  set budget\n", stderr = "")

    monkeypatch.setattr(backend, "_run_selected_probe", staticmethod(fake))
    monkeypatch.setattr(
        backend, "_find_llama_server_binary", staticmethod(lambda: pytest.fail("Default fallback"))
    )
    before = set(backend._capability_cache)
    with pytest.raises(RuntimeError, match = "unavailable|changed"):
        backend.probe_server_capabilities(runtime = runtime)
    assert set(backend._capability_cache) == before


def test_selected_probe_environment_isolates_known_foreign_paths_and_credentials(tmp_path):
    import os
    from utils.llama_runtime_probe import selected_probe_environment

    selected, other, sdk, unknown = [
        tmp_path / name for name in ("selected", "other", "sdk", "unknown")
    ]
    for directory in (selected, other, sdk, unknown):
        directory.mkdir()
    base = {
        "PATH": os.pathsep.join(map(str, (other, sdk, unknown))),
        "HF_TOKEN": "test-value",
        "OPENAI_API_KEY": "test",
        "LLAMA_ARG_MODEL": "unapproved",
        "LD_PRELOAD": "bad",
        "HOME": str(other),
        "CUDA_VISIBLE_DEVICES": "0",
    }
    home = tmp_path / "scratch"
    env = selected_probe_environment(base, selected, (selected, sdk), (other,), home)
    assert env["PATH"].split(os.pathsep) == [str(selected), str(sdk)]
    assert env["HOME"] == str(home) and env["CUDA_VISIBLE_DEVICES"] == "0"
    assert all(
        key not in env for key in ("HF_TOKEN", "OPENAI_API_KEY", "LLAMA_ARG_MODEL", "LD_PRELOAD")
    )
    assert base["HF_TOKEN"] == "test-value"


def test_bounded_probe_runner_captures_only_test_python_and_enforces_limits(tmp_path):
    import os
    import sys
    from utils.llama_runtime_probe import _bounded_command

    env = dict(os.environ)
    result = _bounded_command(
        [sys.executable, "-B", "-c", "print('synthetic probe')"],
        env,
        tmp_path,
        timeout = 3,
        limit = 1024,
    )
    assert result.returncode == 0 and "synthetic probe" in result.stdout
    with pytest.raises(OSError, match = "output limit"):
        _bounded_command(
            [sys.executable, "-B", "-c", "print('x'*100000)"], env, tmp_path, timeout = 3, limit = 1024
        )
    with pytest.raises(OSError, match = "time limit"):
        _bounded_command(
            [sys.executable, "-B", "-c", "import time; time.sleep(10)"],
            env,
            tmp_path,
            timeout = 0.2,
            limit = 1024,
        )


def test_reasoning_budget_preflight_uses_selected_help_and_value_probe(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    import asyncio
    from types import SimpleNamespace
    from fastapi import HTTPException
    from models.inference import LoadRequest
    from core.inference.llama_cpp import LlamaCppBackend as backend
    from routes import inference as routes

    aid, ab = _register(tmp_path, "A")
    bid, bb = _register(tmp_path, "B")
    a, b = backend.resolve_selected_runtime(aid), backend.resolve_selected_runtime(bid)
    seen = []
    monkeypatch.setattr(
        backend,
        "_find_llama_server_binary",
        staticmethod(lambda: pytest.fail("Default discovery used")),
    )
    monkeypatch.setattr(routes, "get_llama_cpp_backend", lambda: backend.__new__(backend))

    def fake(runtime, args):
        seen.append((runtime.key.profile_id, tuple(args)))
        return SimpleNamespace(
            returncode = 0,
            stdout = "--reasoning-budget N  budget\n"
            if runtime.key.profile_id == aid
            else "--threads N  threads\n",
            stderr = "",
        )

    monkeypatch.setattr(backend, "_run_selected_probe", staticmethod(fake))
    req = LoadRequest(model_path = "org/model", reasoning_budget = 50, llama_runtime_id = aid)
    req._resolved_llama_runtime = a
    asyncio.run(
        routes._validate_reasoning_budget_preflight(SimpleNamespace(is_gguf = True), False, [], req)
    )
    req = LoadRequest(model_path = "org/model", reasoning_budget = 50, llama_runtime_id = bid)
    req._resolved_llama_runtime = b
    with pytest.raises(HTTPException) as err:
        asyncio.run(
            routes._validate_reasoning_budget_preflight(
                SimpleNamespace(is_gguf = True), False, [], req
            )
        )
    assert err.value.status_code == 400 and str(bb) not in str(err.value.detail)
    assert seen == [
        (aid, ("--help",)),
        (aid, ("--reasoning-budget", "50", "--help")),
        (bid, ("--help",)),
    ]


def test_successful_probe_reaps_helper_that_closed_inherited_output(tmp_path):
    import os
    import sys
    import time
    from utils.llama_runtime_probe import _bounded_command

    marker = tmp_path / "helper-survived"
    child = (
        "import pathlib,sys,time; time.sleep(2); pathlib.Path(sys.argv[1]).write_text('survived')"
    )
    parent = (
        "import subprocess,sys; "
        "p=subprocess.Popen([sys.executable,'-B','-c',sys.argv[1],sys.argv[2]], "
        "stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); "
        "print(p.pid, flush=True)"
    )
    result = _bounded_command(
        [sys.executable, "-B", "-c", parent, child, str(marker)],
        dict(os.environ),
        tmp_path,
        timeout = 5,
        limit = 1024,
    )
    assert result.returncode == 0 and result.stdout.strip().isdigit()
    # The synthetic helper is finite even on failure; it touches only this test's tmp_path.
    time.sleep(3)
    assert not marker.exists(), "probe helper survived after successful parent exit"


@pytest.mark.parametrize("failure", ["overflow", "read_error", None])
def test_completed_probe_rechecks_reader_terminal_flags(tmp_path, monkeypatch, failure):
    from types import SimpleNamespace
    from utils import llama_runtime_probe as probe

    events = []

    class Event:
        def __init__(self):
            self.value = False
            self.index = len(events)
            events.append(self)

        def set(self):
            self.value = True

        def is_set(self):
            if self.index == 0 and self.value and failure:
                events[1 if failure == "overflow" else 2].set()
            return self.value

    class Thread:
        def __init__(self, target, **kw):
            self.target = target

        def start(self):
            self.target()

        def join(self, timeout):
            pass

    class Stream:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def fileno(self):
            return 1

    proc = SimpleNamespace(pid = 123, stdout = Stream(), poll = lambda: 0, wait = lambda **kw: 0)
    monkeypatch.setattr(probe, "threading", SimpleNamespace(Event = Event, Thread = Thread))
    monkeypatch.setattr(probe.process_lifetime, "spawn_on_lifetime_thread", lambda _: proc)
    monkeypatch.setattr(probe.process_lifetime, "adopt_pid", lambda _: None)
    monkeypatch.setattr(probe.process_lifetime, "terminate_pid", lambda *a, **k: None)
    chunks = iter([b"valid", b""])
    monkeypatch.setattr(probe, "os", SimpleNamespace(name = "posix", read = lambda *a: next(chunks)))
    if failure:
        with pytest.raises(OSError, match = "output limit|could not be read"):
            probe._bounded_command(["fake"], {}, tmp_path, timeout = 1, limit = 5)
    else:
        assert probe._bounded_command(["fake"], {}, tmp_path, timeout = 1, limit = 5).stdout == "valid"


@pytest.mark.parametrize("job_ok", [True, False])
def test_supervisor_explicitly_forwards_bounded_std_streams(monkeypatch, job_ok):
    import io
    from pathlib import Path
    from types import SimpleNamespace
    import subprocess
    from utils import llama_runtime_probe_worker as worker

    output = object()
    error = io.StringIO()
    observed = []
    selected = [r"C:\selected-runtime\llama-server.exe", "--help"]
    monkeypatch.setattr(
        worker,
        "sys",
        SimpleNamespace(platform = "win32", argv = ["worker", *selected], stdout = output, stderr = error),
    )

    def run_path(path):
        observed.append(("helper", path))
        return {
            "_install_windows_job": lambda: observed.append("job"),
            "windows_job_status": lambda: (job_ok, None),
        }

    monkeypatch.setattr(worker.runpy, "run_path", run_path)
    monkeypatch.setattr(
        worker,
        "subprocess",
        SimpleNamespace(
            DEVNULL = subprocess.DEVNULL,
            call = lambda argv, **kwargs: observed.append((argv, kwargs)) or 0,
        ),
    )
    # The selected runtime controls probe argv, but never which Python helper
    # runs. The exact shipped sibling is loaded before the private job closes.
    expected = [("helper", str(Path(worker.__file__).with_name("process_lifetime.py"))), "job"]
    if job_ok:
        assert worker.main() == 0
        assert observed == expected + [
            (selected, dict(shell = False, stdin = subprocess.DEVNULL, stdout = output, stderr = error)),
        ]
        assert error.getvalue() == ""
    else:
        assert worker.main() == 1
        assert observed == expected  # No selected native process launched.
        assert "could not establish an isolated process job" in error.getvalue()


def test_windows_bounded_supervisor_uses_isolated_shipped_script(tmp_path, monkeypatch):
    from pathlib import Path
    from utils import llama_runtime_probe as probe

    observed = []
    selected = [str(tmp_path / "llama-server.exe"), "--version"]
    env = {"PATH": str(tmp_path)}

    class Stream:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def fileno(self):
            return 1

    proc = SimpleNamespace(pid = 123, stdout = Stream(), poll = lambda: 0, wait = lambda **kw: 0)
    chunks = iter([b"ok\n", b""])
    monkeypatch.setattr(probe, "os", SimpleNamespace(name = "nt", read = lambda *a: next(chunks)))
    monkeypatch.setattr(probe.process_lifetime, "spawn_on_lifetime_thread", lambda spawn: spawn())
    monkeypatch.setattr(probe.process_lifetime, "child_popen_kwargs", lambda: {})
    monkeypatch.setattr(probe.process_lifetime, "adopt_pid", lambda _: None)
    monkeypatch.setattr(probe.process_lifetime, "terminate_pid", lambda *a, **k: None)

    def launch(argv, **kwargs):
        observed.append((argv, kwargs))
        return proc

    monkeypatch.setattr(probe.subprocess, "Popen", launch)
    result = probe._bounded_command(selected, env, tmp_path, timeout = 1, limit = 10)
    assert result.stdout == "ok\n" and result.returncode == 0
    [(argv, options)] = observed
    worker = Path(probe.__file__).with_name("llama_runtime_probe_worker.py").resolve(strict = True)
    assert argv == [
        getattr(probe.sys, "_base_executable", None) or probe.sys.executable,
        "-I",
        "-S",
        str(worker),
        *selected,
    ]
    assert options["cwd"] == str(tmp_path) and options["env"] == env and options["shell"] is False
    assert options["stdin"] == probe.subprocess.DEVNULL


def test_bounded_supervisor_captures_both_streams(tmp_path):
    import os
    import sys
    from utils.llama_runtime_probe import _bounded_command

    result = _bounded_command(
        [sys.executable, "-B", "-c", "import sys; print('OUT'); print('ERR', file=sys.stderr)"],
        dict(os.environ),
        tmp_path,
        timeout = 5,
        limit = 128,
    )
    assert result.returncode == 0
    assert result.stdout.split() == ["ERR", "OUT"] or result.stdout.split() == ["OUT", "ERR"]


@pytest.mark.parametrize(
    "method, flag, output",
    [
        ("probe_build_number", "--version", "version: 12345\n"),
        ("probe_server_capabilities", "--help", "--threads N  set threads\n"),
    ],
)
@pytest.mark.parametrize("mutation", ["none", "before", "during", "failed"])
def test_qualified_hip_probe_deduplicates_only_verified_miss(
    tmp_path, registry_db, signed_owner, monkeypatch, method, flag, output, mutation
):
    from core.inference.llama_cpp import LlamaCppBackend as backend
    from utils import llama_runtime_probe as probe
    from utils.prebuilt import runtime_qualification as qualification

    pid, binary = _register(tmp_path)
    runtime = backend.resolve_selected_runtime(pid)
    monkeypatch.setattr(backend, "_NAMED_RUNTIME_LAUNCH_READY", True)
    # Exercise the real before/after checks with a synthetic, locally approved
    # bundle and a simulated catalog lookup; never execute a native model.
    monkeypatch.setattr(
        qualification, "managed_release_for_runtime", lambda _: SimpleNamespace(accelerator = "hip")
    )
    monkeypatch.setattr(
        qualification, "restrict_loader_environment", lambda _runtime, _release, env: env
    )
    monkeypatch.setattr(backend, "_llama_server_env_for_binary", staticmethod(lambda *_a, **_k: {}))
    full = backend._assert_selected_runtime_current
    checks, executions = [], []

    def counted(snapshot):
        checks.append(snapshot.public_revision)
        return full(snapshot)

    def child(snapshot, args, env):
        executions.append(tuple(args))
        if mutation == "during":
            binary.write_bytes(binary.read_bytes() + b"changed")
        if mutation == "failed":
            raise OSError("synthetic probe failure")
        return SimpleNamespace(returncode = 0, stdout = output, stderr = "")

    monkeypatch.setattr(backend, "_assert_selected_runtime_current", staticmethod(counted))
    monkeypatch.setattr(probe, "run_selected_probe", child)
    invoke = getattr(backend, method)
    if mutation == "before":
        binary.write_bytes(binary.read_bytes() + b"changed")
    if mutation in {"before", "during"}:
        with pytest.raises(RuntimeError, match = "changed|unavailable"):
            invoke(runtime = runtime)
        assert len(executions) == (0 if mutation == "before" else 1)
        return
    if mutation == "failed":
        result = invoke(runtime = runtime)
        assert len(checks) == 2  # pre-check and fail-closed caller recheck
        assert len(executions) == 1
        if method == "probe_build_number":
            assert result is None
        else:
            assert not result["help_probe_ok"]
        return
    result = invoke(runtime = runtime)
    assert len(checks) == 2 and executions == [(flag,)]  # one fresh pre/post pair
    assert invoke(runtime = runtime) == result
    assert len(checks) == 3 and executions == [(flag,)]  # independent full cache-hit check
    binary.write_bytes(binary.read_bytes() + b"changed")
    with pytest.raises(RuntimeError, match = "changed|unavailable"):
        invoke(runtime = runtime)
    assert len(executions) == 1
