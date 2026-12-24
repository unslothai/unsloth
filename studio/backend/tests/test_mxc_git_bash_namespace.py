# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.inference import mxc_probe, mxc_read_grants, os_sandbox, sandbox_windows_mxc

MSYS_STARTUP_FAILURE = (
    "      0 [main] bash (8852) C:\\Program Files\\Git\\bin\\..\\usr\\bin\\bash.exe: *** fatal error - "
    "NtCreateDirectoryObject(\\BaseNamedObjects\\msys-2.0S5-1888ae32e00d56aa): 0xC0000022\n"
)
DLL_INIT_FAILED = 3221225794  # 0xC0000142


@pytest.fixture(autouse = True)
def _fresh_probe_cache(monkeypatch):
    monkeypatch.setattr(mxc_read_grants, "ensure", lambda _roots: ())
    monkeypatch.setattr(mxc_read_grants, "revoke_recorded", lambda: ())
    mxc_probe.invalidate_cache()
    yield
    mxc_probe.invalidate_cache()


def _run_probe(
    monkeypatch,
    tmp_path,
    executable,
    kind,
    output,
    exit_code,
    cleanup = "complete",
):
    class Finished:
        returncode = exit_code

        def poll(self):
            return exit_code

        def communicate(self, timeout = None):
            return output, None

    monkeypatch.setattr(mxc_probe.sys, "platform", "win32")
    monkeypatch.setattr(
        mxc_probe.sys, "getwindowsversion", lambda: SimpleNamespace(build = 26100), raising = False
    )
    monkeypatch.setattr(mxc_probe.mxc_runtime, "wxc_path", lambda: tmp_path / "wxc-exec.exe")
    monkeypatch.setattr(mxc_probe.mxc_policy, "build_launch_request", lambda _plan: {})
    monkeypatch.setattr(mxc_probe.mxc_adapter, "spawn", lambda *_a, **_k: Finished())
    monkeypatch.setattr(mxc_probe.mxc_adapter, "abort", lambda _proc: None)
    monkeypatch.setattr(mxc_probe.mxc_adapter, "release_runtime", lambda _proc: None)
    monkeypatch.setattr(
        mxc_probe.mxc_adapter,
        "completion_result",
        lambda _proc: {"exitCode": exit_code, "cleanup": cleanup},
    )
    monkeypatch.setattr(mxc_probe.subprocess, "CREATE_NO_WINDOW", 0, raising = False)
    return mxc_probe._probe(str(tmp_path / executable), kind)


@pytest.mark.parametrize("cleanup", ["complete", "deferred"])
def test_git_bash_namespace_failure_is_named(monkeypatch, tmp_path, cleanup):
    available, reason = _run_probe(
        monkeypatch,
        tmp_path,
        "bash.exe",
        "terminal",
        MSYS_STARTUP_FAILURE,
        DLL_INIT_FAILED,
        cleanup,
    )
    assert available is False
    assert reason == mxc_probe.MSYS_NAMESPACE_REASON


@pytest.mark.parametrize(
    "executable, kind, output, cleanup",
    [
        ("bash.exe", "terminal", "bash: some other startup error\n", "complete"),
        # Uncertain cleanup outranks any diagnosis of the shell.
        ("bash.exe", "terminal", MSYS_STARTUP_FAILURE, "uncertain"),
        ("cmd.exe", "terminal", MSYS_STARTUP_FAILURE, "complete"),
        ("pwsh.exe", "terminal", MSYS_STARTUP_FAILURE, "complete"),
        ("python.exe", "python", MSYS_STARTUP_FAILURE, "complete"),
    ],
)
def test_other_failures_keep_the_generic_reason(
    monkeypatch, tmp_path, executable, kind, output, cleanup
):
    available, reason = _run_probe(
        monkeypatch, tmp_path, executable, kind, output, DLL_INIT_FAILED, cleanup
    )
    assert available is False
    assert reason == "the live MXC probe did not complete cleanly"


@pytest.mark.parametrize("cleanup", ["uncertain", "pending", None])
def test_unknown_cleanup_is_rejected_even_after_a_successful_exit(monkeypatch, tmp_path, cleanup):
    available, reason = _run_probe(monkeypatch, tmp_path, "python.exe", "python", "", 0, cleanup)
    assert available is False
    assert reason == "the live MXC probe did not complete cleanly"


# wxc-exec's last line with the fallback off on Windows Server 2025 (windows-latest), which has no BaseContainer.
NO_BASECONTAINER = (
    "error: BaseContainer is unavailable on this system and DACL fallback is disabled "
    "(fallback.allowDaclMutation=false). Run on a system with the BaseContainer API or bfscfg.exe, "
    "or set fallback.allowDaclMutation=true in your config.\n"
)


@pytest.mark.parametrize("cleanup", ["complete", "deferred", "uncertain"])
@pytest.mark.parametrize("executable, kind", [("python.exe", "python"), ("cmd.exe", "terminal")])
def test_a_missing_builtin_container_is_named(monkeypatch, tmp_path, executable, kind, cleanup):
    """It refuses before any container exists, so the cleanup state cannot hide it."""
    available, reason = _run_probe(
        monkeypatch, tmp_path, executable, kind, NO_BASECONTAINER, 1, cleanup
    )
    assert available is False
    assert reason == mxc_probe.NO_BUILTIN_CONTAINER_REASON


def _count_live_probes(monkeypatch, reason):
    clock = [1000.0]
    calls = []

    def leaping_monotonic():
        clock[0] += 86400.0
        return clock[0]

    monkeypatch.setattr(mxc_probe.time, "monotonic", leaping_monotonic)
    monkeypatch.setattr(mxc_probe.mxc_runtime, "installation_identity", lambda: "runtime-a")

    def live_probe(
        executable,
        execution_kind,
        cancel_event = None,
    ):
        calls.append(executable)
        return False, reason

    monkeypatch.setattr(mxc_probe, "_probe", live_probe)
    return clock, calls


@pytest.mark.parametrize(
    "reason", [mxc_probe.MSYS_NAMESPACE_REASON, "the live MXC probe did not complete cleanly"]
)
def test_a_failure_is_held_until_invalidated_not_until_a_timer(monkeypatch, tmp_path, reason):
    _clock, calls = _count_live_probes(monkeypatch, reason)
    bash = str(tmp_path / "bash.exe")
    for _ in range(5):
        assert mxc_probe.probe(bash, execution_kind = "terminal") == (False, reason)
    assert len(calls) == 1
    mxc_probe.invalidate_cache()
    mxc_probe.probe(bash, execution_kind = "terminal")
    assert len(calls) == 2
    mxc_probe.probe(bash, execution_kind = "terminal", force = True)
    assert len(calls) == 3


def test_an_invalidate_during_a_probe_keeps_its_result_out(monkeypatch, tmp_path):
    import threading

    _clock, calls = _count_live_probes(monkeypatch, "blocked before the fix")
    # The real answer builds this test's settings database inside the waits below.
    monkeypatch.setattr(mxc_probe.mxc_policy, "dacl_fallback_enabled", lambda: False)
    started, release = threading.Event(), threading.Event()
    live = mxc_probe._probe

    def slow(*args, **kwargs):
        started.set()
        release.wait(5)
        return live(*args, **kwargs)

    monkeypatch.setattr(mxc_probe, "_probe", slow)
    bash = str(tmp_path / "bash.exe")
    worker = threading.Thread(
        target = mxc_probe.probe, args = (bash,), kwargs = {"execution_kind": "terminal"}
    )
    worker.start()
    assert started.wait(5)
    mxc_probe.invalidate_cache()
    release.set()
    worker.join(5)
    mxc_probe.probe(bash, execution_kind = "terminal")
    assert len(calls) == 2, "a verdict from before the invalidate was cached"


def test_a_new_runtime_or_opt_in_probes_the_shell_again(monkeypatch, tmp_path):
    _clock, calls = _count_live_probes(monkeypatch, mxc_probe.MSYS_NAMESPACE_REASON)
    bash = str(tmp_path / "bash.exe")
    monkeypatch.delenv("UNSLOTH_MXC_ALLOW_DACL_FALLBACK", raising = False)
    mxc_probe.probe(bash, execution_kind = "terminal")
    monkeypatch.setenv("UNSLOTH_MXC_ALLOW_DACL_FALLBACK", "1")
    mxc_probe.probe(bash, execution_kind = "terminal")
    monkeypatch.setattr(mxc_probe.mxc_runtime, "installation_identity", lambda: "runtime-b")
    mxc_probe.probe(bash, execution_kind = "terminal")
    assert len(calls) == 3


def _incompatible_snapshot(monkeypatch):
    monkeypatch.setattr(sandbox_windows_mxc.sys, "platform", "win32")
    monkeypatch.setenv("UNSLOTH_MXC_ALLOW_DACL_FALLBACK", "1")
    monkeypatch.setattr(
        sandbox_windows_mxc.mxc_probe,
        "probe",
        lambda *_a, **_k: (False, mxc_probe.MSYS_NAMESPACE_REASON),
    )
    monkeypatch.setattr(sandbox_windows_mxc.mxc_runtime, "installation_identity", lambda: "runner")
    monkeypatch.setattr(
        mxc_probe.mxc_runtime,
        "probe_host_prep_steps",
        lambda **_kwargs: pytest.fail("host preparation was probed for a shell it cannot help"),
    )


def test_the_remediation_names_the_shell_not_setup(monkeypatch, tmp_path):
    _incompatible_snapshot(monkeypatch)
    capability = sandbox_windows_mxc.capability_snapshot(
        execution_kind = "terminal", selected_executable = str(tmp_path / "bash.exe")
    )
    assert capability.available is False
    assert capability.reason == mxc_probe.MSYS_NAMESPACE_REASON
    assert "Install the pinned" not in capability.remediation
    assert "prepare" not in capability.remediation
    assert "Python tool" in capability.remediation


def _terminal_plan(tmp_path, mode):
    return os_sandbox.ToolLaunchPlan(
        argv = (str(tmp_path / "bash.exe"), "-c", "echo hi"),
        workdir = str(tmp_path),
        env = {"PATH": "trusted"},
        requested_mode = mode,
        timeout_seconds = 10,
        execution_kind = "terminal",
    )


def test_auto_runs_the_terminal_with_software_safeguards(monkeypatch, tmp_path):
    _incompatible_snapshot(monkeypatch)
    prepared = os_sandbox.prepare_tool_launch(_terminal_plan(tmp_path, "auto"))
    assert prepared.backend == "software-safeguards"
    assert prepared.execution_record.effective_mode == "software_safeguards"
    assert prepared.argv[0] == str(tmp_path / "bash.exe")


def test_required_refuses_with_the_real_cause(monkeypatch, tmp_path):
    _incompatible_snapshot(monkeypatch)
    with pytest.raises(os_sandbox.SandboxUnavailableError) as raised:
        os_sandbox.prepare_tool_launch(_terminal_plan(tmp_path, "required"))
    assert "Git Bash" in str(raised.value)
    assert "Install the pinned" not in raised.value.remediation


def test_an_in_place_git_update_probes_the_shell_again(monkeypatch, tmp_path):
    _clock, calls = _count_live_probes(monkeypatch, mxc_probe.MSYS_NAMESPACE_REASON)
    bin_dir = tmp_path / "Git" / "usr" / "bin"
    bin_dir.mkdir(parents = True)
    bash = bin_dir / "bash.exe"
    bash.write_bytes(b"bash")
    runtime = bin_dir / "msys-2.0.dll"
    runtime.write_bytes(b"msys-old")
    mxc_probe.probe(str(bash), execution_kind = "terminal")
    mxc_probe.probe(str(bash), execution_kind = "terminal")
    assert len(calls) == 1
    runtime.write_bytes(b"msys-new-and-longer")
    mxc_probe.probe(str(bash), execution_kind = "terminal")
    assert len(calls) == 2


@pytest.fixture(autouse = True)
def _dacl_capable_pin(monkeypatch):
    # The AppContainer + DACL tier exists only in the MXC 1.0.1 pin; 1.1.0 turns all of it off.
    from core.inference import mxc_runtime
    monkeypatch.setenv(mxc_runtime.PIN_ENV, mxc_runtime.LEGACY_PIN.version)
