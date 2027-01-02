# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import importlib
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from core.inference import mxc_read_grants, mxc_runtime, os_sandbox, tools


@pytest.fixture(autouse = True)
def _dacl_journal_outside_grants(monkeypatch, tmp_path):
    # The live CI leg opts the runner into the DACL tier; these assert the default policy.
    monkeypatch.delenv("UNSLOTH_MXC_ALLOW_DACL_FALLBACK", raising = False)
    # A venv at the checkout root puts tmp_path under the sys.prefix grant, which the guard refuses.
    outside = Path(os.path.abspath(os.sep)) / "unsloth-test-dacl-journal-never-created"
    monkeypatch.setattr(mxc_runtime, "dacl_state_path", lambda: outside)
    monkeypatch.setattr(mxc_runtime, "dacl_state_dir", lambda: tmp_path)
    monkeypatch.setattr(mxc_read_grants, "ensure", lambda _roots: ())
    monkeypatch.setattr(mxc_read_grants, "revoke_recorded", lambda: ())


def _plan(tmp_path, mode = "auto"):
    return os_sandbox.ToolLaunchPlan(
        argv = (str(Path(__file__).resolve()), "arg"),
        workdir = str(tmp_path),
        env = {"PATH": "trusted"},
        requested_mode = mode,
        timeout_seconds = 10,
        execution_kind = "python",
    )


def _unavailable():
    return os_sandbox.SandboxCapability(
        backend = "mxc-processcontainer",
        available = False,
        reason = "controlled unavailable",
        environment = "win32",
        remediation = "install the pinned runner",
    )


def test_auto_unavailable_preserves_original_launch(monkeypatch, tmp_path):
    plan = _plan(tmp_path)
    monkeypatch.setattr(os_sandbox, "capability_snapshot", lambda **_kwargs: _unavailable())
    prepared = os_sandbox.prepare_tool_launch(plan)
    assert prepared.argv == plan.argv
    assert prepared.workdir == plan.workdir
    assert prepared.env is plan.env
    assert prepared.preexec_fn is plan.preexec_fn
    assert prepared.backend == "software-safeguards"
    assert prepared.execution_record.effective_mode == "software_safeguards"


def test_required_unavailable_refuses_with_remediation(monkeypatch, tmp_path):
    plan = _plan(tmp_path, "required")
    monkeypatch.setattr(os_sandbox, "capability_snapshot", lambda **_kwargs: _unavailable())
    with pytest.raises(
        os_sandbox.SandboxUnavailableError, match = "controlled unavailable"
    ) as raised:
        os_sandbox.prepare_tool_launch(plan)
    assert "pinned runner" in raised.value.remediation


def test_windows_terminal_uses_its_own_capability_identity(monkeypatch, tmp_path):
    from core.inference import sandbox_windows_mxc

    monkeypatch.setattr(sandbox_windows_mxc.sys, "platform", "win32")
    observed = []
    monkeypatch.setattr(
        sandbox_windows_mxc.mxc_probe,
        "probe",
        lambda executable, **kwargs: (
            observed.append((executable, kwargs["execution_kind"])) or (True, "ok")
        ),
    )
    monkeypatch.setattr(sandbox_windows_mxc.mxc_runtime, "installation_identity", lambda: "runner")
    capability = sandbox_windows_mxc.capability_snapshot(
        execution_kind = "terminal",
        selected_executable = str(tmp_path / "cmd.exe"),
    )
    assert capability.available
    assert observed == [(str(tmp_path / "cmd.exe"), "terminal")]


@pytest.mark.parametrize(
    ("steps", "advised"),
    [(("prepare-system-drive", "prepare-null-device"), True), ((), False), (None, False)],
    ids = ["missing", "prepared", "unknown"],
)
def test_unavailable_capability_names_the_host_prep_command(monkeypatch, tmp_path, steps, advised):
    from core.inference import mxc_probe, sandbox_windows_mxc

    monkeypatch.setattr(sandbox_windows_mxc.sys, "platform", "win32")
    monkeypatch.setattr(mxc_probe, "_host_prep_cache", {})
    monkeypatch.setattr(sandbox_windows_mxc.mxc_probe, "probe", lambda *_a, **_k: (False, "no"))
    monkeypatch.setattr(sandbox_windows_mxc.mxc_runtime, "installation_identity", lambda: "runner")
    monkeypatch.setattr(mxc_probe.mxc_runtime, "probe_host_prep_steps", lambda **_kwargs: steps)
    monkeypatch.setenv("UNSLOTH_MXC_ALLOW_DACL_FALLBACK", "1")
    capability = sandbox_windows_mxc.capability_snapshot(
        execution_kind = "python", selected_executable = str(tmp_path / "python.exe")
    )
    assert ("--prepare-host" in capability.remediation) is advised
    assert ("undone by every reboot" in capability.remediation) is advised
    assert "install_mxc_prebuilt.py" in capability.remediation or not advised


def test_an_inconclusive_host_prep_check_is_asked_again(monkeypatch):
    from core.inference import mxc_probe

    monkeypatch.setattr(mxc_probe, "_host_prep_cache", {})
    monkeypatch.setattr(mxc_probe.mxc_runtime, "installation_identity", lambda: "runner")
    answers = [None, ("prepare-null-device",)]
    monkeypatch.setattr(
        mxc_probe.mxc_runtime, "probe_host_prep_steps", lambda **_kwargs: answers.pop(0)
    )
    assert mxc_probe.host_prep_remediation() is None
    assert "prepare-null-device" in mxc_probe.host_prep_remediation()
    assert "prepare-null-device" in mxc_probe.host_prep_remediation()
    assert answers == []


def test_host_prep_is_not_advised_without_the_dacl_opt_in(monkeypatch, tmp_path):
    from core.inference import mxc_probe, sandbox_windows_mxc

    monkeypatch.setattr(sandbox_windows_mxc.sys, "platform", "win32")
    monkeypatch.setattr(mxc_probe, "_host_prep_cache", {})
    monkeypatch.delenv("UNSLOTH_MXC_ALLOW_DACL_FALLBACK", raising = False)
    monkeypatch.setattr(sandbox_windows_mxc.mxc_probe, "probe", lambda *_a, **_k: (False, "no"))
    monkeypatch.setattr(sandbox_windows_mxc.mxc_runtime, "installation_identity", lambda: "runner")
    monkeypatch.setattr(
        mxc_probe.mxc_runtime,
        "probe_host_prep_steps",
        lambda **_kwargs: pytest.fail("host preparation was probed with the DACL tier off"),
    )
    capability = sandbox_windows_mxc.capability_snapshot(
        execution_kind = "python", selected_executable = str(tmp_path / "python.exe")
    )
    assert "--prepare-host" not in capability.remediation
    assert "UNSLOTH_MXC_ALLOW_DACL_FALLBACK=1" in capability.remediation


def test_available_capability_never_runs_the_host_prep_probe(monkeypatch, tmp_path):
    from core.inference import mxc_probe, sandbox_windows_mxc

    monkeypatch.setattr(sandbox_windows_mxc.sys, "platform", "win32")
    monkeypatch.setattr(sandbox_windows_mxc.mxc_probe, "probe", lambda *_a, **_k: (True, "ok"))
    monkeypatch.setattr(sandbox_windows_mxc.mxc_runtime, "installation_identity", lambda: "runner")
    monkeypatch.setattr(
        mxc_probe.mxc_runtime,
        "probe_host_prep_steps",
        lambda **_kwargs: pytest.fail("a qualified host was probed for host preparation"),
    )
    capability = sandbox_windows_mxc.capability_snapshot(
        execution_kind = "python", selected_executable = str(tmp_path / "python.exe")
    )
    assert "--prepare-host" not in capability.remediation


@pytest.mark.parametrize("name", ["powershell.exe", "pwsh.exe"])
def test_terminal_probe_supports_powershell_argv(name, tmp_path):
    from core.inference import mxc_probe

    argv = mxc_probe._terminal_probe(
        str(tmp_path / name),
        tmp_path,
        tmp_path / "other's secret.txt",
        tmp_path / "outside write.txt",
    )
    assert argv[:5] == (
        str(tmp_path / name),
        "-NoLogo",
        "-NoProfile",
        "-NonInteractive",
        "-Command",
    )
    assert "UNSLOTH_MXC_TERMINAL_PROBE_OK" in argv[-1]
    assert "other''s secret.txt" in argv[-1]


def test_terminal_probe_supports_native_bash_argv(tmp_path):
    from core.inference import mxc_probe

    argv = mxc_probe._terminal_probe(
        str(tmp_path / "bash.exe"),
        tmp_path,
        tmp_path / "secret.txt",
        tmp_path / "outside.txt",
    )
    assert argv[:2] == (str(tmp_path / "bash.exe"), "-c")
    assert "UNSLOTH_MXC_TERMINAL_PROBE_OK" in argv[-1]


def test_unexpected_planner_failure_never_becomes_auto_host_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(
        os_sandbox, "prepare_tool_launch", lambda _plan: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    with pytest.raises(os_sandbox.SandboxBuildError, match = "without host fallback"):
        tools._prepare_tool_launch(_plan(tmp_path))


def test_selected_python_spelling_is_preserved_in_trusted_policy(monkeypatch, tmp_path):
    from core.inference import mxc_policy

    monkeypatch.setattr(mxc_policy.sys, "platform", "win32")
    selected = str(tmp_path / "venv" / "Scripts" / "python.exe")
    Path(selected).parent.mkdir(parents = True)
    Path(selected).touch()
    plan = os_sandbox.ToolLaunchPlan(
        argv = (selected, "-u", str(tmp_path / "tool.py")),
        workdir = str(tmp_path),
        env = {"PATH": str(Path(selected).parent)},
        execution_kind = "python",
    )
    request = mxc_policy.build_launch_request(plan)
    assert request["config"]["containerId"].startswith("unsloth-")
    assert request["policyHash"].startswith("sha256:")
    assert request["config"]["filesystem"]["readwritePaths"] == [str(tmp_path)]
    assert request["config"]["fallback"] == {"allowDaclMutation": False}
    assert request["config"]["ui"] == {"disable": False, "clipboard": "none", "injection": False}
    assert request["config"]["processContainer"]["ui"]["isolation"] == "container"


@pytest.mark.skipif(sys.platform != "win32", reason = "requires Windows MXC launch routing")
def test_dacl_refusal_after_successful_probe_is_never_replayed(monkeypatch, tmp_path):
    from core.inference import sandbox_windows_mxc

    plan = _plan(tmp_path, "required")
    identity = "qualified-runner"
    capability = os_sandbox.SandboxCapability(
        backend = "mxc-processcontainer",
        available = True,
        reason = "probe passed before the host changed",
        environment = "win32",
        profile_id = mxc_runtime.PROFILE_ID,
        environment_fingerprint = sandbox_windows_mxc._capability_fingerprint(
            identity, "python", plan.argv[0]
        ),
    )
    monkeypatch.setattr(os_sandbox, "capability_snapshot", lambda **_kwargs: capability)
    monkeypatch.setattr(sandbox_windows_mxc.mxc_runtime, "installation_identity", lambda: identity)
    monkeypatch.setattr(
        sandbox_windows_mxc.mxc_adapter,
        "spawn",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError("fallback.allowDaclMutation=false refused Tier 3")
        ),
    )
    host_calls = []
    monkeypatch.setattr(subprocess, "Popen", lambda *_args, **_kwargs: host_calls.append(True))

    prepared = os_sandbox.prepare_tool_launch(plan)
    assert "ui_isolation" in prepared.execution_record.retained_safeguards
    with pytest.raises(os_sandbox.SandboxBuildError, match = "without host replay"):
        os_sandbox.spawn_prepared_launch(prepared)
    assert host_calls == []


def test_capability_probe_is_single_flight_and_keyed_by_runtime(monkeypatch, tmp_path):
    from core.inference import mxc_probe

    mxc_probe.invalidate_cache()
    identity = ["generation-a"]
    calls = []
    monkeypatch.setattr(mxc_probe.mxc_runtime, "installation_identity", lambda: identity[0])

    def live_probe(
        executable,
        execution_kind,
        cancel_event = None,
    ):
        calls.append((identity[0], executable, execution_kind))
        time.sleep(0.05)
        return True, "qualified"

    monkeypatch.setattr(mxc_probe, "_probe", live_probe)
    executable = str(tmp_path / "python.exe")
    with ThreadPoolExecutor(max_workers = 4) as executor:
        results = list(
            executor.map(
                lambda _index: mxc_probe.probe(executable, execution_kind = "python"), range(4)
            )
        )
    assert results == [(True, "qualified")] * 4
    assert len(calls) == 1

    identity[0] = "generation-b"
    assert mxc_probe.probe(executable, execution_kind = "python") == (True, "qualified")
    assert len(calls) == 2


def test_cancelled_probe_waiter_does_not_block_behind_the_live_probe(monkeypatch, tmp_path):
    from core.inference import mxc_probe

    mxc_probe.invalidate_cache()
    started = threading.Event()
    release = threading.Event()
    calls = []
    monkeypatch.setattr(mxc_probe.mxc_runtime, "installation_identity", lambda: "generation")
    # The real answer builds a settings database (one per test home) inside the waits below.
    monkeypatch.setattr(mxc_probe.mxc_policy, "dacl_fallback_enabled", lambda: False)

    def live_probe(*_args, **_kwargs):
        calls.append(True)
        started.set()
        assert release.wait(5)
        return True, "qualified"

    monkeypatch.setattr(mxc_probe, "_probe", live_probe)
    executable = str(tmp_path / "python.exe")
    cancel = threading.Event()
    with ThreadPoolExecutor(max_workers = 2) as executor:
        leader = executor.submit(mxc_probe.probe, executable)
        assert started.wait(2)
        waiter = executor.submit(mxc_probe.probe, executable, cancel_event = cancel)
        cancel.set()
        assert waiter.result(timeout = 1) == (False, "MXC capability probe was cancelled")
        assert not release.is_set()
        mxc_probe.invalidate_cache()
        release.set()
        assert leader.result(timeout = 2) == (True, "qualified")
    assert calls == [True]


@pytest.mark.skipif(sys.platform != "win32", reason = "requires Windows MXC launch routing")
def test_runner_replacement_after_probe_is_refused_before_spawn(monkeypatch, tmp_path):
    from core.inference import sandbox_windows_mxc

    plan = _plan(tmp_path, "required")
    qualified_identity = "qualified-runner"
    fingerprint = sandbox_windows_mxc._capability_fingerprint(
        qualified_identity, "python", plan.argv[0]
    )
    capability = os_sandbox.SandboxCapability(
        backend = "mxc-processcontainer",
        available = True,
        reason = "qualified",
        environment = "win32",
        profile_id = mxc_runtime.PROFILE_ID,
        environment_fingerprint = fingerprint,
    )
    monkeypatch.setattr(os_sandbox, "capability_snapshot", lambda **_kwargs: capability)
    monkeypatch.setattr(
        sandbox_windows_mxc.mxc_runtime,
        "installation_identity",
        lambda: "replacement-runner",
    )
    spawned = []
    monkeypatch.setattr(
        sandbox_windows_mxc.mxc_adapter,
        "spawn",
        lambda *_args, **_kwargs: spawned.append(True),
    )
    prepared = os_sandbox.prepare_tool_launch(plan)
    with pytest.raises(os_sandbox.SandboxBuildError, match = "changed after capability"):
        os_sandbox.spawn_prepared_launch(prepared)
    assert spawned == []


def test_terminal_policy_preserves_constructed_shell_argv(monkeypatch, tmp_path):
    from core.inference import mxc_policy

    shell = tmp_path / "Program Files" / "PowerShell" / "7" / "pwsh.exe"
    shell.parent.mkdir(parents = True)
    shell.touch()
    monkeypatch.setattr(mxc_policy.sys, "platform", "win32")
    plan = os_sandbox.ToolLaunchPlan(
        argv = (str(shell), "-NoProfile", "-Command", '"quoted"; $env:VALUE | Out-File "x y.txt"'),
        workdir = str(tmp_path),
        env = {"PATH": str(shell.parent)},
        execution_kind = "terminal",
    )
    request = mxc_policy.build_launch_request(plan)
    assert request["config"]["process"]["commandLine"] == subprocess.list2cmdline(list(plan.argv))
    assert request["config"]["fallback"]["allowDaclMutation"] is False


def test_wsl_bash_is_refused_before_execution(monkeypatch, tmp_path):
    from core.inference import mxc_policy

    shell = tmp_path / "Windows" / "System32" / "bash.exe"
    shell.parent.mkdir(parents = True)
    shell.touch()
    monkeypatch.setattr(mxc_policy.sys, "platform", "win32")
    plan = os_sandbox.ToolLaunchPlan(
        argv = (str(shell), "-c", "echo hi"),
        workdir = str(tmp_path),
        env = {},
        execution_kind = "terminal",
    )
    with pytest.raises(mxc_policy.MxcPolicyError, match = "WSL-backed"):
        mxc_policy.build_launch_request(plan)


@pytest.mark.skipif(sys.platform != "win32", reason = "requires Windows junction semantics")
def test_workdir_junction_escape_is_refused(monkeypatch, tmp_path):
    from core.inference import mxc_policy

    if not hasattr(os.path, "isjunction"):
        pytest.skip("junction detection requires Python 3.12 on Windows")
    workdir = tmp_path / "会話"
    outside = tmp_path / "other-chat"
    workdir.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("secret", encoding = "utf-8")
    junction = workdir / "junction_to_secret"
    created = subprocess.run(
        ["cmd", "/d", "/c", "mklink", "/J", str(junction), str(outside)],
        capture_output = True,
        text = True,
        check = False,
    )
    if created.returncode != 0:
        pytest.skip(f"junction creation unavailable: {created.stderr or created.stdout}")
    monkeypatch.setattr(mxc_policy.sys, "platform", "win32")
    plan = os_sandbox.ToolLaunchPlan(
        argv = (sys.executable, "-c", "print('never')"),
        workdir = str(workdir),
        env = {},
        execution_kind = "python",
    )
    with pytest.raises(mxc_policy.MxcPolicyError, match = "reparse point"):
        mxc_policy.build_launch_request(plan)


def test_workdir_hard_link_to_outside_object_is_refused(monkeypatch, tmp_path):
    from core.inference import mxc_policy

    workdir = tmp_path / "workdir"
    outside = tmp_path / "other-chat"
    workdir.mkdir()
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("secret", encoding = "utf-8")
    try:
        os.link(secret, workdir / "linked-secret.txt")
    except OSError as exc:
        pytest.skip(f"hard-link creation unavailable: {exc}")
    monkeypatch.setattr(mxc_policy.sys, "platform", "win32")
    plan = os_sandbox.ToolLaunchPlan(
        argv = (sys.executable, "-c", "print('never')"),
        workdir = str(workdir),
        env = {},
        execution_kind = "python",
    )
    with pytest.raises(mxc_policy.MxcPolicyError, match = "hard-linked"):
        mxc_policy.build_launch_request(plan)


def _policy_plan(workdir, mode = "auto"):
    # A plain file: a venv's python is a symlink on POSIX, which the policy refuses.
    runtime = Path(workdir).parent / "runtime" / "python.exe"
    runtime.parent.mkdir(exist_ok = True)
    runtime.touch()
    return os_sandbox.ToolLaunchPlan(
        argv = (str(runtime), "-c", "print('ok')"),
        workdir = str(workdir),
        env = {},
        requested_mode = mode,
        execution_kind = "python",
    )


def _workload_env(request):
    return dict(entry.split("=", 1) for entry in request["config"]["process"]["env"])


def test_localappdata_prefers_host_profile_so_appcontainer_temp_exists(monkeypatch, tmp_path):
    """AppContainer rewrites TEMP under launch LOCALAPPDATA; that root must be the real profile (#23646)."""
    from core.inference import mxc_policy

    host = tmp_path / "host-local"
    host.mkdir()
    workdir = tmp_path / "workdir"
    workdir.mkdir()
    monkeypatch.setenv("LOCALAPPDATA", str(host))
    monkeypatch.setattr(mxc_policy.sys, "platform", "win32")
    request = mxc_policy.build_launch_request(_policy_plan(workdir))
    assert _workload_env(request)["LOCALAPPDATA"] == os.path.realpath(host)


def test_localappdata_falls_back_to_workdir_when_host_profile_missing(monkeypatch, tmp_path):
    from core.inference import mxc_policy

    workdir = tmp_path / "workdir"
    workdir.mkdir()
    monkeypatch.delenv("LOCALAPPDATA", raising = False)
    monkeypatch.setattr(mxc_policy.sys, "platform", "win32")
    request = mxc_policy.build_launch_request(_policy_plan(workdir))
    assert _workload_env(request)["LOCALAPPDATA"] == str(workdir)


def test_workdir_hard_links_within_it_are_allowed(monkeypatch, tmp_path):
    # uv and pip hard-link from caches, so nlink > 1 must not be refused.
    from core.inference import mxc_policy

    workdir = tmp_path / "workdir"
    workdir.mkdir()
    (workdir / "a.txt").write_text("same", encoding = "utf-8")
    try:
        os.link(workdir / "a.txt", workdir / "b.txt")
    except OSError as exc:
        pytest.skip(f"hard-link creation unavailable: {exc}")
    monkeypatch.setattr(mxc_policy.sys, "platform", "win32")
    request = mxc_policy.build_launch_request(_policy_plan(workdir))
    assert request["launchLimitations"] == ()


@pytest.mark.parametrize("mode", ["auto", "required"])
def test_oversized_workdir_degrades_auto_and_refuses_required(monkeypatch, tmp_path, mode):
    from core.inference import mxc_policy

    for index in range(8):
        (tmp_path / f"f{index}.txt").write_text("x", encoding = "utf-8")
    monkeypatch.setattr(mxc_policy.sys, "platform", "win32")
    monkeypatch.setattr(os_sandbox, "WORKDIR_SCAN_ENTRIES", 3)
    if mode == "required":
        with pytest.raises(mxc_policy.MxcPolicyError, match = "too large"):
            mxc_policy.build_launch_request(_policy_plan(tmp_path, mode))
        return
    request = mxc_policy.build_launch_request(_policy_plan(tmp_path, mode))
    assert request["launchLimitations"] == (os_sandbox.WORKDIR_SCAN_INCOMPLETE,)
    mxc_policy.verify_launch_identities(request)


def test_incomplete_workdir_scan_is_named_on_the_execution_record(monkeypatch, tmp_path):
    from core.inference import sandbox_windows_mxc

    plan = _plan(tmp_path, "auto")
    capability = os_sandbox.SandboxCapability(
        backend = "mxc-processcontainer",
        available = True,
        reason = "qualified",
        environment = "win32",
        profile_id = mxc_runtime.PROFILE_ID,
        limitations = ("mxc_preview_not_a_security_boundary",),
    )
    monkeypatch.setattr(
        sandbox_windows_mxc.mxc_policy,
        "build_launch_request",
        lambda _plan: {
            "policyHash": "sha256:controlled",
            "launchLimitations": (os_sandbox.WORKDIR_SCAN_INCOMPLETE,),
        },
    )
    prepared = sandbox_windows_mxc.prepare(plan, capability)
    assert prepared.launch_limitations == (os_sandbox.WORKDIR_SCAN_INCOMPLETE,)
    assert os_sandbox.WORKDIR_SCAN_INCOMPLETE in prepared.execution_record.limitations


def test_a_project_launch_gets_its_own_temp_dir_removed_at_cleanup(monkeypatch, tmp_path):
    from core.inference import sandbox_windows_mxc

    shared = tmp_path / "studio-temp" / "project-tool-shared"
    shared.mkdir(parents = True)
    host_file = tmp_path / "host.txt"
    host_file.write_text("host")
    os.link(host_file, shared / "alias.txt")
    built = []
    monkeypatch.setattr(
        sandbox_windows_mxc.mxc_policy,
        "build_launch_request",
        lambda plan, **_kw: built.append(plan) or {"policyHash": "sha256:controlled"},
    )
    capability = os_sandbox.SandboxCapability(
        backend = "mxc-processcontainer",
        available = True,
        reason = "qualified",
        environment = "win32",
        profile_id = mxc_runtime.PROFILE_ID,
    )
    plan = replace(
        _plan(tmp_path),
        private_temp_dir = str(shared),
        env = {"PATH": "trusted", **{key: str(shared) for key in ("TEMP", "TMP", "TMPDIR")}},
    )
    prepared = sandbox_windows_mxc.prepare(plan, capability)
    call_temp = built[0].private_temp_dir
    assert Path(call_temp).parent == shared.parent and Path(call_temp).is_dir()
    assert list(Path(call_temp).iterdir()) == []
    assert {built[0].env[key] for key in ("TEMP", "TMP", "TMPDIR")} == {call_temp}
    assert prepared.env["TEMP"] == call_temp
    prepared.cleanup()
    assert not os.path.exists(call_temp)
    assert (shared / "alias.txt").exists()


def test_registered_model_folders_are_granted_read_only(monkeypatch, tmp_path):
    from core.inference import mxc_policy

    workdir = tmp_path / "workdir"
    models = tmp_path / "models"
    inside = workdir / "local-models"
    for path in (workdir, models, inside):
        path.mkdir()
    missing = tmp_path / "gone"
    monkeypatch.setattr(mxc_policy.sys, "platform", "win32")
    monkeypatch.setattr(
        os_sandbox, "model_library_roots", lambda: (str(models), str(missing), str(inside))
    )
    # Only the runtime's own dir: here sys.prefix may contain tmp_path and swallow the grant.
    monkeypatch.setattr(
        mxc_policy,
        "_runtime_read_roots",
        lambda executable, extra = (): [os.path.dirname(executable)],
    )
    request = mxc_policy.build_launch_request(_policy_plan(workdir))
    filesystem = request["config"]["filesystem"]
    assert str(models) in filesystem["readonlyPaths"]
    assert str(missing) not in filesystem["readonlyPaths"]
    assert str(inside) not in filesystem["readonlyPaths"]
    assert filesystem["readwritePaths"] == [str(workdir)]


@pytest.mark.skipif(sys.platform != "win32", reason = "requires Windows 8.3 short names")
def test_short_name_workdir_is_not_mistaken_for_a_reparse_point(monkeypatch, tmp_path):
    import ctypes
    from core.inference import mxc_policy

    workdir = tmp_path / "long directory name for 8dot3"
    workdir.mkdir()
    buffer = ctypes.create_unicode_buffer(1024)
    if not ctypes.windll.kernel32.GetShortPathNameW(str(workdir), buffer, 1024):
        pytest.skip("GetShortPathNameW failed")
    short = buffer.value
    if os.path.normcase(short) == os.path.normcase(str(workdir)):
        pytest.skip("8.3 name generation is disabled on this volume")
    monkeypatch.setattr(mxc_policy.sys, "platform", "win32")
    canonical = mxc_policy._safe_canonical_path(short, directory = True)
    assert os.path.normcase(canonical) == os.path.normcase(os.path.realpath(workdir))


@pytest.mark.parametrize(
    "path",
    [
        r"\\server\share\workdir",
        r"\\?\C:\workdir",
        r"\\.\C:\workdir",
        r"C:\workdir\file.txt:secret",
        "C:\\workdir\\e\u0301",
    ],
)
@pytest.mark.skipif(sys.platform != "win32", reason = "requires Windows path semantics")
def test_unsupported_windows_path_namespaces_are_refused(monkeypatch, path):
    from core.inference import mxc_policy
    monkeypatch.setattr(mxc_policy.sys, "platform", "win32")
    with pytest.raises(mxc_policy.MxcPolicyError, match = "not supported"):
        mxc_policy._safe_canonical_path(path, directory = True)


def test_direct_adapter_sends_the_exact_canonical_config(monkeypatch, tmp_path):
    import base64
    import json
    from types import SimpleNamespace

    from core.inference import mxc_adapter, mxc_policy

    config = {
        "version": mxc_runtime.MXC_SCHEMA_VERSION,
        "fallback": {"allowDaclMutation": False},
        "ui": {"disable": False},
    }
    request = {
        "config": config,
        "configBytes": mxc_policy.canonical_config_bytes(config),
        "policyHash": mxc_policy.compute_policy_hash(config),
    }
    lease = SimpleNamespace(
        info = SimpleNamespace(path = tmp_path / "wxc-exec.exe", sha256 = "digest"),
        release = lambda: None,
    )
    monkeypatch.setattr(mxc_adapter.mxc_runtime, "acquire_runtime", lambda: lease)
    monkeypatch.setattr(mxc_adapter.mxc_policy, "verify_launch_identities", lambda _request: None)
    observed = {}

    class Proc:
        returncode = None

    def popen(argv, **kwargs):
        observed["argv"] = argv
        observed["kwargs"] = kwargs
        return Proc()

    monkeypatch.setattr(mxc_adapter.subprocess, "Popen", popen)
    proc = mxc_adapter.spawn(request)
    sent = base64.b64decode(observed["argv"][2])
    assert observed["argv"][:2] == [str(lease.info.path), "--config-base64"]
    assert sent == request["configBytes"]
    assert json.loads(sent)["fallback"]["allowDaclMutation"] is False
    assert json.loads(sent)["ui"]["disable"] is False
    assert proc._mxc_backend_tier == "unknown"


def test_policy_mutation_is_refused_before_wxc_dispatch(monkeypatch):
    from core.inference import mxc_adapter, mxc_policy

    config = {
        "fallback": {"allowDaclMutation": False},
        "ui": {"disable": False},
    }
    request = {
        "config": config,
        "configBytes": mxc_policy.canonical_config_bytes(config),
        "policyHash": mxc_policy.compute_policy_hash(config),
    }
    request["config"]["fallback"]["allowDaclMutation"] = True
    monkeypatch.setattr(
        mxc_adapter.subprocess,
        "Popen",
        lambda *_args, **_kwargs: pytest.fail("mutated configuration was executed"),
    )
    with pytest.raises(mxc_adapter.MxcAdapterError, match = "changed before dispatch"):
        mxc_adapter.spawn(request)


@pytest.mark.parametrize("dacl, grants", [(True, True), (True, False)])
def test_a_launch_holds_the_read_grants_until_its_last_cleanup(monkeypatch, tmp_path, dacl, grants):
    from core.inference import sandbox_windows_mxc

    released = []
    lease = type("Lease", (), {"release": lambda self: released.append("grants")})()
    monkeypatch.setattr(sandbox_windows_mxc.mxc_policy, "dacl_fallback_enabled", lambda: dacl)
    monkeypatch.setattr(mxc_read_grants, "enabled", lambda: grants)
    monkeypatch.setattr(mxc_read_grants, "hold", lambda: released.append("hold") or lease)

    def build(_plan, **_kw):
        released.append("build")
        return {"policyHash": "sha256:controlled"}

    monkeypatch.setattr(sandbox_windows_mxc.mxc_policy, "build_launch_request", build)
    capability = os_sandbox.SandboxCapability(
        backend = "mxc-processcontainer",
        available = True,
        reason = "qualified",
        environment = "win32",
        profile_id = mxc_runtime.PROFILE_ID,
    )
    prepared = sandbox_windows_mxc.prepare(_plan(tmp_path), capability)
    prepared.cleanup_callbacks.append(lambda: released.append("workload"))
    prepared.cleanup()
    assert released == ["hold", "build", "workload", "grants"]


def test_a_launch_that_fails_to_build_gives_its_grant_lease_back(monkeypatch, tmp_path):
    from core.inference import sandbox_windows_mxc

    released = []
    lease = type("Lease", (), {"release": lambda self: released.append("grants")})()
    monkeypatch.setattr(sandbox_windows_mxc.mxc_policy, "dacl_fallback_enabled", lambda: True)
    monkeypatch.setattr(mxc_read_grants, "enabled", lambda: True)
    monkeypatch.setattr(mxc_read_grants, "hold", lambda: lease)

    def refuse(_plan, **_kw):
        raise sandbox_windows_mxc.mxc_policy.MxcPolicyError("controlled refusal")

    monkeypatch.setattr(sandbox_windows_mxc.mxc_policy, "build_launch_request", refuse)
    with pytest.raises(os_sandbox.SandboxBuildError, match = "controlled refusal"):
        sandbox_windows_mxc.prepare(_plan(tmp_path), _unavailable())
    assert released == ["grants"]


def test_a_launch_whose_grant_lease_cannot_be_recorded_is_refused(monkeypatch, tmp_path):
    from core.inference import sandbox_windows_mxc

    def refuse():
        raise mxc_read_grants.ReadGrantError("controlled lease failure")

    built = []
    monkeypatch.setattr(mxc_read_grants, "hold_before_build", refuse)
    monkeypatch.setattr(
        sandbox_windows_mxc.mxc_policy,
        "build_launch_request",
        lambda _plan, **_kw: built.append(True) or {"policyHash": "sha256:controlled"},
    )
    with pytest.raises(os_sandbox.SandboxBuildError, match = "controlled lease failure"):
        sandbox_windows_mxc.prepare(_plan(tmp_path), _unavailable())
    assert built == []


def test_launch_failure_is_not_replayed(monkeypatch, tmp_path):
    calls = []
    prepared = os_sandbox.PreparedSandboxLaunch(
        argv = ("model-authored.exe", "argument"),
        workdir = str(tmp_path),
        env = {},
        preexec_fn = None,
        backend = "mxc-processcontainer",
    )

    def fail(_prepared, _kwargs):
        calls.append("mxc")
        raise os_sandbox.SandboxBuildError("controlled launch failure")

    prepared.spawn_callback = fail
    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_k: calls.append("host"))
    with pytest.raises(os_sandbox.SandboxBuildError, match = "controlled"):
        os_sandbox.spawn_prepared_launch(prepared)
    assert calls == ["mxc"]


@pytest.mark.skipif(sys.platform != "win32", reason = "requires Windows MXC launch routing")
def test_auto_spawn_failure_before_dispatch_uses_software_safeguards(monkeypatch, tmp_path):
    from core.inference import mxc_adapter, sandbox_windows_mxc

    plan = _plan(tmp_path, "auto")
    identity = "qualified-wxc"
    capability = os_sandbox.SandboxCapability(
        backend = "mxc-processcontainer",
        available = True,
        reason = "qualified",
        environment = "win32",
        profile_id = mxc_runtime.PROFILE_ID,
        environment_fingerprint = sandbox_windows_mxc._capability_fingerprint(
            identity, "python", plan.argv[0]
        ),
    )
    monkeypatch.setattr(os_sandbox, "capability_snapshot", lambda **_kwargs: capability)
    monkeypatch.setattr(sandbox_windows_mxc.mxc_runtime, "installation_identity", lambda: identity)
    monkeypatch.setattr(
        sandbox_windows_mxc.mxc_adapter,
        "spawn",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            mxc_adapter.MxcAdapterError("CreateProcess failed", stage = "spawn")
        ),
    )
    calls = []
    envs = []
    packages = Path(plan.workdir) / os_sandbox.SESSION_PACKAGES_RELPATH
    packages.mkdir(parents = True, exist_ok = True)

    class Proc:
        pass

    monkeypatch.setattr(
        sandbox_windows_mxc.subprocess,
        "Popen",
        lambda argv, **kwargs: calls.append(tuple(argv))
        or envs.append(kwargs.get("env"))
        or Proc(),
    )
    promised = os_sandbox.prepare_tool_launch(replace(plan, host_fallback = False))
    with pytest.raises(os_sandbox.SandboxBuildError, match = "Call the tool again"):
        os_sandbox.spawn_prepared_launch(promised)
    assert not calls and os_sandbox.cached_tool_isolation("python") is False
    prepared = os_sandbox.prepare_tool_launch(plan)
    os_sandbox.spawn_prepared_launch(prepared)
    assert calls == [plan.argv]
    assert str(packages) in envs[0]["PYTHONPATH"].split(os.pathsep)
    assert prepared.backend == "software-safeguards"
    assert prepared.execution_record.effective_mode == "software_safeguards"


def test_auto_cancellation_before_dispatch_never_replays_on_host(monkeypatch, tmp_path):
    from core.inference import sandbox_windows_mxc

    cancel = threading.Event()
    plan = replace(_plan(tmp_path, "auto"), cancel_event = cancel)
    identity = "qualified-wxc"
    capability = os_sandbox.SandboxCapability(
        backend = "mxc-processcontainer",
        available = True,
        reason = "qualified",
        environment = "win32",
        profile_id = mxc_runtime.PROFILE_ID,
        environment_fingerprint = sandbox_windows_mxc._capability_fingerprint(
            identity, "python", plan.argv[0]
        ),
    )
    monkeypatch.setattr(sandbox_windows_mxc.mxc_runtime, "installation_identity", lambda: identity)
    monkeypatch.setattr(
        sandbox_windows_mxc.mxc_policy,
        "build_launch_request",
        lambda _plan: {"policyHash": "sha256:controlled"},
    )
    monkeypatch.setattr(
        sandbox_windows_mxc.subprocess,
        "Popen",
        lambda *_args, **_kwargs: pytest.fail("cancelled command was replayed on the host"),
    )

    prepared = sandbox_windows_mxc.prepare(plan, capability)
    cancel.set()
    with pytest.raises(os_sandbox.SandboxBuildError, match = "without host replay"):
        os_sandbox.spawn_prepared_launch(prepared)
    assert prepared.execution_record.execution_status == "not_started"
    assert prepared.execution_record.completion_status == "cancelled"
    assert prepared.execution_record.cleanup_status == "complete"


@pytest.mark.skipif(sys.platform != "win32", reason = "requires Windows MXC launch routing")
@pytest.mark.parametrize(
    ("stage", "may_have_started"), [("dispatch", True), ("engine", True), ("engine", False)]
)
def test_auto_failure_after_possible_dispatch_never_replays_on_host(
    monkeypatch, tmp_path, stage, may_have_started
):
    from core.inference import mxc_adapter, sandbox_windows_mxc

    plan = _plan(tmp_path, "auto")
    identity = "qualified-wxc"
    capability = os_sandbox.SandboxCapability(
        backend = "mxc-processcontainer",
        available = True,
        reason = "qualified",
        environment = "win32",
        profile_id = mxc_runtime.PROFILE_ID,
        environment_fingerprint = sandbox_windows_mxc._capability_fingerprint(
            identity, "python", plan.argv[0]
        ),
    )
    monkeypatch.setattr(os_sandbox, "capability_snapshot", lambda **_kwargs: capability)
    monkeypatch.setattr(sandbox_windows_mxc.mxc_runtime, "installation_identity", lambda: identity)
    monkeypatch.setattr(
        sandbox_windows_mxc.mxc_adapter,
        "spawn",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            mxc_adapter.MxcAdapterError(
                "WXC process state was lost",
                stage = stage,
                may_have_started = may_have_started,
            )
        ),
    )
    monkeypatch.setattr(
        sandbox_windows_mxc.subprocess,
        "Popen",
        lambda *_args, **_kwargs: pytest.fail("original command was replayed"),
    )
    prepared = os_sandbox.prepare_tool_launch(plan)
    with pytest.raises(os_sandbox.SandboxBuildError, match = "without host replay"):
        os_sandbox.spawn_prepared_launch(prepared)
    assert prepared.execution_record.execution_status == (
        "unknown_start" if may_have_started else "not_started"
    )


def test_uncertain_completion_is_terminal_and_invalidates_probe(monkeypatch, tmp_path):
    from core.inference import sandbox_windows_mxc

    prepared = os_sandbox.PreparedSandboxLaunch(
        argv = ("python.exe",),
        workdir = str(tmp_path),
        env = {},
        preexec_fn = None,
        backend = "mxc-processcontainer",
    )
    invalidated = []
    monkeypatch.setattr(
        sandbox_windows_mxc.mxc_adapter,
        "completion_result",
        lambda _proc: (_ for _ in ()).throw(RuntimeError("missing completion state")),
    )
    monkeypatch.setattr(
        sandbox_windows_mxc.mxc_probe, "invalidate_cache", lambda: invalidated.append(True)
    )
    with pytest.raises(os_sandbox.SandboxBuildError, match = "state is uncertain"):
        sandbox_windows_mxc.verify_success(prepared, object())
    assert invalidated == [True]


def test_public_full_remains_separate_from_tool_execution_mode():
    with pytest.raises(os_sandbox.SandboxUnavailableError, match = "not requestable"):
        tools._requested_execution_mode("full", False)
    assert tools._requested_execution_mode("auto", True) == "full"
    assert os_sandbox.PUBLIC_TOOL_EXECUTION_MODES == ("auto", "required")


def test_native_backends_do_not_import_or_reference_mxc():
    inference = Path(os_sandbox.__file__).parent
    for name in ("sandbox_linux.py", "sandbox_macos.py"):
        source = (inference / name).read_text(encoding = "utf-8").lower()
        assert "mxc" not in source


def test_non_windows_capability_does_not_import_windows_backend(monkeypatch):
    import sys

    sys.modules.pop("core.inference.sandbox_windows_mxc", None)
    monkeypatch.setattr(os_sandbox.sys, "platform", "unsupported-test-platform")
    capability = os_sandbox.capability_snapshot()
    assert not capability.available
    assert "core.inference.sandbox_windows_mxc" not in sys.modules


def test_nested_runtime_grants_collapse_to_their_outermost_root(monkeypatch, tmp_path):
    from core.inference import mxc_policy

    prefix = tmp_path / "venv"
    scripts = prefix / "Scripts"
    site_packages = prefix / "Lib" / "site-packages"
    base = tmp_path / "base-python"
    for path in (scripts, site_packages, base):
        path.mkdir(parents = True)
    executable = scripts / "python.exe"
    executable.touch()
    monkeypatch.setattr(mxc_policy.sys, "prefix", str(prefix))
    monkeypatch.setattr(mxc_policy.sys, "base_prefix", str(base))
    monkeypatch.setattr(mxc_policy.site, "getsitepackages", lambda: [str(site_packages)])
    monkeypatch.delenv("SystemRoot", raising = False)
    monkeypatch.delenv("WINDIR", raising = False)
    roots = mxc_policy._runtime_read_roots(str(executable))
    assert str(prefix) in roots and str(base) in roots
    assert str(scripts) not in roots and str(site_packages) not in roots
    assert len(roots) == len(set(roots))


def test_editable_package_sources_are_granted_read_only(monkeypatch, tmp_path):
    """The .pth or PEP 660 finder stays visible in site-packages; without its source the import fails only under MXC."""
    from core.inference import mxc_policy

    workdir = tmp_path / "workdir"
    package = tmp_path / "checkout" / "mypkg"
    for path in (workdir, package):
        path.mkdir(parents = True)
    module = tmp_path / "checkout" / "single_module.py"
    module.write_text("", encoding = "utf-8")
    monkeypatch.setattr(mxc_policy.sys, "platform", "win32")
    monkeypatch.setattr(os_sandbox, "model_library_roots", lambda: ())
    monkeypatch.setattr(os_sandbox, "editable_source_roots", lambda: (str(package), str(module)))
    monkeypatch.setattr(
        mxc_policy,
        "_runtime_read_roots",
        lambda executable, extra = (): [os.path.dirname(executable)],
    )
    readonly = mxc_policy.build_launch_request(_policy_plan(workdir))["config"]["filesystem"][
        "readonlyPaths"
    ]
    assert str(package) in readonly
    assert str(module) not in readonly
    assert str(tmp_path / "checkout") not in readonly


def test_uv_base_prefix_junction_grants_concrete_runtime(monkeypatch, tmp_path):
    from core.inference import mxc_policy

    prefix = tmp_path / "venv"
    prefix.mkdir()
    base = tmp_path / "cpython-3.13.14"
    base.mkdir()
    alias = tmp_path / "cpython-3.13"
    if os.name == "nt":
        import subprocess
        subprocess.run(
            ["cmd.exe", "/d", "/c", "mklink", "/J", str(alias), str(base)],
            check = True,
            capture_output = True,
        )
    else:
        alias.symlink_to(base, target_is_directory = True)
    monkeypatch.setattr(mxc_policy.sys, "prefix", str(prefix))
    monkeypatch.setattr(mxc_policy.sys, "base_prefix", str(alias))
    monkeypatch.setattr(mxc_policy.site, "getsitepackages", lambda: [])
    monkeypatch.delenv("SystemRoot", raising = False)
    monkeypatch.delenv("WINDIR", raising = False)
    roots = mxc_policy._runtime_read_roots(str(prefix / "python.exe"))
    assert str(base.resolve()) in roots
    assert str(alias) not in roots
    assert str(tmp_path) not in roots
    # Only Python's own base prefix is exempt; grants and workdirs must still reject redirects.
    with pytest.raises(mxc_policy.MxcPolicyError, match = "reparse point"):
        mxc_policy._runtime_read_roots(str(prefix / "python.exe"), [str(alias)])
    with pytest.raises(mxc_policy.MxcPolicyError, match = "reparse point"):
        mxc_policy._safe_canonical_path(str(alias), directory = True)


@pytest.fixture(autouse = True)
def _dacl_capable_pin(monkeypatch):
    # The AppContainer + DACL tier exists only in the MXC 1.0.1 pin; 1.1.0 turns all of it off.
    from core.inference import mxc_runtime
    monkeypatch.setenv(mxc_runtime.PIN_ENV, mxc_runtime.LEGACY_PIN.version)
