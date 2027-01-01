# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys

import pytest

from core.inference import mxc_adapter, mxc_policy, mxc_read_grants, mxc_runtime, os_sandbox

from .test_mxc_native_windows import _stage_installed_native_runtime  # noqa: F401


@pytest.fixture(autouse = True)
def _dacl_journal_outside_grants(monkeypatch, tmp_path, tmp_grants_allowed):
    if sys.platform == "win32":
        return
    outside = Path(os.path.abspath(os.sep)) / "unsloth-test-dacl-journal-never-created"
    monkeypatch.setattr(mxc_runtime, "dacl_state_path", lambda: outside)
    monkeypatch.setattr(mxc_runtime, "dacl_state_dir", lambda: tmp_path)


@pytest.fixture
def as_windows(monkeypatch, tmp_path):
    monkeypatch.setattr(mxc_policy.sys, "platform", "win32")
    # The interpreter may live above tmp_path, which would cover every approved folder.
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    monkeypatch.setattr(mxc_policy, "_runtime_read_roots", lambda *_: [os.path.realpath(runtime)])
    monkeypatch.setattr(mxc_policy, "_model_read_roots", lambda *_: [])
    ensured = []
    monkeypatch.setattr(mxc_read_grants, "ensure", lambda roots: ensured.append(list(roots)) or ())
    monkeypatch.setattr(mxc_read_grants, "revoke_recorded", lambda: ())
    monkeypatch.setattr(mxc_read_grants, "refresh_saved_switches", lambda: None)
    return ensured


def _plan(
    tmp_path,
    read = (),
    write = (),
):
    workdir = tmp_path / "session"
    workdir.mkdir(exist_ok = True)
    return os_sandbox.ToolLaunchPlan(
        argv = (os.path.realpath(sys.executable), "-c", "pass"),
        workdir = str(workdir),
        env = {"PATH": ""},
        execution_kind = "python",
        approved_read_paths = tuple(str(p) for p in read),
        approved_write_paths = tuple(str(p) for p in write),
    )


def _folder(
    tmp_path,
    name,
    files = ("data.csv",),
):
    folder = tmp_path / name
    folder.mkdir(parents = True)
    for file in files:
        (folder / file).write_text("x")
    return Path(os.path.realpath(folder))


def _filesystem(request):
    return request["config"]["filesystem"]


def _baseline(tmp_path):
    return _filesystem(mxc_policy.build_launch_request(_plan(tmp_path), run_id = "r"))


def test_empty_approvals_change_nothing(tmp_path, as_windows):
    plan = _plan(tmp_path)
    request = mxc_policy.build_launch_request(plan, run_id = "r")
    assert _filesystem(request)["readwritePaths"] == [os.path.realpath(plan.workdir)]
    assert request["approvedGrants"] == []
    legacy = mxc_policy.build_launch_request(
        os_sandbox.ToolLaunchPlan(
            argv = plan.argv, workdir = plan.workdir, env = plan.env, execution_kind = "python"
        ),
        run_id = "r",
    )
    assert legacy["policyHash"] == request["policyHash"]


def test_only_the_launch_owned_project_temp_dir_is_writable(tmp_path, as_windows):
    plan = _plan(tmp_path)
    parent = _folder(tmp_path, "studio-temp", files = ())
    scratch = _folder(parent, "call-one", files = ())
    other_call = _folder(parent, "call-two", files = ())
    plan = replace(
        plan,
        private_temp_dir = str(scratch),
        env = {key: str(scratch) for key in ("TEMP", "TMP", "TMPDIR")},
    )
    request = mxc_policy.build_launch_request(plan, run_id = "r")
    assert _filesystem(request)["readwritePaths"] == [os.path.realpath(plan.workdir), str(scratch)]
    assert [grant["path"] for grant in request["approvedGrants"]] == [str(scratch)]
    assert {f"{key}={scratch}" for key in ("TEMP", "TMP", "TMPDIR")} <= set(
        request["config"]["process"]["env"]
    )
    mxc_policy.verify_launch_identities(request)
    scratch.rename(parent / "finished-call")
    other_call.rename(scratch)
    with pytest.raises(mxc_policy.MxcPolicyError, match = "changed before WXC dispatch"):
        mxc_policy.verify_launch_identities(request)


def test_exactly_the_approved_folders_appear_with_their_access(tmp_path, as_windows):
    baseline = _baseline(tmp_path)
    reads = _folder(tmp_path, "reads")
    writes = _folder(tmp_path, "writes")
    request = mxc_policy.build_launch_request(_plan(tmp_path, [reads], [writes]), run_id = "r")
    filesystem = _filesystem(request)
    assert filesystem["readwritePaths"] == baseline["readwritePaths"] + [str(writes)]
    assert set(filesystem["readonlyPaths"]) - set(baseline["readonlyPaths"]) == {str(reads)}
    assert str(writes) not in filesystem["readonlyPaths"]
    assert str(reads) not in filesystem["readwritePaths"]
    assert {grant["path"] for grant in request["approvedGrants"]} == {str(reads), str(writes)}


def test_a_file_grant_becomes_its_checked_parent_folder(tmp_path, as_windows):
    baseline = _baseline(tmp_path)
    reads = _folder(tmp_path, "docs", files = ("sales.csv",))
    writes = _folder(tmp_path, "out", files = ("report.txt",))
    request = mxc_policy.build_launch_request(
        _plan(tmp_path, [reads / "sales.csv"], [writes / "report.txt"]), run_id = "r"
    )
    filesystem = _filesystem(request)
    assert set(filesystem["readonlyPaths"]) - set(baseline["readonlyPaths"]) == {str(reads)}
    assert filesystem["readwritePaths"][1:] == [str(writes)]


def test_a_changed_grant_changes_the_policy_hash(tmp_path, as_windows):
    one = _folder(tmp_path, "one")
    two = _folder(tmp_path, "two")
    first = mxc_policy.build_launch_request(_plan(tmp_path, [one]), run_id = "r")
    second = mxc_policy.build_launch_request(_plan(tmp_path, [two]), run_id = "r")
    as_write = mxc_policy.build_launch_request(_plan(tmp_path, (), [one]), run_id = "r")
    assert len({first["policyHash"], second["policyHash"], as_write["policyHash"]}) == 3


@pytest.mark.parametrize("credential", sorted(mxc_read_grants.CREDENTIAL_FILES))
def test_a_folder_holding_a_credential_file_is_dropped(tmp_path, as_windows, credential):
    baseline = _baseline(tmp_path)
    folder = _folder(tmp_path, "project", files = ("data.csv", credential))
    request = mxc_policy.build_launch_request(
        _plan(tmp_path, [folder / "data.csv", folder], [folder]), run_id = "r"
    )
    assert _filesystem(request) == baseline
    assert request["approvedGrants"] == []


def test_a_nested_credential_is_dropped(tmp_path, as_windows):
    baseline = _baseline(tmp_path)
    folder = _folder(tmp_path, "project")
    _folder(folder, "deep/er", files = (".env",))
    request = mxc_policy.build_launch_request(_plan(tmp_path, [folder]), run_id = "r")
    assert _filesystem(request) == baseline


@pytest.mark.skipif(sys.platform == "win32", reason = "symlinks need privileges on Windows")
def test_a_link_in_the_path_or_the_tree_is_dropped(tmp_path, as_windows):
    baseline = _baseline(tmp_path)
    real = _folder(tmp_path, "real")
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory = True)
    linked_tree = _folder(tmp_path, "tree")
    (linked_tree / "out").symlink_to(tmp_path, target_is_directory = True)
    request = mxc_policy.build_launch_request(
        _plan(tmp_path, [link, link / "data.csv", linked_tree], [link]), run_id = "r"
    )
    assert _filesystem(request) == baseline


def test_unsafe_targets_are_dropped(tmp_path, as_windows, monkeypatch):
    baseline = _baseline(tmp_path)
    journal_home = _folder(tmp_path, "journal-home")
    monkeypatch.setattr(mxc_runtime, "dacl_state_path", lambda: journal_home / "dacl.json")
    state = _folder(tmp_path, "studio-state")
    monkeypatch.setattr(os_sandbox, "studio_state_roots", lambda: (str(state),))
    request = mxc_policy.build_launch_request(
        _plan(tmp_path, [journal_home, state, Path(os.path.abspath(os.sep)), "relative"], [state]),
        run_id = "r",
    )
    assert _filesystem(request) == baseline


def test_grants_inside_the_workdir_or_a_write_grant_are_not_repeated(tmp_path, as_windows):
    plan = _plan(tmp_path)
    inside = _folder(Path(plan.workdir), "inner")
    writes = _folder(tmp_path, "writes")
    nested = _folder(writes, "nested")
    request = mxc_policy.build_launch_request(
        replace(
            plan,
            approved_read_paths = (str(inside), str(nested)),
            approved_write_paths = (str(inside), str(writes), str(nested)),
        ),
        run_id = "r",
    )
    filesystem = _filesystem(request)
    assert filesystem["readwritePaths"] == [os.path.realpath(plan.workdir), str(writes)]
    assert not {str(inside), str(nested)} & set(filesystem["readonlyPaths"])


def test_the_persistent_read_grant_cache_never_sees_approved_paths(
    tmp_path, as_windows, monkeypatch
):
    monkeypatch.setattr(mxc_policy, "dacl_fallback_enabled", lambda: True)
    reads = _folder(tmp_path, "reads")
    writes = _folder(tmp_path, "writes")
    request = mxc_policy.build_launch_request(_plan(tmp_path, [reads], [writes]), run_id = "r")
    assert str(reads) in _filesystem(request)["readonlyPaths"]
    assert as_windows, "the runtime roots still go through the cache"
    for roots in as_windows:
        assert not any(mxc_policy._within(root, str(reads)) for root in roots)
        assert not any(mxc_policy._within(root, str(writes)) for root in roots)


@pytest.mark.skipif(sys.platform == "win32", reason = "symlinks need privileges on Windows")
def test_an_approved_folder_swapped_for_a_link_refuses_dispatch(tmp_path, as_windows):
    reads = _folder(tmp_path, "reads")
    elsewhere = _folder(tmp_path, "elsewhere")
    request = mxc_policy.build_launch_request(_plan(tmp_path, [reads]), run_id = "r")
    mxc_policy.verify_launch_identities(request)
    moved = tmp_path / "moved"
    reads.rename(moved)
    reads.symlink_to(elsewhere, target_is_directory = True)
    with pytest.raises(mxc_policy.MxcPolicyError):
        mxc_policy.verify_launch_identities(request)


def _require_native_mxc():
    from .test_mxc_native_windows import _require_native_mxc as require
    require()


@pytest.mark.native_mxc
@pytest.mark.usefixtures("_stage_installed_native_runtime")
def test_native_approved_read_and_write_hold_for_one_launch(tmp_path):
    _require_native_mxc()
    workdir = tmp_path / "workdir"
    workdir.mkdir()
    reads = tmp_path / "reads"
    reads.mkdir()
    (reads / "sales.csv").write_text("ok")
    writes = tmp_path / "writes"
    writes.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    (other / "secret.txt").write_text("hidden")
    code = (
        "import sys\n"
        f"print(open({str(reads / 'sales.csv')!r}).read())\n"
        f"open({str(writes / 'out.txt')!r}, 'w').write('w')\n"
        "for probe in ("
        f"lambda: open({str(other / 'secret.txt')!r}).read(), "
        f"lambda: open({str(reads / 'new.txt')!r}, 'w').write('x')):\n"
        "    try:\n"
        "        probe()\n"
        "        sys.exit(3)\n"
        "    except OSError:\n"
        "        pass\n"
    )
    env = {
        key: value
        for key, value in os.environ.items()
        if key.upper() in {"SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP", "PATHEXT"}
    }
    plan = os_sandbox.ToolLaunchPlan(
        argv = (sys.executable, "-c", code),
        workdir = str(workdir),
        env = env,
        execution_kind = "python",
        timeout_seconds = 60,
        approved_read_paths = (os.path.realpath(reads / "sales.csv"),),
        approved_write_paths = (os.path.realpath(writes),),
    )
    request = mxc_policy.build_launch_request(plan)
    proc = mxc_adapter.spawn(
        request,
        popen_kwargs = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "creationflags": subprocess.CREATE_NO_WINDOW,
        },
    )
    output, _ = proc.communicate(timeout = 90)
    assert proc.returncode == 0, output
    assert (writes / "out.txt").read_text() == "w"
    assert not (reads / "new.txt").exists()
    plain = replace(
        plan,
        argv = (sys.executable, "-c", f"open({str(reads / 'sales.csv')!r}).read()"),
        approved_read_paths = (),
        approved_write_paths = (),
    )
    proc = mxc_adapter.spawn(
        mxc_policy.build_launch_request(plain),
        popen_kwargs = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "creationflags": subprocess.CREATE_NO_WINDOW,
        },
    )
    proc.communicate(timeout = 90)
    assert proc.returncode != 0


@pytest.mark.native_mxc
@pytest.mark.usefixtures("_stage_installed_native_runtime")
def test_native_an_approved_card_reads_writes_and_deletes_on_the_host(
    tmp_path, monkeypatch, tmp_grants_allowed
):
    from core.inference import tools

    _require_native_mxc()
    workdir, data, other = (tmp_path / name for name in ("chat", "data", "other"))
    for folder in (workdir, data, other):
        folder.mkdir()
    (data / "sales.csv").write_text("SALES-ROW")
    (data / "old.csv").write_text("old")
    (other / "secret.txt").write_text("SECRET-ROW")
    monkeypatch.setattr(tools, "_get_workdir", lambda session_id = None: str(workdir))
    for kind in ("python", "terminal"):
        assert os_sandbox.refresh_tool_isolation(kind)

    def approve(kind, text):
        card = tools.approval_sandbox_paths(
            kind, {"code" if kind == "python" else "command": text}, "live-approved"
        )
        assert isinstance(card, tools.ApprovedPaths), text
        return card

    def python(code):
        return tools._python_exec(
            code, session_id = "live-approved", host_access_approved = approve("python", code)
        )

    assert "SALES-ROW" in python(f"print(open({str(data / 'sales.csv')!r}).read())")
    assert tools._last_tool_execution_record.os_isolation
    out = python(f"open({str(data / 'out.csv')!r}, 'w').write('NEW')")
    assert (data / "out.csv").read_text() == "NEW", out
    out = python(f"import os\nos.remove({str(data / 'old.csv')!r})")
    assert not (data / "old.csv").exists(), out

    (workdir / "probe.py").write_text(f"print(open({str(other / 'secret.txt')!r}).read())")
    code = f"open({str(data / 'sales.csv')!r}).read()\nimport probe"
    assert "SECRET-ROW" not in python(code)

    command = f"type {data / 'sales.csv'}  \n"
    out = tools._bash_exec(
        command, session_id = "live-approved", host_access_approved = approve("terminal", command)
    )
    assert "SALES-ROW" in out
