# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import sys

import pytest

from core.inference import os_sandbox, tool_path_approval, tools
from core.inference.os_sandbox import PreparedSandboxLaunch, ToolExecutionRecord, ToolLaunchPlan

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason = "POSIX paths")

_SESSION = "__LOCALID_approved_paths"


@pytest.fixture(autouse = True)
def _grants_under_tmp(tmp_grants_allowed):
    pass


@pytest.fixture
def host(tmp_path, monkeypatch):
    home = tmp_path / "home" / "alice"
    (home / ".ssh").mkdir(parents = True)
    (home / ".ssh" / "id_rsa").write_text("key\n")
    (home / ".ssh" / "authorized_keys").write_text("key\n")
    (home / ".bashrc").write_text("# rc\n")
    data = tmp_path / "srv" / "data"
    data.mkdir(parents = True)
    (data / "sales.csv").write_text("a,b\n")
    workspace = tmp_path / "workspace"
    (workspace / ".cache").mkdir(parents = True)
    monkeypatch.setenv("HOME", str(home))
    # Only system roots are silent, so the temp folders read as host paths.
    monkeypatch.setattr(
        tool_path_approval, "_silent_roots", lambda: (("/usr", "/bin", "/lib", "/etc"), ())
    )
    return {
        "home": os.path.realpath(home),
        "data": os.path.realpath(data),
        "workspace": os.path.realpath(workspace),
        "workdir": tmp_path / "chat",
    }


def _jailed(monkeypatch, workdir):
    planned: list = []

    def prepare(plan):
        planned.append(plan)
        return PreparedSandboxLaunch(
            argv = ("true",),
            workdir = plan.workdir,
            env = plan.env,
            preexec_fn = plan.preexec_fn,
            backend = "bubblewrap",
            execution_record = ToolExecutionRecord(
                requested_mode = plan.requested_mode,
                effective_mode = "os_isolated",
                environment = sys.platform,
                backend = "bubblewrap",
                profile_id = "test",
                probe_generation = "test",
                os_isolation = True,
                retained_safeguards = (),
            ),
        )

    workdir.mkdir(exist_ok = True)
    monkeypatch.setattr(os_sandbox, "prepare_tool_launch", prepare)
    monkeypatch.setattr(tools, "_get_workdir", lambda session_id = None: str(workdir))
    monkeypatch.setattr(tools, "_account_confinement", lambda: None)
    return planned


def _grants(plans):
    return [(p.requested_mode, p.approved_read_paths, p.approved_write_paths) for p in plans]


def test_an_approved_read_of_a_named_file_grants_exactly_that_file(host, monkeypatch):
    planned = _jailed(monkeypatch, host["workdir"])
    sales = os.path.join(host["data"], "sales.csv")
    code = f"print(open({sales!r}).read())"
    assert tools._reaches_host_paths("python", code)
    approval = tools.ApprovedPaths.capture("python", code)
    tools._python_exec(code, None, 60, _SESSION, host_access_approved = approval)
    assert _grants(planned) == [("auto", (sales,), ())]
    record = tools._last_tool_execution_record
    assert record.os_isolation and f"approved_read:{sales}" in record.limitations


def test_an_approved_document_grants_exactly_that_file(host, monkeypatch):
    planned = _jailed(monkeypatch, host["workdir"])
    report = os.path.join(host["data"], "report.pdf")
    with open(report, "wb") as f:
        f.write(b"%PDF-1.4")
    code = f"import fitz\nprint(fitz.open({report!r})[0].get_text())"
    assert tools._reaches_host_paths("python", code)
    approval = tools.ApprovedPaths.capture("python", code)
    tools._python_exec(code, None, 60, _SESSION, host_access_approved = approval)
    assert _grants(planned) == [("auto", (report,), ())]


def test_a_new_file_does_not_grant_its_parent_folder(host, monkeypatch):
    planned = _jailed(monkeypatch, host["workdir"])
    target = os.path.join(host["data"], "out.csv")
    command = f"echo x > {target}"
    approval = tools.ApprovedPaths.capture("terminal", command)
    assert approval.paths == ((), (), (target,))
    tools._bash_exec(command, None, 60, _SESSION, host_access_approved = approval)
    assert not planned


def test_a_file_removal_never_grants_the_parent_directory(host, monkeypatch):
    planned = _jailed(monkeypatch, host["workdir"])
    target = os.path.join(host["data"], "sales.csv")
    command = f"rm {target}"
    approval = tools.ApprovedPaths.capture("terminal", command)
    tools._bash_exec(command, None, 60, _SESSION, host_access_approved = approval)
    assert _grants(planned) == [("auto", (), (target,))]


@pytest.mark.parametrize("exists", [True, False])
def test_the_reported_cache_dir_call_stays_jailed_without_the_home(host, monkeypatch, exists):
    planned = _jailed(monkeypatch, host["workdir"])
    cache = os.path.join(host["workspace"], ".cache")
    if not exists:
        os.rmdir(cache)
    command = f"./preflight.sh --cache-dir {cache}"
    assert tools._reaches_host_paths("terminal", command)
    approval = tools.ApprovedPaths.capture("terminal", command)
    tools._bash_exec(command, None, 60, _SESSION, host_access_approved = approval)
    assert _grants(planned) == ([("auto", (cache,), ())] if exists else [])
    for plan in planned:
        for path in (*plan.approved_read_paths, *plan.approved_write_paths):
            assert not os_sandbox._is_within(host["home"], path)


@pytest.mark.parametrize(
    "operand, writing",
    [
        ("{home}", False),
        ("{home}/.ssh", False),
        ("{home}/new.txt", True),
        ("{home}/.ssh/authorized_keys", True),
        ("{home}/.bashrc", True),
        ("{parent}", False),
        ("/", False),
    ],
)
def test_the_home_its_parents_and_credential_writes_are_never_granted(host, operand, writing):
    path = operand.format(home = host["home"], parent = os.path.dirname(host["home"]))
    assert tools._vetted_host_grant(path, writing) is None


def test_a_named_credential_file_is_readable_but_never_through_a_link(host, tmp_path):
    key = os.path.join(host["home"], ".ssh", "id_rsa")
    assert tools._vetted_host_grant(key, False) == key
    link = os.path.join(host["data"], "notes.txt")
    os.symlink(key, link)
    assert tools._vetted_host_grant(link, False) is None


def test_a_writable_folder_never_holds_a_config_folder(host):
    rc_folder = os.path.join(host["data"], "proj")
    os.makedirs(rc_folder)
    os.makedirs(os.path.join(rc_folder, ".config"))
    assert tools._vetted_host_grant(rc_folder, True) is None
    assert tools._vetted_host_grant(rc_folder, False) == rc_folder


def test_an_unapproved_call_is_unchanged(host, monkeypatch):
    planned = _jailed(monkeypatch, host["workdir"])
    sales = os.path.join(host["data"], "sales.csv")
    tools._bash_exec(f"cat {sales}", None, 60, _SESSION)
    assert _grants(planned) == [("auto", (), ())]
    assert not any(
        item.startswith("approved_") for item in tools._last_tool_execution_record.limitations
    )


def test_an_api_key_approval_grants_nothing(host, monkeypatch):
    planned = _jailed(monkeypatch, host["workdir"])
    monkeypatch.setattr(tools, "_api_host_access_refused", lambda: True)
    plan = ToolLaunchPlan(
        argv = ("true",), workdir = str(host["workdir"]), env = {}, requested_mode = "auto"
    )
    sales = os.path.join(host["data"], "sales.csv")
    tools._prepare_tool_launch(
        plan, host_access_approved = True, host_paths = ("terminal", f"cat {sales}")
    )
    assert _grants(planned) == [("required", (), ())]


def test_the_card_names_the_grants_only_when_the_os_sandbox_works(host, monkeypatch):
    from state.tool_approvals import sandbox_paths_for_card

    sales = os.path.join(host["data"], "sales.csv")
    arguments = {"command": f"cat {sales}"}
    monkeypatch.setattr(os_sandbox, "cached_tool_capability", lambda tool: (True, "bubblewrap", ""))
    assert sandbox_paths_for_card("terminal", arguments, _SESSION, "high").card() == {
        "read": [sales],
        "write": [],
    }
    assert sandbox_paths_for_card("terminal", arguments, _SESSION, "low") is None
    assert sandbox_paths_for_card("terminal", {"command": "ls"}, _SESSION, "high") is None
    monkeypatch.setattr(os_sandbox, "cached_tool_capability", lambda tool: None)
    assert sandbox_paths_for_card("terminal", arguments, _SESSION, "high") is None


def test_the_windows_card_cannot_expand_a_file_to_its_parent_folder(host, monkeypatch):
    from state.tool_approvals import sandbox_paths_for_card

    sales = os.path.join(host["data"], "sales.csv")
    monkeypatch.setattr(os_sandbox, "cached_tool_capability", lambda tool: (True, "mxc", ""))
    monkeypatch.setattr(tools.sys, "platform", "win32")
    approval = sandbox_paths_for_card("terminal", {"command": f"cat {sales}"}, _SESSION, "high")
    assert approval.paths == ((), (), (sales,))
    assert approval.card() == {"read": [], "write": []}


def test_backends_never_receive_a_root_home_or_ancestor_grant(tmp_path, monkeypatch):
    # tools.py vets every grant; os_sandbox drops the broad ones again before any backend sees them.
    from core.inference import os_sandbox

    home = tmp_path / "home" / "u"
    (home / "Documents").mkdir(parents = True)
    monkeypatch.setenv("HOME", str(home))
    named = str(home / "Documents")
    kept = os_sandbox._never_broad_grants((os.sep, str(home), str(home.parent), named, "relative"))
    assert kept == (named,)


@pytest.mark.parametrize("kind", ["python", "terminal"])
def test_scoped_approval_requires_isolated_launch(host, monkeypatch, kind):
    path = os.path.join(host["data"], "sales.csv")
    call = ("python", f"open({path!r})") if kind == "python" else ("terminal", f"cat {path}")
    plan = ToolLaunchPlan(
        argv = ("true",), workdir = str(host["workdir"]), env = {}, execution_kind = kind
    )

    approval = tools.ApprovedPaths.capture(*call)

    def unavailable(plan):
        raise os_sandbox.SandboxUnavailableError("unavailable")

    monkeypatch.setattr(os_sandbox, "prepare_tool_launch", unavailable)
    with pytest.raises(os_sandbox.SandboxUnavailableError):
        tools._prepare_tool_launch(plan, host_access_approved = approval, host_paths = call)
    monkeypatch.setattr(
        os_sandbox, "prepare_tool_launch",
        lambda plan: tools._software_safeguards_launch(plan, "test"),
    )
    with pytest.raises(os_sandbox.SandboxBuildError, match = "Scoped file access"):
        tools._prepare_tool_launch(plan, host_access_approved = approval, host_paths = call)


def test_replacing_a_file_after_approval_prevents_launch(host, monkeypatch):
    planned = _jailed(monkeypatch, host["workdir"])
    target = os.path.join(host["data"], "sales.csv")
    call = ("terminal", f"cat {target}")
    approval = tools.ApprovedPaths.capture(*call)
    os.rename(target, target + ".old")
    with open(target, "w") as stream:
        stream.write("new file")
    plan = ToolLaunchPlan(
        argv = ("true",), workdir = str(host["workdir"]), env = {}, execution_kind = "terminal"
    )
    with pytest.raises(os_sandbox.SandboxBuildError, match = "approved paths changed"):
        tools._prepare_tool_launch(plan, host_access_approved = approval, host_paths = call)
    assert not planned
